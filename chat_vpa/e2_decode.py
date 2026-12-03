# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_decode.py -- E2's drafter in the decoding loop (docs/e2.md, Section 4): the released model's own assisted
``generate``, greedy, with the KV-injected block drafter proposing each cycle's tokens in one call.

    python -m chat_vpa.e2_decode --model MODEL --e2 runs/e2/train --drafter a1=ASSETS/models/gemma-4-E2B-it-assistant \\
        --prompts runs/e1-protocol/prompts/ifeval.jsonl --limit 40 --max-new-tokens 512 --dtype fp32 \\
        --arms ar a1:2 e2:7 e2:15 --out runs/e2/decode/dev-fp32

Arms (E1's rules, docs/e1.md, Section 3.1: one prompt at a time, the arms of a prompt back to back, ``ar`` first
and the reference of every comparison):

    ar             the model alone (``e1_decode``'s arm)
    D:G[:clean]    a drafter of ``--drafter D=PATH`` through ``e1_decode`` (Google's drafter as E1's bar)
    e2:G           E2's drafter: one call drafts the block's B - 1 tokens, the target verifies the first G
    e2:G:oracle    the same calls, but the drafts handed to the target are its own continuation (the ``ar`` arm's
                   tokens of this prompt), so every draft is accepted. **It conditions on the reference**: it
                   measures what a cycle costs when everything is accepted, and is never a result (agreement 5).

The loop is Transformers' ``_assisted_decoding``: the target verifies the anchor and the drafts in one pass, keeps
the drafts that equal its own argmax and adds its next token, so whatever the drafter proposes, the output is the
target's own greedy text in exact arithmetic (R1 is read per precision, as in E1). ``KVBlockCandidates`` replaces
Transformers' candidate generator for this drafter: it asks the target's passes for the tapped layers' states only,
keeps the drafter's cache of context keys and values (``e2_drafter.ContextCache``), and before each draft extends
it by the positions the target has just accepted: all of the prompt after the prefill, then the anchor and the
accepted drafts of each cycle. So the context is always every token before the new anchor, as in training.

``samples.jsonl`` and ``summary.json`` are ``e1_decode``'s (``summarize``: decode tok/s, tokens per cycle,
exactness against ``ar``, paired-bootstrap speed-ups), so E1's readers apply; an e2 record also holds each cycle's
anchor (``anchors``, new-token indices: a cycle at anchor j yields the tokens up to the next cycle's anchor).
Nothing of the sealed test set is decoded here.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from chat_vpa.e2_drafter import ContextCache, KVBlockDrafter, block_logits

__all__ = ["Gemma4AssistantKVBlockDrafter", "decode_e2", "kv_block_candidates", "parse_arms", "run_table"]

_E2_ARM = re.compile(r"^e2:([1-9]\d*)(:oracle)?$")


class Gemma4AssistantKVBlockDrafter(nn.Module):
    """E2's drafter as the assistant of Transformers' assisted ``generate``. The class name begins as Transformers
    requires of an assistant that reads the target's outputs; ``KVBlockCandidates`` calls it once per cycle, so a
    hook on it counts the drafter's passes. It reads the target's embedding and output matrices and owns none of
    its weights."""

    drafts_kv_blocks = True

    def __init__(self, drafter: KVBlockDrafter, target: Any) -> None:
        from transformers import GenerationConfig

        super().__init__()
        self.drafter = drafter
        self.config = target.config                       # the same vocabulary, as generate checks
        self.block_size = drafter.spec.block_size
        self.generation_config = GenerationConfig(num_assistant_tokens=self.block_size - 1,
                                                  num_assistant_tokens_schedule="constant")
        self._target = (target,)                          # a tuple: not a submodule of the drafter
        self.replay: tuple[int, Sequence[int]] | None = None    # (prompt length, the reference's new tokens)
        self.cycle_lengths: list[int] = []                # the sequence's length at each cycle's start

    @property
    def device(self) -> torch.device:
        return next(self.drafter.parameters()).device

    @torch.no_grad()
    def forward(self, cache: ContextCache, features: Tensor, anchor: Tensor, count: int) -> Tensor:
        """One cycle: ``cache`` grows by ``features`` (the tap states of the positions accepted since the last
        cycle), and the block after ``anchor`` (``[1]``) is drafted. Returns its first ``count`` drafts ``[1, count]``."""
        target = self._target[0]
        cache.extend(features)
        embedding = target.get_input_embeddings()(anchor)[0]
        hidden = self.drafter.draft(cache, embedding)[:count]
        logits = block_logits(hidden, target.get_output_embeddings().weight, None, self.drafter.spec.banned)
        return logits.argmax(-1)[None]


@lru_cache(maxsize=1)
def _candidates_class() -> Any:
    from transformers.generation.candidate_generator import SinglePositionMultiTokenCandidateGenerator

    class KVBlockCandidates(SinglePositionMultiTokenCandidateGenerator):
        def __init__(self, assistant_model: Any, *args: Any, **kwargs: Any) -> None:
            if not getattr(assistant_model, "drafts_kv_blocks", False):
                raise ValueError(f"{type(assistant_model).__name__} is not E2's block drafter")
            super().__init__(assistant_model, *args, **kwargs)
            self.taps = list(assistant_model.drafter.spec.taps)
            self.model_kwargs_overrides = {"output_hidden_states": self.taps}
            self._cache = ContextCache(assistant_model.drafter)   # generate builds a generator anew per call

        def get_candidates(self, input_ids: Tensor, model_kwargs: dict[str, Any], model_outputs: Any,
                           is_first_iteration: bool, n_last_matches: int, **kwargs: Any) -> Any:
            if is_first_iteration:                                # as Transformers: the prefill first
                return input_ids, None
            assistant = self.assistant_model
            assistant.cycle_lengths.append(int(input_ids.shape[1]))
            count = min(int(self.num_assistant_tokens), self.main_model_max_length - input_ids.shape[1] - 1,
                        assistant.block_size - 1)
            if count <= 0:
                return input_ids, None
            states = getattr(model_outputs, "hidden_states", None)
            if states is None or any(states[i] is None for i in self.taps):
                raise ValueError("the target's pass did not return the tapped layers' states")
            anchor = input_ids.shape[1] - 1                       # the last token: the target has not read it
            new = anchor - self._cache.length                     # the positions accepted since the last cycle
            if not 0 < new <= states[self.taps[0]].shape[1]:
                raise ValueError(f"the target's last pass covers {states[self.taps[0]].shape[1]} positions, but "
                                 f"{new} were accepted since the drafter's last cycle")
            device = assistant.device
            features = torch.cat([states[i][:, :new].to(device) for i in self.taps], dim=-1)
            drafts = assistant(self._cache, features, input_ids[:, -1].to(device), count)
            if assistant.replay is not None:
                start, reference = assistant.replay
                wanted = list(reference[input_ids.shape[1] - start:input_ids.shape[1] - start + count])
                if len(wanted) == count:                          # past the reference's end: the real drafts
                    drafts = torch.tensor([wanted], dtype=torch.long, device=device)
            return torch.cat([input_ids, drafts.to(input_ids.device)], dim=1), None

    return KVBlockCandidates


@contextmanager
def kv_block_candidates() -> Iterator[None]:
    """Within the block, ``generate`` builds ``KVBlockCandidates`` where it would build Transformers' own candidate
    generator for a Gemma 4 assistant (it looks the class up by name at each call, as ``e1_decode`` relies on)."""
    import transformers.generation.utils as generation

    original = generation.SinglePositionMultiTokenCandidateGenerator
    generation.SinglePositionMultiTokenCandidateGenerator = _candidates_class()
    try:
        yield
    finally:
        generation.SinglePositionMultiTokenCandidateGenerator = original


@torch.no_grad()
def decode_e2(model: Any, assistant: Gemma4AssistantKVBlockDrafter, ids: Tensor, g: int, max_new_tokens: int,
              reference: Sequence[int] | None = None) -> dict[str, Any]:
    """One greedy response with E2's drafter at draft length ``g``, as ``e1_decode.decode_once`` records it. With
    ``reference`` (the ``ar`` arm's new tokens for this prompt) the drafts handed to the target are the reference's
    (the oracle arm)."""
    from chat_vpa.e1_common import synchronizer
    from chat_vpa.e1_decode import PassCounter, _Arrival

    if not 1 <= g <= assistant.block_size - 1:
        raise ValueError(f"the block drafts {assistant.block_size - 1} tokens a cycle: G is 1 to that, not {g}")
    sync = synchronizer(ids.device)
    assistant.generation_config.num_assistant_tokens = g
    assistant.generation_config.num_assistant_tokens_schedule = "constant"
    assistant.replay = None if reference is None else (int(ids.shape[1]), list(reference))
    assistant.cycle_lengths = []
    arrival = _Arrival(sync)
    target, drafter = PassCounter(model), PassCounter(assistant)
    try:
        with kv_block_candidates():
            sync()
            start = time.perf_counter()
            output = model.generate(ids, attention_mask=torch.ones_like(ids), streamer=arrival, assistant_model=assistant,
                                    max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                    top_k=None)
            sync()
            end = time.perf_counter()
    finally:
        target.close()
        drafter.close()
        assistant.replay = None
    tokens = output[0, ids.shape[1]:].tolist()
    first = (arrival.first_time - start) if arrival.first_time is not None else end - start
    return {"tokens": tokens, "seconds": end - start, "first_seconds": first,
            "first_tokens": arrival.first_tokens if arrival.first_time is not None else len(tokens),
            "target_passes": target.calls, "drafter_passes": drafter.calls,
            "anchors": [n - int(ids.shape[1]) - 1 for n in assistant.cycle_lengths]}


def parse_arms(texts: Sequence[str], labels: Sequence[str]) -> list[dict[str, Any]]:
    """The arms of a table: ``e2:G`` and ``e2:G:oracle`` here, everything else by ``e1_decode.parse_arm``."""
    from chat_vpa.e1_decode import parse_arm

    arms: list[dict[str, Any]] = []
    for text in texts:
        match = _E2_ARM.match(text)
        if match:
            g, oracle = int(match.group(1)), bool(match.group(2))
            arms.append({"name": f"e2-{g}" + ("-oracle" if oracle else ""), "kind": "e2", "g": g, "oracle": oracle})
        else:
            arm = parse_arm(text, labels)
            arms.append({"name": arm.name, "kind": "e1", "arm": arm})
    if not arms or arms[0]["name"] != "ar" or len({a["name"] for a in arms}) != len(arms):
        raise ValueError("--arms must start with 'ar' and name each arm once")
    return arms


def run_table(model: Any, tokenizer: Any, prompts: Sequence[dict[str, str]], arms: Sequence[dict[str, Any]],
              e2: Gemma4AssistantKVBlockDrafter | None, others: dict[str, Any], max_new_tokens: int, warmup: int = 2,
              sink: Callable[[dict[str, Any]], None] | None = None, log: Callable[[str], None] | None = None
              ) -> list[dict[str, Any]]:
    """Every arm on every prompt, the arms of a prompt back to back; ``warmup`` prompts are decoded first for 16
    tokens and thrown away. Returns ``e1_decode``'s records."""
    from chat_vpa.e1_common import chat_ids
    from chat_vpa.e1_decode import decode_once

    device = next(model.parameters()).device
    encoded = [torch.tensor([chat_ids(tokenizer, row["prompt"])], dtype=torch.long, device=device) for row in prompts]

    def one(arm: dict[str, Any], ids: Tensor, budget: int, reference: Sequence[int] | None) -> dict[str, Any]:
        if arm["kind"] == "e1":
            return decode_once(model, others, ids, arm["arm"], budget)
        if e2 is None:
            raise ValueError(f"the arm {arm['name']} needs E2's drafter (--e2 or --untrained)")
        return decode_e2(model, e2, ids, arm["g"], budget, reference if arm["oracle"] else None)

    for ids in encoded[:warmup]:
        reference = None
        for arm in arms:
            record = one(arm, ids, min(max_new_tokens, 16), reference)
            if arm["name"] == "ar":
                reference = record["tokens"]
    records: list[dict[str, Any]] = []
    for index, (row, ids) in enumerate(zip(prompts, encoded, strict=True)):
        reference = None
        for arm in arms:
            record = {"id": row["id"], "arm": arm["name"], "prompt_tokens": int(ids.shape[1]),
                      **one(arm, ids, max_new_tokens, reference)}
            if arm["name"] == "ar":
                reference = record["tokens"]
            records.append(record)
            if sink is not None:
                sink(record)
        if log is not None and (index + 1) % 10 == 0:
            log(f"  {index + 1}/{len(prompts)} prompts")
    return records


def load_e2(path: Path | None, untrained: bool, target: Any, tokenizer: Any, dtype: str, device: torch.device,
            allow_unfinished: bool = False, **overrides: Any) -> tuple[Gemma4AssistantKVBlockDrafter, dict[str, Any]]:
    """E2's drafter for a table: a run's final checkpoint, or (``untrained``) a new drafter with its initial
    weights, which drafts nothing the target accepts and costs what a trained one costs."""
    from chat_vpa.e1_common import torch_dtype
    from chat_vpa.e2_drafter import build_drafter, load_drafter, spec_for

    if untrained:
        drafter = build_drafter(target, spec_for(target, tokenizer, **overrides)).to(device, torch_dtype(dtype)).eval()
        info: dict[str, Any] = {"path": None, "untrained": True, "step": 0, "steps": 0}
    else:
        if path is None:
            raise ValueError("give --e2 RUN or --untrained")
        drafter, info = load_drafter(path, device, torch_dtype(dtype))
        if int(info.get("step", 0)) < int(info.get("steps", 0)) and not allow_unfinished:
            raise ValueError(f"{info['path']} is at step {info['step']} of {info['steps']}: the final checkpoint is "
                             "measured (--allow-unfinished for a dry run)")
    if drafter.spec.hidden_size != target.get_input_embeddings().weight.shape[1]:
        raise ValueError("the drafter's width is not this target's")
    return Gemma4AssistantKVBlockDrafter(drafter, target).eval(), {**info, "spec": drafter.spec.to_dict()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2: greedy decoding with the KV-injected block drafter", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--e2", type=Path, default=None, help="a run directory of e2_train, or a checkpoint")
    p.add_argument("--untrained", action="store_true", help="a new drafter with its initial weights (cost only)")
    p.add_argument("--allow-unfinished", action="store_true")
    p.add_argument("--drafter", action="append", default=[], metavar="LABEL=PATH", help="an e1_decode drafter (a1=...)")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["ar", "e2:7", "e2:15"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, file_sha256, load_target, read_prompts, write_json
    from chat_vpa.e1_decode import _markdown, load_drafter, summarize
    from chat_vpa.e2_data import refuse_sealed

    paths: dict[str, str] = {}
    for item in args.drafter:
        label, _, path = item.partition("=")
        if not path or not re.fullmatch(r"[a-z][a-z0-9]*", label) or label in ("ar", "lookup", "mtp", "e2") or label in paths:
            raise SystemExit(f"--drafter takes LABEL=PATH with a new lower-case label, not {item!r}")
        paths[label] = path
    try:
        arms = parse_arms(args.arms, ("mtp", *paths))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    prompts = read_prompts(args.prompts, args.limit)
    refuse_sealed(row["id"] for row in prompts)
    device = resolve_device(args.device)
    model, tokenizer = load_target(args.model, args.dtype, device)
    e2, info = None, None
    try:
        if any(a["kind"] == "e2" for a in arms):
            e2, info = load_e2(args.e2, args.untrained, model, tokenizer, args.dtype, device, args.allow_unfinished)
        used = sorted({a["arm"].label for a in arms if a["kind"] == "e1" and a["arm"].kind == "mtp"})
        others = {label: load_drafter(paths[label], args.dtype, device, model, tokenizer) for label in used}
    except ValueError as error:
        raise SystemExit(str(error)) from None
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "samples.jsonl", "w", encoding="utf-8") as handle:
        def sink(record: dict[str, Any]) -> None:
            handle.write(json.dumps({**record, "text": tokenizer.decode(record["tokens"])}, ensure_ascii=False) + "\n")
            handle.flush()

        records = run_table(model, tokenizer, prompts, arms, e2, others, args.max_new_tokens, args.warmup, sink,
                            lambda text: print(text, file=sys.stderr, flush=True))
    summary = summarize(records, [a["name"] for a in arms])
    write_json(args.out / "summary.json", {
        "what": "E2: greedy decoding with the KV-injected block drafter, measured (docs/e2.md, Section 4)",
        "environment": environment(device, args.dtype), "model": str(args.model), "e2": info,
        "drafters": {label: paths[label] for label in used}, "prompts": str(args.prompts),
        "prompts_sha256": file_sha256(args.prompts), "limit": args.limit, "max_new_tokens": args.max_new_tokens,
        "warmup": args.warmup, "oracle_arms": [a["name"] for a in arms if a.get("oracle")], "arms": summary})
    text = _markdown(summary)
    oracle = [a["name"] for a in arms if a.get("oracle")]
    if oracle:
        text += ("\n\n" + ", ".join(oracle) + ": the drafts are the reference's own tokens. A cost measurement that "
                 "conditions on the reference, never a result.")
    (args.out / "table.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
