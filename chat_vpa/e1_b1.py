# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e1_b1.py -- B1 of E1's Step 1 (docs/e1.md, Sections 11.6 and 11.17): E0's Block-DFM realizer on the frozen
instruction-tuned target, as a block drafter that the target verifies.

    python -m chat_vpa.e1_b1 train --model ASSETS/models/gemma-4-E2B-it --rollouts runs/e1-step1/rollouts/train \\
        --held-out runs/e1-step1/rollouts/held-out --run runs/e1-step1/b1 [--stop-at 100]
    python -m chat_vpa.e1_b1 count --model ASSETS/models/gemma-4-E2B-it --run runs/e1-step1/b1 \\
        --table runs/e1-step1/measure/l4-fp32 --prompts ASSETS/prompts/dev.jsonl --out runs/e1-step1/b1/count

**S13, as registered (27 November 2026).** E0's realizer -- rank-64 LoRA, the mask embedding, the (t, h)
modulation, no registers -- on the frozen ``google/gemma-4-E2B-it``, B = 16, trained anew with T16's recipe
(``train_e0``: L_DFM, docs/e0.md C1; C7's optimisation) on the target's own greedy rollouts of Section 11.3, at one
step only (K = 1: every block of every training state is all masked, t = 0, h = 1). The data: per rollout, its
chat prompt as the target saw it (``prompt_ids``) and its response with the stop token that ended it, so that the
drafter learns where the target stops; a response that the 256-token budget ended keeps its whole blocks only
(16 of 16 at 256 tokens), so that no block teaches a stop that the target did not make. The canvas need not end in
<eos> (``collate_blocks(require_eos=False)``); the slots after a stop token are E0's <eos> filling at weight 0.1.
Held-out: the first ``val_examples`` held-out rollouts. The memory check's worst case is the longest prompt of the
data (``max_prompt_tokens``, set when a run starts) with a whole canvas. Checkpoints are of stage ``e1-b1``: E0's
tools refuse them.

**S14, as amended by the author on 30 November 2026.** 10,000 steps of 32 examples; then the count first: tokens
per cycle at K = 1 along the ``ar`` continuations of a decode table (the float32 table's 100 development prompts),
each cycle one draft of B tokens from the committed text and the target's verification, a + 1 tokens for a
accepted (``e1_bridge.simulate``). The gate: the count's point value at least 2.3 tokens per cycle (the bar
against the model alone, *predicted* in Section 11.15), its paired interval over prompts beside it. Only if it
clears is the wall-clock loop built and measured (R8). The count also gives tokens per backbone pass (a cycle is
two passes: the realizer's and the verification's), the drafts at the training's block boundaries per slot, the
committed-stream check (the backbone through this repository's path, B = K = 1, adapters off: in exact
arithmetic it is accepted everywhere) and, per prompt, the first cycle's draft and its text.

**The decoding loop (R8; docs/e1.md, Section 11.19).** The count cleared the gate (2.943 [2.860, 3.037] tokens per
cycle), so B1 is measured in the loop that A3-0 runs in: Transformers' assisted ``generate``, with the released
model verifying each cycle's drafts in its own pass. ``Gemma4AssistantBlockDrafter`` is B1 in that loop.

- *The weights.* Two float32 copies of the target do not fit on the L4, so B1's realizer is built on
  ``drafter_view``: a second module tree over the target's own weights (new objects for the text model, its layers
  and their attention and MLP, which the realizer modifies in place; every parameter, buffer and other module the
  target's). The target's passes run through no adapter wrapper, and nothing is copied.
- *The keys.* The drafter reads the frozen backbone's keys and values of everything committed (Rule 1). At its
  first cycle it takes them from the target's own cache after the target's prefill: its full-attention layers hold
  every position, and its sliding layers the last W - 1. That is every key a window reads, because a window row at
  or after the cache's end attends no further back than W - 1 positions. The older sliding positions are zeros that
  no row attends to. From then on it keeps its own cache: each cycle's fused pass commits the tokens accepted since
  the last one (the anchor and the drafts the target kept) through the frozen blocks, and drafts the next window,
  in one pass (Prop. 2). So a cycle is two passes: the realizer's and the verification.
- *The draft.* As the count drafts: K = 1, all B slots masked, the anchor the last token (the one the target has
  not read yet), each slot the argmax of its posterior without [MASK], <pad> and <bos> (``block_sampler``'s draw at
  temperature 0). A cycle verifies the first G drafts (G <= B).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from chat_vpa.block_data import BlockBatch, collate_blocks
from chat_vpa.data import Example
from chat_vpa.e1_common import write_json
from chat_vpa.train_e0 import E0Config, E0Trainer

__all__ = ["B1Config", "B1Trainer", "GATE", "Gemma4AssistantBlockDrafter", "block_drafter", "chat_examples", "count",
           "drafter_view", "is_b1_run", "rollouts_fingerprint"]

STAGE = "e1-b1"
GATE = 2.3                       # S14 as amended: tokens per cycle against the model alone (predicted, 11.15)
BESIDE = {"A2 at G = 4 (predicted bar, 11.15)": 3.5, "A3-0 at G = 6 (predicted bar, 11.15)": 3.7}


@dataclass
class B1Config(E0Config):
    """E0's configuration with S13's values: K = 1 only, the instruction-tuned target, the chat rollouts."""

    step_budgets: list[int] = field(default_factory=lambda: [1])             # S13: one step
    model: str = "google/gemma-4-E2B-it"
    held_out: str = ""                     # the held-out rollouts' directory (recorded)
    val_examples: int = 500                # the first held-out rollouts the held-out loss is measured on

    def check(self) -> B1Config:
        super().check()
        if self.step_budgets != [1]:
            raise SystemExit("B1 trains at one step (S13): step_budgets must be [1]")
        if self.val_examples < 1:
            raise SystemExit("val_examples must be positive")
        return self


def chat_examples(records: Iterable[dict[str, Any]], block_size: int) -> tuple[list[Example], dict[str, int]]:
    """Rollout records (``e1_rollouts``) -> examples: the chat prompt, and the response followed by its stop token;
    a response without one (the budget ended it) cut to its whole blocks. Returns what was kept and dropped."""
    out: list[Example] = []
    counts = {"rollouts": 0, "stopped": 0, "budget": 0, "dropped_empty": 0}
    for r in records:
        counts["rollouts"] += 1
        response = [int(t) for t in r["response_ids"]]
        if r.get("stop_id") is not None:
            canvas = [*response, int(r["stop_id"])]
            counts["stopped"] += 1
        else:
            canvas = response[: len(response) // block_size * block_size]
            counts["budget"] += 1
        if not canvas or len(r["prompt_ids"]) < 2:
            counts["dropped_empty"] += 1
            continue
        out.append(Example([int(t) for t in r["prompt_ids"]], canvas, "chat"))
    return out, counts


def rollouts_fingerprint(directory: str | Path) -> str:
    """SHA-256 over the finished chunks of a rollout directory, in order (each chunk's own SHA-256)."""
    from chat_vpa.e1_common import file_sha256

    paths = [p for p in sorted(Path(directory).glob("chunk-*.jsonl")) if p.with_suffix(".json").exists()]
    if not paths:
        raise SystemExit(f"no finished chunk under {directory}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{path.name} {file_sha256(path)}\n".encode())
    return digest.hexdigest()


class B1Trainer(E0Trainer):
    """E0's trainer with B1's checkpoints and canvases that need not end in <eos>."""

    stage = STAGE

    def collate(self, examples: Sequence[Example]) -> BlockBatch:
        return collate_blocks(examples, self.cfg.block_size, self.tokenizer.eos_id, require_eos=False)


# ---------------------------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------------------------

def _build(model: Any, spec: Any, cfg: B1Config, payload: dict[str, Any] | None = None, view: bool = False) -> Any:
    """E0's realizer on ``model`` (the target, loaded by ``load_gemma4``) inside a block model, as ``train_e0``
    builds it; with a checkpoint's ``payload``, its trained state. The encoders of other modalities are dropped.
    With ``view`` the realizer is built on ``drafter_view`` of ``model``'s text model, and ``model`` stays the
    released model (the decoding loop)."""
    from chat_vpa.backbone import Stage0Realizer
    from chat_vpa.block_dfm import BlockDFM

    torch.manual_seed(cfg.seed)
    if view:
        inner = model.model
        realizer = Stage0Realizer(drafter_view(getattr(inner, "language_model", inner)), model.lm_head, spec)
    else:
        realizer = Stage0Realizer.from_pretrained_model(model, spec)
    for tower in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(model.model, tower):
            setattr(model.model, tower, None)                    # text only: frees the encoders' memory
    block_model = BlockDFM(realizer, num_registers=cfg.num_registers, register_seed=cfg.register_seed)
    if payload is not None:
        realizer.load_trainable_state(payload["trainable"])
        if cfg.num_registers:
            with torch.no_grad():
                block_model.registers.copy_(payload["registers"].to(block_model.registers.dtype))
    return block_model


def train(args: argparse.Namespace) -> int:
    from chat_vpa.backbone import RealizerSpec, load_gemma4
    from chat_vpa.data import HFTokenizer
    from chat_vpa.device import resolve_device
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.runtime import load_checkpoint
    from chat_vpa.train import _overrides
    from chat_vpa.train_e0 import EpochStream

    device = resolve_device(args.device)
    args.run.mkdir(parents=True, exist_ok=True)
    last = args.run / "last.pt"
    payload = load_checkpoint(last) if last.exists() else None
    if payload is not None:
        if payload.get("stage") != STAGE:
            raise SystemExit(f"{last} is a {payload.get('stage', 'stage0')!r} checkpoint, not B1's")
        cfg = B1Config.from_dict(payload["config"]).check()
        if args.set:
            print("resuming: --set is ignored (the run's configuration is in its checkpoint)", file=sys.stderr)
    else:
        cfg = _overrides(B1Config(), args.set).check()
        cfg.data, cfg.held_out, cfg.model = str(args.rollouts), str(args.held_out), str(args.model)
    model, hf_tokenizer = load_gemma4(str(args.model), revision=cfg.revision, token=os.environ.get("HF_TOKEN") or None)
    tokenizer = HFTokenizer(hf_tokenizer)
    fingerprint = rollouts_fingerprint(args.rollouts)
    if payload is not None and payload.get("data_fingerprint") not in (None, fingerprint):
        raise SystemExit(f"{args.rollouts} is not the rollouts this run started with")
    examples, counts = chat_examples(read_rollouts(args.rollouts), cfg.block_size)
    validation, _ = chat_examples(read_rollouts(args.held_out, cfg.val_examples), cfg.block_size)
    if not examples or not validation:
        raise SystemExit("no training or no held-out example")
    if payload is None:                    # the memory check's worst case: the data's longest prompt, a whole canvas
        cfg.max_prompt_tokens = max(len(e.prompt_ids) for e in [*examples, *validation])
    spec = RealizerSpec(mask_id=tokenizer.mask_id, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                        modulation=cfg.modulation)
    block_model = _build(model, spec, cfg).to(device)
    stream = EpochStream(examples, cfg.data_seed, payload["stream"] if payload else None)
    trainer = B1Trainer(block_model, tokenizer, cfg, stream, {"rollouts": validation}, args.run, device)
    trainer.data_fingerprint = fingerprint
    if payload is not None:
        trainer.restore(payload)
        print(f"resumed {last} at step {trainer.step}", file=sys.stderr)
    elif not args.no_memory_check:
        report = trainer.fit_memory()
        (args.run / "memory.json").write_text(json.dumps(report, indent=2))
        print(f"memory check: {json.dumps(report)}", file=sys.stderr)
    trainable = sum(p.numel() for p in block_model.trainable_parameters())
    write_json(args.run / "config.json", {
        **cfg.to_dict(), "stage": STAGE, "trainable_parameters": trainable, "data_fingerprint": fingerprint,
        "train_examples": len(examples), "validation_examples": len(validation), "data": counts,
        "tokenizer": {"bos": tokenizer.bos_id, "eos": tokenizer.eos_id, "pad": tokenizer.pad_id,
                      "mask": tokenizer.mask_id, "vocab_size": tokenizer.vocab_size}})
    print(f"B1 (B = {cfg.block_size}, K = 1): {trainable / 1e6:.1f}M trainable parameters, steps {trainer.step} -> "
          f"{cfg.steps if args.stop_at is None else min(cfg.steps, args.stop_at)} of {cfg.steps}, "
          f"{cfg.micro_batch} x {cfg.grad_accum} examples per step, {len(examples)} examples ({counts['stopped']} "
          f"stopped, {counts['budget']} at the budget)", file=sys.stderr)
    trainer.fit(stop_at=args.stop_at)
    return 0


# ---------------------------------------------------------------------------------------------
# count
# ---------------------------------------------------------------------------------------------

def count(tokenizer: Any, block_model: Any, block_size: int, schedule: str, prompts: Sequence[Sequence[int]],
          targets: Sequence[Sequence[int]], device: torch.device, batch_size: int, precise: bool, check: int = 10,
          resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """S14's count (the module docstring) of a block model along ``targets`` (the continuations) after ``prompts``;
    ``tokenizer`` is an ``HFTokenizer``."""
    from chat_vpa.block_sampler import BlockSamplerConfig
    from chat_vpa.e0_report import paired_bootstrap
    from chat_vpa.e1_bridge import aligned, block_drafter, simulate, summarize

    forbidden = [tokenizer.pad_id, tokenizer.bos_id]
    out: dict[str, Any] = {"prompts": len(prompts), "tokens": sum(len(y) for y in targets), "block_size": block_size,
                           "num_steps": 1}
    if check:
        n = min(check, len(prompts))
        own = block_drafter(block_model, BlockSamplerConfig(1, 1, schedule, "prefix", 0.0, 0.0), forbidden, device,
                            causal=True, adapters=False, precise=precise)
        traces = simulate(prompts[:n], targets[:n], own, batch_size)
        drafts, kept = sum(t.cycles for t in traces), sum(sum(t.accepted) for t in traces)
        out["committed_stream_check"] = {"prompts": n, "drafts": drafts, "accepted": kept,
                                         "share": kept / max(drafts, 1)}
    cfg = BlockSamplerConfig(block_size, 1, schedule, "prefix", 0.0, 0.0)
    draft = block_drafter(block_model, cfg, forbidden, device, precise=precise)
    out["first_drafts"] = [d for start in range(0, len(prompts), batch_size)
                           for d in draft([list(p) for p in prompts[start:start + batch_size]])]
    traces = simulate(prompts, targets, draft, batch_size)
    speculative = summarize(traces, 1, block_size, resamples, seed)
    used = [t for t in traces if t.cycles]
    point, low, high = paired_bootstrap([[float(t.tokens) for t in used], [float(t.cycles) for t in used]],
                                        lambda a, b: a / b, resamples, seed)
    speculative["tokens_per_cycle_interval"] = [low, high]
    out["speculative"] = speculative
    out["per_prompt"] = [[t.cycles, t.tokens] for t in traces]
    per_block, hits, counts = aligned(prompts, targets, draft, block_size, batch_size)
    blocks = sum(len(b) for b in per_block)
    out["aligned"] = {"blocks": blocks, "accepted_per_block": sum(sum(b) for b in per_block) / max(blocks, 1),
                      "slot_agreement": [h / c if c else None for h, c in zip(hits, counts, strict=True)]}
    clears = point >= GATE
    out["gate"] = {"bar": GATE, "tokens_per_cycle": point, "interval": [low, high], "clears": clears,
                   "reading": (f"{point:.3f} [{low:.3f}, {high:.3f}] tokens per cycle: at least {GATE}: B1 clears "
                               "S14's gate, and its decoding loop is built and measured (R8)" if clears else
                               f"{point:.3f} [{low:.3f}, {high:.3f}] tokens per cycle: below {GATE}: B1 does not "
                               "clear S14's gate; it is reported by its count, and Step 1 closes without its timing"),
                   "beside": BESIDE}
    return out


def render_count(r: dict[str, Any]) -> str:
    s, g = r["speculative"], r["gate"]
    lines = ["# B1's count (docs/e1.md, Sections 11.6 and 11.17)", "",
             f"`{r['checkpoint']}` (step {r['step']}), B = {r['block_size']}, K = 1, along the `ar` continuations of "
             f"`{r['table']}` ({r['prompts']} prompts, {r['tokens']} tokens); {r['dtype']} on {r['device']}. Counted, "
             "not timed: exact under greedy verification up to rounding.", "",
             f"- **S14's gate**: {g['reading']}.",
             f"- Accepted per cycle {s['accepted_per_cycle']:.3f}; tokens per backbone pass {s['tokens_per_backbone_pass']:.3f}"
             f" [{s['tokens_per_backbone_pass_interval'][0]:.3f}, {s['tokens_per_backbone_pass_interval'][1]:.3f}] "
             "(a cycle is two passes; the model alone yields 1).",
             f"- Cycles that accept nothing: {100 * s['cycles_with_nothing_accepted']:.1f}%; that accept the whole "
             f"block: {100 * s['cycles_with_the_whole_block_accepted']:.1f}%.",
             f"- At the training's block boundaries: {r['aligned']['accepted_per_block']:.3f} accepted per block over "
             f"{r['aligned']['blocks']} blocks; per slot, the draft equals the continuation's token: "
             + ", ".join("--" if a is None else f"{a:.3f}" for a in r["aligned"]["slot_agreement"]) + ".",
             "- Beside the gate (*predicted* bars, Section 11.15): " + "; ".join(
                 f"{k}: {v}" for k, v in g["beside"].items()) + "."]
    c = r.get("committed_stream_check")
    if c:
        lines.append(f"- The committed-stream check: {c['accepted']} of {c['drafts']} one-token drafts accepted on "
                     f"{c['prompts']} prompts" + ("." if c["accepted"] == c["drafts"] else
                                                   ": the realizer's path and `generate` choose different tokens "
                                                   "there, a numerical difference in this precision."))
    if r["step"] < r["steps"]:
        lines.append(f"- **Not B1's count**: step {r['step']} of {r['steps']} (a dry run).")
    texts = r.get("first_drafts_text") or []
    if texts:
        lines += ["", "The first cycle's draft of the first prompts (from the prompt alone):", ""]
        lines += [f"- `{r['ids'][i]}`: {json.dumps(text, ensure_ascii=False)}" for i, text in enumerate(texts[:5])]
    return "\n".join(lines)


def count_main(args: argparse.Namespace) -> int:
    from chat_vpa.backbone import RealizerSpec, load_gemma4
    from chat_vpa.data import HFTokenizer
    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import torch_dtype
    from chat_vpa.e1_count import continuations

    device = resolve_device(args.device)
    checkpoint = args.checkpoint or args.run / "last.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("stage") != STAGE:
        raise SystemExit(f"{checkpoint} is not a B1 checkpoint")
    cfg = B1Config.from_dict(payload["config"])
    if int(payload["step"]) < cfg.steps and not args.allow_unfinished:
        raise SystemExit(f"{checkpoint} is at step {payload['step']} of {cfg.steps}: the final checkpoint is counted "
                         "(--allow-unfinished for a dry run)")
    model, hf_tokenizer = load_gemma4(str(args.model), dtype=torch_dtype(args.dtype),
                                      token=os.environ.get("HF_TOKEN") or None)
    tokenizer = HFTokenizer(hf_tokenizer)
    spec = RealizerSpec.from_dict(payload["spec"])
    if spec.mask_id != tokenizer.mask_id:
        raise SystemExit("the checkpoint's [MASK] id is not this tokenizer's")
    block_model = _build(model, spec, cfg, payload).to(device).eval()
    model.to(device)
    records, _ = continuations(args.table, args.prompts, hf_tokenizer)
    if args.limit:
        records = records[: args.limit]
    prompts = [r["prompt_ids"] for r in records]
    targets = [r["response_ids"] for r in records]
    result = count(tokenizer, block_model, cfg.block_size, cfg.schedule, prompts, targets, device, args.batch_size,
                   args.dtype == "fp32", args.check)
    result.update({"what": "B1's count: tokens per cycle at K = 1 under greedy verification (docs/e1.md, Sections "
                           "11.6 and 11.17); counted, not timed", "checkpoint": str(checkpoint),
                   "step": int(payload["step"]), "steps": cfg.steps, "table": str(args.table), "dtype": args.dtype,
                   "device": str(device), "ids": [r["id"] for r in records],
                   "first_drafts_text": [hf_tokenizer.decode(d, skip_special_tokens=False)
                                         for d in result["first_drafts"]]})
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "count.json", result)
    text = render_count(result)
    (args.out / "count.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


# ---------------------------------------------------------------------------------------------
# the decoding loop (R8)
# ---------------------------------------------------------------------------------------------

def _own_containers(module: torch.nn.Module) -> torch.nn.Module:
    """A new object of ``module``'s class with ``module``'s attributes, parameters, buffers and children, in
    containers of its own: replacing a child of it, or hooking it, leaves ``module`` as it was."""
    if "forward" in module.__dict__:
        raise ValueError(f"{type(module).__name__} has a forward of its own instance (a hook library's?): a view of "
                         "it would run the original")
    clone = module.__class__.__new__(module.__class__)
    state = dict(module.__dict__)
    for key, value in state.items():
        if key.startswith("_") and isinstance(value, (dict, set)):
            state[key] = copy.copy(value)
    clone.__dict__.update(state)
    return clone


def drafter_view(text_model: torch.nn.Module) -> torch.nn.Module:
    """A second module tree over ``text_model``'s weights, for the realizer to modify in place: new objects for the
    model, its layer list, every layer and every layer's attention and MLP; every parameter, buffer and other module
    is ``text_model``'s own (the module docstring)."""
    view = _own_containers(text_model)
    layers = _own_containers(text_model.layers)
    for index, layer in enumerate(text_model.layers):
        clone = _own_containers(layer)
        for name in ("self_attn", "mlp"):
            clone._modules[name] = _own_containers(layer._modules[name])
        layers._modules[str(index)] = clone
    view._modules["layers"] = layers
    return view


def is_b1_run(path: str | Path) -> bool:
    """Whether ``path`` is a run directory of B1 (its ``last.pt`` of stage ``e1-b1``)."""
    checkpoint = Path(path) / "last.pt"
    if not checkpoint.is_file():
        return False
    return torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True).get("stage") == STAGE


class Gemma4AssistantBlockDrafter(torch.nn.Module):
    """B1 as the drafter of Transformers' assisted ``generate`` (the module docstring). Its class name begins as
    Transformers requires of a drafter that it hands the target's own cache and outputs
    (``SinglePositionMultiTokenCandidateGenerator``); ``e1_decode.BlockCandidates`` calls it once per cycle, as
    ``drafter(cache, commit, anchor)``, so that a hook counts its passes."""

    drafts_blocks = True

    def __init__(self, block_model: Any, config: Any, cfg: B1Config, forbidden: Sequence[int]) -> None:
        from transformers import GenerationConfig

        from chat_vpa.block_sampler import BlockSamplerConfig

        super().__init__()
        self.block = block_model
        self.config = config                          # the target's: the same vocabulary, as generate checks
        self.block_size = int(cfg.block_size)
        self.sampler = BlockSamplerConfig(cfg.block_size, 1, cfg.schedule, "prefix", 0.0, 0.0)
        self.banned = sorted({int(block_model.realizer.spec.mask_id), *(int(t) for t in forbidden)})
        self.generation_config = GenerationConfig(num_assistant_tokens=self.block_size,
                                                  num_assistant_tokens_schedule="constant")

    def cache_from_target(self, past_key_values: Any, length: int) -> Any:
        """The drafter's cache from the target's after its prefill: ``length`` committed positions. A full-attention
        layer must hold all of them; a sliding layer at least the W - 1 last (fewer only if ``length`` is smaller),
        and its older positions are zeros that no window row reads."""
        from chat_vpa.block_dfm import BlockCache

        realizer = self.block.realizer
        layers = getattr(past_key_values, "layers", None)
        if layers is None or len(layers) < realizer.num_kv_layers:
            raise ValueError(f"the target's cache has no keys of its {realizer.num_kv_layers} KV-storing layers")
        keys, values = {}, {}
        for index in range(realizer.num_kv_layers):
            k, v = layers[index].keys, layers[index].values
            held = int(k.shape[2])
            sliding = realizer.layer_types[index] == "sliding_attention"
            if held > length or (held < length and (not sliding or held < min(length, realizer.window - 1))):
                raise ValueError(f"layer {index} of the target's cache holds {held} positions, not the {length} "
                                 "committed ones (or, if it slides, at least the last W - 1 of them)")
            if held < length:
                k = torch.cat([k.new_zeros(k.shape[0], k.shape[1], length - held, k.shape[3]), k], dim=2)
                v = torch.cat([v.new_zeros(v.shape[0], v.shape[1], length - held, v.shape[3]), v], dim=2)
            keys[index], values[index] = k, v
        device = keys[0].device
        pos = torch.arange(length, device=device)[None]
        return BlockCache(keys, values, pos, torch.ones_like(pos, dtype=torch.bool))

    @torch.no_grad()
    def forward(self, cache: Any, commit: torch.Tensor | None, anchor: torch.Tensor) -> torch.Tensor:
        """One cycle's B drafts ``[1, B]``: commits ``commit`` (``[1, C]``, or None) to ``cache`` in place and
        drafts the window after ``anchor`` (``[1]``), in one fused pass at K = 1."""
        from chat_vpa.canvas_sampler import _draw_in_chunks
        from chat_vpa.flow import uniform_time_grid

        realizer = self.block.realizer
        bk, device = self.block_size, anchor.device
        slots = torch.full((1, bk), realizer.spec.mask_id, dtype=torch.long, device=device)
        masked = torch.ones((1, bk), dtype=torch.bool, device=device)
        ((t, h),) = uniform_time_grid(1)
        hidden = self.block.fused_pass(cache, commit, anchor, slots, masked, torch.full((1,), t, device=device),
                                       torch.full((1,), h, device=device))[:, :bk]
        drawn, _ = _draw_in_chunks(realizer, hidden[masked], self.sampler, self.banned, None)
        return drawn.view(1, bk)


def block_drafter(target: Any, run: str | Path, tokenizer: Any, checkpoint: str | Path | None = None) -> Any:
    """B1 of ``run`` (its final checkpoint, unless ``checkpoint`` names another) as a drafter of ``target``, a
    loaded ``Gemma4ForConditionalGeneration`` in float32, on ``target``'s own weights (``drafter_view``);
    ``tokenizer`` is its Hugging Face tokenizer. B1 is built and loaded as its count builds it (``_build``)."""
    from chat_vpa.backbone import RealizerSpec
    from chat_vpa.data import HFTokenizer

    path = Path(checkpoint) if checkpoint is not None else Path(run) / "last.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("stage") != STAGE:
        raise ValueError(f"{path} is not a B1 checkpoint")
    cfg = B1Config.from_dict(payload["config"])
    if checkpoint is None and int(payload["step"]) < cfg.steps:
        raise ValueError(f"{path} is at step {payload['step']} of {cfg.steps}: the final checkpoint is measured")
    spec = RealizerSpec.from_dict(payload["spec"])
    ids = HFTokenizer(tokenizer)                                  # the count's ids of [MASK], <pad> and <bos>
    if spec.mask_id != ids.mask_id:
        raise ValueError(f"the checkpoint's [MASK] id {spec.mask_id} is not this tokenizer's ({ids.mask_id})")
    weight = target.get_input_embeddings().weight
    if weight.dtype != torch.float32:
        raise ValueError(f"B1's decoding loop runs in float32 (S10, R8); the target is in {weight.dtype}")
    block_model = _build(target, spec, cfg, payload, view=True).to(weight.device).eval()
    drafter = Gemma4AssistantBlockDrafter(block_model, target.config, cfg, [ids.pad_id, ids.bos_id])
    drafter.checkpoint, drafter.step = str(path), int(payload["step"])
    return drafter.eval()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E1 Step 1: B1, E0's Block-DFM as a verified block drafter",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", type=Path, required=True, help="the instruction-tuned target")
    t.add_argument("--rollouts", type=Path, required=True, help="the training rollouts (e1_rollouts)")
    t.add_argument("--held-out", type=Path, required=True, help="the held-out rollouts")
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--device", default="auto")
    t.add_argument("--no-memory-check", action="store_true")
    t.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="B1Config fields of a new run")
    t.add_argument("--stop-at", type=int, default=None, help="end after this step (a later start resumes)")
    c = sub.add_parser("count")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--checkpoint", type=Path, default=None, help="default: RUN/last.pt")
    c.add_argument("--allow-unfinished", action="store_true", help="count a checkpoint before the run's last step")
    c.add_argument("--table", type=Path, required=True, help="a decode table: its ar continuations are counted")
    c.add_argument("--prompts", type=Path, required=True)
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--batch-size", type=int, default=8)
    c.add_argument("--check", type=int, default=10, help="prompts of the committed-stream check (0: skip)")
    c.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    c.add_argument("--device", default="auto")
    c.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    return train(args) if args.command == "train" else count_main(args)


if __name__ == "__main__":
    sys.exit(main())
