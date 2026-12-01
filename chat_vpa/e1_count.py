# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e1_count.py -- tokens per cycle counted along the target's greedy continuations of the development prompts
(docs/e1.md, Sections 3.3, 6.1 and 11.5): what A3's oracle gate reads (A3-oracle against A3-0, a paired bootstrap
over the prompts), and the same counts for A1, A2 and A3-0 beside it. Nothing is timed.

    python -m chat_vpa.e1_count --model ASSETS/models/gemma-4-E2B-it --table runs/e1-step1/measure/l4-fp32 \\
        --prompts ASSETS/prompts/dev.jsonl --drafter a1=ASSETS/models/gemma-4-E2B-it-assistant \\
        --drafter a2=runs/e1-step1/a2/final --drafter a3-0=runs/e1-step1/a3-0/final --out runs/e1-step1/count

**The continuations** are the ``ar`` responses of a decode table (``e1_decode``): the target's own greedy decoding
in that table's runtime and precision, the reference of every arm there. Each prompt's chat ids are made again from
the prompt file the table names (its SHA-256 must match) and must have the table's length.

**The count.** The target runs once over each prompt and its continuation, in the table's precision unless
``--dtype`` says otherwise, and every drafter drafts at every position q of the continuation with the keys of a
cycle that starts at q (``e1_train.visibility``: the accepted prefix's keys, the kind R9 measures with the arms
``a1-4-clean`` and ``a2-4-clean``): Google's drafter and A2 unrolled on the accepted path over up to 8 depths
(``e1_train.a2_hidden``), an A3 realiser (a ``realiser.pt`` beside its drafter, ``e1_train.load_realiser``) in one
call over its slots. A draft is the drafter's greedy choice, the best token among its top clusters, as it drafts at
inference; the same counts are made a second time with each draft the best token over the whole vocabulary, which
is what the LiteRT drafter's graph drafts (Section 11.7). A drafter directory with an ``extracted.json`` (a LiteRT
drafter read into Transformers, ``e1_p3_route.as_transformers``; Section 11.15) has the template's centroid layer,
not one of its own: only its whole-vocabulary counts are reported.

``--engine LABEL`` counts a drafter a second time as ``LABEL+qd8``, inside ``engine_activations``: the input of each
of its quantised matrices goes through ``qd8`` first, XNNPACK's 8-bit quantisation of a float input with a range
per vector, which is how LiteRT's CPU delegate runs a quantised matrix on a float input (Section 11.16). With a
drafter read back from a copy of the LiteRT file (its weights as the route quantised them) the count is then the
LiteRT graph's arithmetic in Transformers, but for the keys and values, which stay the float target's. A cycle at q accepts the leading drafts among its first G that equal the continuation and adds the next
token; the first token after the prompt comes from the prefill (``e1_train.tokens_per_cycle``). Under greedy
verification this is what decoding with those keys yields, up to where the one teacher-forced pass and the decode
loop's passes round differently.

**Reported** per drafter and G: tokens per cycle (a ratio of sums over prompts), the hit rate by depth, and the
acceptance profile (depth k's hits among the positions where every depth below it hit); per pair of drafters and
each G both have, the later one's tokens per cycle minus the earlier one's with its 95% paired bootstrap over
prompts (``e0_report.paired_bootstrap``, 10,000 resamples, seed 0), and which way it lies (``e1_readings.verdict``);
beside them, where the table has the same drafter's arm with the accepted prefix's keys at the same G, the tokens
per cycle that decoding measured there (described, not read). It applies no rule: the oracle gate (6.1) is read on
these counts once A3-oracle exists.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chat_vpa.e1_common import chat_ids, environment, file_sha256, read_prompts, torch_dtype, write_json

__all__ = ["acceptance_profile", "continuations", "count_drafter", "compare", "gate", "render"]

LENGTHS = (2, 4, 6, 8)


def continuations(table: Path, prompts: Path, tokenizer: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The ``ar`` responses of a decode table as rollout records (``e1_train.prepare``'s input), and the table's
    summary."""
    summary = json.loads((Path(table) / "summary.json").read_text(encoding="utf-8"))
    expected = summary.get("prompts_sha256")
    if expected is not None and expected != file_sha256(prompts):
        raise ValueError(f"{prompts} is not the prompt file of {table} (SHA-256 differs)")
    rows = {row["id"]: row for row in read_prompts(prompts)}
    records = []
    with open(Path(table) / "samples.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["arm"] != "ar":
                continue
            ids = chat_ids(tokenizer, rows[record["id"]]["prompt"])
            if len(ids) != int(record["prompt_tokens"]):
                raise ValueError(f"prompt {record['id']}: {len(ids)} chat ids, the table has {record['prompt_tokens']}")
            records.append({"id": record["id"], "prompt_ids": ids, "response_ids": [int(t) for t in record["tokens"]],
                            "stop_id": None})
    if not records:
        raise ValueError(f"{table} has no 'ar' responses")
    return records, summary


def acceptance_profile(hits: Sequence[Sequence[Sequence[bool]]], count: int) -> list[float | None]:
    """Per depth k (1-based), among the drafted positions where depth k has a token of the continuation to match and
    every depth below it hit, the share at which depth k hits too (None where no position qualifies). Along a
    continuation of P drafted positions, depth k at the i-th (from 0) has one if i + k <= P."""
    out: list[float | None] = []
    for k in range(count):
        reached = accepted = 0
        for sequence in hits:
            for i, depths in enumerate(sequence):
                if i + k < len(sequence) and len(depths) > k and all(depths[:k]):
                    reached += 1
                    accepted += bool(depths[k])
        out.append(accepted / reached if reached else None)
    return out


# ---------------------------------------------------------------------------------------------
# The engine's 8-bit inputs (docs/e1.md, Section 11.16)
# ---------------------------------------------------------------------------------------------

# Where a quantised matrix of the drafter takes its input, by group: the input projection; every query, output,
# gate-and-up and down projection; and the final norm's output, which the token table and the output projection read.
ENGINE_GROUPS = ("pre", "q", "o", "mlp", "down", "out")
GROUP_ORDER = ("pre", "q", "o", "mlp", "down", "post", "other")          # e1_static.group_of's, for the report


def qd8(x: Tensor) -> Tensor:
    """``x`` as XNNPACK's dynamically quantised operators see a float input: each vector along the last dimension
    quantised to 8 bits with a range of its own, and back to floats (``xnn_qd8_asymmetric_quantization_params``
    and the f32-to-qs8 conversion, XNNPACK ``src/xnnpack/quantization.h`` at ``4c8a38e``). The range runs from the
    vector's smallest value or 0 to its largest or 0; the scale is 255 over its width; the zero point is the
    integer nearest to the end with the smaller rounding error, inside [-128, 127]; a value is rounded to the
    nearest integer (ties to even) and clipped to [-128, 127]. Computed in float32, as the engine does."""
    values = x.detach().to(torch.float32)
    low = values.amin(dim=-1, keepdim=True).clamp(max=0.0)
    high = values.amax(dim=-1, keepdim=True).clamp(min=0.0)
    width = high - low
    scale = torch.where(width > 0, 255.0 / width, torch.ones_like(width))
    from_low, from_high = -128.0 - low * scale, 127.0 - high * scale
    zero = torch.where((-128.0 + low * scale) + (127.0 + high * scale) > 0, from_low, from_high)
    zero = torch.round(zero.clamp(-128.0, 127.0))
    integers = (torch.round(values * scale) + zero).clamp(-128.0, 127.0)
    return ((integers - zero) / scale).to(x.dtype)


def _engine_modules(drafter: Any) -> dict[str, list[Any]]:
    layers = list(drafter.model.layers)
    return {"pre": [drafter.pre_projection], "q": [layer.self_attn.q_proj for layer in layers],
            "o": [layer.self_attn.o_proj for layer in layers],
            "mlp": [m for layer in layers for m in (layer.mlp.gate_proj, layer.mlp.up_proj)],
            "down": [layer.mlp.down_proj for layer in layers], "out": [drafter.model.norm]}


@contextlib.contextmanager
def engine_activations(drafter: Any, groups: Sequence[str] = ENGINE_GROUPS) -> Iterator[dict[str, dict[str, float]]]:
    """Inside the context the drafter computes with the inputs of its quantised matrices as LiteRT's XNNPACK
    delegate hands them over on the CPU: every input of the modules of ``groups`` goes through ``qd8`` first (the
    final norm's output for ``out``, which the token table and the output projection read). Yields the running
    totals per group: the vectors seen (``n``), the summed relative error of the 8-bit vector against the float one
    (``error``) and the summed ratio of the vector's largest magnitude to its root mean square (``crest``; the
    gate-and-up projections share an input, counted once). The keys and values the drafter attends to, and
    everything inside its attention, stay as Transformers computes them."""
    unknown = sorted(set(groups) - set(ENGINE_GROUPS))
    if unknown:
        raise ValueError(f"no group called {', '.join(unknown)} (there are: {', '.join(ENGINE_GROUPS)})")
    modules = _engine_modules(drafter)
    totals = {g: {"n": 0.0, "error": 0.0, "crest": 0.0} for g in groups}

    def through(group: str, value: Tensor, count: bool) -> Tensor:
        held = qd8(value)
        if count:
            flat, back = value.detach().float().reshape(-1, value.shape[-1]), held.float().reshape(-1, value.shape[-1])
            norm = flat.norm(dim=-1).clamp_min(1e-30)
            totals[group]["n"] += float(flat.shape[0])
            totals[group]["error"] += float(((back - flat).norm(dim=-1) / norm).sum())
            totals[group]["crest"] += float((flat.abs().amax(dim=-1) * (flat.shape[-1] ** 0.5) / norm).sum())
        return held

    handles = []
    for group in groups:
        for index, module in enumerate(modules[group]):
            count = not (group == "mlp" and index % 2 == 1)          # up reads what gate read
            if group == "out":
                handles.append(module.register_forward_hook(
                    lambda _m, _args, output, group=group: through(group, output, True)))
            else:
                handles.append(module.register_forward_pre_hook(
                    lambda _m, args, group=group, count=count: (through(group, args[0], count), *args[1:])))
    try:
        yield totals
    finally:
        for handle in handles:
            handle.remove()


def _is_out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def count_drafter(target: Any, path: Path, dtype: str, device: torch.device, examples: Sequence[dict[str, Any]],
                  lengths: Sequence[int], batch_size: int, pad_id: int, vocab_chunk: int = 1_024,
                  engine: Sequence[str] | None = None, static: dict[str, Any] | None = None,
                  convention: Any = None) -> dict[str, Any]:
    """One drafter's counts along the examples (``e1_train.prepare``'s output); a batch that runs out of GPU memory
    is counted again in batches of half the size. With ``engine`` (groups of ``ENGINE_GROUPS``) the drafter
    computes inside ``engine_activations``; with ``static`` (``{"name", "path", "modules"}``, a ranges file) inside
    ``e1_static.static_activations``: its counts are then the LiteRT graph's arithmetic as far as that reaches, and
    only its choice over the whole vocabulary is reported. With ``convention`` (``e1_gap.Convention``) the drafter
    is handed its inputs as that runtime's loop hands them (Section 11.18); only its choice over the whole
    vocabulary is reported then too."""
    if engine and static:
        raise ValueError("a count simulates either the dynamic or the static 8-bit activations, not both")
    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.e1_train import choice_hits, cluster_map, load_realiser, tokens_per_cycle

    drafter = Gemma4AssistantForCausalLM.from_pretrained(str(path), dtype=torch_dtype(dtype)).to(device).eval()
    handle = convention.install(drafter) if convention is not None else None
    module = load_realiser(path, drafter).eval() if (Path(path) / "realiser.pt").exists() else None
    count = module.slots if module is not None else max(lengths)
    clusters = cluster_map(drafter)
    size = batch_size
    seen: dict[str, dict[str, float]] = {}
    while True:
        try:
            if static:
                from chat_vpa.e1_static import static_activations

                context: Any = static_activations(drafter, static["modules"])
            elif engine:
                context = engine_activations(drafter, engine)
            else:
                context = contextlib.nullcontext({})
            with context as seen:
                hits, overall, sums = choice_hits(target, drafter, module, count, examples, size, pad_id, device,
                                                  vocab_chunk, clusters)
            break
        except Exception as error:                              # noqa: BLE001 - only out-of-memory is retried
            if not _is_out_of_memory(error) or size == 1:
                raise
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        size = max(1, size // 2)
    source = getattr(module, "source", "one vector") if module is not None else None

    def counted(which: Sequence[Sequence[Sequence[bool]]], name: str) -> dict[str, Any]:
        per_prompt = {g: [tokens_per_cycle(h, g) for h in which] for g in lengths if g <= count}
        return {"per_prompt": {str(g): [list(x) for x in v] for g, v in per_prompt.items()},
                "tokens_per_cycle": {str(g): sum(t for _, t in v) / sum(c for c, _ in v)
                                     for g, v in per_prompt.items()},
                "hit": [sums[name][k] / sums["n"][k] if sums["n"][k] else None for k in range(count)],
                "profile": acceptance_profile(which, count)}

    out = {"path": str(path), "kind": "one pass" if module is not None else "sequential", "depths": count,
           "slot_input": None if module is None else module.slot_input, "code": source, "batch_size": size,
           **counted(hits, "clustered"), "whole_vocabulary": counted(overall, "overall"),
           # A LiteRT drafter read into Transformers (e1_p3_route.as_transformers) has the template's centroid
           # layer, not one of its own: only its choice over the whole vocabulary is its own.
           "clustered_is_its_own": (not engine and not static and convention is None
                                    and not (Path(path) / "extracted.json").exists())}
    if convention is not None:
        handle.remove()
        out["convention"] = convention.report()
    if static:
        from chat_vpa.e1_static import group_of

        sides: dict[str, dict[str, float]] = {}
        for (name, side), t in seen.items():
            key = f"{group_of(name)} {side}"
            x = sides.setdefault(key, {"n": 0.0, "clipped": 0.0, "sse": 0.0, "ssv": 0.0})
            for k in x:
                x[k] += t[k]
        out["static"] = {"name": static["name"], "ranges": static["path"], "sides": {
            key: {"values": int(x["n"]), "clipped": x["clipped"] / x["n"] if x["n"] else None,
                  "relative_error": math.sqrt(x["sse"] / x["ssv"]) if x["ssv"] else None}
            for key, x in sorted(sides.items())}}
    if engine:
        out["engine"] = {"groups": list(engine), "inputs": {
            g: {"vectors": int(t["n"]), "relative_error": t["error"] / t["n"] if t["n"] else None,
                "crest": t["crest"] / t["n"] if t["n"] else None} for g, t in seen.items()}}
    del drafter, module
    gc.collect()
    return out


def _difference(a: Any, b: Any, c: Any, d: Any) -> Any:
    return a / b - c / d


def _kept(a: Any, b: Any, c: Any, d: Any) -> Any:
    """Accepted drafts per cycle of the first (tokens over cycles, less the one token a cycle always yields) over
    the second's."""
    return (a / b - 1.0) / (c / d - 1.0)


def compare(counts: dict[str, dict[str, Any]], resamples: int = 10_000, seed: int = 0,
            whole_vocabulary: bool = False, pairs: Sequence[tuple[str, str]] | None = None) -> list[dict[str, Any]]:
    """Every later drafter against every earlier one (or the ``pairs`` named, later first), at each G both have:
    tokens per cycle, later minus earlier, with its paired bootstrap over prompts. The drafts are each drafter's
    clustered choice (a drafter whose centroid layer is not its own is left out), or with ``whole_vocabulary`` its
    best token over the whole vocabulary; there each row also gives the share of the earlier one's accepted drafts
    per cycle that the later one keeps (``_kept``), where the earlier one accepts any."""
    from chat_vpa.e0_report import paired_bootstrap
    from chat_vpa.e1_readings import verdict

    if whole_vocabulary:
        counts = {label: c["whole_vocabulary"] for label, c in counts.items() if "whole_vocabulary" in c}
    else:
        counts = {label: c for label, c in counts.items() if c.get("clustered_is_its_own", True)}
    labels = list(counts)
    if pairs is None:
        pairs = [(later, earlier) for j, later in enumerate(labels) for earlier in labels[:j]]
    out = []
    for later, earlier in pairs:
        if later not in counts or earlier not in counts:
            continue
        for g in sorted(set(counts[later]["per_prompt"]) & set(counts[earlier]["per_prompt"]), key=int):
            a, b = counts[later]["per_prompt"][g], counts[earlier]["per_prompt"][g]
            vectors = [[float(t) for _, t in a], [float(c) for c, _ in a], [float(t) for _, t in b],
                       [float(c) for c, _ in b]]
            point, low, high = paired_bootstrap(vectors, _difference, resamples, seed)
            row = {"later": later, "earlier": earlier, "g": int(g),
                   "difference": {"point": point, "low": low, "high": high},
                   "reading": verdict(low, high, 0.0, f"{later} accepts more", f"{later} accepts fewer")}
            if whole_vocabulary and sum(vectors[2]) > sum(vectors[3]):
                kept, kept_low, kept_high = paired_bootstrap(vectors, _kept, resamples, seed)
                row["kept"] = {"point": kept, "low": kept_low, "high": kept_high}
            out.append(row)
    return out


def _ratio(a: Any, b: Any) -> Any:
    return a / b


def gate(counts: dict[str, dict[str, Any]], comparisons: Sequence[dict[str, Any]], oracle: str, control: str,
         length: int, bar: float | None = None, resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Section 6.1's oracle gate, read at G = ``length`` (A3's B): A3 is trained only if the oracle's tokens per
    cycle are clearly above the control's (the interval of the difference above 0). Beside it, the oracle's tokens
    per cycle with its interval against ``bar`` (tau* against A1 at B = ``length``): if the whole interval lies below
    it, no predictor can make A3 faster than A1 in that table."""
    from chat_vpa.e0_report import paired_bootstrap

    if oracle not in counts or control not in counts:
        raise ValueError(f"the gate needs counts of {oracle} and {control}")
    key = str(length)
    difference = next((x for x in comparisons if x["g"] == length and {x["later"], x["earlier"]} == {oracle, control}),
                      None)
    if difference is None:
        raise ValueError(f"no comparison of {oracle} and {control} at G = {length}")
    point = difference["difference"]
    if difference["later"] != oracle:                  # the comparison is control - oracle: turn it round
        point = {"point": -point["point"], "low": -point["high"], "high": -point["low"]}
    above = point["low"] > 0
    out: dict[str, Any] = {"oracle": oracle, "control": control, "g": length, "difference": point,
                           "reading": ("the oracle is clearly above the control: A3 may be trained" if above else
                                       "the oracle is not clearly above the control: A3 is not trained (6.1)")}
    pairs = counts[oracle]["per_prompt"][key]
    value, low, high = paired_bootstrap([[float(t) for _, t in pairs], [float(c) for c, _ in pairs]], _ratio,
                                        resamples, seed)
    out["oracle_tokens_per_cycle"] = {"point": value, "low": low, "high": high}
    if bar is not None:
        out["bar"] = bar
        out["bar_reading"] = ("the oracle lies below tau* against A1: no predictor can make A3 faster than A1 here"
                              if high < bar else "the oracle does not lie below tau* against A1")
    return out


def render(result: dict[str, Any]) -> str:
    """The counts as markdown; every number is *counted* along the table's continuations."""
    env = result["environment"]
    counts = result["drafters"]
    lengths = sorted({int(g) for c in counts.values() for g in c["tokens_per_cycle"]})
    lines = ["# Tokens per cycle counted along the development prompts' greedy continuations "
             "(docs/e1.md, Sections 6.1 and 11.5)", "",
             f"Continuations: the `ar` responses of `{result['table']}` ({result['prompts']} prompts, "
             f"{result['tokens']} tokens counted after the first of each). The target's pass in {env['dtype']} on "
             f"{env.get('gpu') or env['device']}; every draft with the keys of a cycle that starts at its position "
             "(the accepted prefix's). Counted, not timed: exact under greedy verification up to rounding.", "",
             "| drafter | kind | " + " | ".join(f"G = {g}" for g in lengths) + " | hit rate by depth |",
             "|---|---|" + "---|" * len(lengths) + "---|"]
    for label, c in counts.items():
        code = {"oracle": "the true block's code: conditions on the reference", "predicted": "the predicted code",
                "one vector": "one learned vector"}.get(c.get("code") or "", "")
        kind = (f"one pass, {c['depths']} slots ({c['slot_input']}; {code})" if c["kind"] == "one pass"
                else f"sequential, {c['depths']} depths")
        if not c.get("clustered_is_its_own", True):
            why = ("counted with 8-bit inputs, as the LiteRT graph computes" if c.get("engine")
                   else "counted with the 8-bit activations of a ranges file" if c.get("static")
                   else "its centroid layer is the template's, not its own")
            lines.append(f"| {label} | {kind} | " + " | ".join("--" for _ in lengths)
                         + f" | -- ({why}: see the next table) |")
            continue
        cells = " | ".join(f"{c['tokens_per_cycle'][str(g)]:.3f}" if str(g) in c["tokens_per_cycle"] else "--"
                           for g in lengths)
        hits = ", ".join("--" if h is None else f"{h:.3f}" for h in c["hit"])
        lines.append(f"| {label} | {kind} | {cells} | {hits} |")
    lines.append("")
    for label, c in counts.items():
        if c.get("clustered_is_its_own", True):
            profile = ", ".join("--" if p is None else f"{p:.3f}" for p in c["profile"])
            lines.append(f"- {label}: acceptance profile (depth k's hits where every depth below it hit): {profile}")
    if any("whole_vocabulary" in c for c in counts.values()):
        lines += ["", "The same counts with each draft the drafter's best token over the whole vocabulary, which is "
                  "what the LiteRT drafter's graph drafts (Section 11.7), not the best among its top clusters:", "",
                  "| drafter | " + " | ".join(f"G = {g}" for g in lengths) + " | hit rate by depth | acceptance "
                  "profile |", "|---|" + "---|" * len(lengths) + "---|---|"]
        for label, c in counts.items():
            w = c.get("whole_vocabulary")
            if w is None:
                continue
            cells = " | ".join(f"{w['tokens_per_cycle'][str(g)]:.3f}" if str(g) in w["tokens_per_cycle"] else "--"
                               for g in lengths)
            hits = ", ".join("--" if h is None else f"{h:.3f}" for h in w["hit"])
            profile = ", ".join("--" if x is None else f"{x:.3f}" for x in w["profile"])
            lines.append(f"| {label} | {cells} | {hits} | {profile} |")
    if result.get("comparisons_whole_vocabulary"):
        lines += ["", "| later - earlier (whole vocabulary) | G | tokens per cycle | which way | accepted drafts "
                  "kept (later's per cycle over earlier's) |", "|---|---|---|---|---|"]
        for x in result["comparisons_whole_vocabulary"]:
            d, k = x["difference"], x.get("kept")
            kept = "--" if k is None else f"{k['point']:.3f} [{k['low']:.3f}, {k['high']:.3f}]"
            lines.append(f"| {x['later']} - {x['earlier']} | {x['g']} | {d['point']:+.3f} [{d['low']:+.3f}, "
                         f"{d['high']:+.3f}] | {x['reading']} | {kept} |")
    simulated = {label: c["engine"] for label, c in counts.items() if c.get("engine")}
    if simulated:
        groups = [g for g in ENGINE_GROUPS if any(g in e["inputs"] for e in simulated.values())]
        lines += ["", "Drafters marked `+qd8` compute with the inputs of their quantised matrices in 8 bits, one "
                  "range per vector, as LiteRT's XNNPACK delegate runs them on the CPU (Section 11.16; the keys, the "
                  "values and the attention itself stay Transformers'). What an input loses to it: the mean "
                  "relative error of the 8-bit vector, with the mean ratio of the vector's largest magnitude to "
                  "its root mean square in brackets.", "",
                  "| drafter | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
        for label, e in simulated.items():
            cells = []
            for g in groups:
                x = e["inputs"].get(g)
                cells.append("--" if not x or x["relative_error"] is None
                             else f"{x['relative_error']:.4f} ({x['crest']:.1f})")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += ["", "(pre: the input projection's input; q, o, mlp, down: the query, output, gate-and-up and down "
                  "projections' inputs, all layers; out: the final norm's output, read by the token table and the "
                  "output projection.)"]
    statics = {label: c["static"] for label, c in counts.items() if c.get("static")}
    if statics:
        keys = sorted({k for x in statics.values() for k in x["sides"]},
                      key=lambda k: (GROUP_ORDER.index(k.split()[0]) if k.split()[0] in GROUP_ORDER else 99, k))
        lines += ["", "Drafters marked `+NAME` compute with every static 8-bit activation of a ranges file (Section "
                  "11.17: the scale and zero point the graph fixes for each module's input and output; the table's "
                  "input in 8 bits per vector; the keys, the values and the attention itself stay Transformers'). Per "
                  "group and side: the share of values outside the range (clipped), with the relative error of what "
                  "is handed on in brackets.", "",
                  "| drafter | ranges | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
        for label, x in statics.items():
            cells = []
            for k in keys:
                v = x["sides"].get(k)
                cells.append("--" if not v or v["clipped"] is None
                             else f"{100 * v['clipped']:.2f}% ({v['relative_error']:.3f})")
            lines.append(f"| {label} | {x['ranges']} | " + " | ".join(cells) + " |")
    if result["comparisons"]:
        lines += ["", "| later - earlier | G | tokens per cycle | which way |", "|---|---|---|---|"]
        for x in result["comparisons"]:
            d = x["difference"]
            lines.append(f"| {x['later']} - {x['earlier']} | {x['g']} | {d['point']:+.3f} [{d['low']:+.3f}, "
                         f"{d['high']:+.3f}] | {x['reading']} |")
    if result.get("gate"):
        g = result["gate"]
        d, o = g["difference"], g["oracle_tokens_per_cycle"]
        lines += ["", f"**The oracle gate** (Section 6.1, at G = {g['g']}): {g['oracle']} - {g['control']} = "
                  f"{d['point']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] tokens per cycle: {g['reading']}. "
                  f"{g['oracle']} alone: {o['point']:.3f} [{o['low']:.3f}, {o['high']:.3f}]"
                  + (f" against tau* = {g['bar']:.3f}: {g['bar_reading']}." if "bar" in g else ".")]
    if result["measured_beside"]:
        lines += ["", "Beside them (described, not read): tokens per cycle that decoding measured in the table with "
                  "the accepted prefix's keys, against the count at the same G:"]
        for x in result["measured_beside"]:
            lines.append(f"- {x['arm']}: measured {x['measured']:.3f}, counted {x['counted']:.3f}")
    return "\n".join(lines)


def _drafters(pairs: Sequence[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pair in pairs:
        label, sep, path = pair.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--drafter takes LABEL=PATH, not {pair!r}")
        if label in out:
            raise SystemExit(f"drafter {label} is named twice")
        out[label] = Path(path)
    if not out:
        raise SystemExit("name at least one --drafter")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E1 Step 1: tokens per cycle counted along the development prompts' "
                                "greedy continuations", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="the instruction-tuned target")
    p.add_argument("--table", type=Path, required=True, help="a decode table of e1_decode with an 'ar' arm")
    p.add_argument("--prompts", type=Path, required=True, help="the table's prompt file")
    p.add_argument("--drafter", action="append", default=[], metavar="LABEL=PATH", help="repeatable; in order")
    p.add_argument("--engine", action="append", default=[], metavar="LABEL[:GROUP,...]",
                   help="count that drafter a second time as LABEL+qd8, with the inputs of its quantised matrices in "
                        f"8 bits (Section 11.16; groups: {', '.join(ENGINE_GROUPS)}; default all); repeatable")
    p.add_argument("--static", action="append", default=[], metavar="LABEL=NAME:PATH",
                   help="count that drafter a second time as LABEL+NAME, with every static 8-bit activation of the "
                        "ranges file PATH (e1_p3_route ranges, e1_static calibrate; Section 11.17); repeatable")
    p.add_argument("--pairs", nargs="+", default=None, metavar="LATER:EARLIER",
                   help="compare only these pairs (default: every later drafter with every earlier one)")
    p.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    p.add_argument("--dtype", default=None, choices=["bf16", "fp32"], help="default: the table's")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--gate", default=None, metavar="ORACLE:CONTROL", help="read the oracle gate (Section 6.1)")
    p.add_argument("--gate-length", type=int, default=8, help="the G at which the gate is read (A3's B)")
    p.add_argument("--breakeven", type=Path, default=None, help="breakeven.json: tau* against A1 beside the gate")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    drafters = _drafters(args.drafter)
    if min(args.lengths) < 1:
        raise SystemExit("--lengths must be positive")
    engines: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for spec in args.engine:
        label, _, names = spec.partition(":")
        groups = tuple(g for g in names.split(",") if g) or ENGINE_GROUPS
        if label not in drafters:
            raise SystemExit(f"--engine names {label}, which no --drafter gives")
        if set(groups) - set(ENGINE_GROUPS):
            raise SystemExit(f"--engine {spec}: the groups are {', '.join(ENGINE_GROUPS)}")
        name = f"{label}+qd8" + ("" if groups == ENGINE_GROUPS else ":" + ",".join(groups))
        engines.setdefault(label, []).append((name, groups))
    statics: dict[str, list[dict[str, Any]]] = {}
    for spec in args.static:
        label, _, rest = spec.partition("=")
        name, _, path = rest.partition(":")
        if label not in drafters:
            raise SystemExit(f"--static names {label}, which no --drafter gives")
        if not name or not path:
            raise SystemExit(f"--static takes LABEL=NAME:PATH, not {spec!r}")
        from chat_vpa.e1_static import read_ranges

        statics.setdefault(label, []).append({"name": f"{label}+{name}", "path": path,
                                              "modules": read_ranges(path)["modules"]})
    pairs = None
    if args.pairs:
        pairs = [tuple(x.rsplit(":", 1)) for x in args.pairs]       # a label may hold a colon: a1+qd8:down
        if any(len(x) != 2 for x in pairs):
            raise SystemExit("--pairs takes LATER:EARLIER")

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import load_target
    from chat_vpa.e1_train import prepare

    device = resolve_device(args.device)
    summary = json.loads((args.table / "summary.json").read_text(encoding="utf-8"))
    dtype = args.dtype or summary["environment"]["dtype"]
    target, tokenizer = load_target(args.model, dtype, device)
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    try:
        records, summary = continuations(args.table, args.prompts, tokenizer)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    examples, dropped = prepare(records)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    counts = {}
    for label, path in drafters.items():
        counts[label] = count_drafter(target, path, dtype, device, examples, sorted(set(args.lengths)),
                                      args.batch_size, pad_id)
        for name, groups in engines.get(label, []):
            counts[name] = count_drafter(target, path, dtype, device, examples, sorted(set(args.lengths)),
                                         args.batch_size, pad_id, engine=groups)
        for spec in statics.get(label, []):
            counts[spec["name"]] = count_drafter(target, path, dtype, device, examples, sorted(set(args.lengths)),
                                                 args.batch_size, pad_id, static=spec)
        print(f"  {label}: " + ", ".join(f"G={g} {v:.3f}" for g, v in counts[label]["tokens_per_cycle"].items()),
              file=sys.stderr, flush=True)
    beside = []
    for label, c in counts.items():
        for g, counted in c["tokens_per_cycle"].items():
            arm = summary["arms"].get(f"{label}-{g}-clean")
            if arm is not None and arm.get("tokens_per_cycle") is not None:
                beside.append({"arm": f"{label}-{g}-clean", "measured": arm["tokens_per_cycle"], "counted": counted})
    result = {"what": "tokens per cycle counted along the target's greedy continuations of the development prompts "
                      "(docs/e1.md, Sections 6.1 and 11.5); not timed",
              "table": str(args.table), "table_environment": summary["environment"],
              "prompts_file": str(args.prompts), "prompts_sha256": file_sha256(args.prompts),
              "model": str(args.model), "environment": environment(device, dtype), "prompts": len(examples),
              "dropped": dropped, "tokens": sum(len(e["ids"]) - e["start"] - 1 for e in examples),
              "drafters": counts, "comparisons": compare(counts, pairs=pairs),
              "comparisons_whole_vocabulary": compare(counts, whole_vocabulary=True, pairs=pairs),
              "measured_beside": beside}
    if args.gate:
        oracle, _, control = args.gate.partition(":")
        bar = None
        if args.breakeven is not None:
            bars = json.loads(args.breakeven.read_text(encoding="utf-8"))["bars"]
            gate_bar = next(b for b in bars if b["registered"])
            bar = next((x["tau_star"] for x in gate_bar["by_block"] if x["b"] == args.gate_length), None)
        result["gate"] = gate(counts, result["comparisons"], oracle, control, args.gate_length, bar)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "count.json", result)
    text = render(result)
    (args.out / "count.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
