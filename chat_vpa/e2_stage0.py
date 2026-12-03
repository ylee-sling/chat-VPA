# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_stage0.py -- E2's Stage 0, the fast gate (docs/e2.md, Section 7): before anything is trained, what a cycle of
the KV-injected block drafter costs on this GPU, what it needs in memory, and whether the loop keeps the target's
text.

    python -m chat_vpa.e2_stage0 --model MODEL --prompts runs/e1-protocol/prompts/ifeval.jsonl --out runs/e2/stage0

A cycle's cost does not depend on what the drafter has learned: one call of the drafter over a block of B slots and
one pass of the target over the anchor and G drafts, whatever the drafts are. So the drafter here has its *initial*
weights, and each table (bfloat16, then float32) holds, per prompt and back to back:

    ar             the model alone: its time per token is the unit, one step of the model alone
    e2:G           the untrained drafter: nothing is accepted, every cycle yields one token
    e2:G:oracle    the same calls with the ``ar`` arm's own continuation handed over as the drafts: everything is
                   accepted as long as the response is ``ar``'s (it conditions on the reference; a cost measurement,
                   never a result)

    cost(G) = time per cycle / time per ``ar`` token, the larger of the two arms' (their cycles differ in how many
              positions the drafter's cache takes in and how many the target keeps)

A drafter that accepts tau tokens per cycle then decodes tau / cost(G) times as fast as the model alone, so a
speed-up of s needs tau >= s * cost(G): the break-even bars reported here. Also measured: the drafter's call alone
(a synchronised timer, the median) and the peak GPU memory of each table.

Where each arm parts from ``ar`` (``partings``). In bfloat16 a verification pass over G + 1 positions can choose
another token than ``ar``'s pass over one (E1: docs/e1.md, Section 12.7, X1). From that parting on, the oracle
hands over the tokens of a text the target no longer writes, and almost nothing is accepted: its cycles there are
reject cycles, and only those before the parting are the all-accept cycles it exists for. ``partings`` reports per
arm the responses identical to ``ar``, the median first parting, and the oracle's tokens per cycle before and after
it (each cycle's anchor is recorded by ``e2_decode``). In float32 no arm parts (K0-4).

The training probe: ``e2_train.train_step`` itself, the trainer's configuration (``--set``), the target in
bfloat16 and nothing else on the GPU (the decode table's drafter is freed first), three steps on each of the
trainer's largest batches, each batch with its own peak:

    most slots   ``max_sequences`` sequences of ``max_tokens / max_sequences`` tokens, ``max_anchors`` anchors each
                 (8 x 512 x 96: 12,288 slots, the drafter's largest batch; common with responses of 300 to 500 tokens)
    long pair    2 sequences of ``max_tokens / 2`` tokens        longest   1 sequence of ``max_tokens`` tokens
    typical      5 sequences of 800 tokens (with "most slots", the rates of the time prediction)

The kill-gates (docs/e2.md, Section 7.2; ``gates``). Stage 1 starts only if all hold:

    K0-1  decoding in bfloat16 peaks at no more than 20.0 GiB
    K0-2  the training probe in bfloat16 peaks at no more than 21.5 GiB, every batch whole: a batch that ran out of
          memory and was run again as halves fails it whatever the peak
    K0-3  cost(B - 1) in bfloat16 is at most 1.75 steps: a 2.0x speed-up then needs at most 3.5 tokens per cycle
    K0-4  in float32 every e2 arm is token-identical to ``ar`` on every prompt (the loop is lossless); a float32
          table that cannot run (memory) fails this gate too

Exit status: 0 when every gate holds, 3 when one fails (the overnight script then stops and says why), anything
else is an error. On a machine without a GPU (a dry run, ``--dry-run``) memory is not measured and K0-1 and K0-2
are recorded as not measured.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

__all__ = ["BARS", "GATES", "cycle_costs", "gates", "partings", "probe_shapes", "render"]

GATES = {"decode_peak_gib": 20.0, "train_peak_gib": 21.5, "cycle_cost": 1.75}
BARS = {"A1 on IFEval (E1, T1: 1.350x)": 1.350, "2.0x": 2.0, "3.0x": 3.0}


def cycle_costs(records: Sequence[dict[str, Any]], gs: Sequence[int]) -> dict[str, Any]:
    """From a table's records: the time of one ``ar`` token after the first, and per G the time per cycle of the
    untrained and the oracle arm and ``cost``, the larger of the two over the ``ar`` token's time."""
    def decode(name: str) -> tuple[float, float, float]:
        rows = [r for r in records if r["arm"] == name]
        seconds = sum(r["seconds"] - r["first_seconds"] for r in rows)
        cycles = sum(r["target_passes"] - 1 for r in rows)
        tokens = sum(len(r["tokens"]) - r["first_tokens"] for r in rows)
        return seconds, float(cycles), float(tokens)

    seconds, steps, _ = decode("ar")
    if steps <= 0:
        raise ValueError("the ar arm decoded nothing after its first token")
    step_ms = 1000 * seconds / steps
    out: dict[str, Any] = {"ar_step_ms": step_ms, "cycle_cost": {}}
    for g in gs:
        arms = {}
        for label, name in (("untrained", f"e2-{g}"), ("oracle", f"e2-{g}-oracle")):
            if not any(r["arm"] == name for r in records):
                continue
            s, cycles, tokens = decode(name)
            if cycles > 0:
                arms[label] = {"cycle_ms": 1000 * s / cycles, "cycles": int(cycles), "tokens_per_cycle": tokens / cycles,
                               "cost": (1000 * s / cycles) / step_ms}
        if arms:
            out["cycle_cost"][str(g)] = {**arms, "cost": max(a["cost"] for a in arms.values())}
    return out


def partings(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """For each arm but ``ar``: on how many prompts its response is ``ar``'s, the median new-token index at which it
    first parts from ``ar``'s over the prompts that part, and, from each cycle's anchor, the tokens per cycle of the
    cycles whose anchor lies before that parting and of those at or after it (a response that does not part has
    all its cycles before)."""
    from statistics import median

    reference = {r["id"]: list(r["tokens"]) for r in records if r["arm"] == "ar"}
    out: dict[str, Any] = {}
    for name in dict.fromkeys(r["arm"] for r in records if r["arm"] != "ar"):
        firsts, identical, prompts = [], 0, 0
        sides = {"before": [0, 0], "after": [0, 0]}
        for record in records:
            if record["arm"] != name:
                continue
            prompts += 1
            tokens, ref = list(record["tokens"]), reference[record["id"]]
            parting = next((i for i, (a, b) in enumerate(zip(tokens, ref, strict=False)) if a != b), None)
            if parting is None and len(tokens) != len(ref):
                parting = min(len(tokens), len(ref))
            if parting is None:
                identical += 1
            else:
                firsts.append(parting)
            anchors = list(record.get("anchors") or [])
            for anchor, end in zip(anchors, [*anchors[1:], len(tokens) - 1], strict=True):
                side = sides["before" if parting is None or anchor < parting else "after"]
                side[0] += end - anchor
                side[1] += 1
        out[name] = {"prompts": prompts, "identical": identical,
                     "first_parting_median": median(firsts) if firsts else None,
                     **{f"tokens_per_cycle_{k}": v[0] / v[1] if v[1] else None for k, v in sides.items()},
                     **{f"cycles_{k}": v[1] for k, v in sides.items()}}
    return out


def probe_shapes(cfg: Any) -> list[tuple[str, int, int]]:
    """(name, sequences, tokens each) of the probe's batches for a ``TrainConfig`` (module docstring)."""
    return [("most slots", cfg.max_sequences, max(cfg.block_size + 2, cfg.max_tokens // cfg.max_sequences)),
            ("long pair", min(2, cfg.max_sequences), cfg.max_tokens // 2),
            ("longest", 1, cfg.max_tokens),
            ("typical", min(cfg.max_sequences, max(1, cfg.max_tokens // 800)), min(800, cfg.max_tokens))]


def gates(tables: dict[str, Any], probe: dict[str, Any] | None, block_size: int, dry_run: bool,
          limits: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """K0-1 to K0-4 of the module docstring, each with its value and whether it holds (None: not measured).
    ``limits`` replaces the registered bounds ``GATES`` (dry runs only)."""
    GATES = {**globals()["GATES"], **(limits or {})}  # noqa: N806 - the registered names, locally overridden
    bf16, fp32 = tables.get("bf16") or {}, tables.get("fp32") or {}
    first = bf16 if bf16.get("cycle_cost") else fp32 if dry_run else {}
    cost = ((first.get("cycle_cost") or {}).get(str(block_size - 1)) or {}).get("cost")
    decode_peak, train_peak = bf16.get("peak_memory_gib"), (probe or {}).get("peak_memory_gib")
    exact = fp32.get("e2_exact")

    def bound(value: float | None, limit: float) -> bool | None:
        return None if value is None else value <= limit

    halved = (probe or {}).get("micro_batches") not in (None, 1)
    out = [
        {"gate": "K0-1", "what": f"decoding in bfloat16 peaks at no more than {GATES['decode_peak_gib']} GiB",
         "value": decode_peak, "holds": bound(decode_peak, GATES["decode_peak_gib"])},
        {"gate": "K0-2", "what": f"the training probe in bfloat16 peaks at no more than {GATES['train_peak_gib']} GiB, "
                                 "every batch whole",
         "value": train_peak, "holds": False if halved else bound(train_peak, GATES["train_peak_gib"]),
         **({"note": "a probe batch ran out of memory and was run again as halves"} if halved else {})},
        {"gate": "K0-3", "what": f"a cycle at G = {block_size - 1} costs at most {GATES['cycle_cost']} steps of the model "
                                 "alone" + ("" if bf16.get("cycle_cost") else " (float32: a dry run)"),
         "value": cost, "holds": None if cost is None else cost <= GATES["cycle_cost"]},
        {"gate": "K0-4", "what": "in float32 every e2 arm is token-identical to ar on every prompt",
         "value": exact, "holds": None if exact is None else bool(exact["identical"] == exact["of"]) and exact["of"] > 0},
    ]
    for gate in out:
        if gate["holds"] is None:
            memory = gate["gate"] in ("K0-1", "K0-2")
            gate["holds"] = True if (dry_run and memory) else False
            gate["note"] = "not measured (no GPU: a dry run)" if (dry_run and memory) else "NOT MEASURED: counted as failed"
    return out


def render(result: dict[str, Any]) -> str:
    b = result["block_size"]
    lines = [f"# E2 Stage 0: the gate (docs/e2.md, Section 7), {result['time']}", "",
             f"Target `{result['model']}`; an untrained drafter of {result['drafter_parameters'] / 1e6:.1f}M parameters "
             f"({result['spec']['num_layers']} layers, B = {b}, taps {result['spec']['taps']}); {result['prompts']} "
             f"prompts x {result['max_new_tokens']} new tokens. Everything is *measured* here "
             f"({result['environment'].get('gpu', result['environment']['device'])}, PyTorch, eager).", ""]
    for dtype, table in result["tables"].items():
        if table.get("error"):
            lines += [f"## {dtype}: **did not run**: {table['error']}", ""]
            continue
        lines += [f"## {dtype}: one `ar` token takes {table['ar_step_ms']:.2f} ms; peak memory "
                  f"{table.get('peak_memory_gib')} GiB (weights and drafter {table.get('loaded_memory_gib')} GiB)", "",
                  "| G | untrained: ms per cycle (cost) | oracle: ms per cycle (cost), tokens per cycle | cost(G), steps | "
                  + " | ".join(f"tokens per cycle for {name}" for name in BARS) + " |",
                  "|---|---|---|---|" + "---|" * len(BARS)]
        for g, row in table["cycle_cost"].items():
            u, o = row.get("untrained"), row.get("oracle")
            lines.append(f"| {g} | " + (f"{u['cycle_ms']:.2f} ({u['cost']:.3f})" if u else "--") + " | "
                         + (f"{o['cycle_ms']:.2f} ({o['cost']:.3f}), {o['tokens_per_cycle']:.2f}" if o else "--")
                         + f" | **{row['cost']:.3f}** | " + " | ".join(f"{s * row['cost']:.2f}" for s in BARS.values()) + " |")
        e, t = table.get("e2_exact"), table.get("latency_ms") or {}
        lines += ["", f"- Token-identical to `ar`: {e['identical']} of {e['of']} e2 responses"
                  + (" (the oracle arms included)." if e else "."),
                  f"- The drafter's call alone (synchronised, median): {t.get('drafter_call')} ms at a context of "
                  f"{t.get('context')} positions, {t.get('drafter_call', 0) / table['ar_step_ms']:.3f} of an `ar` token's "
                  "time."]
        parts = table.get("partings") or {}
        if parts:
            lines.append("- Partings from `ar` (identical responses; median first parting, new tokens; tokens per cycle "
                         "of the cycles before / after it): " + "; ".join(
                             f"`{name}` {r['identical']} of {r['prompts']}"
                             + ("" if r["first_parting_median"] is None else f", at {r['first_parting_median']:g}")
                             + (f", {r['tokens_per_cycle_before']:.2f}" if r["tokens_per_cycle_before"] else ", --")
                             + (f" / {r['tokens_per_cycle_after']:.2f}" if r["tokens_per_cycle_after"] else " / --")
                             for name, r in parts.items()) + ".")
        lines.append("")
    probe = result.get("training_probe")
    if probe and probe.get("error"):
        lines += [f"## The training probe: **did not run**: {probe['error']}", ""]
    elif probe:
        lines += ["## The training probe (`e2_train.train_step` on the trainer's largest batches; bfloat16 target, "
                  "autocast)", "",
                  f"The target alone holds {probe.get('target_gib')} GiB at the probe's start; the drafter's layers are "
                  f"{'checkpointed' if probe.get('checkpoint_layers') else 'NOT checkpointed'}, the loss runs in chunks "
                  f"of {probe.get('loss_chunk')} slots.", "",
                  "| batch | sequences x tokens | anchors each | slots | s per step | micro-batches | peak GiB |",
                  "|---|---|---|---|---|---|---|"]
        for row in probe["batches"]:
            lines.append(f"| {row['name']} | {row['sequences']} x {row['length']} | {row['anchors']} | {row['slots']} | "
                         f"{row['step_seconds']:.2f} | {row['micro_batches']} | {row.get('peak_memory_gib')} |")
        steps = probe.get("predicted_steps") or {}
        lines += ["", f"- Peak memory {probe.get('peak_memory_gib')} GiB. In {probe['train_hours']:g} h: about "
                  + " to ".join(str(steps[k]) for k in ("most slots", "typical") if k in steps)
                  + " steps, at the rates of the most-slots and the typical batch (*predicted*).", ""]
    lines += ["## Gates", ""]
    for gate in result["gates"]:
        value = gate["value"]
        shown = (f"{value['identical']} of {value['of']}" if isinstance(value, dict) else
                 "--" if value is None else f"{value:.3f}")
        lines.append(f"- **{gate['gate']}: {'PASS' if gate['holds'] else 'FAIL'}** ({gate['what']}): {shown}"
                     + (f" [{gate['note']}]" if gate.get("note") else ""))
    if result.get("gates_set_by_hand"):
        lines.append(f"- **Not the registered gates**: set by hand for a dry run: {result['gates_set_by_hand']}.")
    lines += ["", f"**Stage 0 {'clears the gate: Stage 1 may start' if result['passed'] else 'FAILS the gate: Stage 1 does not start'}.**"]
    return "\n".join(lines)


def _median_ms(function: Any, sync: Any, repeats: int, after: Any = None) -> float:
    """The median wall-clock time of ``function`` in ms (device synchronised; ``after`` runs outside the timer)."""
    from chat_vpa.e1_common import median

    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        function()
        sync()
        times.append(1000 * (time.perf_counter() - start))
        if after is not None:
            after()
    return round(median(times[2:] if len(times) > 4 else times), 3)


@torch.no_grad()
def _latencies(model: Any, assistant: Any, ids: torch.Tensor, repeats: int) -> dict[str, Any]:
    """The drafter's call alone (the cache's extension by one position, the block's pass, the output layer on its
    B - 1 slots and the argmax) after the prompt ``ids``."""
    from chat_vpa.e1_common import synchronizer
    from chat_vpa.e2_drafter import ContextCache, tap_features

    sync = synchronizer(ids.device)
    drafter, b = assistant.drafter, assistant.block_size
    features = tap_features(model, ids, torch.ones_like(ids), drafter.spec.taps).to(assistant.device)
    cache = ContextCache(drafter)
    cache.extend(features[:, :-1])
    last, anchor = features[:, -1:], ids[:, -1].to(assistant.device)

    def call() -> None:
        assistant(cache, last, anchor, b - 1)

    def forget() -> None:
        cache.length -= 1                                    # the same context at every repeat

    return {"context": int(ids.shape[1]), "drafter_call": _median_ms(call, sync, repeats, forget)}


def _out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def _free(device: torch.device) -> None:
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def _decode_table(model: Any, tokenizer: Any, prompts: Sequence[dict[str, str]], arms: Sequence[dict[str, Any]],
                  gs: Sequence[int], shape: dict[str, Any], dtype: str, device: torch.device, max_new_tokens: int,
                  repeats: int) -> tuple[dict[str, Any], dict[str, Any], int]:
    """One precision's table (module docstring) with an untrained drafter, which is freed on return."""
    from chat_vpa.e1_common import chat_ids
    from chat_vpa.e1_decode import summarize
    from chat_vpa.e2_decode import load_e2, run_table

    table: dict[str, Any] = {}
    assistant, info = load_e2(None, True, model, tokenizer, dtype, device, **shape)
    parameters = sum(q.numel() for q in assistant.drafter.parameters())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        table["loaded_memory_gib"] = round(torch.cuda.memory_allocated(device) / 2**30, 2)
        torch.cuda.reset_peak_memory_stats(device)
    records = run_table(model, tokenizer, prompts, arms, assistant, {}, max_new_tokens, 2, None,
                        lambda text: print(text, file=sys.stderr, flush=True))
    if device.type == "cuda":
        table["peak_memory_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    summary = summarize(records, [a["name"] for a in arms], resamples=1000)
    e2_arms = [a["name"] for a in arms if a["kind"] == "e2"]
    table.update(cycle_costs(records, gs))
    table["e2_exact"] = {"identical": sum(summary[name]["exact"] for name in e2_arms), "of": len(e2_arms) * len(prompts)}
    table["arms"] = {name: {k: summary[name][k] for k in ("decode_tokens_per_second", "tokens_per_cycle", "exact",
                                                         "prompts")} for name in summary}
    table["partings"] = partings(records)
    ids = torch.tensor([chat_ids(tokenizer, prompts[0]["prompt"])], dtype=torch.long, device=device)
    table["latency_ms"] = _latencies(model, assistant, ids, repeats)
    return table, info, parameters


def _training_probe(model: Any, tokenizer: Any, device: torch.device, train_hours: float, overrides: Sequence[str]
                    ) -> dict[str, Any]:
    """Three steps of the trainer's own ``train_step`` on each of ``probe_shapes``, each batch's peak memory apart
    (module docstring)."""
    from chat_vpa.e1_common import synchronizer
    from chat_vpa.e2_drafter import build_drafter, spec_for
    from chat_vpa.e2_train import TrainConfig, make_batch, make_optimizer, train_step

    cfg = TrainConfig.with_overrides(overrides)
    cuda = device.type == "cuda"
    _free(device)
    target_gib = round(torch.cuda.memory_allocated(device) / 2**30, 2) if cuda else None
    spec = spec_for(model, tokenizer, taps=cfg.taps, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                    block_size=cfg.block_size, intermediate_size=cfg.intermediate_size)
    drafter = build_drafter(model, spec, cfg.seed).to(device).train()
    optimizer = make_optimizer(drafter, cfg)
    vocab = model.get_input_embeddings().weight.shape[0]
    generator = torch.Generator().manual_seed(0)
    sync, amp = synchronizer(device), cuda
    rows = []
    for name, sequences, length in probe_shapes(cfg):
        examples = [{"ids": torch.randint(6, vocab, (length,), generator=generator).tolist(), "start": length // 6}
                    for _ in range(sequences)]
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        times, micro, anchors, slots = [], 1, 0, 0
        for repeat in range(3):
            batch = make_batch(examples, cfg, 0, repeat, device)
            anchors, slots = int(batch.anchors.shape[1]), int(batch.anchors.numel()) * cfg.block_size
            sync()
            start = time.perf_counter()
            _, used = train_step(drafter, model, batch, optimizer, cfg, amp)
            sync()
            times.append(time.perf_counter() - start)
            micro = max(micro, used)
            del batch
        rows.append({"name": name, "sequences": sequences, "length": length, "anchors": anchors, "slots": slots,
                     "step_seconds": min(times[1:]), "micro_batches": micro,
                     "peak_memory_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if cuda else None})
    del drafter, optimizer
    _free(device)
    peaks = [r["peak_memory_gib"] for r in rows if r["peak_memory_gib"] is not None]
    rates = {r["name"]: r["step_seconds"] for r in rows}
    return {"batches": rows, "peak_memory_gib": max(peaks) if peaks else None,
            "micro_batches": max(r["micro_batches"] for r in rows), "target_gib": target_gib,
            "checkpoint_layers": cfg.checkpoint_layers, "loss_chunk": cfg.loss_chunk, "train_hours": train_hours,
            "predicted_steps": {k: int(train_hours * 3600 / rates[k]) for k in ("most slots", "typical")},
            "config": cfg.__dict__.copy()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Stage 0: the cost of a cycle, memory, exactness; the kill-gates",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True, help="development prompts (the first --limit are used)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--g", type=int, nargs="+", default=None, help="draft lengths (default: 7 and B - 1)")
    p.add_argument("--dtypes", nargs="+", default=["bf16", "fp32"], choices=["bf16", "fp32"])
    p.add_argument("--train-hours", type=float, default=5.5)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="TrainConfig fields (the drafter's shape)")
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--dry-run", action="store_true", help="no GPU: memory is not measured")
    p.add_argument("--gate-cycle-cost", type=float, default=None,
                   help="K0-3's bound set by hand: for dry runs only, and recorded as not the registered gate")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target, read_prompts, write_json
    from chat_vpa.e2_data import refuse_sealed
    from chat_vpa.e2_decode import parse_arms
    from chat_vpa.e2_train import TrainConfig

    device = resolve_device(args.device)
    if device.type != "cuda" and not args.dry_run:
        raise SystemExit("Stage 0 measures the GPU: no CUDA device (--dry-run for a check of the pipeline)")
    cfg = TrainConfig.with_overrides(args.set)
    gs = sorted({g for g in (args.g or [min(7, cfg.block_size - 1), cfg.block_size - 1]) if 1 <= g <= cfg.block_size - 1})
    prompts = read_prompts(args.prompts, args.limit)
    refuse_sealed(row["id"] for row in prompts)
    arms = parse_arms(["ar", *(f"e2:{g}" for g in gs), *(f"e2:{g}:oracle" for g in gs)], ())
    shape = {"taps": cfg.taps, "num_layers": cfg.num_layers, "num_heads": cfg.num_heads, "block_size": cfg.block_size,
             "intermediate_size": cfg.intermediate_size}
    result: dict[str, Any] = {"what": "E2 Stage 0 (docs/e2.md, Section 7), measured", "model": str(args.model),
                              "time": time.strftime("%Y-%m-%d %H:%M %Z"), "prompts": len(prompts),
                              "max_new_tokens": args.max_new_tokens, "block_size": cfg.block_size, "g": gs,
                              "environment": environment(device, args.dtypes[0]), "tables": {}}
    probe = None
    for dtype in args.dtypes:
        model = tokenizer = None
        try:
            model, tokenizer = load_target(args.model, dtype, device)
            table, info, parameters = _decode_table(model, tokenizer, prompts, arms, gs, shape, dtype, device,
                                                    args.max_new_tokens, args.repeats)
            result["spec"], result["drafter_parameters"] = info["spec"], parameters
        except Exception as error:  # noqa: BLE001 - a table that cannot run is a reading (K0-4), not a crash
            if not _out_of_memory(error):
                raise
            table = {"error": f"out of GPU memory ({type(error).__name__})"}
        result["tables"][dtype] = table
        _free(device)
        if model is not None and (dtype == "bf16" or (args.dry_run and probe is None)):
            try:
                probe = _training_probe(model, tokenizer, device, args.train_hours, args.set)
            except Exception as error:  # noqa: BLE001 - a probe that cannot run fails K0-2, it is not a crash
                if not _out_of_memory(error):
                    raise
                probe = {"error": f"out of GPU memory ({type(error).__name__})", "batches": [],
                         "peak_memory_gib": None, "micro_batches": None}
        del model, tokenizer
        _free(device)
        print(f"{dtype}: " + (table.get("error") or f"one ar token {table['ar_step_ms']:.2f} ms; cost "
                              + ", ".join(f"G={g}: {v['cost']:.3f}" for g, v in table["cycle_cost"].items())), flush=True)
    result["training_probe"] = probe
    limits = {} if args.gate_cycle_cost is None else {"cycle_cost": args.gate_cycle_cost}
    if limits and not args.dry_run:
        raise SystemExit("--gate-cycle-cost is for dry runs: the registered gate is docs/e2.md's")
    result["gates"] = gates(result["tables"], probe, cfg.block_size, args.dry_run, limits)
    result["gates_set_by_hand"] = limits
    result["passed"] = all(g["holds"] for g in result["gates"])
    result.setdefault("spec", {"num_layers": cfg.num_layers, "taps": []})
    result.setdefault("drafter_parameters", 0)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "stage0.json", result)
    text = render(result)
    (args.out / "stage0.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
