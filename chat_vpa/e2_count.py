# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_count.py -- exact verification and counts for E2's drafter (docs/e2.md, Section 4): what greedy verification by
the frozen target accepts of a block draft, and the tokens per cycle that follow along the target's own greedy
continuations.

    python -m chat_vpa.e2_count --model MODEL --run runs/e2/train --table runs/e1-protocol/t1-l4-fp32 \\
        --prompts runs/e1-protocol/prompts/ifeval.jsonl --dtype fp32 --stage0 runs/e2/stage0/stage0.json \\
        --out runs/e2/count/dev-fp32

Verification (greedy, lossless by construction). The target's continuation of a prompt is y_0, ..., y_{n-1}: y_0
comes from the prefill, and a stop token, if the response has one, is y_{n-1}. A cycle at anchor y_j hands the
target ``c`` drafts for the places j + 1, ..., j + c; the target keeps the longest prefix that equals its own
tokens (``accepted_length``) and adds its own next token, so the cycle yields min(a + 1, n - 1 - j) tokens and the
next anchor is that many places on. With a budget of N new tokens, Transformers' loop drafts at most
N - j - 2 tokens at anchor y_j, and none of a response's tokens come after its stop token (``walk``). A walk is the
loop of ``e2_decode`` in exact arithmetic (tested against it); in floating point the two can part where the target's
own argmax is a near tie between a pass over one token and a pass over a block.

The count. One pass of the target over prompt and continuation gives every position's tap states; the drafter
then drafts after *every* anchor at once (``all_anchor_drafts``), and each G's walk only reads the table of
accepted lengths. So one count serves every draft length G <= B - 1: a cycle at G verifies the first G drafts of
the same full block. Reported per G: tokens per cycle (tokens after the first over cycles, a ratio of sums over
prompts with a paired bootstrap), the cycles that accept nothing or everything, and, over all anchors, how often
slot k equals the continuation and the mean yield of a cycle started anywhere. With Stage 0's measured cost of a
cycle (``--stage0``) each G also gets a *predicted* speed-up, tokens per cycle over that cost.

Nothing of the sealed test set is counted here (``e2_data.refuse_sealed``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chat_vpa.e2_drafter import KVBlockDrafter, block_logits, tap_features

__all__ = ["accepted_length", "all_anchor_drafts", "count", "count_row", "draft_limit", "drafts_from_features",
           "hits_table", "read_continuations", "render", "sequence_ids", "summarize", "walk"]


def accepted_length(drafts: Sequence[int], truth: Sequence[int]) -> int:
    """How many leading drafts equal the target's own tokens: the longest common prefix."""
    count = 0
    for draft, token in zip(drafts, truth, strict=False):
        if int(draft) != int(token):
            break
        count += 1
    return count


def draft_limit(g: int, budget: int | None, anchor: int) -> int:
    """The drafts of a cycle at anchor y_``anchor``: G, or fewer near a budget of ``budget`` new tokens
    (Transformers drafts min(G, max_length - length - 1) tokens, and the length there is prompt + anchor + 1)."""
    return max(0, g if budget is None else min(g, budget - anchor - 2))


def walk(accepted: Sequence[int], n: int, g: int, budget: int | None = None) -> list[tuple[int, int, int]]:
    """The cycles along a continuation of ``n`` tokens. ``accepted[j]`` is how many of the block's drafts after
    anchor y_j equal the continuation (for j < n - 1). Returns (anchor, drafts verified, drafts accepted) per
    cycle; the tokens after y_0 are n - 1."""
    if g < 1:
        raise ValueError("G must be at least 1")
    cycles: list[tuple[int, int, int]] = []
    j = 0
    while j < n - 1:
        limit = draft_limit(g, budget, j)
        kept = min(int(accepted[j]), limit, n - 1 - j)
        cycles.append((j, limit, kept))
        j += min(kept + 1, n - 1 - j)
    return cycles


@torch.no_grad()
def all_anchor_drafts(drafter: KVBlockDrafter, target: Any, prompt_ids: Sequence[int], response_ids: Sequence[int],
                      chunk: int = 32) -> Tensor:
    """The block's drafts after every anchor of a continuation: ``[n - 1, B - 1]`` token ids (row j: the drafts
    for the places j + 1, ..., j + B - 1), from one pass of the target over prompt and continuation."""
    ids = sequence_ids(drafter, prompt_ids, response_ids)
    features = tap_features(target, ids, torch.ones_like(ids), drafter.spec.taps)
    return drafts_from_features(drafter, target, ids, features, len(prompt_ids), chunk)


def sequence_ids(drafter: KVBlockDrafter, prompt_ids: Sequence[int], response_ids: Sequence[int]) -> Tensor:
    """``[1, T]``: prompt and continuation on the drafter's device."""
    if len(prompt_ids) < 1 or len(response_ids) < 2:
        raise ValueError("need a prompt and a continuation of at least two tokens")
    device = next(drafter.parameters()).device
    return torch.tensor([list(prompt_ids) + list(response_ids)], dtype=torch.long, device=device)


@torch.no_grad()
def drafts_from_features(drafter: KVBlockDrafter, target: Any, ids: Tensor, features: Tensor, start: int,
                         chunk: int = 32) -> Tensor:
    """``all_anchor_drafts`` from given tap states ``features`` ``[1, T, taps * d]`` of ``ids`` ``[1, T]``, whose
    continuation starts at ``start``: so that states changed on purpose (``e2_diagnose``) are drafted from the
    same way."""
    device = ids.device
    n = ids.shape[1] - start
    positions = torch.arange(ids.shape[1], device=device)[None]
    context = drafter.context_keys_values(drafter.encode_context(features), positions)
    embed, head = target.get_input_embeddings(), target.get_output_embeddings().weight
    anchors = start + torch.arange(n - 1, device=device)
    offsets = torch.arange(drafter.spec.block_size, device=device)
    rows = []
    for s in range(0, n - 1, chunk):
        part = anchors[s:s + chunk][None]                                            # [1, a]
        inputs = drafter.block_inputs(embed(ids[0, part[0]])[None])
        hidden = drafter.run_blocks(inputs, part[:, :, None] + offsets, context, positions[:, None, :] < part[:, :, None])
        rows.append(block_logits(hidden[0, :, 1:], head, None, drafter.spec.banned).argmax(-1))
    return torch.cat(rows)


def hits_table(drafts: Tensor, response_ids: Sequence[int]) -> Tensor:
    """``[n - 1, B - 1]`` bool: draft k of anchor j equals y_{j + 1 + k} (False past the continuation's end)."""
    n, width = len(response_ids), drafts.shape[1]
    truth = torch.full((n - 1, width), -1, dtype=torch.long)
    tokens = torch.tensor(list(response_ids), dtype=torch.long)
    for k in range(width):
        m = n - 1 - k
        if m > 0:
            truth[:m, k] = tokens[1 + k:]
    return drafts.cpu() == truth


def count(drafter: KVBlockDrafter, target: Any, records: Sequence[dict[str, Any]], chunk: int = 32
          ) -> list[dict[str, Any]]:
    """Per continuation: ``accepted`` (per anchor, of the whole block), and per slot: the hits, the anchors that
    have that slot inside the continuation (``slot_anchors``), those of them whose earlier slots all hit
    (``slot_prior``), and those whose slots up to this one all hit (``slot_chain``)."""
    out = []
    for record in records:
        response = list(record["response_ids"])
        if len(response) < 2:
            continue
        hits = hits_table(all_anchor_drafts(drafter, target, record["prompt_ids"], response, chunk), response)
        out.append(count_row(record["id"], response, hits))
    return out


def count_row(name: str, response: Sequence[int], hits: Tensor) -> dict[str, Any]:
    """One continuation's row of ``count`` from its ``hits_table``."""
    width = hits.shape[1]
    inside = [max(0, len(response) - 1 - k) for k in range(width)]
    chain = hits.long().cumprod(1)
    prior = [inside[0]] + [int(chain[:inside[k], k - 1].sum()) for k in range(1, width)]
    return {"id": name, "n": len(response), "accepted": chain.sum(1).tolist(), "slot_hits": hits.sum(0).tolist(),
            "slot_anchors": inside, "slot_prior": prior, "slot_chain": chain.sum(0).tolist()}


def _ratio(a: Any, b: Any) -> Any:
    return a / b


def summarize(rows: Sequence[dict[str, Any]], gs: Sequence[int], budget: int | None = None,
              costs: dict[int, float] | None = None, resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """The count's readings for each G of ``gs``; ``costs`` maps a G to Stage 0's cost of a cycle in steps of the
    model alone, for the *predicted* speed-up."""
    from chat_vpa.e0_report import paired_bootstrap

    if not rows:
        raise ValueError("nothing was counted")
    width = len(rows[0]["slot_hits"])
    per_g: dict[str, Any] = {}
    for g in gs:
        if not 1 <= g <= width:
            raise ValueError(f"G must be 1 to {width} (the block drafts {width} tokens), not {g}")
        tokens, cycles, nothing, everything, kept_total, drafter_calls = [], [], 0, 0, 0, 0
        for row in rows:
            steps = walk(row["accepted"], row["n"], g, budget)
            tokens.append(float(row["n"] - 1))
            cycles.append(float(len(steps)))
            drafted = [(limit, kept) for _, limit, kept in steps if limit > 0]
            drafter_calls += len(drafted)
            nothing += sum(kept == 0 for _, kept in drafted)
            everything += sum(kept == limit for limit, kept in drafted)
            kept_total += sum(kept for _, kept in drafted)
        point, low, high = paired_bootstrap([tokens, cycles], _ratio, resamples, seed)
        anywhere = sum(sum(min(a, g) + 1 for a in row["accepted"]) for row in rows) / sum(
            len(row["accepted"]) for row in rows)
        reading = {"tokens_per_cycle": point, "tokens_per_cycle_interval": [low, high],
                   "cycles": int(sum(cycles)), "drafter_calls": drafter_calls,
                   "accepted_per_drafted_cycle": kept_total / max(1, drafter_calls),
                   "nothing_accepted": nothing / max(1, drafter_calls),
                   "everything_accepted": everything / max(1, drafter_calls),
                   "tokens_per_cycle_from_any_anchor": anywhere}
        if costs and g in costs:
            reading["cycle_cost_steps"] = costs[g]
            reading["predicted_speedup"] = point / costs[g]
            reading["predicted_speedup_interval"] = [low / costs[g], high / costs[g]]
        per_g[str(g)] = reading
    anchors = [sum(row["slot_anchors"][k] for row in rows) for k in range(width)]
    agreement = [sum(row["slot_hits"][k] for row in rows) / anchors[k] if anchors[k] else None for k in range(width)]
    chain = [sum(row["slot_chain"][k] for row in rows) for k in range(width)]
    prior = [sum(row["slot_prior"][k] for row in rows) for k in range(width)]
    conditional = [chain[k] / prior[k] if prior[k] else None for k in range(width)]
    # The best G: by predicted speed-up among the G whose cost was measured, else by tokens per cycle; a tie goes
    # to the smaller G, whose cycle is the cheaper one.
    priced = [g for g in per_g if "predicted_speedup" in per_g[g]]
    key = "predicted_speedup" if priced else "tokens_per_cycle"
    best = max(priced or per_g, key=lambda g: (per_g[g][key], -int(g)))
    return {"prompts": len(rows), "tokens": int(sum(row["n"] for row in rows)), "budget": budget, "g": per_g,
            "best_g": int(best), "best_by": "predicted speed-up" if priced else "tokens per cycle",
            "slot_agreement": agreement, "slot_conditional_acceptance": conditional}


def read_continuations(tokenizer: Any, table: Path | None = None, prompts: Path | None = None,
                       rollouts: Path | None = None, limit: int | None = None
                       ) -> tuple[list[dict[str, Any]], int | None, str]:
    """Continuations from an E1 decode table's ``ar`` arm (with its prompt file), or from rollout chunks (a stop
    token is the continuation's last token). Returns the records, the budget of new tokens, and a description."""
    from chat_vpa.e2_data import refuse_sealed

    if (table is None) == (rollouts is None):
        raise ValueError("give --table (with --prompts) or --rollouts, not both")
    if table is not None:
        from chat_vpa.e1_count import continuations

        if prompts is None:
            raise ValueError("--table needs its --prompts file")
        records, summary = continuations(table, prompts, tokenizer)
        budget, source = summary.get("max_new_tokens"), f"the `ar` arm of `{table}`"
    else:
        from chat_vpa.e1_rollouts import read_rollouts

        records = [{"id": r["id"], "prompt_ids": r["prompt_ids"],
                    "response_ids": list(r["response_ids"]) + ([] if r["stop_id"] is None else [r["stop_id"]])}
                   for r in read_rollouts(rollouts)]
        writer = json.loads((Path(rollouts) / "writer.json").read_text(encoding="utf-8"))
        budget, source = writer.get("max_new_tokens"), f"the rollouts of `{rollouts}`"
    refuse_sealed(r["id"] for r in records)
    if limit:
        records = records[:limit]
    return records, None if budget is None else int(budget), source


def render(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [f"# E2 count: {result['label']} (docs/e2.md, Section 4)", "",
             f"`{result['checkpoint']}` (step {result['step']} of {result['steps']}), B = {result['block_size']}, "
             f"K = 1, along {result['source']}: {s['prompts']} prompts, {s['tokens']} tokens, budget {s['budget']}; "
             f"{result['dtype']} on {result['device']}. *Counted*, not timed.", "",
             "| G | tokens per cycle | nothing accepted | all G accepted | from any anchor | cycle cost, steps | "
             "predicted speed-up |", "|---|---|---|---|---|---|---|"]
    for g, r in s["g"].items():
        low, high = r["tokens_per_cycle_interval"]
        cost = f"{r['cycle_cost_steps']:.3f}" if "cycle_cost_steps" in r else "--"
        speed = "--"
        if "predicted_speedup" in r:
            a, b = r["predicted_speedup_interval"]
            speed = f"{r['predicted_speedup']:.3f} [{a:.3f}, {b:.3f}]"
        lines.append(f"| {g} | {r['tokens_per_cycle']:.3f} [{low:.3f}, {high:.3f}] | {100 * r['nothing_accepted']:.1f}% "
                     f"| {100 * r['everything_accepted']:.1f}% | {r['tokens_per_cycle_from_any_anchor']:.3f} | {cost} "
                     f"| {speed} |")
    lines += ["", f"- Best G by {s['best_by']}: {s['best_g']}.",
              "- Per slot, the draft equals the continuation's token (all anchors): "
              + ", ".join("--" if a is None else f"{a:.3f}" for a in s["slot_agreement"]) + ".",
              "- Per slot, accepted given every earlier slot was: "
              + ", ".join("--" if a is None else f"{a:.3f}" for a in s["slot_conditional_acceptance"]) + "."]
    if result.get("costs_from"):
        lines.append(f"- The cycle costs are Stage 0's, *measured* in {result['costs_dtype']} (`{result['costs_from']}`); "
                     "the speed-up is *predicted* as tokens per cycle over that cost, not measured.")
    if result["step"] < result["steps"]:
        lines.append(f"- **Not the final checkpoint**: step {result['step']} of {result['steps']}.")
    return "\n".join(lines)


def stage0_costs(path: Path, dtype: str) -> dict[int, float]:
    """Stage 0's measured cost of a cycle per G in ``dtype`` (``e2_stage0``'s ``cycle_cost``)."""
    stage0 = json.loads(Path(path).read_text(encoding="utf-8"))
    table = stage0.get("tables", {}).get(dtype) or {}
    return {int(g): float(v["cost"]) for g, v in (table.get("cycle_cost") or {}).items()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2: tokens per cycle of the KV-injected block drafter, counted",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="a run directory of e2_train (its last.pt) or a checkpoint")
    p.add_argument("--table", type=Path, default=None, help="an E1 decode table: its ar continuations")
    p.add_argument("--prompts", type=Path, default=None, help="the table's prompt file")
    p.add_argument("--rollouts", type=Path, default=None, help="rollout chunks instead of a table")
    p.add_argument("--g", type=int, nargs="+", default=[3, 7, 11, 15])
    p.add_argument("--stage0", type=Path, default=None, help="stage0.json: the measured cost of a cycle")
    p.add_argument("--label", default="development prompts")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--allow-unfinished", action="store_true")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import load_target, torch_dtype, write_json
    from chat_vpa.e2_drafter import load_drafter

    device = resolve_device(args.device)
    drafter, extra = load_drafter(args.run, device, torch_dtype(args.dtype))
    step, steps = int(extra.get("step", 0)), int(extra.get("steps", 0))
    if step < steps and not args.allow_unfinished:
        raise SystemExit(f"{extra['path']} is at step {step} of {steps}: the final checkpoint is counted "
                         "(--allow-unfinished for a dry run)")
    target, tokenizer = load_target(args.model, args.dtype, device)
    try:
        records, budget, source = read_continuations(tokenizer, args.table, args.prompts, args.rollouts, args.limit)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    gs = [g for g in args.g if g <= drafter.spec.block_size - 1]
    costs = stage0_costs(args.stage0, args.dtype) if args.stage0 and args.stage0.exists() else None
    rows = count(drafter, target, records, args.chunk)
    result = {"what": "E2's count (docs/e2.md, Section 4): counted, not timed", "label": args.label,
              "checkpoint": extra["path"], "step": step, "steps": steps, "block_size": drafter.spec.block_size,
              "source": source, "dtype": args.dtype, "device": str(device),
              "costs_from": str(args.stage0) if costs else None, "costs_dtype": args.dtype if costs else None,
              "summary": summarize(rows, gs, budget, costs), "rows": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "count.json", result)
    text = render(result)
    (args.out / "count.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
