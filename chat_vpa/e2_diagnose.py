# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_diagnose.py -- the diagnosis of E2's pilot (docs/e2.md, Section 11.7): where its drafts go wrong on IFEval, how
it stands against E1's drafters on the same continuations, and which of the target's tapped states it reads.
Described, not read: nothing here is a gate, nothing is trained, and nothing of the sealed test set is read.

    python -m chat_vpa.e2_diagnose split --count runs/e2/count/dev-fp32/count.json \\
        --input runs/e1-protocol/prompts/input_data.jsonl --table runs/e1-protocol/t1-l4-fp32 --out DIR
    python -m chat_vpa.e2_diagnose e1dev --count DIR/count.json --out DIR
    python -m chat_vpa.e2_diagnose taps --model MODEL --run runs/e2/train --rollouts runs/e2/rollouts/heldout \\
        --table runs/e1-protocol/t1-l4-fp32 --prompts runs/e1-protocol/prompts/ifeval.jsonl --limit 64 --out DIR

``split`` (D-1; files only, no GPU) reads E2's count along IFEval's continuations by IFEval's instruction groups
(an instruction id's part before the colon; a prompt with several instructions counts in each of their groups) and
by the anchor's place in the response, beside the per-prompt tokens per cycle of E1's measured arms on the same
prompts (an E1 decode table: the tokens after the first arrival over the target's passes after the prefill, as
``e1_decode.summarize`` counts them).

``e1dev`` (D-2) sets E2's count along E1's float32 development table (``e2_count --table
runs/e1-step1/measure/l4-fp32``) beside what E1 counted along the same continuations (``E1_DEV``).

``taps`` (D-3; the GPU) counts the drafter again on held-out rollouts and on IFEval with one tapped layer's states
replaced, from the second position on, by their mean over the prompt's positions from the second (a mean ablation:
the scale stays, what varies along the text goes, and nothing of the continuation leaks into the mean; the first
position, the start token's, keeps its states). It also reports each tap's RMS and the share of each tap in the
context projection's output. The count without an ablation is ``e2_count``'s (tested).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chat_vpa.e2_count import walk

__all__ = ["E1_DEV", "EDGES", "LEXICAL", "by_position", "e1_dev_table", "group_table", "instruction_groups",
           "mean_ablated", "render_split", "render_taps", "slot1", "table_rows", "tap_statistics", "taps_report",
           "tokens_per_cycle"]

# The anchor's place in the response: [0, 64), [64, 256), [256, 512), [512, ...).
EDGES = (0, 64, 256, 512)
# Groups whose instructions constrain the tokens themselves: case, the response's language, commas.
LEXICAL = ("change_case", "language", "punctuation")
# E1's counts along the float32 development table's continuations (`runs/e1-step1/measure/l4-fp32`, 100 prompts,
# 23,070 tokens; docs/e1.md, Sections 11.14 and 11.19): tokens per cycle at G = 2, 4, 6, 8, and the first draft's
# hit rate (depth 1 or slot 1). B1 was counted at B = 16, K = 1, every slot drafted (G = 16).
E1_DEV: dict[str, Any] = {
    "prompts": 100, "tokens": 23_070,
    "tokens_per_cycle": {"A1 (Google's drafter)": {2: 1.901, 4: 2.159, 6: 2.251, 8: 2.290},
                         "A2 (A1 distilled on UltraChat)": {2: 1.999, 4: 2.334, 6: 2.465, 8: 2.524},
                         "A3-0 (one pass, 8 slots)": {2: 1.855, 4: 1.970, 6: 1.983, 8: 1.984},
                         "B1 (the backbone with adapters, B = 16)": {16: 2.943}},
    "slot1": {"A1 (Google's drafter)": 0.592, "A2 (A1 distilled on UltraChat)": 0.639,
              "A3-0 (one pass, 8 slots)": 0.616, "B1 (the backbone with adapters, B = 16)": 0.843},
}


# ---------------------------------------------------------------------------------------------
# readings of count rows (e2_count.count's rows)
# ---------------------------------------------------------------------------------------------

def slot1(rows: Sequence[dict[str, Any]]) -> float | None:
    """How often the first draft equals the continuation's token, over every anchor of ``rows``."""
    anchors = sum(row["slot_anchors"][0] for row in rows)
    return sum(row["slot_hits"][0] for row in rows) / anchors if anchors else None


def tokens_per_cycle(rows: Sequence[dict[str, Any]], g: int, budget: int | None) -> float | None:
    """Tokens after the first over cycles, summed over ``rows``: ``e2_count.summarize``'s point value."""
    cycles = sum(len(walk(row["accepted"], row["n"], g, budget)) for row in rows)
    return sum(row["n"] - 1 for row in rows) / cycles if cycles else None


def by_position(rows: Sequence[dict[str, Any]], edges: Sequence[int] = EDGES) -> list[dict[str, Any]]:
    """The first draft's hit rate by the anchor's place j in the response (``accepted[j]`` >= 1 is a hit)."""
    out = []
    for i, low in enumerate(edges):
        high = edges[i + 1] if i + 1 < len(edges) else None
        anchors = hits = 0
        for row in rows:
            part = row["accepted"][low:high]
            anchors += len(part)
            hits += sum(1 for a in part if a >= 1)
        out.append({"from": low, "to": high, "anchors": anchors, "slot1": hits / anchors if anchors else None})
    return out


# ---------------------------------------------------------------------------------------------
# D-1: IFEval by instruction group, beside E1's measured arms
# ---------------------------------------------------------------------------------------------

def instruction_groups(path: str | Path) -> dict[str, list[str]]:
    """IFEval's ``input_data.jsonl``: per prompt id (``ifeval-<key>``, E1's), the groups of its instructions."""
    from chat_vpa.e1_ifeval import prompt_id, read_input

    return {prompt_id(r["key"]): sorted({str(i).split(":", 1)[0] for i in r["instruction_id_list"]})
            for r in read_input(path)}


def table_rows(table: str | Path) -> dict[str, dict[str, dict[str, float]]]:
    """Per arm and prompt of an E1 decode table (its ``samples.jsonl``): the tokens after the first arrival and
    the cycles (the target's passes after the prefill), as ``e1_decode.summarize`` sums them."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    path = Path(table) / "samples.jsonl"
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            if "target_passes" not in r or "first_tokens" not in r:
                continue
            out.setdefault(r["arm"], {})[r["id"]] = {"tokens": float(len(r["tokens"]) - r["first_tokens"]),
                                                     "cycles": float(r["target_passes"] - 1)}
    if not out:
        raise ValueError(f"{path} holds no decode records with passes")
    return out


def _arm_rate(arm: dict[str, dict[str, float]], ids: Sequence[str]) -> float | None:
    present = [arm[i] for i in ids if i in arm]
    cycles = sum(r["cycles"] for r in present)
    return sum(r["tokens"] for r in present) / cycles if cycles > 0 else None


def group_table(rows: Sequence[dict[str, Any]], groups: dict[str, list[str]], budget: int | None,
                gs: Sequence[int], arms: dict[str, dict[str, dict[str, float]]] | None = None
                ) -> list[dict[str, Any]]:
    """One line per set of prompts: every prompt, those with and without a lexical constraint (``LEXICAL``), and
    each instruction group. Per line: prompts, tokens, E2's first-draft hit rate and tokens per cycle at each G
    of ``gs``, and each arm's measured tokens per cycle on the same prompts."""
    missing = [row["id"] for row in rows if row["id"] not in groups]
    if missing:
        raise ValueError(f"{len(missing)} counted prompts have no instructions in the input file, e.g. {missing[0]}")
    sets: list[tuple[str, list[dict[str, Any]]]] = [("every prompt", list(rows))]
    lexical = [row for row in rows if set(groups[row["id"]]) & set(LEXICAL)]
    sets += [("a lexical constraint (" + ", ".join(LEXICAL) + ")", lexical),
             ("no lexical constraint", [row for row in rows if not set(groups[row["id"]]) & set(LEXICAL)])]
    for name in sorted({g for row in rows for g in groups[row["id"]]}):
        sets.append((name, [row for row in rows if name in groups[row["id"]]]))
    out = []
    for name, chosen in sets:
        line: dict[str, Any] = {"set": name, "prompts": len(chosen), "tokens": int(sum(r["n"] for r in chosen)),
                                "slot1": slot1(chosen) if chosen else None,
                                "e2": {str(g): tokens_per_cycle(chosen, g, budget) if chosen else None for g in gs}}
        ids = [r["id"] for r in chosen]
        line["arms"] = {name: _arm_rate(arm, ids) for name, arm in (arms or {}).items()}
        out.append(line)
    return out


def _f(x: float | None, digits: int = 3) -> str:
    return "--" if x is None else f"{x:.{digits}f}"


def render_split(result: dict[str, Any]) -> str:
    gs, arms = [int(g) for g in result["g"]], list(result["arms"])
    head = ["set", "prompts", "tokens", "E2 slot 1"] + [f"E2, G = {g}" for g in gs] + arms
    ratio = "a1-2" in arms and 2 in gs
    if ratio:
        head.append("E2 (G = 2) / a1-2")
    lines = ["# E2 diagnosis D-1: IFEval by instruction group (docs/e2.md, Section 11.7)", "",
             f"E2's count `{result['count']}` ({result['source']}), budget {result['budget']}; E1's arms from "
             f"`{result['table']}` (*measured* tokens per cycle). E2's are *counted*. Described, not read.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for line in result["groups"]:
        cells = [line["set"], str(line["prompts"]), str(line["tokens"]), _f(line["slot1"])]
        cells += [_f(line["e2"][str(g)]) for g in gs] + [_f(line["arms"][a]) for a in arms]
        if ratio:
            e2, a1 = line["e2"]["2"], line["arms"]["a1-2"]
            cells.append(_f(e2 / a1 if e2 and a1 else None))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "The first draft's hit rate by the anchor's place in the response:", "",
              "| place | anchors | E2 slot 1 |", "|---|---|---|"]
    for p in result["positions"]:
        span = f"{p['from']} to {p['to'] - 1}" if p["to"] is not None else f"{p['from']} on"
        lines.append(f"| {span} | {p['anchors']} | {_f(p['slot1'])} |")
    return "\n".join(lines)


def split(count_path: Path, input_path: Path, table: Path | None, gs: Sequence[int]) -> dict[str, Any]:
    count = json.loads(Path(count_path).read_text(encoding="utf-8"))
    rows, budget = count["rows"], count["summary"].get("budget")
    from chat_vpa.e2_data import refuse_sealed

    refuse_sealed(row["id"] for row in rows)
    arms = {}
    if table is not None:
        arms = {name: arm for name, arm in table_rows(table).items() if name != "ar"}
    return {"what": "E2's diagnosis D-1 (docs/e2.md, Section 11.7): described, not read",
            "count": str(count_path), "source": count.get("source"), "table": str(table) if table else None,
            "budget": budget, "g": [str(g) for g in gs], "arms": sorted(arms),
            "groups": group_table(rows, instruction_groups(input_path), budget, gs, {a: arms[a] for a in sorted(arms)}),
            "positions": by_position(rows)}


# ---------------------------------------------------------------------------------------------
# D-2: E2 along E1's development continuations
# ---------------------------------------------------------------------------------------------

def e1_dev_table(count: dict[str, Any]) -> str:
    """E2's count along E1's float32 development table beside ``E1_DEV`` (the same continuations if the prompts
    and tokens agree)."""
    s, rows = count["summary"], count["rows"]
    same = s["prompts"] == E1_DEV["prompts"] and s["tokens"] == E1_DEV["tokens"]
    gs = sorted({int(g) for g in s["g"]})
    lines = ["# E2 diagnosis D-2: E2 along E1's development continuations (docs/e2.md, Section 11.7)", "",
             f"`{count.get('checkpoint')}` along {count.get('source')}: {s['prompts']} prompts, {s['tokens']} "
             f"tokens, budget {s['budget']}; {count.get('dtype')}. *Counted*.",
             ("The same continuations as E1's counts (100 prompts, 23,070 tokens)." if same else
              f"**Not E1's continuations**: E1 counted {E1_DEV['prompts']} prompts and {E1_DEV['tokens']} tokens; "
              "the comparison below does not hold."), "",
             "| drafter | slot or depth 1 | " + " | ".join(f"G = {g}" for g in gs) + " |",
             "|" + "---|" * (2 + len(gs))]
    lines.append("| E2 (this count) | " + _f(slot1(rows)) + " | "
                 + " | ".join(_f(s["g"][str(g)]["tokens_per_cycle"]) for g in gs) + " |")
    for name, rates in E1_DEV["tokens_per_cycle"].items():
        cells = [_f(rates.get(g)) if g in rates else ("2.943 at G = 16" if g == 15 and 16 in rates else "--")
                 for g in gs]
        lines.append(f"| {name} | {_f(E1_DEV['slot1'][name])} | " + " | ".join(cells) + " |")
    lines += ["", "E1's rows are *counted* in E1 (docs/e1.md, Sections 11.14 and 11.19), with the accepted prefix's "
              "keys; B1's is at G = 16, every slot of its block drafted."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# D-3: which taps the drafter reads
# ---------------------------------------------------------------------------------------------

def mean_ablated(features: Any, tap: int, width: int, start: int) -> Any:
    """``features`` ``[1, T, taps * d]`` with tap ``tap``'s states at positions 1, ..., T - 1 replaced by their
    mean over the prompt's positions 1, ..., ``start`` - 1 (the continuation starts at ``start``); position 0
    keeps its states."""
    if start < 2:
        raise ValueError("the mean is taken over the prompt's positions from the second: a prompt of two or more")
    out = features.clone()
    block = out[:, :, tap * width:(tap + 1) * width]
    block[:, 1:] = block[:, 1:start].mean(dim=1, keepdim=True)
    return out


def tap_statistics(drafter: Any, features: Any) -> dict[str, list[float]]:
    """Per tap, summed over positions 1, ..., T - 1: the mean square of its states (for the RMS) and the norm of
    its part of the context projection's output, W_c[:, tap] h_tap (for its share); and the positions counted."""
    import torch

    d = drafter.spec.hidden_size
    weight = drafter.context_proj.weight
    squares, norms = [], []
    with torch.no_grad():
        for j in range(len(drafter.spec.taps)):
            h = features[0, 1:, j * d:(j + 1) * d].to(weight.dtype)
            squares.append(float(h.double().pow(2).mean(-1).sum()))
            norms.append(float((h @ weight[:, j * d:(j + 1) * d].T).double().norm(dim=-1).sum()))
    return {"squares": squares, "norms": norms, "positions": [float(features.shape[1] - 1)] * len(drafter.spec.taps)}


def taps_report(drafter: Any, target: Any, records: Sequence[dict[str, Any]], budget: int | None,
                gs: Sequence[int] = (3, 7, 15), chunk: int = 32) -> dict[str, Any]:
    """D-3 on one set of continuations: per variant (``none``, then each tap's layer mean-ablated) the count's
    rows read as the first draft's hit rate and tokens per cycle; the taps' RMS and shares; positions."""
    import torch

    from chat_vpa.e2_count import count_row, drafts_from_features, hits_table, sequence_ids
    from chat_vpa.e2_drafter import tap_features

    taps, d = list(drafter.spec.taps), drafter.spec.hidden_size
    variants = ["none"] + [f"layer {t}" for t in taps]
    rows: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
    squares, norms, positions = [0.0] * len(taps), [0.0] * len(taps), 0.0
    for record in records:
        response = list(record["response_ids"])
        if len(response) < 2:
            continue
        ids = sequence_ids(drafter, record["prompt_ids"], response)
        with torch.no_grad():
            features = tap_features(target, ids, torch.ones_like(ids), taps)
        stats = tap_statistics(drafter, features)
        squares = [a + b for a, b in zip(squares, stats["squares"], strict=True)]
        norms = [a + b for a, b in zip(norms, stats["norms"], strict=True)]
        positions += stats["positions"][0]
        for i, variant in enumerate(variants):
            states = features if i == 0 else mean_ablated(features, i - 1, d, len(record["prompt_ids"]))
            drafts = drafts_from_features(drafter, target, ids, states, len(record["prompt_ids"]), chunk)
            rows[variant].append(count_row(record["id"], response, hits_table(drafts, response)))
    total = sum(norms)
    return {"prompts": len(rows["none"]), "tokens": int(sum(r["n"] for r in rows["none"])), "budget": budget,
            "taps": taps, "rms": [(s / positions) ** 0.5 if positions else None for s in squares],
            "share": [n / total if total else None for n in norms],
            "variants": {v: {"slot1": slot1(rows[v]),
                             "tokens_per_cycle": {str(g): tokens_per_cycle(rows[v], g, budget) for g in gs}}
                         for v in variants},
            "positions": by_position(rows["none"]), "rows": rows["none"]}


def render_taps(result: dict[str, Any]) -> str:
    sets = result["sets"]
    lines = ["# E2 diagnosis D-3: which tapped layers the drafter reads (docs/e2.md, Section 11.7)", "",
             f"`{result['checkpoint']}` (step {result['step']}), {result['dtype']} on {result['device']}. *Counted*. "
             "A mean ablation replaces one tap's states, from the second position on, by their mean over the "
             "prompt's positions from the second. Described, not read.", ""]
    names = list(sets)
    lines += ["| tap (layer) | " + " | ".join(f"RMS, {n}" for n in names) + " | "
              + " | ".join(f"share of W_c's output, {n}" for n in names) + " |", "|" + "---|" * (1 + 2 * len(names))]
    taps = sets[names[0]]["taps"]
    for j, t in enumerate(taps):
        lines.append(f"| {t} | " + " | ".join(_f(sets[n]["rms"][j], 2) for n in names) + " | "
                     + " | ".join(_f(sets[n]["share"][j]) for n in names) + " |")
    for n in names:
        s = sets[n]
        gs = list(s["variants"]["none"]["tokens_per_cycle"])
        base = s["variants"]["none"]
        lines += ["", f"**{n}**: {s['prompts']} continuations, {s['tokens']} tokens, budget {s['budget']}.", "",
                  "| ablated | slot 1 | change | " + " | ".join(f"tokens per cycle, G = {g}" for g in gs) + " |",
                  "|" + "---|" * (3 + len(gs))]
        for variant, v in s["variants"].items():
            change = "--" if variant == "none" or v["slot1"] is None or base["slot1"] is None \
                else f"{v['slot1'] - base['slot1']:+.3f}"
            lines.append(f"| {variant} | {_f(v['slot1'])} | {change} | "
                         + " | ".join(_f(v["tokens_per_cycle"][g]) for g in gs) + " |")
        lines += ["", "| place | anchors | slot 1 |", "|---|---|---|"]
        for p in s["positions"]:
            span = f"{p['from']} to {p['to'] - 1}" if p["to"] is not None else f"{p['from']} on"
            lines.append(f"| {span} | {p['anchors']} | {_f(p['slot1'])} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------

def _write(out: Path, name: str, result: dict[str, Any], text: str) -> None:
    from chat_vpa.e1_common import write_json

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{name}.json", result)
    (out / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2: the pilot's diagnosis (described, not read)", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split", help="D-1: IFEval by instruction group, beside E1's measured arms")
    s.add_argument("--count", type=Path, required=True, help="e2_count's count.json along IFEval")
    s.add_argument("--input", type=Path, required=True, help="IFEval's input_data.jsonl (E1's prompts directory)")
    s.add_argument("--table", type=Path, default=None, help="an E1 decode table on the same prompts (T1)")
    s.add_argument("--g", type=int, nargs="+", default=[2, 3, 7])
    s.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("e1dev", help="D-2: E2's count along E1's development table beside E1's counts")
    e.add_argument("--count", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("taps", help="D-3: the taps' RMS and shares, and counts with each tap mean-ablated")
    t.add_argument("--model", type=Path, required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--rollouts", type=Path, default=None, help="held-out rollouts")
    t.add_argument("--table", type=Path, default=None, help="an E1 decode table (IFEval)")
    t.add_argument("--prompts", type=Path, default=None, help="the table's prompt file")
    t.add_argument("--limit", type=int, default=64)
    t.add_argument("--g", type=int, nargs="+", default=[3, 7, 15])
    t.add_argument("--chunk", type=int, default=32)
    t.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    t.add_argument("--device", default="auto")
    t.add_argument("--allow-unfinished", action="store_true")
    t.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.command == "split":
        result = split(args.count, args.input, args.table, args.g)
        _write(args.out, "split", result, render_split(result))
        return 0
    if args.command == "e1dev":
        count = json.loads(Path(args.count).read_text(encoding="utf-8"))
        text = e1_dev_table(count)
        _write(args.out, "e1dev", {"what": "E2's diagnosis D-2", "count": str(args.count), "e1": E1_DEV}, text)
        return 0

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import load_target, torch_dtype
    from chat_vpa.e2_count import read_continuations
    from chat_vpa.e2_drafter import load_drafter

    if args.rollouts is None and args.table is None:
        raise SystemExit("give --rollouts, --table (with --prompts), or both")
    device = resolve_device(args.device)
    drafter, extra = load_drafter(args.run, device, torch_dtype(args.dtype))
    step, steps = int(extra.get("step", 0)), int(extra.get("steps", 0))
    if step < steps and not args.allow_unfinished:
        raise SystemExit(f"{extra['path']} is at step {step} of {steps}: the final checkpoint is diagnosed "
                         "(--allow-unfinished for a dry run)")
    target, tokenizer = load_target(args.model, args.dtype, device)
    gs = [g for g in args.g if 1 <= g <= drafter.spec.block_size - 1]
    sets: dict[str, Any] = {}
    sources = (("held-out rollouts", {"rollouts": args.rollouts}), ("IFEval", {"table": args.table,
                                                                             "prompts": args.prompts}))
    for name, where in sources:
        if all(v is None for v in where.values()):
            continue
        try:
            records, budget, source = read_continuations(tokenizer, limit=args.limit, **where)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        sets[name] = {"source": source, **taps_report(drafter, target, records, budget, gs, args.chunk)}
    result = {"what": "E2's diagnosis D-3 (docs/e2.md, Section 11.7): described, not read",
              "checkpoint": extra["path"], "step": step, "steps": steps, "dtype": args.dtype, "device": str(device),
              "sets": sets}
    _write(args.out, "taps", result, render_taps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
