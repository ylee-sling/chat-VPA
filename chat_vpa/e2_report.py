# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_report.py -- what E2's overnight run leaves, in one page, read by the registered rules (docs/e2.md, Sections 7
and 8).

    python -m chat_vpa.e2_report --out runs/e2

It reads what exists under ``--out`` and computes nothing new: Stage 0's gates (``stage0/stage0.json``), the
rollouts' summaries, the training summary, the counts along the development continuations
(``count/dev-fp32``, ``count/dev-bf16``) and the measured decode table (``decode/dev-fp32``). A part that is
missing is reported as missing.

The pilot's reading (``verdict``; docs/e2.md, Section 8.2), on the float32 count along the development
continuations at its best G, with Stage 0's float32 cost of a cycle:

    predicted speed-up = tokens per cycle / cost of a cycle            (*predicted*: counted over measured)

    P-GO      predicted speed-up >= 2.0: the track's first target is met on the development prompts; next are the
              full training run and the protocol run's registration
    P-EXTEND  below 2.0, but at least 1.35 (Google's drafter on the same prompts in E1's table T1), or still rising:
              the development tokens per cycle of the last evaluation exceed those of the evaluation at or before
              two thirds of the run by more than 5%; the pilot is extended (more rollouts, more steps)
    P-STOP    below 1.35 and flat (no such rise): the design does not pay at this scale, and the track is stopped
              or redesigned before more GPU time is spent

The verdict is a reading for the author, who decides what follows; it starts nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["BAR_A1", "TARGET", "render", "verdict"]

TARGET = 2.0
BAR_A1 = 1.350           # A1 (Google's drafter) over the model alone on IFEval, E1's T1 (L4, float32): measured
RISE = 1.05


def _largest_g(reading: dict[str, Any]) -> float:
    """An evaluation's tokens per cycle at its largest G (the whole block's drafts)."""
    found = {int(k.rsplit("g", 1)[1]): v for k, v in reading.items() if k.startswith("tokens_per_cycle_g")}
    return float(found[max(found)])


def verdict(count: dict[str, Any] | None, training: dict[str, Any] | None) -> dict[str, Any]:
    """The pilot's reading from the float32 count's summary and the training summary (module docstring)."""
    if not count:
        return {"verdict": "not read", "why": "the float32 count along the development continuations is missing"}
    best = count["g"][str(count["best_g"])]
    if "predicted_speedup" not in best:
        return {"verdict": "not read", "why": "Stage 0 measured no cost of a cycle for the count's draft lengths",
                "tokens_per_cycle": best["tokens_per_cycle"], "g": count["best_g"]}
    speed = best["predicted_speedup"]
    curve = [(e["step"], _largest_g(e["dev"])) for e in (training or {}).get("evaluations", []) if e.get("dev")]
    rising, rise = None, None
    if len(curve) >= 2 and curve[-1][0] > 0:
        earlier = [value for step, value in curve[:-1] if step <= 2 * curve[-1][0] / 3] or [curve[0][1]]
        rise = curve[-1][1] / earlier[-1] if earlier[-1] > 0 else None
        rising = rise is not None and rise > RISE
    out = {"g": count["best_g"], "tokens_per_cycle": best["tokens_per_cycle"], "cycle_cost_steps": best["cycle_cost_steps"],
           "predicted_speedup": speed, "predicted_speedup_interval": best["predicted_speedup_interval"],
           "rise_over_the_last_third": rise, "rising": rising}
    if speed >= TARGET:
        return {**out, "verdict": "P-GO", "why": f"the predicted speed-up is at least {TARGET}"}
    if speed >= BAR_A1 or rising:
        why = (f"the predicted speed-up is below {TARGET}"
               + (f" and at least {BAR_A1} (Google's drafter on these prompts)" if speed >= BAR_A1 else f" and below {BAR_A1}")
               + ("; the development tokens per cycle are still rising" if rising else
                  "; the development tokens per cycle are flat" if rising is False else ""))
        return {**out, "verdict": "P-EXTEND", "why": why}
    if rising is None:
        return {**out, "verdict": "P-EXTEND", "why": f"the predicted speed-up is below {BAR_A1}, and the run has no "
                                                     "development curve to say whether it is flat"}
    return {**out, "verdict": "P-STOP", "why": f"the predicted speed-up is below {BAR_A1} and the development tokens "
                                               "per cycle are flat"}


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8").rstrip() if path.is_file() else None


def render(out: Path) -> tuple[str, dict[str, Any]]:
    """The page, and the pilot's reading."""
    from chat_vpa.e2_data import summary_line

    lines = ["# E2 overnight run: Stage 0 and Stage 1 (docs/e2.md)", ""]
    killed = _text(out / "KILLED")
    if killed:
        lines += ["**The run stopped at a kill-gate:**", "", killed, ""]
    lines += [_text(out / "stage0/stage0.md") or "Stage 0: no reading yet (`stage0/stage0.md` is missing).", ""]
    manifest = _json(out / "prompts/manifest.json")
    lines += ["# Stage 1", "", "## Data", ""]
    if manifest:
        sealed = manifest.get("sealed_test")
        lines += [f"- Prompts: {manifest['train']} for training and {manifest['held_out']} held out, by domain "
                  f"{manifest['by_domain']}; {manifest['with_directive']} with a format directive; left out as "
                  f"development or test prompts {manifest['left_out_as_dev_or_test']}; missing sources: "
                  f"{manifest['missing_sources'] or 'none'}.",
                  f"- Sealed test set: {sealed['count']} prompts of {sealed['source']}, sha256 `{sealed['sha256'][:16]}`; "
                  "not read by this run." if sealed else
                  "- **No sealed test set is written yet** (No Robots was not downloaded): register it before the protocol run."]
    for name in ("heldout", "dev", "train"):
        summary = _json(out / "rollouts" / name / "summary.json")
        if summary:
            lines.append(f"- Rollouts, {name}: {summary.get('reason', '')}: {summary_line(summary)}.")
    training = _json(out / "train/summary.json")
    lines += ["", _text(out / "train/train.md") or "Training: no summary yet (`train/summary.json` is missing).", ""]
    counts = {dtype: _json(out / f"count/dev-{dtype}/count.json") for dtype in ("fp32", "bf16")}
    for dtype in ("fp32", "bf16"):
        lines += [_text(out / f"count/dev-{dtype}/count.md") or f"Count ({dtype}): missing.", ""]
    table = _text(out / "decode/dev-fp32/table.md")
    decode = _json(out / "decode/dev-fp32/summary.json")
    if table and decode:
        lines += [f"# The decode table (*measured*: PyTorch, eager, float32, {decode['environment'].get('gpu', 'no GPU')}; "
                  f"the first {decode['limit']} development prompts x {decode['max_new_tokens']} new tokens)", "", table, ""]
    else:
        lines += ["The decode table: not run (or not finished).", ""]
    reading = verdict((counts["fp32"] or {}).get("summary"), training)
    lines += ["# The pilot's reading (docs/e2.md, Section 8.2)", ""]
    if "predicted_speedup" in reading:
        low, high = reading["predicted_speedup_interval"]
        lines.append(f"- Float32 count along the development continuations at G = {reading['g']}: "
                     f"{reading['tokens_per_cycle']:.3f} tokens per cycle over a cycle of {reading['cycle_cost_steps']:.3f} "
                     f"steps: **{reading['predicted_speedup']:.3f} [{low:.3f}, {high:.3f}] times the model alone, "
                     "*predicted***.")
        if reading.get("rise_over_the_last_third") is not None:
            lines.append(f"- The development tokens per cycle of the last evaluation are "
                         f"{reading['rise_over_the_last_third']:.3f} times those two thirds into the run.")
    if decode:
        for name, arm in decode["arms"].items():
            if name != "ar" and "decode_speedup" in arm:
                low, high = arm["decode_speedup_interval"]
                lines.append(f"- *Measured* in the decode table, `{name}`: {arm['decode_speedup']:.3f} [{low:.3f}, {high:.3f}] "
                             f"times `ar`, {arm['tokens_per_cycle']:.3f} tokens per cycle, token-identical on "
                             f"{arm['exact']} of {arm['prompts']} prompts.")
    lines += [f"- **{reading['verdict']}**: {reading['why']}.", "",
              "Bars beside it (*measured* by E1 on IFEval, T1, L4, float32, 541 x 1,024): Google's drafter 1.350 "
              "[1.335, 1.366] at 1.74 tokens per cycle; A3-0 1.363 [1.341, 1.384] at 1.66. The reading starts nothing: "
              "the author decides what follows."]
    return "\n".join(lines), reading


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2: the overnight run's page", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="the run's directory (runs/e2)")
    p.add_argument("--write", action="store_true", help="also write OUT/report.md and OUT/report.json")
    args = p.parse_args(argv)
    text, reading = render(args.out)
    if args.write:
        from chat_vpa.e1_common import write_json

        (args.out / "report.md").write_text(text + "\n", encoding="utf-8")
        write_json(args.out / "report.json", reading)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
