# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e1_static.py -- the drafter's activations as the LiteRT graph quantises them (docs/e1.md, Section 11.17).

    python -m chat_vpa.e1_static calibrate --model ASSETS/models/gemma-4-E2B-it \\
        --ranges runs/e1-p3/route/ranges/ranges.json --rollouts runs/e1-step1/rollouts/train --limit 200 \\
        --drafter a1-held=runs/e1-p3/a1-held --drafter litert=runs/e1-p3/litert-drafter --out runs/e1-step1/static
    python -m chat_vpa.e1_static read --count runs/e1-step1/count/static --out runs/e1-step1/count/static

The readers report of 30 November 2026 (Section 11.17) found that the drafter's graph in Google's LiteRT-LM file
applies 22 of its 23 quantised matrices to 8-bit activations that its own QUANTIZE operators make, and writes their
products as 8-bit activations too: one scale and one zero point per tensor, fixed in the file (``e1_p3_route
ranges`` reads them, per module of Transformers' drafter), set for Google's drafter. A drafter written into the
file computes with those numbers whatever its own activations are. Only the token table reads a float input, which
the engine quantises per vector (``e1_count.qd8``).

``static_activations`` makes Transformers' drafter compute that way: the input and the output of every module that a
ranges file names as static go through ``fake_quantise`` with its scale and zero point (round, clip to [-128, 127],
back to floats); the final norm's output reaches the token table through ``qd8`` and the output projection through
its own static input, as in the graph. The keys, the values, the attention's own products and the target stay
Transformers'. It counts, per module and side, the values that fall outside the range (clipped) and the relative
error of what is handed on.

``calibrate`` runs drafters over training rollouts (the target's states, the accepted prefix's keys, ``choice_hits``
one rollout at a time so that no padding is observed) and records every static side's smallest and largest value.
It writes, per drafter, a ranges file of the drafter's own (TFLite's rule for post-training quantisation,
``e1_p3_route.calibrated``; the graph's input keeps the file's range as well, because its target half is the LiteRT
target's), the share of the drafter's values that the file's ranges would clip, and how far its extremes lie from
the file's.

``read`` applies Section 11.17's rules V1 and V2 to a count's report (``e1_count --static``) and says whether the
calibrated copies are to be written (``decision.json``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chat_vpa.e1_common import write_json
from chat_vpa.e1_p3_route import ACTIVATION_QMAX, ACTIVATION_QMIN, calibrated, representable

__all__ = ["GROUPS", "calibrate", "fake_quantise", "group_of", "observe", "read", "read_ranges",
           "static_activations"]

# What Section 11.17's tables group the modules by: module name -> group.
GROUPS = ("pre", "q", "o", "mlp", "down", "post")
KEPT_HIGH, KEPT_LOW = 0.5, 0.1               # V1, V2: shares of accepted drafts kept (and the control's 0.5)


def group_of(name: str) -> str:
    if name == "pre_projection":
        return "pre"
    if name == "post_projection":
        return "post"
    for suffix, group in ((".self_attn.q_proj", "q"), (".self_attn.o_proj", "o"), (".mlp.gate_proj", "mlp"),
                          (".mlp.up_proj", "mlp"), (".mlp.down_proj", "down")):
        if name.endswith(suffix):
            return group
    return "other"


def read_ranges(path: str | Path) -> dict[str, Any]:
    """A ranges file (``e1_p3_route ranges`` or ``calibrate``): its modules, each side static (``scale``,
    ``zero_point``, ``low``, ``high``), dynamic or float (null)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "modules" not in data:
        raise ValueError(f"{path} is not a ranges file (it has no modules)")
    return data


def _static(side: Any) -> bool:
    return isinstance(side, dict) and "scale" in side


def fake_quantise(x: Tensor, scale: float, zero_point: int) -> Tensor:
    """``x`` as an 8-bit activation of this scale and zero point holds it: rounded to the nearest step (ties to
    even), the integer clipped to [-128, 127], and back to floats; computed in float32, returned in ``x``'s dtype."""
    values = x.detach().to(torch.float32)
    q = torch.clamp(torch.round(values / float(scale)) + int(zero_point), ACTIVATION_QMIN, ACTIVATION_QMAX)
    return ((q - int(zero_point)) * float(scale)).to(x.dtype)


@contextlib.contextmanager
def static_activations(drafter: Any, modules: dict[str, Any]) -> Iterator[dict[tuple[str, str], dict[str, float]]]:
    """Inside the context the drafter computes as the graph of the ranges file computes: every static side of a
    named module goes through ``fake_quantise`` (an input before the module, an output after it); if the token
    table's input is dynamic, the final norm's output goes through ``e1_count.qd8`` (the table reads it), while the
    output projection reads the norm's own output through its static input, as in the graph. Yields the totals per
    (module, side): values seen (``n``), values outside the side's range (``clipped``), and the squared error and
    the squared values (``sse``, ``ssv``) of what is handed on."""
    from chat_vpa.e1_count import qd8

    totals: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"n": 0.0, "clipped": 0.0, "sse": 0.0,
                                                                            "ssv": 0.0})
    pending: dict[str, Tensor] = {}
    handles = []

    def through(key: tuple[str, str], value: Tensor, side: dict[str, Any]) -> Tensor:
        held = fake_quantise(value, side["scale"], side["zero_point"])
        raw = value.detach().float()
        low, high = representable(side["scale"], side["zero_point"])
        t = totals[key]
        t["n"] += float(raw.numel())
        t["clipped"] += float(((raw < low) | (raw > high)).sum())
        t["sse"] += float((held.float() - raw).pow(2).sum())
        t["ssv"] += float(raw.pow(2).sum())
        return held

    table = modules.get("lm_head") or {}
    dynamic_table = bool((table.get("input") or {}).get("dynamic"))
    if _static(table.get("output")):
        raise ValueError("the token table's output is static in this file: the count cannot simulate it")
    if dynamic_table:
        def norm_hook(_m: Any, _args: Any, output: Tensor) -> Tensor:
            pending["norm"] = output
            return qd8(output)

        handles.append(drafter.model.norm.register_forward_hook(norm_hook))
    try:
        for name, sides in modules.items():
            if name == "lm_head":
                continue
            module = drafter.get_submodule(name)                 # an unknown name raises here, before any count
            source = sides.get("input")
            if _static(source):
                def pre(_m: Any, args: tuple[Any, ...], name: str = name, side: dict[str, Any] = source) -> Any:
                    value = args[0]
                    if name == "post_projection" and "norm" in pending:
                        value = pending.pop("norm")               # the norm's own output, not the table's copy
                    return (through((name, "input"), value, side), *args[1:])

                handles.append(module.register_forward_pre_hook(pre))
            target = sides.get("output")
            if _static(target):
                def post(_m: Any, _args: Any, output: Tensor, name: str = name,
                         side: dict[str, Any] = target) -> Tensor:
                    return through((name, "output"), output, side)

                handles.append(module.register_forward_hook(post))
        yield totals
    finally:
        for handle in handles:
            handle.remove()


@contextlib.contextmanager
def observe(drafter: Any, modules: dict[str, Any]) -> Iterator[dict[tuple[str, str], dict[str, float]]]:
    """Inside the context every static side of a named module is recorded as the drafter computes it in float:
    the smallest and largest value (``min``, ``max``), the values seen (``n``) and how many lie outside the
    module's range in ``modules`` (``outside``). The output projection's input is the final norm's output."""
    seen: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"n": 0.0, "outside": 0.0,
                                                                          "min": math.inf, "max": -math.inf})
    handles = []

    def record(key: tuple[str, str], value: Tensor, side: dict[str, Any]) -> None:
        raw = value.detach().float()
        low, high = representable(side["scale"], side["zero_point"])
        s = seen[key]
        s["n"] += float(raw.numel())
        s["outside"] += float(((raw < low) | (raw > high)).sum())
        s["min"] = min(s["min"], float(raw.min()))
        s["max"] = max(s["max"], float(raw.max()))

    try:
        for name, sides in modules.items():
            if name == "lm_head":
                continue
            module = drafter.get_submodule(name)
            if _static(sides.get("input")):
                handles.append(module.register_forward_pre_hook(
                    lambda _m, args, name=name, side=sides["input"]: record((name, "input"), args[0], side)))
            if _static(sides.get("output")):
                handles.append(module.register_forward_hook(
                    lambda _m, _args, output, name=name, side=sides["output"]: record((name, "output"), output,
                                                                                     side)))
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def own_ranges(file_modules: dict[str, Any], seen: dict[tuple[str, str], dict[str, float]]) -> dict[str, Any]:
    """A drafter's own ranges: every static side of the file's modules over the drafter's observed [min, max]
    (``calibrated``); the graph's input (the input projection's) over the union with the file's range, since its
    target half is the LiteRT target's. Dynamic and float sides are the file's."""
    out: dict[str, Any] = {}
    for name, sides in file_modules.items():
        entry: dict[str, Any] = {}
        for side, have in sides.items():
            if not _static(have):
                entry[side] = have
                continue
            s = seen.get((name, side))
            if s is None or not s["n"]:
                raise ValueError(f"{name} {side}: no value was observed")
            low, high = s["min"], s["max"]
            if name == "pre_projection" and side == "input":
                low, high = min(low, have["low"]), max(high, have["high"])
            scale, zero = calibrated(low, high)
            new_low, new_high = representable(scale, zero)
            entry[side] = {"scale": scale, "zero_point": zero, "low": new_low, "high": new_high}
        out[name] = entry
    return out


def calibrate(target: Any, drafter: Any, file_modules: dict[str, Any], examples: Sequence[dict[str, Any]],
              depths: int, pad_id: int, device: torch.device, vocab_chunk: int = 1_024) -> dict[str, Any]:
    """One drafter over the examples (``e1_train.prepare``'s output) with ``observe``: ``choice_hits`` along each
    rollout, one at a time, unrolled over ``depths``; its own ranges (``own_ranges``) and what the file's ranges do
    to its values."""
    from chat_vpa.e1_train import choice_hits, cluster_map

    with torch.no_grad(), observe(drafter, file_modules) as seen:
        choice_hits(target, drafter, None, depths, examples, 1, pad_id, device, vocab_chunk, cluster_map(drafter))
    modules = own_ranges(file_modules, seen)
    sides = []
    for (name, side), s in sorted(seen.items()):
        have = file_modules[name][side]
        sides.append({"module": name, "side": side, "group": group_of(name), "values": int(s["n"]),
                      "min": s["min"], "max": s["max"], "file": [have["low"], have["high"]],
                      "own": [modules[name][side]["low"], modules[name][side]["high"]],
                      "outside_the_files_range": s["outside"] / s["n"],
                      "extent_over_the_files": max(abs(s["min"]), abs(s["max"]))
                      / max(abs(have["low"]), abs(have["high"]), 1e-30)})
    return {"modules": modules, "sides": sides, "examples": len(examples), "depths": depths}


def _calibration_text(label: str, result: dict[str, Any]) -> list[str]:
    lines = [f"## {label}", "",
             f"{result['examples']} training rollouts, {result['depths']} depths, every drafted position; observed in "
             "float (*measured*).", "",
             "| module | side | observed [min, max] | the file's range | values outside it | extent over the file's | "
             "own range |", "|---|---|---|---|---|---|---|"]
    for s in result["sides"]:
        lines.append(f"| {s['module']} | {s['side']} | [{s['min']:.4g}, {s['max']:.4g}] | [{s['file'][0]:.4g}, "
                     f"{s['file'][1]:.4g}] | {100 * s['outside_the_files_range']:.2f}% | "
                     f"{s['extent_over_the_files']:.2f} | [{s['own'][0]:.4g}, {s['own'][1]:.4g}] |")
    return [*lines, ""]


# ---------------------------------------------------------------------------------------------
# Rules V1 and V2 (Section 11.17)
# ---------------------------------------------------------------------------------------------

def _kept_reading(kept: dict[str, float] | None, high: str, low: str, between: str) -> str:
    if kept is None:
        return "not counted"
    if kept["low"] >= KEPT_HIGH:
        return high
    if kept["high"] <= KEPT_LOW:
        return low
    return between


def read(count: dict[str, Any], g: int = 4, drafters: Sequence[str] = ("a1-held", "a2-held")) -> dict[str, Any]:
    """V1 and V2 over a count's whole-vocabulary comparisons at ``g`` (each a share of accepted drafts per cycle
    kept, with its paired interval):

    - the control: ``litert+file`` keeps of ``litert`` an interval at or above 0.5 (Google's drafter works in the
      engine with the file's ranges); without it V1 and V2 are not read;
    - V1: ``D+file`` of ``D``: at or below 0.1, the file's ranges erase the drafter; at or above 0.5, they do not;
      otherwise they cost part;
    - V2: ``D+own`` of ``D``: at or above 0.5, the drafter's own ranges keep it; at or below 0.1, they do not;
      otherwise part.

    The calibrated copies are written (``make_copies``) if the control holds and, for the first drafter, V1's
    interval lies below 0.5 and V2's at or above it."""
    rows = {(x["later"], x["earlier"], int(x["g"])): x for x in count.get("comparisons_whole_vocabulary", [])}

    def kept(later: str, earlier: str) -> dict[str, float] | None:
        x = rows.get((later, earlier, g))
        return None if x is None else x.get("kept")

    control = kept("litert+file", "litert")
    out: dict[str, Any] = {"g": g, "control": control,
                           "control_reading": _kept_reading(control, "holds", "does NOT hold", "does NOT hold"),
                           "drafters": {}}
    holds = out["control_reading"] == "holds"
    for d in drafters:
        file_, own = kept(f"{d}+file", d), kept(f"{d}+own", d)
        out["drafters"][d] = {
            "v1": file_, "v2": own,
            "v1_reading": (_kept_reading(file_, "the file's ranges do not erase it", "the file's ranges erase it",
                                         "the file's ranges cost part of it") if holds else "not read"),
            "v2_reading": (_kept_reading(own, "its own ranges keep it", "its own ranges do not keep it",
                                         "its own ranges keep part of it") if holds else "not read")}
    first = out["drafters"].get(drafters[0], {})
    out["make_copies"] = bool(holds and first.get("v1") and first["v1"]["high"] < KEPT_HIGH and first.get("v2")
                              and first["v2"]["low"] >= KEPT_HIGH)
    beside = kept("litert-sym+file", "litert")
    out["beside"] = {"litert-sym+file of litert": beside, "litert+file of litert": control}
    return out


def render_read(r: dict[str, Any]) -> str:
    def cell(k: dict[str, float] | None) -> str:
        return "--" if k is None else f"{k['point']:.3f} [{k['low']:.3f}, {k['high']:.3f}]"

    lines = ["# Rules V1 and V2 (docs/e1.md, Section 11.17)", "",
             f"Shares of accepted drafts per cycle kept at G = {r['g']}, whole-vocabulary choice, counted on the float "
             "target in PyTorch (a simulation of the LiteRT graph's 8-bit activations, never LiteRT-LM's result).", "",
             f"- The control, `litert+file` of `litert`: {cell(r['control'])}: {r['control_reading']}."]
    for d, x in r["drafters"].items():
        lines.append(f"- V1, `{d}+file` of `{d}`: {cell(x['v1'])}: {x['v1_reading']}.")
        lines.append(f"- V2, `{d}+own` of `{d}`: {cell(x['v2'])}: {x['v2_reading']}.")
    lines.append(f"- Beside them (described): `litert-sym+file` of `litert`: {cell(r['beside']['litert-sym+file of litert'])}"
                 " (Google's drafter as the copy `sym` holds it; in the engine `sym` kept 0.89 of Google's accepted "
                 "drafts per round, Section 11.16).")
    lines.append("- The calibrated copies: " + ("to be written (the control holds, the file's ranges cost the first "
                                                 "drafter at least half, and its own ranges keep at least half)"
                                                 if r["make_copies"] else "not written") + ".")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------

def _labelled(items: Sequence[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        label, _, path = item.partition("=")
        if not label or not path:
            raise SystemExit(f"--drafter takes LABEL=PATH, not {item!r}")
        out[label] = Path(path)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E1 Step 1: the drafter's 8-bit activations as the LiteRT graph holds "
                                            "them", epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--model", type=Path, required=True, help="the target (the instruction-tuned checkpoint)")
    c.add_argument("--ranges", type=Path, required=True, help="the file's ranges (e1_p3_route ranges)")
    c.add_argument("--rollouts", type=Path, required=True, help="training rollouts (e1_rollouts)")
    c.add_argument("--limit", type=int, default=200)
    c.add_argument("--depths", type=int, default=4)
    c.add_argument("--drafter", action="append", default=[], metavar="LABEL=PATH", help="repeatable")
    c.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    c.add_argument("--device", default="auto")
    c.add_argument("--out", type=Path, required=True, help="OUT/LABEL/ranges.json per drafter, OUT/calibration.md")
    r = sub.add_parser("read")
    r.add_argument("--count", type=Path, required=True, help="an e1_count directory with the --static drafters")
    r.add_argument("--g", type=int, default=4)
    r.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.command == "read":
        result = read(json.loads((args.count / "count.json").read_text(encoding="utf-8")), args.g)
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "decision.json", result)
        text = render_read(result)
        (args.out / "static-read.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import load_target, torch_dtype
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e1_train import prepare

    drafters = _labelled(args.drafter)
    if not drafters:
        raise SystemExit("calibrate needs at least one --drafter")
    file_ranges = read_ranges(args.ranges)
    device = resolve_device(args.device)
    target, tokenizer = load_target(args.model, args.dtype, device)
    examples, _ = prepare(read_rollouts(args.rollouts, args.limit))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Calibration of the drafters' own activation ranges (docs/e1.md, Section 11.17)", "",
            f"The file's ranges: `{args.ranges}`. Rollouts: `{args.rollouts}`, the first {len(examples)}.", ""]
    summary: dict[str, Any] = {"what": "the drafters' own activation ranges (docs/e1.md, Section 11.17)",
                               "ranges": str(args.ranges), "rollouts": str(args.rollouts), "drafters": {}}
    for label, path in drafters.items():
        drafter = Gemma4AssistantForCausalLM.from_pretrained(str(path), dtype=torch_dtype(args.dtype)).to(device).eval()
        result = calibrate(target, drafter, file_ranges["modules"], examples, args.depths, pad, device)
        write_json(args.out / label / "ranges.json",
                   {"version": 1, "what": f"{label}'s own activation ranges (TFLite's min/max rule; Section 11.17)",
                    "drafter": str(path), "calibrated_on": str(args.rollouts), "examples": len(examples),
                    "file_ranges": str(args.ranges), "modules": result["modules"]})
        summary["drafters"][label] = {"path": str(path), "sides": result["sides"]}
        text += _calibration_text(label, result)
        del drafter
        print(f"{label}: calibrated on {len(examples)} rollouts", file=sys.stderr, flush=True)
    write_json(args.out / "calibration.json", summary)
    (args.out / "calibration.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
