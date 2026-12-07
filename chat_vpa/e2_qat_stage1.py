# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_stage1.py -- E2 Track 2's Stage 1 (``docs/e2_qat.md``, Section 5): after the rollouts (``e2_qat_rollouts``)
and the two trained arms (``e2_qat_train``), each arm's export to llama.cpp's format, the cells, the counts on the
mirror and the readings U1 to U5. Nothing here trains; every rule is the registration's.

    python -m chat_vpa.e2_qat_stage1 data   --assets ASSETS --out RUN/data.json      # the mix's sources
    python -m chat_vpa.e2_qat_stage1 export --run RUN --llama LLAMA --arm seq
    python -m chat_vpa.e2_qat_stage1 cells  --run RUN --stage0 RUN0 --device gpu --backend LLAMA/backend.json
    python -m chat_vpa.e2_qat_stage1 count  --run RUN --stage0 RUN0
    python -m chat_vpa.e2_qat_stage1 read   --run RUN --stage0 RUN0      # RUN/stage1.json, RUN/stage1.md
    python -m chat_vpa.e2_qat_stage1 show   --run RUN
    python -m chat_vpa.e2_qat_stage1 tiny-sources --out DIR              # the dry run's five sources

**Export** (``export``): an arm's final directory converted as Stage 0 converted Google's assistants (the pinned
converter to F16, then ``llama-quantize --token-embedding-type q4_0 ... F16``: T5), and mirrored back
(``e2_qat_gguf.mirror_drafter``). Its check: the trained drafter's T5 forward pass (``e2_qat_train
.quantisation_aware``) against the mirror of its exported file, weight by weight; it must be exact, or the file is
not what was trained. The one-pass arm's slot vectors stay in its ``realiser.pt`` (llama.cpp has no one-pass driver
without the patch of T4; the counts read them from there).

**Cells** (``cells``; Section 5.4): on the L4, the plain run, Google's QAT assistant and its float assistant (the
post-training-quantised baseline), both at T5, and the sequential arm at T5, each at G = 1 .. 4, on Stage 0's 64
development prompts, then the plain run again in reverse order; on the CPU (4 threads), the plain run, Google's QAT
assistant and the sequential arm at G = 1 .. 4 on Stage 0's 16 CPU prompts. Every server is Stage 0's (one slot,
flash attention off, 512 new tokens).

**Counts** (``count``): Google's two assistants, the sequential arm and the one-pass arm, each at T5 on the mirror
(float32, the CPU backend's activation rules: Stage 0's K0-4 setting) along the L4's plain responses, and the
sequential arm also along its own G = 4 cell's responses, against the engine's counters (the export's parity).

**Readings** (``read``; Section 5.5): U1 to U5 and the verdict, every number labelled measured, counted or
predicted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chat_vpa.e2_qat_stage0 import (
    LENGTHS,
    Cell,
    _bootstrap,
    _f,
    _interval,
    _kappa,
    _paired,
    _ratio_of_rates,
    _records,
    _state,
    _write_json,
    cell_summary,
    exactness,
    read_prompt_file,
    speedup,
)

__all__ = ["ARMS", "CELLS", "DATA_REPOS", "U2_MATCH", "U4_MARGIN", "plan", "read_stage1", "recovery", "render",
           "tiny_sources"]

ARMS = ("seq", "onepass")
N_PREDICT = 512
GATE_G = 4                     # U1, U2 and U5 are read at G = 4 (Stage 0's Q3)
U2_MATCH = 0.95                # the sequential arm "matches" Google's QAT assistant at this ratio
U2_GO = 0.5                    # the recovery of Q3's gap that says go
U4_MARGIN = 1.05               # T4: the one-pass prediction over the sequential arm's best measured speed-up
DRAFTERS = ("qat", "float", "seq")


def plan(n_predict: int = N_PREDICT) -> list[Cell]:
    """Stage 1's cells in their order (module docstring)."""
    c: list[Cell] = [Cell("gpu/plain-1", "gpu", "qat", None, 0, None, "dev", n_predict, "plain")]
    for label, role in (("qat", "matched"), ("float", "float"), ("seq", "seq")):
        c += [Cell(f"gpu/{label}-t5-g{g}", "gpu", "qat", f"{label}-t5", g, None, "dev", n_predict, role)
              for g in LENGTHS]
    c += [Cell("gpu/plain-2", "gpu", "qat", None, 0, None, "dev", n_predict, "drift")]
    c += [Cell("cpu/plain-1", "cpu", "qat", None, 0, None, "cpu", n_predict, "plain")]
    for label, role in (("qat", "matched"), ("seq", "seq")):
        c += [Cell(f"cpu/{label}-t5-g{g}", "cpu", "qat", f"{label}-t5", g, None, "cpu", n_predict, role)
              for g in LENGTHS]
    return c


CELLS = plan()


# ---------------------------------------------------------------------------------------------
# data: the sources of the mix
# ---------------------------------------------------------------------------------------------

# name -> (the Hub's dataset, its directory under the assets, what is downloaded, the files the mix reads)
DATA_REPOS: dict[str, tuple[str, str, list[str], str]] = {
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "data/ultrachat_200k_train",
                  ["data/train_sft-*.parquet", "README.md"], "data/train_sft-*.parquet"),
    "dolly": ("databricks/databricks-dolly-15k", "e2/dolly", ["databricks-dolly-15k.jsonl"],
              "databricks-dolly-15k.jsonl"),
    "code_alpaca": ("sahil2801/CodeAlpaca-20k", "e2/code_alpaca", ["code_alpaca_20k.json"], "code_alpaca_20k.json"),
    "kocommercial": ("MarkrAI/KoCommercial-Dataset", "data/kocommercial", ["*.parquet", "README.md"], "**/*.parquet"),
    "kullm": ("nlpai-lab/kullm-v2", "data/kullm-v2", ["*.jsonl", "README.md"], "*.jsonl"),
}


def data(args: argparse.Namespace) -> dict[str, Any]:
    """The five sources (T6), each looked up on the Hub (its commit), downloaded at that commit unless a finished
    download is there (E1's UltraChat ``train_sft``, E2's Dolly and CodeAlpaca: their ``.complete`` marker), and
    its LFS files hashed against the Hub's: ``data.json``, with the files the mix reads. No sealed set is
    downloaded (E2's ``no_robots`` directory beside Dolly is not opened)."""
    from chat_vpa.e2_qat_stage0 import _download, _hub_info, _marker, _verify

    assets = Path(args.assets)
    out: dict[str, Any] = {"repos": {}, "files": {}}
    for name, (repo, sub, patterns, wanted) in DATA_REPOS.items():
        target = assets / sub
        hub = _hub_info(repo, "dataset")
        if (target / ".complete").exists():
            how = "present (" + (target / ".complete").read_text().strip() + ")"
        elif _marker(target, patterns).exists() or hub["found"]:
            how = _download(hub, target, allow_patterns=patterns, repo_type="dataset")
        else:
            raise SystemExit(f"{repo} is not found on the Hub and not under {target}: {hub.get('errors')}")
        files = sorted(target.glob(wanted))
        if not files:
            raise SystemExit(f"no {wanted} under {target}")
        out["repos"][name] = {"repo": hub.get("repo"), "found": hub["found"], "sha": hub.get("sha"), "how": how,
                              "dir": str(target), "verified": _verify(target, hub) if hub["found"] else None}
        out["files"][name] = [str(f) for f in files]
        differs = [n for n, v in (out["repos"][name]["verified"] or {}).items() if not v["same"]]
        print(f"  {name}: {repo}: {how}; {len(files)} file(s)"
              + (f"; DIFFERS from the Hub's current commit: {', '.join(differs)}" if differs else ""),
              file=sys.stderr, flush=True)
    _write_json(Path(args.out), out)
    return out


# ---------------------------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------------------------

def export(args: argparse.Namespace) -> dict[str, Any]:
    """An arm's final directory as llama.cpp's F16 and T5 files, their mirror and the export's check."""
    return export_arm(Path(args.run), args.arm, Path(args.llama))


def export_arm(run: Path, arm: str, llama: Path) -> dict[str, Any]:
    """``RUN/train/<arm>/final`` as ``RUN/export/<arm>/<arm>-F16.gguf`` and ``-T5.gguf``, mirrored back and checked
    (the module docstring's export; Stage 2's arm uses it too)."""
    import torch
    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.e1_common import file_sha256
    from chat_vpa.e2_qat_gguf import inventory, mirror_drafter
    from chat_vpa.e2_qat_stage0 import _convert, _quantize
    from chat_vpa.e2_qat_train import quantisation_aware, start_check

    final = run / "train" / arm / "final"
    if not (final / "training.json").exists():
        raise SystemExit(f"{final} is not a finished run's final directory")
    converter = llama / "src" / "convert_hf_to_gguf.py"
    quantize_dir = Path(json.loads((llama / "backend.json").read_text())["cpu"]["dir"])
    out = run / "export" / arm
    out.mkdir(parents=True, exist_ok=True)
    f16, t5 = out / f"{arm}-F16.gguf", out / f"{arm}-T5.gguf"
    log = out / "conversions.log"
    _convert(converter, final, "f16", f16, log)
    _quantize(quantize_dir, f16, t5, "F16", log, extra=["--token-embedding-type", "q4_0"])
    mirrored = out / "mirror"
    report = mirror_drafter(final, t5, mirrored)
    types = json.loads((final / "training.json").read_text()).get("t5_types") or report["engine_types"]
    trained = Gemma4AssistantForCausalLM.from_pretrained(str(final), dtype=torch.float32).eval()
    quantisation_aware(trained, types)
    reference = Gemma4AssistantForCausalLM.from_pretrained(str(mirrored), dtype=torch.float32).eval()
    check = start_check(trained, reference)
    result = {"arm": arm, "final": str(final), "f16": str(f16), "t5": str(t5), "mirror": str(mirrored),
              "check": check, "types_match": types == report["engine_types"],
              "t5_inventory": {k: v for k, v in inventory(t5).items() if k != "tensors"},
              "sha256": {f16.name: file_sha256(f16), t5.name: file_sha256(t5)},
              "realiser": str(final / "realiser.pt") if (final / "realiser.pt").exists() else None}
    _write_json(out / "export.json", result)
    print(f"{arm}: {t5.name} ({t5.stat().st_size / 2**20:.0f} MiB); the trained T5 forward pass is "
          f"{'exactly' if check['exact'] else 'NOT'} the exported file ({check['compared']} weights)", flush=True)
    if not check["exact"] or not result["types_match"]:
        raise SystemExit(f"the export of {arm} is not what was trained: {check['differ'][:5]}")
    return result


# ---------------------------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------------------------

def _drafter_files(run: Path, stage0: Path) -> dict[str, str]:
    models = json.loads((stage0 / "models.json").read_text())
    files = {"qat-t5": models["drafters"]["qat-t5"]["gguf"], "float-t5": models["drafters"]["float-t5"]["gguf"]}
    seq = run / "export" / "seq" / "seq-T5.gguf"
    if seq.exists():
        files["seq-t5"] = str(seq)
    return files


def cells(args: argparse.Namespace) -> None:
    from chat_vpa.e2_qat_engine import ServerConfig, run_cell

    run, stage0 = Path(args.run), Path(args.stage0)
    models = json.loads((stage0 / "models.json").read_text())
    backend = json.loads(Path(args.backend).read_text())
    side = backend.get(args.device)
    if not side:
        raise SystemExit(f"{args.backend} names no {args.device} build")
    rows = read_prompt_file(stage0 / "prompts.jsonl")
    files = _drafter_files(run, stage0)
    env = tuple(sorted((side.get("env") or {}).items()))
    for cell in plan(args.n_predict):
        if cell.device != args.device:
            continue
        out = run / "cells" / cell.name
        if (out / ".done").exists():
            print(f"  {cell.name}: done", file=sys.stderr)
            continue
        if cell.drafter and cell.drafter not in files:
            print(f"  {cell.name}: no file for {cell.drafter} (export the arm first)", file=sys.stderr)
            continue
        config = ServerConfig(binary_dir=side["dir"], target=models["targets"][cell.target],
                              drafter=files[cell.drafter] if cell.drafter else None, g=cell.g,
                              gpu=bool(side.get("gpu")), threads=args.threads if args.device == "cpu" else None,
                              context=args.context, env=env)
        subset = [p for p in rows if cell.prompts in p["sets"]]
        if cell.role == "drift":
            subset = subset[::-1]
        print(f"  {cell.name}: {len(subset)} prompts x {cell.n_predict} tokens", file=sys.stderr, flush=True)
        if (out / "failed.json").exists():
            (out / "failed.json").unlink()
        started = time.time()
        try:
            run_cell(cell.name, config, subset, cell.n_predict, out)
        except Exception as error:                               # noqa: BLE001 - a failed cell is recorded, not fatal
            out.mkdir(parents=True, exist_ok=True)
            _write_json(out / "failed.json", {"cell": cell.name, "error": f"{type(error).__name__}: {error}"[-4000:],
                                              "time": time.strftime("%F %T")})
            print(f"  {cell.name}: FAILED ({type(error).__name__}); see {out / 'failed.json'}", file=sys.stderr)
            continue
        print(f"  {cell.name}: done in {time.time() - started:.0f} s", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# count
# ---------------------------------------------------------------------------------------------

def _mirror_of(label: str, run: Path, stage0: Path) -> tuple[Path, Path | None]:
    """The T5 mirror of a drafter (and the one-pass arm's realiser directory)."""
    from chat_vpa.e2_qat_gguf import mirror_drafter

    if label in ("qat-t5", "float-t5"):
        done = stage0 / "mirror" / "drafters" / label
        if (done / "mirror.json").exists():
            return done, None
        models = json.loads((stage0 / "models.json").read_text())
        mine = run / "count" / "drafters" / label
        if not (mine / "mirror.json").exists():
            mirror_drafter(models["drafters"][label]["hf"], models["drafters"][label]["gguf"], mine)
        return mine, None
    arm = label.split("-")[0]
    mirrored = run / "export" / arm / "mirror"
    if not (mirrored / "mirror.json").exists():
        raise FileNotFoundError(f"{mirrored} is missing: export the {arm} arm first")
    return mirrored, (run / "train" / arm / "final") if arm == "onepass" else None


def count(args: argparse.Namespace) -> dict[str, Any]:
    """The counts of the module docstring: ``count.json``."""
    import torch

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target
    from chat_vpa.e1_train import prepare
    from chat_vpa.e2_qat_engine import read_records
    from chat_vpa.e2_qat_gguf import engine_types, mirror_weights
    from chat_vpa.e2_qat_stage0 import count_mirror

    run, stage0 = Path(args.run), Path(args.stage0)
    models = json.loads((stage0 / "models.json").read_text())
    rows = {p["id"]: p for p in read_prompt_file(stage0 / "prompts.jsonl")}
    device = resolve_device(args.device)
    target, tokenizer = load_target(models["hf_target"], "fp32", torch.device("cpu"))
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    report = mirror_weights(target, models["targets"]["qat"])
    target = target.to(device)
    target_types = engine_types(target, report)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out: dict[str, Any] = {"environment": environment(device, "fp32 mirror, the CPU backend's activation rules"),
                           "counts": {}}

    def along(cell_name: str) -> tuple[list[dict[str, Any]], list[bool], int] | None:
        cell = run / "cells" / cell_name
        if not (cell / ".done").exists():
            return None
        records = list(read_records(cell))
        examples, _ = prepare([{"id": r["id"], "prompt_ids": rows[r["id"]]["ids"], "response_ids": r["tokens"],
                                "stop_id": None} for r in records])
        kept = {e["id"] for e in examples}
        stopped = [r.get("stop_type") == "eos" for r in records if r["id"] in kept]
        return examples, stopped, json.loads((cell / "cell.json").read_text())["n_predict"]

    plain = along("gpu/plain-1")
    jobs = [("plain", label, plain) for label in ("qat-t5", "float-t5", "seq-t5", "onepass-t5")]
    jobs.append(("own", "seq-t5", along(f"gpu/seq-t5-g{GATE_G}")))
    for kind, label, data in jobs:
        key = f"{kind}/{label}"
        if data is None:
            out["counts"][key] = {"not_run": "the cell it is counted along is not done"}
            continue
        try:
            drafter_dir, realiser = _mirror_of(label, run, stage0)
        except FileNotFoundError as error:
            out["counts"][key] = {"not_run": str(error)}
            continue
        drafter_types = json.loads((drafter_dir / "mirror.json").read_text())["engine_types"]
        examples, stopped, budget = data
        entry = count_mirror(target, drafter_dir, examples, budget, stopped, device, args.batch_size, pad_id,
                             target_types, drafter_types, realiser)
        out["counts"][key] = {"drafter": str(drafter_dir), "realiser": str(realiser) if realiser else None,
                              "budget": budget, "prompts": len(examples), **entry}
        walks = entry["per_prompt"]
        print(f"  {key}: accepted drafts per step " + ", ".join(
            f"G={g} {sum(w['walk'][str(g)][1] for w in walks) / max(1, sum(w['walk'][str(g)][0] for w in walks)):.3f}"
            for g in LENGTHS), file=sys.stderr, flush=True)
    _write_json(run / "count.json", out)
    return out


# ---------------------------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------------------------

def _accepted(records: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
    return [float(r["draft_accepted"]) for r in records], [float(r["verify_steps"]) for r in records]


def recovery(as_: float, ss: float, af: float, sf: float, aq: float, sq: float) -> float:
    """The share of the gap between the float assistant and Google's QAT assistant (accepted drafts per step) that
    the sequential arm closes: 0 at the float assistant, 1 at Google's."""
    return (as_ / ss - af / sf) / (aq / sq - af / sf)


def _aligned(run: Path, names: Sequence[str]) -> list[list[Mapping[str, Any]]] | None:
    """The records of several cells on their common prompts, in one order."""
    tables = [_records(run, n) for n in names]
    if any(t is None for t in tables):
        return None
    common = set.intersection(*({r["id"] for r in t} for t in tables))
    order = [r["id"] for r in tables[0] if r["id"] in common]
    return [[{r["id"]: r for r in t}[i] for i in order] for t in tables]


def _u2(run: Path) -> dict[str, Any]:
    names = [f"gpu/{label}-t5-g{GATE_G}" for label in ("seq", "float", "qat")]
    tables = _aligned(run, names)
    if not tables or not tables[0]:
        return {"reading": "not read: a cell is missing"}
    vectors: list[list[float]] = []
    for records in tables:
        acc, steps = _accepted(records)
        vectors += [acc, steps]
    if sum(vectors[5]) == 0 or sum(vectors[3]) == 0:
        return {"reading": "not read: a drafter made no verification step"}
    gap = sum(vectors[4]) / sum(vectors[5]) - sum(vectors[2]) / sum(vectors[3])
    out: dict[str, Any] = {"prompts": len(tables[0]),
                           "per_step": {label: sum(vectors[2 * i]) / sum(vectors[2 * i + 1])
                                        for i, label in enumerate(("seq", "float", "qat"))},
                           "gap": gap}
    if gap <= 0:
        out["reading"] = "not read: Google's QAT assistant accepts no more than the float one here (no gap)"
        return out
    out["recovery"] = _bootstrap(vectors, recovery)
    out["seq_over_qat"] = _kappa(run, names[0], names[2])
    point = out["seq_over_qat"]["point"] if out["seq_over_qat"] else None
    out["matches"] = point is not None and point >= U2_MATCH
    out["beats"] = bool(out["seq_over_qat"] and out["seq_over_qat"].get("low", 0) > 1.0)
    by_language = {}
    for lang in sorted({str(r.get("lang")) for r in tables[0]}):
        idx = [i for i, r in enumerate(tables[0]) if r.get("lang") == lang]
        s = [sum(vectors[k][i] for i in idx) for k in range(6)]
        try:
            by_language[lang] = {"recovery": recovery(*s), "per_step": {
                label: s[2 * i] / s[2 * i + 1] for i, label in enumerate(("seq", "float", "qat"))}}
        except ZeroDivisionError:
            by_language[lang] = None
    out["by_language"] = by_language
    return out


def _device(run: Path, stage0: Path, device: str) -> dict[str, Any]:
    plain = _records(run, f"{device}/plain-1")
    d: dict[str, Any] = {"plain": None, "drafters": {}}
    if plain is None:
        return d
    s = cell_summary(plain)
    d["plain"] = {"rate": s["rate"], "ms_per_token": s["ms"] / s["tokens"] if s["tokens"] else None,
                  "prompts": s["prompts"], "mean_length": s["mean_length"]}
    for label in DRAFTERS:
        rows: dict[str, Any] = {}
        for g in LENGTHS:
            records = _records(run, f"{device}/{label}-t5-g{g}")
            if records is None:
                continue
            c = cell_summary(records)
            speed = speedup(records, plain)
            row: dict[str, Any] = {"tokens_per_cycle": c["tokens_per_cycle"], "speedup": speed,
                                   "accepted_per_step": c["accepted"] / c["steps"] if c["steps"] else None,
                                   "drafter_share": c["drafter_share"], "exact": exactness(records, plain)}
            if speed and speed["point"] and c["tokens_per_cycle"]:
                row["cycle_cost"] = c["tokens_per_cycle"] / speed["point"]
                ms = d["plain"]["ms_per_token"]
                row["call_cost"] = c["drafter_ms_per_call"] / ms if c["drafter_ms_per_call"] and ms else None
            rows[str(g)] = row
        if rows:
            best = max(rows, key=lambda g: (rows[g]["speedup"] or {}).get("point") or 0.0)
            d["drafters"][label] = {"by_g": rows, "best_g": int(best), "best": rows[best]["speedup"]}
    for label in ("seq",):
        mine, theirs = d["drafters"].get(label), d["drafters"].get("qat")
        if mine and theirs:
            a = _records(run, f"{device}/{label}-t5-g{mine['best_g']}")
            b = _records(run, f"{device}/qat-t5-g{theirs['best_g']}")
            x, y = _paired(a or [], b or [])
            if x:
                d["u3"] = {"seq_g": mine["best_g"], "qat_g": theirs["best_g"],
                           "rate_ratio": _bootstrap([[max(int(r["predicted_n"]) - 1, 0) for r in x],
                                                     [float(r["predicted_ms"]) for r in x],
                                                     [max(int(r["predicted_n"]) - 1, 0) for r in y],
                                                     [float(r["predicted_ms"]) for r in y]], _ratio_of_rates)}
    if device == "gpu":
        second = _records(run, "gpu/plain-2")
        if second is not None:
            d["drift"] = speedup(second, plain)
            d["plain_repeat_exact"] = exactness(second, plain)
        earlier = _records(stage0, "gpu/plain-1")
        if earlier is not None:
            d["stage0_reference"] = exactness(plain, earlier)
    return d


def _walk_rate(walks: Sequence[Mapping[str, Any]], g: int) -> tuple[float, float]:
    steps = sum(w["walk"][str(g)][0] for w in walks)
    accepted = sum(w["walk"][str(g)][1] for w in walks)
    return steps, accepted


def _u4(counts: Mapping[str, Any], devices: Mapping[str, Any]) -> dict[str, Any]:
    """T4's one-pass gate (Section 5.5): per device, the one-pass arm's predicted speed-up at each G (its tokens
    per cycle counted on the mirror over the one-pass cycle cost c(G) - (G - 1) x call, both from the sequential
    arm's cells on that device) against the sequential arm's best measured speed-up there. The same model applied
    to the sequential arm's own count is shown beside it (how well the model reproduces a measurement)."""
    one = counts.get("plain/onepass-t5", {})
    seq = counts.get("plain/seq-t5", {})
    out: dict[str, Any] = {"by_device": {}}
    if "per_prompt" not in one:
        out["holds"] = None
        out["reading"] = "not read: the one-pass arm was not counted"
        return out
    verdicts = []
    for device, d in devices.items():
        cells_of = d.get("drafters", {}).get("seq")
        if not cells_of or not cells_of.get("best"):
            continue
        rows = {}
        for g in LENGTHS:
            r = cells_of["by_g"].get(str(g))
            if not r or r.get("cycle_cost") is None or r.get("call_cost") is None:
                continue
            steps, accepted = _walk_rate(one["per_prompt"], g)
            tau = 1.0 + accepted / steps if steps else None
            cost = r["cycle_cost"] - (g - 1) * r["call_cost"]
            row = {"tokens_per_cycle": tau, "one_pass_cost": cost,
                   "predicted": tau / cost if tau and cost > 0 else None}
            if "per_prompt" in seq:
                s_steps, s_acc = _walk_rate(seq["per_prompt"], g)
                s_tau = 1.0 + s_acc / s_steps if s_steps else None
                row["seq_counted_tokens_per_cycle"] = s_tau
                row["seq_predicted"] = s_tau / r["cycle_cost"] if s_tau else None
                row["seq_measured"] = r["speedup"]["point"] if r.get("speedup") else None
            rows[str(g)] = row
        predictions = {g: r["predicted"] for g, r in rows.items() if r["predicted"]}
        if not predictions:
            continue
        best_g = max(predictions, key=lambda g: predictions[g])
        measured = cells_of["best"]["point"]
        ratio = predictions[best_g] / measured
        holds = ratio >= U4_MARGIN
        verdicts.append(holds)
        out["by_device"][device] = {"by_g": rows, "best_g": int(best_g), "predicted": predictions[best_g],
                                    "seq_best_g": cells_of["best_g"], "seq_measured": measured, "ratio": ratio,
                                    "holds": holds}
    out["holds"] = any(verdicts) if verdicts else None
    if out["holds"] is None:
        out["reading"] = "not read: no device has the sequential arm's cells"
    return out


def _parity(run: Path, counts: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sequential arm's mirror count along its own G = 4 cell against the engine's counters (Stage 0's K0-4
    measure, here for the exported file; described)."""
    entry = counts.get("own/seq-t5", {})
    records = _records(run, f"gpu/seq-t5-g{GATE_G}")
    if "per_prompt" not in entry or records is None:
        return None
    by_id = {r["id"]: r for r in records}
    walks = [w for w in entry["per_prompt"] if w["id"] in by_id]
    acc_m = [float(w["walk"][str(GATE_G)][1]) for w in walks]
    steps_m = [float(w["walk"][str(GATE_G)][0]) for w in walks]
    acc_e = [float(by_id[w["id"]]["draft_accepted"]) for w in walks]
    steps_e = [float(by_id[w["id"]]["verify_steps"]) for w in walks]
    if not walks or sum(acc_e) == 0 or sum(steps_m) == 0:
        return {"reading": "not read: nothing accepted"}
    return {"prompts": len(walks), "engine": sum(acc_e) / sum(steps_e), "mirror": sum(acc_m) / sum(steps_m),
            "parity": _bootstrap([acc_m, steps_m, acc_e, steps_e], lambda a, b, c, d: (a / b) / (c / d))}


def _training(run: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ARMS:
        base = run / "train" / arm
        entry: dict[str, Any] = {}
        if (base / "final" / "training.json").exists():
            note = json.loads((base / "final" / "training.json").read_text())
            entry.update({k: note.get(k) for k in ("step", "guarded", "hours", "horizon")})
        if (base / "config.json").exists():
            config = json.loads((base / "config.json").read_text())
            entry["start_exact"] = config.get("start_check", {}).get("exact")
            entry["rollouts_used"] = config.get("rollouts_used")
        evals = []
        if (base / "metrics.jsonl").exists():
            for line in (base / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                if any(k.startswith("eval/") for k in row):
                    evals.append(row)
        if evals:
            first, last = evals[0], evals[-1]
            entry["curves"] = {key.split("/", 1)[1]: [first.get(key), last.get(key)] for key in sorted(last)
                               if key.startswith("eval/overall_tokens_per_cycle") or key.startswith("eval/hit_overall")}
            entry["evaluations"] = len(evals)
        if (base.parent.parent / "export" / arm / "export.json").exists():
            entry["export_exact"] = json.loads((base.parent.parent / "export" / arm / "export.json").read_text())[
                "check"]["exact"]
        out[arm] = entry
    rollouts = run / "rollouts" / "summary.json"
    if rollouts.exists():
        out["rollouts"] = json.loads(rollouts.read_text())
    return out


def read_stage1(run_dir: Path, stage0_dir: Path) -> dict[str, Any]:
    """Stage 1 read by its rules (``docs/e2_qat.md``, Section 5.5)."""
    run, stage0 = Path(run_dir), Path(stage0_dir)
    result: dict[str, Any] = {"cells": {}, "devices": {}}
    for cell in CELLS:
        entry: dict[str, Any] = {**asdict(cell), "state": _state(run, cell.name)}
        records = _records(run, cell.name)
        if records is not None:
            entry["summary"] = cell_summary(records)
        result["cells"][cell.name] = entry
    for device in ("gpu", "cpu"):
        result["devices"][device] = _device(run, stage0, device)
    counts = json.loads((run / "count.json").read_text())["counts"] if (run / "count.json").exists() else {}
    result["counts"] = {key: {"per_step": {str(g): (lambda s, a: a / s if s else None)(*_walk_rate(e["per_prompt"], g))
                                           for g in LENGTHS},
                              "prompts": e.get("prompts")} if "per_prompt" in e else e for key, e in counts.items()}
    u1 = _kappa(run, f"gpu/seq-t5-g{GATE_G}", f"gpu/float-t5-g{GATE_G}")
    result["u1"] = {"seq_over_float": u1, "holds": None if not u1 or u1.get("point") is None else u1["low"] > 1.0}
    result["u2"] = _u2(run)
    result["u4"] = _u4(counts, result["devices"])
    result["parity"] = _parity(run, counts)
    result["training"] = _training(run)
    stage0_read = stage0 / "stage0.json"
    result["stage0"] = (json.loads(stage0_read.read_text())["gates"] if stage0_read.exists() else None)
    result["verdict"] = _verdict(result)
    return result


def _verdict(result: Mapping[str, Any]) -> dict[str, Any]:
    u1 = result["u1"]["holds"]
    r = (result["u2"].get("recovery") or {}).get("point")
    if u1 is None:
        stage2 = "incomplete: U1 could not be read"
    elif not u1:
        stage2 = ("stop: QAT on the rollouts does not raise the float assistant's accepted drafts per step on the "
                  "deployed file (U1)")
    elif r is not None and r >= U2_GO:
        stage2 = "go: Stage 2's registration may be drafted (U1 holds, and the arm recovers at least half of Q3's gap)"
    else:
        stage2 = "partial: U1 holds but the arm recovers less than half of Q3's gap (U2); the author decides"
    u4 = result["u4"].get("holds")
    patch = ("the one-pass patch is built (T4: its prediction beats the sequential arm by 5% on "
             + ", ".join(dev for dev, x in result["u4"]["by_device"].items() if x["holds"]) + ")") if u4 else (
        "the one-pass arm is reported by its count and its prediction (T4 not met)" if u4 is False else
        "T4 not read")
    k03 = (result.get("stage0") or {}).get("K0-3")
    label = "token-identical" if k03 else "not lossless (Stage 0's K0-3: no device configuration is token-identical)"
    return {"stage2": stage2, "patch": patch, "speed_label": label}


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------

def render(result: Mapping[str, Any], run_dir: Path) -> str:
    """Stage 1 as markdown: what the author pastes back."""
    v = result["verdict"]
    dry = " (DRY RUN on tiny stand-ins: no number here is about Gemma 4)" if result.get("dry_run") else ""
    lines = [f"# E2 Track 2, Stage 1 (docs/e2_qat.md, Section 5){dry}", "", f"Run: `{run_dir}`.", "",
             f"**Stage 2:** {v['stage2']}", "", f"**The one-pass patch (T4):** {v['patch']}", "",
             f"Every speed-up below is {v['speed_label']}.", "", "## Readings", ""]
    u1 = result["u1"]
    lines.append(f"- U1 (the arm beats its start): seq / float accepted drafts per step at G = {GATE_G} on the L4: "
                 f"{_interval(u1['seq_over_float'])} (*measured*); "
                 + {True: "holds", False: "**does not hold**", None: "not read"}[u1["holds"]] + ".")
    u2 = result["u2"]
    if "recovery" in u2:
        lines.append(f"- U2 (Q3's gap recovered): {_interval(u2['recovery'])} of the gap between the float assistant "
                     f"and Google's QAT assistant (accepted drafts per step {_f(u2['per_step']['float'])} -> "
                     f"{_f(u2['per_step']['seq'])}, Google's {_f(u2['per_step']['qat'])}); seq / Google's QAT "
                     f"{_interval(u2['seq_over_qat'])}: "
                     + ("beats it" if u2["beats"] else "matches it" if u2["matches"] else "does not match it")
                     + f" (matching is >= {U2_MATCH}).")
    else:
        lines.append(f"- U2: {u2.get('reading')}")
    for device, d in result["devices"].items():
        if d.get("u3"):
            x = d["u3"]
            lines.append(f"- U3 ({'L4' if device == 'gpu' else 'CPU'}): the arm at G = {x['seq_g']} over Google's QAT "
                         f"assistant at G = {x['qat_g']}, rate {_interval(x['rate_ratio'])} (*measured*).")
    u4 = result["u4"]
    for device, x in u4.get("by_device", {}).items():
        lines.append(f"- U4 ({'L4' if device == 'gpu' else 'CPU'}): one-pass at G = {x['best_g']} *predicted* "
                     f"{_f(x['predicted'])} against the sequential arm's best *measured* {_f(x['seq_measured'])} "
                     f"(G = {x['seq_best_g']}): ratio {_f(x['ratio'])}, "
                     + ("holds" if x["holds"] else "does not hold") + f" (>= {U4_MARGIN}).")
    if u4.get("reading"):
        lines.append(f"- U4: {u4['reading']}")
    if "by_language" in u2:
        lines.append("- U5 (described): " + "; ".join(
            f"{lang}: recovery {_f(x['recovery'])}, per step seq {_f(x['per_step']['seq'])}, float "
            f"{_f(x['per_step']['float'])}, Google's {_f(x['per_step']['qat'])}"
            for lang, x in u2["by_language"].items() if x) + ".")
    for device, d in result["devices"].items():
        name = "L4" if device == "gpu" else "server CPU"
        lines += ["", f"## {name} ({device})", ""]
        if d["plain"]:
            lines.append(f"Plain decoding of the Q4_0 file: {_f(d['plain']['rate'], 1)} tok/s, "
                         f"{_f(d['plain']['ms_per_token'], 2)} ms per token (*measured*, {d['plain']['prompts']} "
                         "prompts).")
        if d.get("drift"):
            lines.append(f"Drift, plain-2 over plain-1: {_interval(d['drift'])}; plain-2 (reverse order) identical "
                         f"on {d['plain_repeat_exact']['identical']}/{d['plain_repeat_exact']['prompts']} prompts.")
        if d.get("stage0_reference"):
            x = d["stage0_reference"]
            lines.append(f"Stage 0's plain run reproduced on {x['identical']}/{x['prompts']} prompts.")
        lines += ["", "| drafter | G | tokens/cycle | accepted/step | speed-up | exact | c | call |",
                  "|---|---|---|---|---|---|---|---|"]
        for label, rows in d["drafters"].items():
            for g, r in rows["by_g"].items():
                lines.append(f"| {label} | {g} | {_f(r['tokens_per_cycle'])} | {_f(r['accepted_per_step'])} | "
                             f"{_interval(r['speedup'])} | {r['exact']['identical']}/{r['exact']['prompts']} | "
                             f"{_f(r.get('cycle_cost'))} | {_f(r.get('call_cost'))} |")
    lines += ["", "## Counts on the mirror (*counted*: float32, the CPU backend's activation rules)", "",
              "Accepted drafts per verification step along the L4's plain responses (`plain/...`), and the arm's "
              "along its own G = 4 cell (`own/...`).", "", "| drafter | G=1 | G=2 | G=3 | G=4 |",
              "|---|---|---|---|---|"]
    for key, c in result["counts"].items():
        if "per_step" in c:
            lines.append(f"| {key} | " + " | ".join(_f(c["per_step"][str(g)]) for g in LENGTHS) + " |")
        else:
            lines.append(f"| {key} | {c.get('not_run', '--')} | | | |")
    if result.get("parity"):
        p = result["parity"]
        lines.append("")
        lines.append(f"The exported arm in the engine against the mirror (G = {GATE_G}, its own responses): engine "
                     f"{_f(p.get('engine'))}, mirror {_f(p.get('mirror'))}, parity {_interval(p.get('parity'))} "
                     "(described; Stage 0's K0-4 band was [0.95, 1.05]).")
    for device, x in result["u4"].get("by_device", {}).items():
        lines += ["", f"One-pass prediction ({'L4' if device == 'gpu' else 'CPU'}; *predicted*: tokens per cycle "
                  "counted on the mirror over the one-pass cycle cost from the sequential arm's measured costs):", "",
                  "| G | one-pass tokens/cycle | one-pass c | predicted | seq counted | seq predicted | seq measured |",
                  "|---|---|---|---|---|---|---|"]
        for g, r in x["by_g"].items():
            lines.append(f"| {g} | {_f(r['tokens_per_cycle'])} | {_f(r['one_pass_cost'])} | {_f(r['predicted'])} | "
                         f"{_f(r.get('seq_counted_tokens_per_cycle'))} | {_f(r.get('seq_predicted'))} | "
                         f"{_f(r.get('seq_measured'))} |")
    t = result["training"]
    lines += ["", "## Training", ""]
    for arm in ARMS:
        e = t.get(arm, {})
        curves = ", ".join(f"{k} {_f(a)} -> {_f(b)}" for k, (a, b) in (e.get("curves") or {}).items())
        lines.append(f"- {arm}: step {e.get('step')}, {_f(e.get('hours'), 2)} h, guard "
                     f"{'ended it' if e.get('guarded') else 'not reached'}; step 0 is T5's file: "
                     f"{e.get('start_exact')}; the export is the trained forward pass: {e.get('export_exact')}; "
                     f"held-out curves (first -> last): {curves}")
    if t.get("rollouts"):
        s = t["rollouts"]
        lines.append(f"- rollouts: {s['splits']['train']['rollouts']} training and {s['splits']['heldout']['rollouts']}"
                     f" held-out, {_f(s['hours'], 2)} h (*measured*), mean response "
                     f"{_f(s['splits']['train']['mean_response_tokens'], 0)} tokens, by language "
                     f"{s['splits']['train']['by_language']}.")
    lines += ["", "## Cells", "", "| cell | state | prompts | tokens/cycle | rate (tok/s) |", "|---|---|---|---|---|"]
    for name, c in result["cells"].items():
        s = c.get("summary") or {}
        lines.append(f"| {name} | {c['state']} | {s.get('prompts', '--')} | {_f(s.get('tokens_per_cycle'))} | "
                     f"{_f(s.get('rate'), 1)} |")
    return "\n".join(lines)


def show(run_dir: Path) -> str:
    run = Path(run_dir)
    report = run / "stage1.md"
    if report.exists():
        return report.read_text()
    lines = [f"{run}: stage1.md is not written yet; where the run stands:"]
    for name in ("prompts/manifest.json", "rollouts/summary.json", "rollouts/gate.json"):
        lines.append(f"  {name}: {'written' if (run / name).exists() else 'not yet'}")
    for arm in ARMS:
        final = run / "train" / arm / "final" / "training.json"
        lines.append(f"  train/{arm}: {'done' if final.exists() else 'not done'}; export: "
                     f"{'done' if (run / 'export' / arm / 'export.json').exists() else 'not done'}")
    for cell in CELLS:
        lines.append(f"  {cell.name}: {_state(run, cell.name)}")
    lines.append(f"  count: {'done' if (run / 'count.json').exists() else 'not run'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The dry run's sources
# ---------------------------------------------------------------------------------------------

TINY_EN = ["Describe a {} in two lines.", "List three facts about {}.", "Write a short note on {}.",
           "Explain {} to a child.", "Give one tip about {}."]
TINY_TOPICS = ["rain", "bread", "a river", "the moon", "trains", "music", "salt", "a garden", "snow", "paper"]
# Korean stand-ins, as escapes (the repository holds no Korean characters): "please explain X briefly" and nouns.
TINY_KO = "{} \uc5d0 \ub300\ud574 \uc9e7\uac8c \uc124\uba85\ud574 \uc8fc\uc138\uc694."
TINY_KO_TOPICS = ["\ube44", "\ube75", "\uac15", "\ub2ec", "\uae30\ucc28", "\uc74c\uc545", "\uc18c\uae08",
                  "\uc815\uc6d0", "\ub208", "\uc885\uc774"]


def tiny_sources(out: Path, rows: int = 60) -> dict[str, Any]:
    """The five sources in their files' formats, ``rows`` each, for the dry run (no download)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out)
    en = [TINY_EN[i % len(TINY_EN)].format(TINY_TOPICS[i % len(TINY_TOPICS)]) + f" ({i})" for i in range(rows)]
    ko = [TINY_KO.format(TINY_KO_TOPICS[i % len(TINY_KO_TOPICS)]) + f" ({i})" for i in range(rows)]
    paths: dict[str, Any] = {}
    (out / "ultrachat" / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"prompt": en, "prompt_id": [f"u{i}" for i in range(rows)]}),
                   out / "ultrachat" / "data" / "train_sft-00000-of-00001.parquet")
    paths["ultrachat"] = [str(out / "ultrachat" / "data" / "train_sft-00000-of-00001.parquet")]
    (out / "dolly").mkdir(parents=True, exist_ok=True)
    (out / "dolly" / "databricks-dolly-15k.jsonl").write_text("".join(
        json.dumps({"instruction": t, "context": "" if i % 2 else "Use one line.", "response": ""}) + "\n"
        for i, t in enumerate(en)))
    paths["dolly"] = str(out / "dolly" / "databricks-dolly-15k.jsonl")
    (out / "code_alpaca").mkdir(parents=True, exist_ok=True)
    (out / "code_alpaca" / "code_alpaca_20k.json").write_text(json.dumps(
        [{"instruction": f"Write a function that returns {i}.", "input": "", "output": ""} for i in range(rows)]))
    paths["code_alpaca"] = str(out / "code_alpaca" / "code_alpaca_20k.json")
    (out / "kocommercial" / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"instruction": ko, "input": [""] * rows, "output": [""] * rows}),
                   out / "kocommercial" / "data" / "train-00000-of-00001.parquet")
    paths["kocommercial"] = [str(out / "kocommercial" / "data" / "train-00000-of-00001.parquet")]
    (out / "kullm").mkdir(parents=True, exist_ok=True)
    origins = ["alpaca", "dolly", "vicuna"]
    (out / "kullm" / "kullm-v2.jsonl").write_text("".join(
        json.dumps({"id": f"{origins[i % 3]}_{i}", "instruction": t, "input": "", "output": ""},
                   ensure_ascii=False) + "\n" for i, t in enumerate(ko)))
    paths["kullm"] = str(out / "kullm" / "kullm-v2.jsonl")
    return paths


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 1", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("data", help="the mix's five sources: data.json")
    s.add_argument("--assets", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("export", help="an arm to llama.cpp's F16 and T5 files, and their mirror")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--llama", type=Path, required=True)
    s = sub.add_parser("cells", help="Stage 1's cells of one device")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--device", choices=["gpu", "cpu"], required=True)
    s.add_argument("--backend", type=Path, required=True)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--context", type=int, default=4_096)
    s.add_argument("--n-predict", type=int, default=N_PREDICT)
    s = sub.add_parser("count", help="the counts on the mirror")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--device", default="auto")
    s.add_argument("--batch-size", type=int, default=4)
    s = sub.add_parser("read", help="the rules; stage1.json and stage1.md")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s = sub.add_parser("show", help="stage1.md, or where the run stands")
    s.add_argument("--run", type=Path, required=True)
    s = sub.add_parser("tiny-sources", help="the dry run's five sources")
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "data":
        data(args)
    elif args.cmd == "export":
        export(args)
    elif args.cmd == "cells":
        cells(args)
    elif args.cmd == "count":
        count(args)
    elif args.cmd == "read":
        result = read_stage1(args.run, args.stage0)
        models = Path(args.stage0) / "models.json"
        result["dry_run"] = bool(models.exists() and json.loads(models.read_text()).get("dry_run"))
        _write_json(Path(args.run) / "stage1.json", result)
        text = render(result, args.run)
        (Path(args.run) / "stage1.md").write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "show":
        print(show(args.run))
    elif args.cmd == "tiny-sources":
        files = {k: v if isinstance(v, list) else [v] for k, v in tiny_sources(args.out).items()}
        _write_json(Path(args.out) / "data.json", {"files": files, "dry_run": True})
        print(f"{args.out}/data.json: the dry run's five sources", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
