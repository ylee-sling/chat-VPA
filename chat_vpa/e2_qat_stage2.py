# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_stage2.py -- E2 Track 2's Stage 2 (``docs/e2_qat.md``, Section 6): a custom target and a drafter trained for
it (Arm B), and Stage 1's drafter on the sealed sets (Arm A). The custom target itself is ``e2_qat_target``'s, the
drafter's training ``e2_qat_train``'s; this module writes the prompts, runs the cells, reads the format gate, counts
on the custom target's mirror, opens the sealed sets, reads every rule and writes the bundle for the author's own
machines (P1).

    python -m chat_vpa.e2_qat_stage2 base    --stage0 RUN0                       # the checkpoint the SFT starts from
    python -m chat_vpa.e2_qat_stage2 prompts --stage0 RUN0 --stage1 RUN1 --out RUN/prompts
    python -m chat_vpa.e2_qat_stage2 cells   --run RUN --stage0 RUN0 --stage1 RUN1 --plan f --backend B.json
    python -m chat_vpa.e2_qat_stage2 fmt     --run RUN --stage0 RUN0             # F; exit status 3 if it fails
    python -m chat_vpa.e2_qat_stage2 export  --run RUN --llama LLAMA             # the arm seq2 (Stage 1's export)
    python -m chat_vpa.e2_qat_stage2 count   --run RUN --stage0 RUN0 --stage1 RUN1
    python -m chat_vpa.e2_qat_stage2 sources --assets ASSETS --out RUN/sealed/sources.json
    python -m chat_vpa.e2_qat_stage2 standins --assets ASSETS [--remove]      # the dry run's stand-ins there
    python -m chat_vpa.e2_qat_stage2 sealed  --run RUN --stage0 RUN0 --stage1 RUN1 --sources RUN/sealed/sources.json
    python -m chat_vpa.e2_qat_stage2 read    --run RUN --stage0 RUN0 --stage1 RUN1   # stage2.json, stage2.md
    python -m chat_vpa.e2_qat_stage2 bundle  --run RUN --stage0 RUN0 --stage1 RUN1   # RUN/bundle (P1)
    python -m chat_vpa.e2_qat_stage2 show    --run RUN

**Prompts** (``prompts``; Section 6.2). Arm B's measurement file ``b.jsonl``: 64 office tasks (``e2_qat_office``,
seed ``eval``, split ``eval``: every second task of a kind in the held-out phrasing) and Stage 0's 64 development
prompts (32 IFEval, 32 IFEval-Ko), in Stage 0's format, the office rows with their gold responses. The rollouts'
prompts (``rollouts/``, ``e2_qat_rollouts``' format): office tasks (seed ``rollout``, the training phrasings) and
Stage 1's mix in its order from the first prompt after the last that Stage 1 rolled out, one after the other; 128
held out (half office, seed ``rollout-heldout``, half Stage 1's held-out prompts).

**Cells** (``cells``; Section 6.4), every server Stage 0's (one slot, flash attention off, 512 new tokens), on the L4
only (T3 of Stage 2: the CPU is left out). Plan ``f``: plain decoding of the stock file and of the custom file on
``b.jsonl``, for the format gate. Plan ``b``: on the custom file, plain decoding, Google's QAT assistant, Google's
float assistant (both at T5) and Stage 2's arm (``seq2``), each at G = 1 .. 4, then plain decoding again in reverse
order. Plan ``a``: on the stock file and the sealed prompts, plain decoding, Google's two assistants and Stage 1's
sequential arm, each at G = 2 (each one's best G on the L4 in Stage 1), then plain decoding of the first 64 sealed
prompts in reverse order.

**The format gate** (``fmt``; F1, F2): each response ends at its first end-of-turn or end-of-text token
(``end_ids``); the custom file's plain responses to the office tasks score at least 0.5 under the content rule
(``e2_qat_office.content``: the author's amendment of 6 December 2026, D29; the registered house rule,
``e2_qat_office.house``, is read beside it for both files), and neither its loops (a response cut by the budget whose
last 64 tokens repeat with a period of at most 32) nor its Korean (the share of Hangul among the letters of a response
to an IFEval-Ko prompt, at least half) are worse than the stock file's by more than 0.10. If F fails, Arm B stops
before its rollouts. Described beside it (Section 6.13): the office prompts' ids under the SFT's tokenizer against the
measurement's (``template_check``) and how much of the fine-tune's update reaches the custom file
(``e2_qat_target.survival``, ``target/survival.json``).

**Counts** (``count``): Google's two assistants and both sequential arms (Stage 1's ``seq``, Stage 2's ``seq2``) on
the custom file's mirror (float32, the CPU backend's activation rules) along ``b/plain-1``'s responses, and ``seq2``
along its own G = 4 cell (B3: the export's parity).

**Sealed sets** (``sources``, ``sealed``; Section 6.5): No Robots' test split (E2's download; ``test`` only, not
its identical copy ``test_sft``), KITE
(``culturally_aware_all`` and ``translated_and_filtered``) and KoMT-Bench's first turns, each looked up on the Hub,
downloaded at its commit unless a finished download is there, and hashed. The prompt file: 128 of No Robots and 128
of KITE drawn by seeded samples, all 80 of KoMT-Bench, after leaving out a blank prompt, one longer than 3,000
tokens, one that is (normalised) a training or development prompt of Stage 1 or 2, one that repeats an earlier row's id
or prompt, and a KITE row whose IFEval key is a development prompt's; the order a seeded shuffle, the first 64 also the
drift subset. It is written only by
the part that runs Arm A's cells.

**Readings** (``read``; Section 6.6): B0, F1, F2, B1 to B4 for Arm B, SA1 to SA4 for Arm A, and the verdicts.
**The bundle** (``bundle``; P1): the files to copy to the author's machines, with their sizes and sha256, the
benchmark's prompts and script (``e2_qat_bench``), and the commands.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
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

__all__ = ["A_DRAFTERS", "B_DRAFTERS", "PLANS", "SEALED_G", "end_ids", "find_standins", "format_lines",
           "hangul_share", "loops", "plan_a", "plan_b", "plan_f", "read_format", "read_stage2", "remove_standins",
           "render", "sealed_rows", "standin_tables", "survival_overview", "template_check", "tiny_sealed",
           "until_end"]

N_PREDICT = 512
GATE_G = 4                      # B2's and B3's acceptance and parity are read at G = 4 (Stage 1's GATE_G)
SEALED_G = 2                    # Arm A: each drafter's best measured G on the L4 in Stage 1 (qat, float, seq: 2)
OFFICE_EVAL = 64
F1_MIN = 0.5                    # F1: the custom file's share of office tasks in the house format
F2_MARGIN = 0.10                # F2: loops and Korean no worse than the stock file's by more than this
PARITY_BAND = (0.95, 1.05)      # B3: the export in the engine against its mirror
LOOP_TAIL = 64
LOOP_PERIOD = 32
SEALED_COUNTS: dict[str, int | None] = {"no_robots": 128, "kite": 128, "komt": None}
SEALED_DRIFT = 64
MAX_PROMPT_TOKENS = 3_000
HELD_OUT = 128
B_DRAFTERS = ("qat", "float", "seq2")
A_DRAFTERS = ("qat", "float", "seq")
CUSTOM = "custom-Q4_0.gguf"

# name -> (the Hub's dataset, its directory under the assets, what is downloaded, the files read). No Robots' test
# split is on the Hub twice, as ``test`` and as ``test_sft`` (the same file): only ``test`` is read (6.11).
SEALED_REPOS: dict[str, tuple[str, str, list[str], list[str]]] = {
    "no_robots": ("HuggingFaceH4/no_robots", "e2/no_robots", ["data/test-*.parquet", "README.md"],
                  ["data/test-*.parquet"]),
    "kite": ("junkim100/KITE", "data/kite",
             ["culturally_aware_all/*.parquet", "translated_and_filtered/*.parquet", "README.md"],
             ["culturally_aware_all/*.parquet", "translated_and_filtered/*.parquet"]),
    "komt": ("LGAI-EXAONE/KoMT-Bench", "data/komt_bench", ["data/*.parquet", "README.md"], ["data/*.parquet"]),
}


# ---------------------------------------------------------------------------------------------
# The plans
# ---------------------------------------------------------------------------------------------

def plan_f(n_predict: int = N_PREDICT) -> list[Cell]:
    """The format gate's two plain runs."""
    return [Cell("f/stock", "gpu", "stock", None, 0, None, "b", n_predict, "format"),
            Cell("f/custom", "gpu", "custom", None, 0, None, "b", n_predict, "format")]


def plan_b(n_predict: int = N_PREDICT) -> list[Cell]:
    """Arm B's cells on the custom file, in their order (module docstring)."""
    c = [Cell("b/plain-1", "gpu", "custom", None, 0, None, "b", n_predict, "plain")]
    for label, role in (("qat", "google-qat"), ("float", "float-ptq"), ("seq2", "ours")):
        c += [Cell(f"b/{label}-t5-g{g}", "gpu", "custom", f"{label}-t5", g, None, "b", n_predict, role)
              for g in LENGTHS]
    return c + [Cell("b/plain-2", "gpu", "custom", None, 0, None, "b", n_predict, "drift")]


def plan_a(n_predict: int = N_PREDICT) -> list[Cell]:
    """Arm A's cells on the stock file and the sealed prompts, in their order (module docstring)."""
    c = [Cell("a/plain-1", "gpu", "stock", None, 0, None, "sealed", n_predict, "plain")]
    c += [Cell(f"a/{label}-t5-g{SEALED_G}", "gpu", "stock", f"{label}-t5", SEALED_G, None, "sealed", n_predict, role)
          for label, role in (("qat", "google-qat"), ("float", "float-ptq"), ("seq", "ours"))]
    return c + [Cell("a/plain-2", "gpu", "stock", None, 0, None, "sealed-drift", n_predict, "drift")]


PLANS = {"f": plan_f, "b": plan_b, "a": plan_a}


def all_cells(n_predict: int = N_PREDICT) -> list[Cell]:
    return [c for make in PLANS.values() for c in make(n_predict)]


# ---------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------

def _models(stage0: Path) -> dict[str, Any]:
    return json.loads((Path(stage0) / "models.json").read_text())


def base_checkpoint(stage0: Path) -> Path:
    """The checkpoint the custom target starts from: Google's float QAT checkpoint, whose Q4_0 is the stock file
    (Stage 0's ``qat_unquantized`` download); on the dry run's stand-ins, the tiny target the tiny Q4_0 file was
    made from."""
    models = _models(stage0)
    directory = (models.get("downloads", {}).get("qat_unquantized") or {}).get("dir")
    if directory and sorted(Path(directory).glob("*.safetensors")):
        return Path(directory)
    if models.get("dry_run"):
        return Path(models["hf_target"])
    raise SystemExit(f"Google's float QAT checkpoint is not under {directory}: Stage 0's models step downloads it "
                     "(QAT_WEIGHTS=1; bash scripts/ncp/e2_qat_stage0.sh with PARTS=models)")


def _targets(run: Path, stage0: Path) -> dict[str, str]:
    return {"stock": _models(stage0)["targets"]["qat"], "custom": str(Path(run) / "target" / CUSTOM)}


def _drafter_files(run: Path, stage0: Path, stage1: Path) -> dict[str, str]:
    models = _models(stage0)
    files = {"qat-t5": models["drafters"]["qat-t5"]["gguf"], "float-t5": models["drafters"]["float-t5"]["gguf"]}
    for label, path in (("seq-t5", Path(stage1) / "export" / "seq" / "seq-T5.gguf"),
                        ("seq2-t5", Path(run) / "export" / "seq2" / "seq2-T5.gguf")):
        if path.exists():
            files[label] = str(path)
    return files


def _prompt_rows(run: Path, subset: str) -> list[dict[str, Any]]:
    name = "b.jsonl" if subset == "b" else "sealed.jsonl"
    path = Path(run) / "prompts" / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing")
    return [r for r in read_prompt_file(path) if subset in r["sets"]]


def _subset(record: Mapping[str, Any]) -> str:
    """office, dev-en or dev-ko for Arm B's prompts; the source (no_robots, kite, komt) for the sealed ones."""
    rid = str(record["id"])
    if rid.startswith("office/"):
        return "office"
    head = rid.split("/", 1)[0]
    if head in SEALED_REPOS:
        return head
    return f"dev-{record.get('lang')}"


# ---------------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------------

def _office_rollout_row(task: Mapping[str, Any], split: str) -> dict[str, Any]:
    return {"domain": f"office-{task['kind']}", "source": "office", "lang": "ko", "source_id": task["id"],
            "directive": None, "prompt": task["prompt"], "id": f"e2-qat2-{split}/office/{task['number']}"}


def _alternate(a: Sequence[Any], b: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for i in range(max(len(a), len(b))):
        out += ([a[i]] if i < len(a) else []) + ([b[i]] if i < len(b) else [])
    return out


def prompts(args: argparse.Namespace) -> dict[str, Any]:
    """``b.jsonl`` and the rollouts' prompts (module docstring)."""
    import transformers

    from chat_vpa.e1_common import chat_ids, file_sha256
    from chat_vpa.e2_qat_data import normalise, read_rows
    from chat_vpa.e2_qat_office import examples
    from chat_vpa.e2_qat_rollouts import done_numbers

    stage0, stage1, out = Path(args.stage0), Path(args.stage1), Path(args.out)
    models = _models(stage0)
    tokenizer = transformers.AutoTokenizer.from_pretrained(models["hf_target"])
    rows = []
    for task in examples(args.office_eval, "eval", "eval"):
        rows.append({"id": task["id"], "lang": "ko", "index": task["number"], "prompt": task["prompt"],
                     "ids": chat_ids(tokenizer, task["prompt"]), "sets": ["b", "office"], "kind": task["kind"],
                     "gold": task["gold"], "held_out_phrasing": task["held_out_phrasing"]})
    for r in read_prompt_file(stage0 / "prompts.jsonl"):
        if "dev" in r["sets"]:
            rows.append({**{k: r[k] for k in ("id", "lang", "index", "prompt", "ids")}, "sets": ["b", "dev"]})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "b.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    seen = {normalise(r["prompt"]) for r in rows}
    office_held = [_office_rollout_row(t, "heldout") for t in examples(args.held_out // 2, "rollout-heldout")]
    stage1_held = read_rows(stage1 / "prompts" / "heldout.jsonl")[:args.held_out - len(office_held)]
    office_train = [_office_rollout_row(t, "train") for t in examples(args.office_rollout, "rollout")]
    rolled = done_numbers(stage1 / "rollouts" / "train") if (stage1 / "rollouts" / "train").exists() else set()
    after = max(rolled) + 1 if rolled else 0                 # Stage 1's mix from where its rollouts stopped
    stage1_train = [r for r in read_rows(stage1 / "prompts" / "train.jsonl") if int(r["number"]) >= after]
    dropped = 0
    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split, listed in (("heldout", _alternate(office_held, stage1_held)),
                          ("train", _alternate(office_train, stage1_train))):
        kept = []
        for r in listed:
            key = normalise(r["prompt"])
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            kept.append({**r, "number": len(kept)})
        split_rows[split] = kept
    roll = out / "rollouts"
    roll.mkdir(parents=True, exist_ok=True)
    for split, kept in split_rows.items():
        with open(roll / f"{split}.jsonl", "w", encoding="utf-8") as handle:
            for r in kept:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"what": "Stage 2's rollout prompts (docs/e2_qat.md, Section 6.3)", "held_out": len(split_rows["heldout"]),
                "train": len(split_rows["train"]), "dropped_as_repeats": dropped,
                "by_source": {s: {src: sum(r["source"] == src for r in k) for src in sorted({r["source"] for r in k})}
                              for s, k in split_rows.items()},
                "stage1_prompts": str(stage1 / "prompts"), "stage1_mix_from": after,
                "sha256": {f"{s}.jsonl": file_sha256(roll / f"{s}.jsonl") for s in split_rows}}
    _write_json(roll / "manifest.json", manifest)
    meta = {"office": sum("office" in r["sets"] for r in rows), "dev": sum("dev" in r["sets"] for r in rows),
            "sha256": file_sha256(out / "b.jsonl"), "tokenizer": models["hf_target"], "rollouts": manifest}
    _write_json(out / "b.meta.json", meta)
    print(f"{out}: b.jsonl ({meta['office']} office tasks, {meta['dev']} development prompts); rollouts: "
          f"{manifest['train']} training and {manifest['held_out']} held-out prompts", file=sys.stderr)
    return meta


# ---------------------------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------------------------

def cells(args: argparse.Namespace) -> None:
    from chat_vpa.e2_qat_engine import ServerConfig, run_cell

    run, stage0, stage1 = Path(args.run), Path(args.stage0), Path(args.stage1)
    backend = json.loads(Path(args.backend).read_text())
    side = backend.get("gpu")
    if not side:
        raise SystemExit(f"{args.backend} names no gpu build")
    targets = _targets(run, stage0)
    files = _drafter_files(run, stage0, stage1)
    env = tuple(sorted((side.get("env") or {}).items()))
    for cell in PLANS[args.plan](args.n_predict):
        out = run / "cells" / cell.name
        if (out / ".done").exists():
            print(f"  {cell.name}: done", file=sys.stderr)
            continue
        if cell.drafter and cell.drafter not in files:
            print(f"  {cell.name}: no file for {cell.drafter}", file=sys.stderr)
            continue
        if not Path(targets[cell.target]).exists():
            print(f"  {cell.name}: no target file {targets[cell.target]}", file=sys.stderr)
            continue
        config = ServerConfig(binary_dir=side["dir"], target=targets[cell.target],
                              drafter=files[cell.drafter] if cell.drafter else None, g=cell.g,
                              gpu=bool(side.get("gpu")), threads=None if side.get("gpu") else args.threads,
                              context=args.context, env=env)
        subset = _prompt_rows(run, cell.prompts)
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
# The format gate
# ---------------------------------------------------------------------------------------------

def loops(tokens: Sequence[int], ended_by_budget: bool, tail: int = LOOP_TAIL, period: int = LOOP_PERIOD) -> bool:
    """A response cut by the budget whose last ``tail`` tokens repeat with a period of at most ``period``."""
    if not ended_by_budget or len(tokens) < tail:
        return False
    last = list(tokens[-tail:])
    return any(all(last[i] == last[i + p] for i in range(tail - p)) for p in range(1, period + 1))


def hangul_share(text: str) -> float | None:
    """Hangul syllables among the Hangul syllables and Latin letters of ``text`` (None without either)."""
    hangul = sum(0xAC00 <= ord(c) <= 0xD7A3 for c in text)
    latin = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in text)
    return hangul / (hangul + latin) if hangul + latin else None


def _response(record: Mapping[str, Any]) -> list[int]:
    tokens = list(record["tokens"])
    return tokens[:-1] if record.get("stop_type") == "eos" and tokens else tokens


def end_ids(tokenizer: Any) -> set[int]:
    """The ids of the end-of-turn and end-of-text tokens that ``tokenizer`` has (``e2_qat_office.END_MARKERS``) and
    its end-of-sequence id: a response ends at the first of them (what follows is not the response)."""
    from chat_vpa.e2_qat_office import END_MARKERS

    vocab = tokenizer.get_vocab()
    ids = {int(vocab[m]) for m in END_MARKERS if m in vocab}
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def until_end(ids: Sequence[int], ends: set[int]) -> list[int]:
    """``ids`` up to the first of ``ends``."""
    for i, t in enumerate(ids):
        if t in ends:
            return list(ids[:i])
    return list(ids)


def template_check(rows: Sequence[Mapping[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Whether a tokenizer (the base checkpoint's, with which the SFT data's office prompts were written) gives the
    office prompts the ids that the measurement sends (``b.jsonl``, written with the target's): described."""
    from chat_vpa.e1_common import chat_ids

    office = [r for r in rows if "office" in r["sets"]]
    same = sum(chat_ids(tokenizer, r["prompt"]) == list(r["ids"]) for r in office)
    return {"prompts": len(office), "identical": same}


def read_format(run: Path, decode: Any) -> dict[str, Any]:
    """F1 and F2 (module docstring) from the cells of plan ``f``; ``decode`` turns a response's token ids (the stop
    token removed) into its text."""
    from chat_vpa.e2_qat_office import score_many

    run = Path(run)
    rows = _prompt_rows(run, "b")
    stock, custom = _records(run, "f/stock"), _records(run, "f/custom")
    if stock is None or custom is None:
        return {"holds": None, "reading": "not read: a cell of plan f is missing"}
    office = [r for r in rows if "office" in r["sets"]]
    korean_dev = {r["id"] for r in rows if "dev" in r["sets"] and r["lang"] == "ko"}
    sides: dict[str, Any] = {}
    for name, records in (("stock", stock), ("custom", custom)):
        texts = {r["id"]: decode(_response(r)) for r in records}
        scores = score_many(office, texts)
        looped = [loops(_response(r), r.get("stop_type") != "eos") for r in records]
        shares = [hangul_share(texts[r["id"]]) for r in records if r["id"] in korean_dev]
        korean = [s is not None and s >= 0.5 for s in shares]
        sides[name] = {"office_content": scores["content"], "office_house": scores["house"],
                       "office_fact_share": scores["fact_share"], "office_line_share": scores["line_share"],
                       "office_by_kind": scores["by_kind"], "office_held_out_phrasing": scores["held_out_phrasing"],
                       "office_trained_phrasing": scores["trained_phrasing"],
                       "loops": sum(looped) / len(looped) if looped else None, "looped": int(sum(looped)),
                       "korean": sum(korean) / len(korean) if korean else None,
                       "stops": sum(r.get("stop_type") == "eos" for r in records) / len(records),
                       "mean_length": sum(len(_response(r)) for r in records) / len(records),
                       "scored": scores["scored"]}
    s, c = sides["stock"], sides["custom"]
    f1 = c["office_content"] is not None and c["office_content"] >= F1_MIN
    loop_ok = c["loops"] is not None and s["loops"] is not None and c["loops"] <= s["loops"] + F2_MARGIN
    korean_ok = c["korean"] is None or s["korean"] is None or c["korean"] >= s["korean"] - F2_MARGIN
    same = exactness(custom, stock)
    return {"f1": {"rule": "content (D29, 6 December 2026)", "custom": c["office_content"],
                   "stock": s["office_content"], "min": F1_MIN, "holds": f1,
                   "house": {"custom": c["office_house"], "stock": s["office_house"]}},
            "f2": {"loops": {"custom": c["loops"], "stock": s["loops"], "holds": loop_ok},
                   "korean": {"custom": c["korean"], "stock": s["korean"], "holds": korean_ok},
                   "margin": F2_MARGIN, "holds": loop_ok and korean_ok},
            "holds": f1 and loop_ok and korean_ok, "sides": sides,
            "identical_to_stock": {"prompts": same["prompts"], "identical": same["identical"]}}


def survival_overview(path: Path) -> dict[str, Any] | None:
    """The overall lines of ``e2_qat_target.survival``'s report (``target/survival.json``), if it was written."""
    if not Path(path).exists():
        return None
    report = json.loads(Path(path).read_text())
    return {"overall": report.get("overall"), "metadata": report.get("metadata", {}).get("same"),
            "metadata_differ": sorted(report.get("metadata", {}).get("differ", {}))}


def fmt(args: argparse.Namespace) -> int:
    import transformers

    run = Path(args.run)
    tokenizer = transformers.AutoTokenizer.from_pretrained(_models(Path(args.stage0))["hf_target"])
    ends = end_ids(tokenizer)
    result = read_format(run, lambda ids: tokenizer.decode(until_end(ids, ends), skip_special_tokens=True))
    if result["holds"] is None:
        _write_json(run / "format.json", result)
        print(f"F: {result['reading']}", file=sys.stderr)
        return 1
    try:
        base = transformers.AutoTokenizer.from_pretrained(str(base_checkpoint(Path(args.stage0))))
        result["template"] = template_check(_prompt_rows(run, "b"), base)
    except (OSError, SystemExit, ValueError) as error:
        result["template"] = {"reading": f"not read: {error}"}
    result["survival"] = survival_overview(run / "target" / "survival.json")
    _write_json(run / "format.json", result)
    f1 = result["f1"]
    print(f"F1: the custom file answers {_f(f1['custom'])} of the office tasks with their content (the stock file "
          f"{_f(f1['stock'])}; at least {F1_MIN}; D29): {'holds' if f1['holds'] else 'DOES NOT HOLD'}; in the house "
          f"format (the registered rule) {_f(f1['house']['custom'])} (the stock file {_f(f1['house']['stock'])})",
          file=sys.stderr)
    f2 = result["f2"]
    print(f"F2: loops {_f(f2['loops']['custom'])} against {_f(f2['loops']['stock'])}, Korean "
          f"{_f(f2['korean']['custom'])} against {_f(f2['korean']['stock'])}: "
          f"{'holds' if f2['holds'] else 'DOES NOT HOLD'}", file=sys.stderr)
    return 0 if result["holds"] or args.no_gate else 3


# ---------------------------------------------------------------------------------------------
# export and count
# ---------------------------------------------------------------------------------------------

def _drafter_mirror(label: str, run: Path, stage0: Path, stage1: Path) -> Path:
    """The T5 mirror of a drafter: Google's from Stage 0's or Stage 1's mirrors (or written here), the arms' from
    their exports."""
    from chat_vpa.e2_qat_gguf import mirror_drafter

    if label in ("qat-t5", "float-t5"):
        for done in (Path(stage0) / "mirror" / "drafters" / label, Path(stage1) / "count" / "drafters" / label):
            if (done / "mirror.json").exists():
                return done
        mine = Path(run) / "count" / "drafters" / label
        if not (mine / "mirror.json").exists():
            entry = _models(stage0)["drafters"][label]
            mirror_drafter(entry["hf"], entry["gguf"], mine)
        return mine
    mirrored = (Path(stage1) / "export" / "seq" / "mirror") if label == "seq-t5" else \
        (Path(run) / "export" / "seq2" / "mirror")
    if not (mirrored / "mirror.json").exists():
        raise FileNotFoundError(f"{mirrored} is missing")
    return mirrored


def count(args: argparse.Namespace) -> dict[str, Any]:
    """The counts on the custom file's mirror (module docstring): ``count.json``."""
    import torch

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target
    from chat_vpa.e1_train import prepare
    from chat_vpa.e2_qat_engine import read_records
    from chat_vpa.e2_qat_gguf import engine_types, mirror_weights
    from chat_vpa.e2_qat_stage0 import count_mirror

    run, stage0, stage1 = Path(args.run), Path(args.stage0), Path(args.stage1)
    models = _models(stage0)
    rows = {p["id"]: p for p in _prompt_rows(run, "b")}
    device = resolve_device(args.device)
    target, tokenizer = load_target(models["hf_target"], "fp32", torch.device("cpu"))
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    report = mirror_weights(target, _targets(run, stage0)["custom"])
    target = target.to(device)
    target_types = engine_types(target, report)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out: dict[str, Any] = {"environment": environment(device, "fp32 mirror of the custom file, the CPU backend's "
                                                              "activation rules"), "counts": {}}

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

    plain = along("b/plain-1")
    jobs = [("plain", label, plain) for label in ("qat-t5", "float-t5", "seq-t5", "seq2-t5")]
    jobs.append(("own", "seq2-t5", along(f"b/seq2-t5-g{GATE_G}")))
    for kind, label, data in jobs:
        key = f"{kind}/{label}"
        if data is None:
            out["counts"][key] = {"not_run": "the cell it is counted along is not done"}
            continue
        try:
            drafter_dir = _drafter_mirror(label, run, stage0, stage1)
        except FileNotFoundError as error:
            out["counts"][key] = {"not_run": str(error)}
            continue
        drafter_types = json.loads((drafter_dir / "mirror.json").read_text())["engine_types"]
        examples, stopped, budget = data
        entry = count_mirror(target, drafter_dir, examples, budget, stopped, device, args.batch_size, pad_id,
                             target_types, drafter_types)
        out["counts"][key] = {"drafter": str(drafter_dir), "budget": budget, "prompts": len(examples), **entry}
        walks = entry["per_prompt"]
        print(f"  {key}: accepted drafts per step " + ", ".join(
            f"G={g} {sum(w['walk'][str(g)][1] for w in walks) / max(1, sum(w['walk'][str(g)][0] for w in walks)):.3f}"
            for g in LENGTHS), file=sys.stderr, flush=True)
    _write_json(run / "count.json", out)
    return out


# ---------------------------------------------------------------------------------------------
# The sealed sets
# ---------------------------------------------------------------------------------------------

def _files(target: Path, patterns: Sequence[str]) -> list[str]:
    return sorted(str(p) for pattern in patterns for p in target.glob(pattern))


def sources(args: argparse.Namespace) -> dict[str, Any]:
    """The three sealed sets, each at the Hub's commit unless a finished download is there (E2's No Robots: its
    ``.complete`` marker), hashed: ``sources.json``. Nothing is read beyond the hashes. The dry run's stand-ins found
    under the assets (by their exact content) are deleted first and named in ``sources.json``, and a set whose files
    are still stand-ins is refused."""
    from chat_vpa.e2_qat_stage0 import _download, _hub_info, _marker, _verify

    assets = Path(args.assets)
    out: dict[str, Any] = {"repos": {}, "files": {}, "dry_run": bool(args.tiny)}
    if args.tiny:
        out["files"] = tiny_sealed(assets)
        _write_json(Path(args.out), out)
        return out
    out["standins_removed"] = remove_standins(assets)
    for path in out["standins_removed"]:
        print(f"  removed the dry run's stand-in {path}", file=sys.stderr)
    for name, (repo, sub, patterns, wanted) in SEALED_REPOS.items():
        target = assets / sub
        hub = _hub_info(repo, "dataset")
        if (target / ".complete").exists():
            how = "present (" + (target / ".complete").read_text().strip() + ")"
        elif _marker(target, patterns).exists() or hub["found"]:
            how = _download(hub, target, allow_patterns=patterns, repo_type="dataset")
        else:
            raise SystemExit(f"{repo} is not found on the Hub and not under {target}: {hub.get('errors')}")
        files = _files(target, wanted)
        if not files:
            raise SystemExit(f"no {wanted} under {target}")
        verified = _verify(target, hub) if hub["found"] else None
        out["repos"][name] = {"repo": hub.get("repo", repo), "found": hub["found"], "sha": hub.get("sha"), "how": how,
                              "dir": str(target), "verified": verified}
        out["files"][name] = files
        left = [f for f in files if _is_standin(Path(f), standin_tables()[name])]
        if left:
            raise SystemExit(f"{name}: the dry run's stand-ins are still read: {left}")
        differs = [n for n, v in (verified or {}).items() if not v["same"]]
        print(f"  {name}: {repo}: {how}; {len(files)} file(s)"
              + (f"; DIFFERS from the Hub's current commit: {', '.join(differs)}" if differs else ""),
              file=sys.stderr, flush=True)
    _write_json(Path(args.out), out)
    return out


def _candidates(files: Mapping[str, Sequence[str]]) -> dict[str, list[dict[str, Any]]]:
    """Every row of the three sets: id, prompt, language and (KITE's translated rows) IFEval's key."""
    import pyarrow.parquet as pq

    from chat_vpa.e1_prompts import first_turns

    out: dict[str, list[dict[str, Any]]] = {"no_robots": [], "kite": [], "komt": []}
    for prompt_id, prompt in first_turns(files.get("no_robots", [])):
        out["no_robots"].append({"id": f"no_robots/{prompt_id}", "prompt": prompt, "lang": "en", "key": None})
    for path in files.get("kite", []):
        config = Path(path).parent.name
        table = pq.read_table(path)
        keys = table.column("key").to_pylist() if "key" in table.column_names else [None] * table.num_rows
        for i, (text, key) in enumerate(zip(_texts(table, path), keys, strict=True)):
            out["kite"].append({"id": f"kite/{config}/{key if key is not None else i}", "prompt": text, "lang": "ko",
                                "key": None if key is None else str(key)})
    for path in files.get("komt", []):
        table = pq.read_table(path)
        ids = table.column("question_id").to_pylist() if "question_id" in table.column_names else \
            list(range(table.num_rows))
        for qid, text in zip(ids, _texts(table, path), strict=True):
            out["komt"].append({"id": f"komt/{qid}", "prompt": text, "lang": "ko", "key": None})
    return out


def _texts(table: Any, path: str) -> list[Any]:
    """A sealed table's prompts: the first of its ``turns`` (KoMT-Bench), else its ``instruction`` (KITE), else a
    ``prompt`` or ``question`` column."""
    names = table.column_names
    if "turns" in names:
        return [(turns or [None])[0] for turns in table.column("turns").to_pylist()]
    for column in ("instruction", "prompt", "question"):
        if column in names:
            return table.column(column).to_pylist()
    raise SystemExit(f"{path} has no turns, instruction, prompt or question column (it has {names})")


def sealed_rows(candidates: Mapping[str, Sequence[Mapping[str, Any]]], tokenize: Any, seen: set[str],
                dev_keys: set[str], counts: Mapping[str, int | None] = SEALED_COUNTS,
                max_tokens: int = MAX_PROMPT_TOKENS, drift: int = SEALED_DRIFT) -> tuple[list[dict[str, Any]],
                                                                                          dict[str, Any]]:
    """The sealed prompt file's rows and what was left out (module docstring). ``tokenize`` turns a prompt into its
    chat ids; ``seen`` holds the normalised training and development prompts."""
    from chat_vpa.e2_qat_data import normalise

    rows: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    for name, listed in candidates.items():
        left = {"blank": 0, "seen": 0, "repeated": 0, "development_key": 0, "too_long": 0}
        kept = []
        taken_ids: set[str] = set()
        taken_texts: set[str] = set()
        for c in listed:
            text = c["prompt"]
            if not isinstance(text, str) or not text.strip():
                left["blank"] += 1
                continue
            if normalise(text) in seen:
                left["seen"] += 1
                continue
            if c["id"] in taken_ids or normalise(text) in taken_texts:
                left["repeated"] += 1
                continue
            taken_ids.add(c["id"])
            taken_texts.add(normalise(text))
            if c.get("key") is not None and c["key"] in dev_keys:
                left["development_key"] += 1
                continue
            ids = tokenize(text)
            if len(ids) > max_tokens:
                left["too_long"] += 1
                continue
            kept.append({"id": c["id"], "lang": c["lang"], "prompt": text, "ids": ids, "source": name})
        k = counts.get(name)
        chosen = random.Random(f"e2-qat-sealed:{name}").sample(kept, k) if k is not None and len(kept) > k else kept
        info[name] = {"rows": len(listed), "left_out": left, "qualifying": len(kept), "taken": len(chosen)}
        rows += chosen
    random.Random("e2-qat-sealed:order").shuffle(rows)
    for i, r in enumerate(rows):
        r["index"] = i
        r["sets"] = ["sealed"] + (["sealed-drift"] if i < drift else [])
    return rows, info


def sealed(args: argparse.Namespace) -> dict[str, Any]:
    """Arm A's prompt file (module docstring): ``RUN/prompts/sealed.jsonl``."""
    import transformers

    from chat_vpa.e1_common import chat_ids, file_sha256
    from chat_vpa.e2_qat_data import normalise, read_rows

    run, stage0, stage1 = Path(args.run), Path(args.stage0), Path(args.stage1)
    out = run / "prompts" / "sealed.jsonl"
    if out.exists():
        return json.loads(out.with_suffix(".meta.json").read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(_models(stage0)["hf_target"])
    seen: set[str] = set()
    dev_keys: set[str] = set()
    for r in read_prompt_file(stage0 / "prompts.jsonl"):
        seen.add(normalise(r["prompt"]))
        head, _, key = str(r["id"]).partition("/")
        if head in ("ifeval", "ifeval-ko"):
            dev_keys.add(key)
    for path in (stage1 / "prompts" / "train.jsonl", stage1 / "prompts" / "heldout.jsonl",
                 run / "prompts" / "rollouts" / "train.jsonl", run / "prompts" / "rollouts" / "heldout.jsonl",
                 run / "prompts" / "b.jsonl"):
        if path.exists():
            seen.update(normalise(r["prompt"]) for r in read_rows(path))
    listed = json.loads(Path(args.sources).read_text())
    files = listed["files"]
    if not _models(stage0).get("dry_run"):
        tables = standin_tables()
        standins = [f for name, paths in files.items() for f in paths if _is_standin(Path(f), tables[name])]
        if listed.get("dry_run") or standins:
            raise SystemExit(f"{args.sources} names the dry run's stand-ins ({standins[:3]}): run the sources part "
                             "again (it removes them and downloads the real sets)")
    rows, info = sealed_rows(_candidates(files), lambda text: chat_ids(tokenizer, text), seen, dev_keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {"what": "Stage 2's sealed prompts (docs/e2_qat.md, Section 6.5)", "by_source": info,
            "prompts": len(rows), "drift_subset": min(SEALED_DRIFT, len(rows)), "sha256": file_sha256(out),
            "sources": str(args.sources), "written": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    _write_json(out.with_suffix(".meta.json"), meta)
    print(f"{out}: {len(rows)} sealed prompts " + ", ".join(f"{k} {v['taken']} of {v['qualifying']}"
                                                            for k, v in info.items()), file=sys.stderr)
    return meta


# ---------------------------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------------------------

def _rates(records: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
    return [max(int(r["predicted_n"]) - 1, 0) for r in records], [float(r["predicted_ms"]) for r in records]


def _rate_ratio(run: Path, a_name: str, b_name: str) -> dict[str, float] | None:
    """Cell ``a_name``'s rate over ``b_name``'s on their common prompts, with the paired bootstrap."""
    a, b = _records(run, a_name), _records(run, b_name)
    if a is None or b is None:
        return None
    x, y = _paired(a, b)
    if not x:
        return None
    return _bootstrap([*_rates(x), *_rates(y)], _ratio_of_rates)


def _by_subset(cell: Sequence[Mapping[str, Any]], plain: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per subset of the prompts: the speed-up over plain decoding and the accepted drafts per step (points)."""
    out: dict[str, Any] = {}
    for subset in sorted({_subset(r) for r in cell}):
        x, y = _paired([r for r in cell if _subset(r) == subset], plain)
        tx, mx = _rates(x)
        ty, my = _rates(y)
        steps = sum(int(r["verify_steps"]) for r in x)
        out[subset] = {"prompts": len(x),
                       "speedup": (sum(tx) / sum(mx)) / (sum(ty) / sum(my)) if sum(mx) and sum(my) and sum(ty) else None,
                       "accepted_per_step": sum(int(r["draft_accepted"]) for r in x) / steps if steps else None}
    return out


def _table(run: Path, prefix: str, labels: Sequence[str], gs: Sequence[int],
           plain: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label in labels:
        rows: dict[str, Any] = {}
        for g in gs:
            records = _records(run, f"{prefix}/{label}-t5-g{g}")
            if records is None:
                continue
            c = cell_summary(records)
            rows[str(g)] = {"tokens_per_cycle": c["tokens_per_cycle"], "speedup": speedup(records, plain),
                            "accepted_per_step": c["accepted"] / c["steps"] if c["steps"] else None,
                            "drafter_share": c["drafter_share"], "exact": exactness(records, plain),
                            "by_subset": _by_subset(records, plain)}
        if rows:
            best = max(rows, key=lambda g: (rows[g]["speedup"] or {}).get("point") or 0.0)
            out[label] = {"by_g": rows, "best_g": int(best), "best": rows[best]["speedup"]}
    return out


def _plain(records: Sequence[Mapping[str, Any]] | None) -> dict[str, Any] | None:
    if records is None:
        return None
    s = cell_summary(records)
    return {"rate": s["rate"], "ms_per_token": s["ms"] / s["tokens"] if s["tokens"] else None,
            "prompts": s["prompts"], "mean_length": s["mean_length"], "stops": s["stops"]}


def _holds(x: Mapping[str, Any] | None) -> bool | None:
    return None if not x or x.get("point") is None else bool(x["low"] > 1.0)


def _arm_b(run: Path) -> dict[str, Any]:
    plain = _records(run, "b/plain-1")
    d: dict[str, Any] = {"plain": _plain(plain), "drafters": {}}
    if plain is None:
        return d
    d["drafters"] = _table(run, "b", B_DRAFTERS, LENGTHS, plain)
    ours, google = d["drafters"].get("seq2"), d["drafters"].get("qat")
    if ours:
        d["b1"] = {"g": ours["best_g"], "speedup": ours["best"], "holds": _holds(ours["best"])}
    if ours and google:
        ratio = _rate_ratio(run, f"b/seq2-t5-g{ours['best_g']}", f"b/qat-t5-g{google['best_g']}")
        d["b2"] = {"seq2_g": ours["best_g"], "qat_g": google["best_g"], "rate_ratio": ratio, "holds": _holds(ratio),
                   "accepted_over_qat": _kappa(run, f"b/seq2-t5-g{GATE_G}", f"b/qat-t5-g{GATE_G}"),
                   "accepted_over_float": _kappa(run, f"b/seq2-t5-g{GATE_G}", f"b/float-t5-g{GATE_G}"),
                   "qat_over_float": _kappa(run, f"b/qat-t5-g{GATE_G}", f"b/float-t5-g{GATE_G}")}
    second = _records(run, "b/plain-2")
    if second is not None:
        d["drift"] = speedup(second, plain)
        d["plain_repeat_exact"] = exactness(second, plain)
    earlier = _records(run, "f/custom")
    if earlier is not None:
        d["format_run_reproduced"] = exactness(plain, earlier)
    return d


def _development(stage1: Path) -> dict[str, Any]:
    """Stage 1's development values at G = SEALED_G on the L4 (its stage1.json), for SA4."""
    path = Path(stage1) / "stage1.json"
    if not path.exists():
        return {}
    gpu = json.loads(path.read_text()).get("devices", {}).get("gpu", {}).get("drafters", {})
    out = {}
    for label in A_DRAFTERS:
        row = (gpu.get(label) or {}).get("by_g", {}).get(str(SEALED_G))
        if row:
            out[label] = {"speedup": (row.get("speedup") or {}).get("point"),
                          "accepted_per_step": row.get("accepted_per_step"),
                          "tokens_per_cycle": row.get("tokens_per_cycle")}
    return out


def _arm_a(run: Path, stage1: Path) -> dict[str, Any]:
    plain = _records(run, "a/plain-1")
    d: dict[str, Any] = {"plain": _plain(plain), "drafters": {}, "development": _development(stage1)}
    if plain is None:
        return d
    d["drafters"] = _table(run, "a", A_DRAFTERS, (SEALED_G,), plain)
    name = {label: f"a/{label}-t5-g{SEALED_G}" for label in A_DRAFTERS}
    seq = d["drafters"].get("seq")
    if seq:
        d["sa1"] = {"speedup": seq["best"], "holds": _holds(seq["best"])}
    if seq and d["drafters"].get("qat"):
        accepted = _kappa(run, name["seq"], name["qat"])
        ratio = _rate_ratio(run, name["seq"], name["qat"])
        d["sa2"] = {"rate_ratio": ratio, "accepted": accepted, "beats": _holds(ratio),
                    "matches": bool(accepted and accepted.get("point") is not None and accepted["point"] >= 0.95)}
    if seq and d["drafters"].get("float"):
        accepted = _kappa(run, name["seq"], name["float"])
        d["sa3"] = {"accepted": accepted, "rate_ratio": _rate_ratio(run, name["seq"], name["float"]),
                    "holds": _holds(accepted)}
    second = _records(run, "a/plain-2")
    if second is not None:
        d["drift"] = speedup(second, plain)
        d["plain_repeat_exact"] = exactness(second, plain)
    return d


def _walk_rate(walks: Sequence[Mapping[str, Any]], g: int) -> float | None:
    steps = sum(w["walk"][str(g)][0] for w in walks)
    return sum(w["walk"][str(g)][1] for w in walks) / steps if steps else None


def _counts(run: Path) -> dict[str, Any]:
    path = Path(run) / "count.json"
    if not path.exists():
        return {}
    counts = json.loads(path.read_text())["counts"]
    out: dict[str, Any] = {}
    for key, entry in counts.items():
        if "per_prompt" not in entry:
            out[key] = entry
            continue
        per_subset = {}
        for subset in sorted({_subset({"id": w["id"], "lang": None}) for w in entry["per_prompt"]}):
            walks = [w for w in entry["per_prompt"] if _subset({"id": w["id"], "lang": None}) == subset]
            per_subset[subset] = _walk_rate(walks, GATE_G)
        out[key] = {"per_step": {str(g): _walk_rate(entry["per_prompt"], g) for g in LENGTHS},
                    "prompts": entry.get("prompts"), f"by_subset_g{GATE_G}": per_subset}
    return out


def _b3(run: Path) -> dict[str, Any] | None:
    """The exported arm in the engine against the custom mirror (G = 4, along its own responses)."""
    path = Path(run) / "count.json"
    records = _records(run, f"b/seq2-t5-g{GATE_G}")
    if not path.exists() or records is None:
        return None
    entry = json.loads(path.read_text())["counts"].get("own/seq2-t5", {})
    if "per_prompt" not in entry:
        return {"holds": None, "reading": "not read: the arm was not counted along its own cell"}
    by_id = {r["id"]: r for r in records}
    walks = [w for w in entry["per_prompt"] if w["id"] in by_id]
    acc_m = [float(w["walk"][str(GATE_G)][1]) for w in walks]
    steps_m = [float(w["walk"][str(GATE_G)][0]) for w in walks]
    acc_e = [float(by_id[w["id"]]["draft_accepted"]) for w in walks]
    steps_e = [float(by_id[w["id"]]["verify_steps"]) for w in walks]
    if not walks or sum(acc_e) == 0 or sum(steps_m) == 0:
        return {"holds": None, "reading": "not read: nothing accepted"}
    parity = _bootstrap([acc_m, steps_m, acc_e, steps_e], lambda a, b, c, d: (a / b) / (c / d))
    return {"prompts": len(walks), "engine": sum(acc_e) / sum(steps_e), "mirror": sum(acc_m) / sum(steps_m),
            "parity": parity, "band": list(PARITY_BAND),
            "holds": PARITY_BAND[0] <= parity["point"] <= PARITY_BAND[1]}


def _b4(run: Path) -> dict[str, Any] | None:
    """The continuation's gain (counted): seq2 over Stage 1's seq on the custom mirror, along b/plain-1."""
    path = Path(run) / "count.json"
    if not path.exists():
        return None
    counts = json.loads(path.read_text())["counts"]
    a, b = counts.get("plain/seq2-t5", {}), counts.get("plain/seq-t5", {})
    if "per_prompt" not in a or "per_prompt" not in b:
        return None
    theirs = {w["id"]: w for w in b["per_prompt"]}
    pairs = [(w, theirs[w["id"]]) for w in a["per_prompt"] if w["id"] in theirs]
    out: dict[str, Any] = {"prompts": len(pairs)}
    for g in LENGTHS:
        vectors = [[float(x["walk"][str(g)][1]) for x, _ in pairs], [float(x["walk"][str(g)][0]) for x, _ in pairs],
                   [float(y["walk"][str(g)][1]) for _, y in pairs], [float(y["walk"][str(g)][0]) for _, y in pairs]]
        out[str(g)] = _bootstrap(vectors, lambda p, q, r, s: (p / q) / (r / s)) if sum(vectors[2]) else None
    return out


def _quantize_info(run: Path) -> dict[str, Any]:
    path = Path(run) / "target" / CUSTOM.replace(".gguf", "-quantize.json")
    merge = Path(run) / "target" / "merged" / "merge.json"
    if not path.exists():
        return {"holds": None, "reading": "not read: the custom file was not written"}
    q = json.loads(path.read_text())
    m = json.loads(merge.read_text()) if merge.exists() else {}
    same = bool(q["types"]["same"])
    equal = q["blocks"].get("equal_share")
    return {"holds": same and equal == 1.0, "types_same": same, "missing": q["types"]["missing"],
            "differ": q["types"]["differ"][:5], "equal_share": equal, "blocks": q["blocks"].get("blocks"),
            "bytes": q.get("bytes"), "merged": m.get("merged"),
            "relative_change": {"max": m.get("relative_change_max"), "mean": m.get("relative_change_mean")}}


def _curves(base: Path, prefix: str, wanted: Sequence[str]) -> dict[str, list[Any]]:
    path = base / "metrics.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if any(k.startswith(prefix) for k in r)]
    if not rows:
        return {}
    first, last = rows[0], rows[-1]
    return {key.split("/", 1)[1]: [first.get(key), last.get(key)] for key in sorted(last)
            if key.startswith(prefix) and any(key.split("/", 1)[1].startswith(w) for w in wanted)}


def _training(run: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sft = Path(run) / "target" / "sft"
    if (sft / "training.json").exists():
        note = json.loads((sft / "training.json").read_text())
        out["sft"] = {k: note.get(k) for k in ("step", "steps", "guarded", "hours")}
        out["sft"]["curves"] = _curves(sft, "eval/", ("nll_",))
        data = Path(run) / "target" / "sft-data" / "data.json"
        if data.exists():
            out["sft"]["data"] = {k: v for k, v in json.loads(data.read_text()).items() if k in ("train", "heldout")}
    arm = Path(run) / "train" / "seq2"
    entry: dict[str, Any] = {}
    if (arm / "final" / "training.json").exists():
        note = json.loads((arm / "final" / "training.json").read_text())
        entry.update({k: note.get(k) for k in ("step", "guarded", "hours", "horizon")})
    if (arm / "config.json").exists():
        config = json.loads((arm / "config.json").read_text())
        entry["start_exact"] = config.get("start_check", {}).get("exact")
        entry["rollouts_used"] = config.get("rollouts_used")
    entry["curves"] = _curves(arm, "eval/", ("overall_tokens_per_cycle", "hit_overall"))
    export = Path(run) / "export" / "seq2" / "export.json"
    if export.exists():
        entry["export_exact"] = json.loads(export.read_text())["check"]["exact"]
    out["seq2"] = entry
    rollouts = Path(run) / "rollouts" / "summary.json"
    if rollouts.exists():
        out["rollouts"] = json.loads(rollouts.read_text())
    return out


def read_stage2(run_dir: Path, stage0_dir: Path, stage1_dir: Path) -> dict[str, Any]:
    """Stage 2 read by its rules (``docs/e2_qat.md``, Section 6.6)."""
    run, stage0, stage1 = Path(run_dir), Path(stage0_dir), Path(stage1_dir)
    result: dict[str, Any] = {"cells": {}}
    for cell in all_cells():
        entry: dict[str, Any] = {**asdict(cell), "state": _state(run, cell.name)}
        records = _records(run, cell.name)
        if records is not None:
            entry["summary"] = cell_summary(records)
        result["cells"][cell.name] = entry
    result["b0"] = _quantize_info(run)
    fmt_path = run / "format.json"
    result["format"] = json.loads(fmt_path.read_text()) if fmt_path.exists() else {"holds": None,
                                                                                    "reading": "not read"}
    result["arm_b"] = _arm_b(run)
    result["counts"] = _counts(run)
    result["b3"] = _b3(run)
    result["b4"] = _b4(run)
    result["arm_a"] = _arm_a(run, stage1)
    sealed_meta = run / "prompts" / "sealed.meta.json"
    result["sealed"] = json.loads(sealed_meta.read_text()) if sealed_meta.exists() else None
    sources_path = run / "sealed" / "sources.json"
    if sources_path.exists():
        listed = json.loads(sources_path.read_text())
        result["sources"] = {"dry_run": listed.get("dry_run"), "standins_removed": listed.get("standins_removed", []),
                             "repos": {k: {"repo": v.get("repo"), "sha": v.get("sha"), "how": v.get("how")}
                                       for k, v in listed.get("repos", {}).items()},
                             "files": {k: len(v) for k, v in listed.get("files", {}).items()}}
    result["training"] = _training(run)
    stage0_read = stage0 / "stage0.json"
    result["stage0"] = json.loads(stage0_read.read_text())["gates"] if stage0_read.exists() else None
    models = stage0 / "models.json"
    result["dry_run"] = bool(models.exists() and json.loads(models.read_text()).get("dry_run"))
    result["verdict"] = _verdict(result)
    return result


def _verdict(result: Mapping[str, Any]) -> dict[str, Any]:
    b0, f = result["b0"].get("holds"), result["format"].get("holds")
    arm_b = result["arm_b"]
    b1 = (arm_b.get("b1") or {}).get("holds")
    b2 = (arm_b.get("b2") or {}).get("holds")
    b3 = (result.get("b3") or {}).get("holds")
    if b0 is None:
        b = "incomplete: the custom file was not written"
    elif not b0:
        b = "stop: B0 does not hold (the custom file is not the merged checkpoint at the stock file's types)"
    elif f is None:
        b = "incomplete: the format gate (F) was not read"
    elif not f:
        b = ("stop: F does not hold (the custom target does not answer in the house format, or it collapses); Arm B "
             "ended before its rollouts")
    elif None in (b1, b2, b3):
        missing = [n for n, v in (("B1", b1), ("B2", b2), ("B3", b3)) if v is None]
        b = "incomplete: " + ", ".join(missing) + " not read"
    elif b1 and b2 and b3:
        b = ("go: the custom bundle (the custom Q4_0 target with Stage 2's drafter) pays over plain decoding and beats "
             "Google's QAT assistant on it, and its export matches its mirror (B1, B2, B3)")
    else:
        failed = [n for n, v, what in (("B1", b1, "does not pay over plain decoding"),
                                       ("B2", b2, "does not beat Google's QAT assistant"),
                                       ("B3", b3, "the export's parity is outside [0.95, 1.05]")) if not v]
        b = "partial: " + "; ".join(f"{n} does not hold" for n in failed)
    arm_a = result["arm_a"]
    parts = []
    if arm_a.get("sa1"):
        parts.append("pays over plain decoding (SA1)" if arm_a["sa1"]["holds"] else "does not pay (SA1)")
    if arm_a.get("sa3"):
        parts.append("beats the float assistant's acceptance (SA3)" if arm_a["sa3"]["holds"] else
                     "does not beat the float assistant's acceptance (SA3)")
    if arm_a.get("sa2"):
        x = arm_a["sa2"]
        parts.append("beats Google's QAT assistant's speed (SA2)" if x["beats"] else
                     ("matches Google's QAT assistant's acceptance (SA2)" if x["matches"] else
                      "does not match Google's QAT assistant (SA2)"))
    a = ("Stage 1's drafter on the sealed sets: " + ", ".join(parts)) if parts else "not read"
    standins = [name for name, v in ((result.get("sources") or {}).get("repos") or {}).items()
                if "stand-in" in str(v.get("how"))]
    if standins and not result.get("dry_run"):
        a = (f"void: the sealed sources {', '.join(standins)} were the dry run's stand-ins (docs/e2_qat.md, 6.11); "
             "SA1 to SA4 are not read")
    k03 = (result.get("stage0") or {}).get("K0-3")
    label = "token-identical" if k03 else "not lossless (Stage 0's K0-3: no device configuration is token-identical)"
    return {"arm_b": b, "arm_a": a, "speed_label": label}


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------

def _state_word(x: bool | None) -> str:
    return {True: "holds", False: "**does not hold**", None: "not read"}[x]


def _drafter_lines(table: Mapping[str, Any]) -> list[str]:
    lines = ["| drafter | G | tokens/cycle | accepted/step | speed-up | exact |", "|---|---|---|---|---|---|"]
    for label, rows in table.items():
        for g, r in rows["by_g"].items():
            lines.append(f"| {label} | {g} | {_f(r['tokens_per_cycle'])} | {_f(r['accepted_per_step'])} | "
                         f"{_interval(r['speedup'])} | {r['exact']['identical']}/{r['exact']['prompts']} |")
    return lines


def _subset_lines(table: Mapping[str, Any]) -> list[str]:
    subsets = sorted({s for rows in table.values() for s in rows["by_g"][str(rows["best_g"])]["by_subset"]})
    lines = ["| drafter (best G) | " + " | ".join(subsets) + " |", "|---|" + "---|" * len(subsets)]
    for label, rows in table.items():
        cells = rows["by_g"][str(rows["best_g"])]["by_subset"]
        lines.append(f"| {label} ({rows['best_g']}) | " + " | ".join(
            f"{_f((cells.get(s) or {}).get('speedup'))} ({_f((cells.get(s) or {}).get('accepted_per_step'))})"
            for s in subsets) + " |")
    return lines


def _phrasings(side: Mapping[str, Any], rule: str) -> str:
    return (f"trained phrasings {_f(side['office_trained_phrasing'][rule])}, held-out phrasing "
            f"{_f(side['office_held_out_phrasing'][rule])}")


def format_lines(fm: Mapping[str, Any]) -> list[str]:
    """The report's lines on F1 and its diagnostics (Section 6.13)."""
    c, s, f1 = fm["sides"]["custom"], fm["sides"]["stock"], fm["f1"]
    if "house" not in f1:                                   # a format.json read before D29 (the house rule alone)
        return [f"- F1 (the house format, read before D29): the custom file {_f(f1['custom'])}, the stock file "
                f"{_f(f1['stock'])} (*measured*; at least {F1_MIN}): {_state_word(f1['holds'])}."]
    lines = [f"- F1 (D29: the office tasks' content): the custom file {_f(f1['custom'])} ({_phrasings(c, 'content')}), "
             f"the stock file {_f(f1['stock'])} ({_phrasings(s, 'content')}) (*measured*; at least {F1_MIN}): "
             f"{_state_word(f1['holds'])}. The registered rule (the house format), described: the custom file "
             f"{_f(f1['house']['custom'])} ({_phrasings(c, 'house')}), the stock file {_f(f1['house']['stock'])}.",
             "  By kind, content / house, the custom file against the stock file: " + "; ".join(
                 f"{k} {_f(c['office_by_kind'][k]['content'])}/{_f(c['office_by_kind'][k]['house'])} against "
                 f"{_f(s['office_by_kind'][k]['content'])}/{_f(s['office_by_kind'][k]['house'])}"
                 for k in c["office_by_kind"]) + "."]
    template = fm.get("template") or {}
    if "identical" in template:
        lines.append(f"- F's prompts (described): {template['identical']}/{template['prompts']} office prompts have "
                     f"the same ids under the SFT's tokenizer (the base checkpoint's) as under the measurement's.")
    survival = fm.get("survival")
    if survival and survival.get("overall"):
        o = survival["overall"]
        metadata = "the same" if survival.get("metadata") else "differ: " + ", ".join(survival["metadata_differ"])
        lines.append(f"- The fine-tune's update in the custom file (described; target/survival.json): the bfloat16 "
                     f"merge carries {_f(o['merge']['projection'])} of it (cosine {_f(o['merge']['cosine'])}, "
                     f"{_f(o['merge']['changed'], 4)} of the weights changed); the Q4_0 file against the stock file "
                     f"{_f(o['q4_0']['projection'])} (cosine {_f(o['q4_0']['cosine'])}; "
                     f"{_f(o['q4_0']['blocks_changed'], 4)} of the blocks and {_f(o['q4_0']['codes_changed'], 4)} of "
                     f"the codes differ); the update's size {_f(o['delta_rms_over_weight_rms'], 5)} of the weights' "
                     f"(root mean squares); the files' metadata {metadata}.")
    return lines


def render(result: Mapping[str, Any], run_dir: Path) -> str:
    """Stage 2 as markdown: what the author pastes back."""
    v = result["verdict"]
    dry = " (DRY RUN on tiny stand-ins: no number here is about Gemma 4)" if result.get("dry_run") else ""
    lines = [f"# E2 Track 2, Stage 2 (docs/e2_qat.md, Section 6){dry}", "", f"Run: `{run_dir}`.", "",
             f"**Arm B (the custom target):** {v['arm_b']}", "", f"**Arm A (the sealed sets):** {v['arm_a']}", "",
             f"Every speed-up below is {v['speed_label']}, measured on the L4 (llama.cpp b13002, CUDA build).", "",
             "## Readings", ""]
    b0 = result["b0"]
    if b0.get("holds") is None:
        lines.append(f"- B0: {b0.get('reading')}")
    else:
        lines.append(f"- B0 (the custom file): every tensor of the stock file at its type and shape: {b0['types_same']}; "
                     f"Q4_0 blocks identical to Q4_0 of the merged checkpoint: {_f(b0['equal_share'], 4)} of "
                     f"{b0['blocks']}; {b0['merged']} matrices merged, relative change at most "
                     f"{_f(b0['relative_change']['max'], 4)} (mean {_f(b0['relative_change']['mean'], 4)}); "
                     f"{_state_word(b0['holds'])}.")
    fm = result["format"]
    if fm.get("holds") is None:
        lines.append(f"- F: {fm.get('reading')}")
    else:
        c, s = fm["sides"]["custom"], fm["sides"]["stock"]
        lines += format_lines(fm)
        f2 = fm["f2"]
        lines.append(f"- F2 (no collapse): loops {_f(f2['loops']['custom'])} against the stock file's "
                     f"{_f(f2['loops']['stock'])}, Korean answers to IFEval-Ko {_f(f2['korean']['custom'])} against "
                     f"{_f(f2['korean']['stock'])} (margin {F2_MARGIN}): {_state_word(f2['holds'])}. Described: stops "
                     f"{_f(c['stops'])} against {_f(s['stops'])}, mean length {_f(c['mean_length'], 0)} against "
                     f"{_f(s['mean_length'], 0)} tokens; {fm['identical_to_stock']['identical']}/"
                     f"{fm['identical_to_stock']['prompts']} responses identical to the stock file's.")
    arm_b = result["arm_b"]
    if arm_b.get("b1"):
        x = arm_b["b1"]
        lines.append(f"- B1 (Stage 2's drafter pays on the custom target): at G = {x['g']} "
                     f"{_interval(x['speedup'])} over plain decoding (*measured*): {_state_word(x['holds'])}.")
    if arm_b.get("b2"):
        x = arm_b["b2"]
        lines.append(f"- B2 (it beats Google's QAT assistant there): the rate at G = {x['seq2_g']} over Google's at "
                     f"G = {x['qat_g']}: {_interval(x['rate_ratio'])} (*measured*): {_state_word(x['holds'])}. "
                     f"Accepted drafts per step at G = {GATE_G}: over Google's QAT assistant "
                     f"{_interval(x['accepted_over_qat'])}, over the float assistant "
                     f"{_interval(x['accepted_over_float'])}; Google's QAT over float "
                     f"{_interval(x['qat_over_float'])}.")
    b3 = result.get("b3")
    if b3:
        if b3.get("holds") is None:
            lines.append(f"- B3: {b3.get('reading')}")
        else:
            lines.append(f"- B3 (the export's parity): engine {_f(b3['engine'])}, mirror {_f(b3['mirror'])} accepted "
                         f"drafts per step at G = {GATE_G}, mirror over engine {_interval(b3['parity'])} (band "
                         f"{PARITY_BAND[0]} to {PARITY_BAND[1]}): {_state_word(b3['holds'])}.")
    b4 = result.get("b4")
    if b4:
        lines.append("- B4 (described, *counted* on the custom mirror): Stage 2's arm over Stage 1's, accepted drafts "
                     "per step along the custom file's plain responses: " + ", ".join(
                         f"G = {g} {_interval(b4.get(str(g)))}" for g in LENGTHS) + ".")
    arm_a = result["arm_a"] if not v["arm_a"].startswith("void") else {"plain": None, "drafters": {}}
    if v["arm_a"].startswith("void"):
        lines.append(f"- SA1 to SA4: {v['arm_a']}.")
    if arm_a.get("sa1"):
        lines.append(f"- SA1 (Stage 1's drafter pays on the sealed sets): at G = {SEALED_G} "
                     f"{_interval(arm_a['sa1']['speedup'])} over plain decoding (*measured*): "
                     f"{_state_word(arm_a['sa1']['holds'])}.")
    if arm_a.get("sa2"):
        x = arm_a["sa2"]
        lines.append(f"- SA2 (against Google's QAT assistant): rate {_interval(x['rate_ratio'])}, accepted drafts per "
                     f"step {_interval(x['accepted'])}: " + ("beats it" if x["beats"] else
                                                           "matches it" if x["matches"] else "does not match it")
                     + " (matching is an accepted ratio of at least 0.95).")
    if arm_a.get("sa3"):
        x = arm_a["sa3"]
        lines.append(f"- SA3 (against the float assistant, post-training quantised): accepted drafts per step "
                     f"{_interval(x['accepted'])}, rate {_interval(x['rate_ratio'])}: {_state_word(x['holds'])}.")
    dev = arm_a.get("development") or {}
    if dev and arm_a.get("drafters"):
        lines.append("- SA4 (described: development against sealed, at G = 2): " + "; ".join(
            f"{label} speed-up {_f(dev[label]['speedup'])} -> {_f(arm_a['drafters'][label]['best']['point'])}, "
            f"accepted per step {_f(dev[label]['accepted_per_step'])} -> "
            f"{_f(arm_a['drafters'][label]['by_g'][str(SEALED_G)]['accepted_per_step'])}"
            for label in A_DRAFTERS if label in dev and label in arm_a["drafters"]) + ".")
    for title, d, what in (("Arm B: the custom target on the office tasks and the development prompts (L4)", arm_b,
                            "the custom file"),
                           ("Arm A: the stock target on the sealed sets (L4)"
                            + (" -- void" if v["arm_a"].startswith("void") else ""), arm_a, "the stock file")):
        lines += ["", f"## {title}", ""]
        if d["plain"]:
            lines.append(f"Plain decoding of {what}: {_f(d['plain']['rate'], 1)} tok/s, "
                         f"{_f(d['plain']['ms_per_token'], 2)} ms per token (*measured*, {d['plain']['prompts']} "
                         "prompts).")
        if d.get("drift"):
            lines.append(f"Drift, plain-2 over plain-1: {_interval(d['drift'])}; plain-2 (reverse order) identical on "
                         f"{d['plain_repeat_exact']['identical']}/{d['plain_repeat_exact']['prompts']} prompts.")
        if d.get("format_run_reproduced"):
            x = d["format_run_reproduced"]
            lines.append(f"The format gate's plain run reproduced on {x['identical']}/{x['prompts']} prompts.")
        if d["drafters"]:
            lines += ["", *_drafter_lines(d["drafters"]), "",
                      "By subset, at each drafter's best G: speed-up over plain decoding (accepted drafts per step).",
                      "", *_subset_lines(d["drafters"])]
    if result["counts"]:
        lines += ["", "## Counts on the custom mirror (*counted*: float32, the CPU backend's activation rules)", "",
                  "Accepted drafts per verification step along the custom file's plain responses (`plain/...`), and "
                  "Stage 2's arm along its own G = 4 cell (`own/...`).", "", "| drafter | G=1 | G=2 | G=3 | G=4 |",
                  "|---|---|---|---|---|"]
        for key, c in result["counts"].items():
            if "per_step" in c:
                lines.append(f"| {key} | " + " | ".join(_f(c["per_step"][str(g)]) for g in LENGTHS) + " |")
            else:
                lines.append(f"| {key} | {c.get('not_run', '--')} | | | |")
    t = result["training"]
    lines += ["", "## Training", ""]
    if t.get("sft"):
        s = t["sft"]
        curves = ", ".join(f"{k} {_f(a)} -> {_f(b)}" for k, (a, b) in (s.get("curves") or {}).items())
        lines.append(f"- SFT of the target (LoRA): step {s.get('step')} of {s.get('steps')}, {_f(s.get('hours'), 2)} h, "
                     f"guard {'ended it' if s.get('guarded') else 'not reached'}; held-out NLL per token (first -> "
                     f"last): {curves}; data {s.get('data')}.")
    e = t.get("seq2", {})
    curves = ", ".join(f"{k} {_f(a)} -> {_f(b)}" for k, (a, b) in (e.get("curves") or {}).items())
    lines.append(f"- seq2: step {e.get('step')}, {_f(e.get('hours'), 2)} h, guard "
                 f"{'ended it' if e.get('guarded') else 'not reached'}; step 0 is Stage 1's export: "
                 f"{e.get('start_exact')}; the export is the trained forward pass: {e.get('export_exact')}; held-out "
                 f"curves (first -> last): {curves}")
    if t.get("rollouts"):
        s = t["rollouts"]
        lines.append(f"- rollouts of the custom file: {s['splits']['train']['rollouts']} training and "
                     f"{s['splits']['heldout']['rollouts']} held-out, {_f(s['hours'], 2)} h (*measured*), mean "
                     f"response {_f(s['splits']['train']['mean_response_tokens'], 0)} tokens, by domain "
                     f"{s['splits']['train']['by_domain']}.")
    if result.get("sources") and result["sources"]["repos"]:
        s = result["sources"]
        lines.append("- sealed sources: " + "; ".join(f"{k}: `{v['repo']}` at `{str(v['sha'])[:12]}` ({v['how']})"
                                                      for k, v in s["repos"].items())
                     + (f"; the dry run's stand-ins removed first: {len(s['standins_removed'])} files"
                        if s["standins_removed"] else "") + ".")
    if result.get("sealed"):
        lines.append("- sealed prompts: " + "; ".join(
            f"{k}: {v['taken']} taken of {v['qualifying']} qualifying ({v['rows']} rows; left out {v['left_out']})"
            for k, v in result["sealed"]["by_source"].items()) + ".")
    lines += ["", "## Cells", "", "| cell | state | prompts | tokens/cycle | rate (tok/s) |", "|---|---|---|---|---|"]
    for name, c in result["cells"].items():
        s = c.get("summary") or {}
        lines.append(f"| {name} | {c['state']} | {s.get('prompts', '--')} | {_f(s.get('tokens_per_cycle'))} | "
                     f"{_f(s.get('rate'), 1)} |")
    bundle_readme = Path(run_dir) / "bundle" / "README.md"
    lines += ["", "## The bundle (P1)", "",
              f"`{bundle_readme}` (printed by `show`)." if bundle_readme.exists() else "Not written yet."]
    return "\n".join(lines)


def show(run_dir: Path) -> str:
    run = Path(run_dir)
    report = run / "stage2.md"
    if report.exists():
        text = report.read_text()
        bundle = run / "bundle" / "README.md"
        return text + ("\n\n" + bundle.read_text() if bundle.exists() else "")
    lines = [f"{run}: stage2.md is not written yet; where the run stands:"]
    for name in ("target/sft-data/data.json", "target/sft/training.json", "target/merged/merge.json",
                 f"target/{CUSTOM.replace('.gguf', '-quantize.json')}", "target/survival.json", "format.json",
                 "rollouts/gate.json",
                 "train/seq2/final/training.json", "export/seq2/export.json", "count.json", "prompts/sealed.jsonl"):
        lines.append(f"  {name}: {'written' if (run / name).exists() else 'not yet'}")
    for cell in all_cells():
        lines.append(f"  {cell.name}: {_state(run, cell.name)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The bundle (P1)
# ---------------------------------------------------------------------------------------------

BUNDLE_FILES = (
    ("custom-Q4_0.gguf", "the custom target: Google's QAT checkpoint after Stage 2's LoRA SFT, merged, Q4_0 at the "
                         "stock file's types"),
    ("seq2-T5.gguf", "Stage 2's drafter for the custom target (T5)"),
    ("stock-Q4_0.gguf", "the stock target: Google's QAT Q4_0 file"),
    ("seq-T5.gguf", "Stage 1's drafter for the stock target (T5)"),
    ("qat-T5.gguf", "Google's QAT assistant (T5)"),
    ("float-T5.gguf", "Google's float assistant, post-training quantised (T5)"),
)


def _bundle_sources(run: Path, stage0: Path, stage1: Path) -> dict[str, Path]:
    models = _models(stage0)
    return {"custom-Q4_0.gguf": run / "target" / CUSTOM, "seq2-T5.gguf": run / "export" / "seq2" / "seq2-T5.gguf",
            "stock-Q4_0.gguf": Path(models["targets"]["qat"]),
            "seq-T5.gguf": stage1 / "export" / "seq" / "seq-T5.gguf",
            "qat-T5.gguf": Path(models["drafters"]["qat-t5"]["gguf"]),
            "float-T5.gguf": Path(models["drafters"]["float-t5"]["gguf"])}


def bundle(args: argparse.Namespace) -> dict[str, Any]:
    """``RUN/bundle``: links to the files (``files/``), their sizes and sha256 (``manifest.json``), the benchmark's
    prompts and script, and ``README.md`` with the commands for the author's machines (P1)."""
    from chat_vpa.e1_common import file_sha256

    run, stage0, stage1 = Path(args.run).resolve(), Path(args.stage0).resolve(), Path(args.stage1).resolve()
    out = run / "bundle"
    files_dir = out / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    sources_of = _bundle_sources(run, stage0, stage1)
    manifest: dict[str, Any] = {"what": "Stage 2's bundle (docs/e2_qat.md, Section 6.7)", "files": {}, "missing": []}
    for name, what in BUNDLE_FILES:
        path = sources_of[name].resolve()
        link = files_dir / name
        if not path.exists():
            manifest["missing"].append(name)
            if link.is_symlink():
                link.unlink()
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(path)
        manifest["files"][name] = {"what": what, "path": str(path), "bytes": path.stat().st_size,
                                   "sha256": file_sha256(path)}
    rows = _prompt_rows(run, "b")
    with open(out / "bench-prompts.jsonl", "w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps({"id": r["id"], "lang": r["lang"], "subset": _subset(r), "ids": r["ids"]}) + "\n")
    shutil.copyfile(Path(__file__).with_name("e2_qat_bench.py"), out / "e2_qat_bench.py")
    manifest["bench_prompts"] = {"file": "bench-prompts.jsonl", "prompts": len(rows), "sha256":
                                 file_sha256(out / "bench-prompts.jsonl")}
    manifest["llama_cpp"] = _models(stage0).get("llama_cpp")
    _write_json(out / "manifest.json", manifest)
    (out / "README.md").write_text(bundle_readme(out, manifest), encoding="utf-8")
    print(f"{out}: {len(manifest['files'])} files linked under files/, {len(manifest['missing'])} missing "
          f"({', '.join(manifest['missing']) or 'none'}); README.md has the commands", file=sys.stderr)
    return manifest


def bundle_readme(out: Path, manifest: Mapping[str, Any]) -> str:
    """The commands of P1 (macOS with Metal, a PC with CUDA or Vulkan), with this bundle's paths."""
    llama = manifest.get("llama_cpp") or {}
    tag = llama.get("tag", "b13002")
    have = manifest["files"]
    lines = ["# Stage 2's bundle (P1): the files and the commands for the author's machines", "",
             "Every speed-up of Track 2 is *not lossless* (Stage 0's K0-3); a number measured on one machine is never "
             "carried to another.", "", "| file | MiB | sha256 | what |", "|---|---|---|---|"]
    for name, entry in have.items():
        lines.append(f"| `{name}` | {entry['bytes'] / 2**20:.0f} | `{entry['sha256'][:16]}` | {entry['what']} |")
    if manifest.get("missing"):
        lines.append("")
        lines.append("Not written (the parts that make them did not finish): " + ", ".join(manifest["missing"]) + ".")
    lines += ["", "## 1. Copy the bundle (on the laptop or the PC)", "", "```bash",
              "SERVER=ylee@vpa-gpu-l4-01            # the address you ssh to",
              f"rsync -avL --progress \"$SERVER:{out}/\" ./e2-qat-bundle/     # -L copies the files the links name",
              "```", "", "Without rsync (Windows, say), one file at a time:", "", "```bash",
              "mkdir -p e2-qat-bundle/files"]
    for name, entry in have.items():
        lines.append(f"scp \"$SERVER:{entry['path']}\" e2-qat-bundle/files/{name}")
    for name in ("bench-prompts.jsonl", "e2_qat_bench.py", "manifest.json"):
        lines.append(f"scp \"$SERVER:{out / name}\" e2-qat-bundle/")
    lines += ["```", "", "Check the copies against `manifest.json` (`shasum -a 256 e2-qat-bundle/files/*` on macOS, "
              "`sha256sum` on Linux, `certutil -hashfile FILE SHA256` on Windows).", "",
              f"## 2. Build llama.cpp {tag} (the server's commit)", "", "```bash",
              "git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp", f"git checkout {tag}",
              "# macOS on Apple silicon (Metal is on by default):",
              "cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target llama-server",
              "# a PC with an NVIDIA GPU (CUDA toolkit installed):",
              "cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release -j "
              "--target llama-server",
              "# a PC with another GPU (Vulkan SDK installed):",
              "cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release -j "
              "--target llama-server",
              "cd ..", "```", "",
              "The server lands in `llama.cpp/build/bin` (`llama.cpp\\build\\bin\\Release` with Visual Studio on "
              "Windows).", "",
              "## 3. Measure (Python 3.9 or later, the standard library only; `python` or `py` on Windows)", "",
              "Each configuration is one `llama-server` with the cells' settings (one slot, flash attention off, "
              "greedy, 512 new tokens, the prompts as token ids, every layer of target and drafter on the GPU); "
              "plain decoding is run first and last, and every speed-up is over the first.", "", "```bash",
              "cd e2-qat-bundle", "BIN=../llama.cpp/build/bin", "# the custom target: Stage 2's drafter against "
              "Google's QAT assistant (Arm B's comparison)",
              "python3 e2_qat_bench.py --bin \"$BIN\" --target files/custom-Q4_0.gguf --drafter seq2=files/seq2-T5.gguf "
              "--drafter qat=files/qat-T5.gguf --g 1 2 3 --prompts bench-prompts.jsonl --out custom.json",
              "# the stock target: Stage 1's drafter against Google's QAT assistant",
              "python3 e2_qat_bench.py --bin \"$BIN\" --target files/stock-Q4_0.gguf --drafter seq=files/seq-T5.gguf "
              "--drafter qat=files/qat-T5.gguf --g 1 2 3 --prompts bench-prompts.jsonl --out stock.json",
              "# a quick look first (16 prompts, 128 new tokens):",
              "python3 e2_qat_bench.py --bin \"$BIN\" --target files/custom-Q4_0.gguf --drafter seq2=files/seq2-T5.gguf "
              "--g 2 --prompts bench-prompts.jsonl --limit 16 --n-predict 128 --out quick.json",
              "```", "",
              "Each run prints its table and writes the JSON (rates, speed-ups with paired-bootstrap intervals, "
              "accepted drafts per step, token identity with plain decoding, the machine and the build). Close "
              "other GPU work while it runs; on a laptop, keep it on power. `--fa on` measures with flash "
              "attention on (the server's cells ran with it off).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The dry run's sealed sets
# ---------------------------------------------------------------------------------------------

TINY_EN = ["Write a haiku about {}.", "Summarise why {} matters in two lines.", "Give three tips about {}.",
           "Explain {} to a new colleague."]
TINY_TOPICS = ["backups", "passwords", "meetings", "invoices", "printers", "deadlines"]
TINY_KO = "{} \uc5d0 \ub300\ud574 \uc124\uba85\ud574 \uc8fc\uc138\uc694."               # "please explain X"
TINY_KO_TOPICS = ["\ubcf4\uc548", "\ud68c\uc758", "\uc608\uc0b0", "\uacc4\uc57d", "\uad50\uc721", "\ubc31\uc5c5"]


STANDIN_MARK = "tiny stand-in (dry run)\n"


def standin_tables(rows: int = 24) -> dict[str, dict[str, Any]]:
    """The dry run's stand-ins of the three sealed sets: for each source, its files (by path under the source's
    directory) and their tables, ``rows`` rows each (KoMT-Bench: 10), in the real files' formats."""
    import pyarrow as pa

    en = [TINY_EN[i % len(TINY_EN)].format(TINY_TOPICS[i % len(TINY_TOPICS)]) + f" ({i})" for i in range(rows)]
    ko = [TINY_KO.format(TINY_KO_TOPICS[i % len(TINY_KO_TOPICS)]) + f" ({i})" for i in range(rows)]
    half = rows // 2
    return {
        "no_robots": {"data/test-00000-of-00001.parquet": pa.table(
            {"prompt": en, "prompt_id": [f"nr{i}" for i in range(rows)], "category": ["Generation"] * rows})},
        "kite": {"culturally_aware_all/test-00000-of-00001.parquet": pa.table(
                     {"instruction": ko[:half], "instruction_id_list": [["x"]] * half}),
                 "translated_and_filtered/test-00000-of-00001.parquet": pa.table(
                     {"instruction": ko[half:], "instruction_id_list": [["x"]] * (rows - half),
                      "key": [1000 + i for i in range(rows - half)]})},
        "komt": {"data/train-00000-of-00001.parquet": pa.table(
            {"question_id": list(range(10)), "category": ["writing"] * 10,
             "turns": [[ko[i], ko[i + 1]] for i in range(10)]})}}


def _is_standin(path: Path, tables: Mapping[str, Any]) -> bool:
    """A finished-download marker that the dry run wrote, or a parquet file whose table is one of ``tables``."""
    import pyarrow.parquet as pq

    if path.name == ".complete":
        return path.read_text(errors="replace") == STANDIN_MARK
    if path.suffix != ".parquet":
        return False
    try:
        table = pq.read_table(path)
    except Exception:                                            # noqa: BLE001 - an unreadable file is not a stand-in
        return False
    return any(table.equals(other) for other in tables.values())


def find_standins(assets: Path, rows: int = 24) -> list[Path]:
    """The dry run's stand-ins found under ``assets`` (by their exact content: a real file is never one)."""
    found = []
    for name, tables in standin_tables(rows).items():
        target = Path(assets) / SEALED_REPOS[name][1]
        for path in sorted({target / rel for rel in tables} | {target / ".complete"}):
            if path.is_file() and _is_standin(path, tables):
                found.append(path)
    return found


def remove_standins(assets: Path) -> list[str]:
    """Deletes the dry run's stand-ins under ``assets`` (``find_standins``) and returns their paths. The first dry run
    of Stage 2 wrote them into the real assets directory (``docs/e2_qat.md``, 6.11)."""
    found = find_standins(assets)
    for path in found:
        path.unlink()
    return [str(path) for path in found]


def tiny_sealed(assets: Path, rows: int = 24) -> dict[str, list[str]]:
    """The three sealed sets as ``standin_tables``, with finished-download markers, for the dry run (no download).
    Refused where a source's directory holds anything but these stand-ins: the dry run writes them only into a
    directory of its own (``e2_qat_stage2.sh dry``: ``DRY/assets``), never beside a real download. KITE's translated
    stand-ins carry keys from 1000, which IFEval's own keys share: the dry run's development prompts have none."""
    import pyarrow.parquet as pq

    assets = Path(assets)
    files: dict[str, list[str]] = {}
    for name, tables in standin_tables(rows).items():
        target = assets / SEALED_REPOS[name][1]
        if target.exists():
            foreign = [path for path in sorted(target.rglob("*"))
                       if path.is_file() and not _is_standin(path, tables)]
            if foreign:
                raise SystemExit(f"{target} holds files that are not the dry run's stand-ins ({foreign[0]}"
                                 f"{' and more' if len(foreign) > 1 else ''}): the stand-ins are written only into a "
                                 "directory of the dry run's own")
        files[name] = []
        for rel, table in tables.items():
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target / rel)
            files[name].append(str(target / rel))
        (target / ".complete").write_text(STANDIN_MARK)
    return files


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 2", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("base", help="the checkpoint the custom target starts from")
    s.add_argument("--stage0", type=Path, required=True)
    s = sub.add_parser("prompts", help="b.jsonl and the rollouts' prompts")
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--stage1", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--office-eval", type=int, default=OFFICE_EVAL)
    s.add_argument("--office-rollout", type=int, default=20_000)
    s.add_argument("--held-out", type=int, default=HELD_OUT)
    s = sub.add_parser("cells", help="the cells of one plan (f, b or a)")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--stage1", type=Path, required=True)
    s.add_argument("--plan", choices=sorted(PLANS), required=True)
    s.add_argument("--backend", type=Path, required=True)
    s.add_argument("--threads", type=int, default=4, help="CPU threads (the dry run's CPU build only)")
    s.add_argument("--context", type=int, default=4_096)
    s.add_argument("--n-predict", type=int, default=N_PREDICT)
    s = sub.add_parser("fmt", help="the format gate F: format.json (exit status 3 if it does not hold)")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--no-gate", action="store_true", help="read F but never stop (the dry run)")
    s = sub.add_parser("export", help="Stage 2's arm to llama.cpp's F16 and T5 files, and their mirror")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--llama", type=Path, required=True)
    s = sub.add_parser("count", help="the counts on the custom file's mirror")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--stage1", type=Path, required=True)
    s.add_argument("--device", default="auto")
    s.add_argument("--batch-size", type=int, default=4)
    s = sub.add_parser("sources", help="the sealed sets: sources.json")
    s.add_argument("--assets", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tiny", action="store_true", help="the dry run's stand-ins (no download)")
    s = sub.add_parser("standins", help="the dry run's sealed stand-ins under an assets directory (--remove: delete "
                                        "them)")
    s.add_argument("--assets", type=Path, required=True)
    s.add_argument("--remove", action="store_true")
    s = sub.add_parser("sealed", help="Arm A's prompt file (opens the sealed sets)")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--stage0", type=Path, required=True)
    s.add_argument("--stage1", type=Path, required=True)
    s.add_argument("--sources", type=Path, required=True)
    for name, text in (("read", "the rules: stage2.json and stage2.md"), ("bundle", "RUN/bundle (P1)")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--run", type=Path, required=True)
        s.add_argument("--stage0", type=Path, required=True)
        s.add_argument("--stage1", type=Path, required=True)
    s = sub.add_parser("show", help="stage2.md and the bundle's commands, or where the run stands")
    s.add_argument("--run", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "base":
        print(base_checkpoint(args.stage0))
    elif args.cmd == "prompts":
        prompts(args)
    elif args.cmd == "cells":
        cells(args)
    elif args.cmd == "fmt":
        return fmt(args)
    elif args.cmd == "export":
        from chat_vpa.e2_qat_stage1 import export_arm

        export_arm(Path(args.run), "seq2", Path(args.llama))
    elif args.cmd == "count":
        count(args)
    elif args.cmd == "sources":
        sources(args)
    elif args.cmd == "standins":
        found = remove_standins(args.assets) if args.remove else [str(p) for p in find_standins(args.assets)]
        for path in found:
            print(("removed " if args.remove else "") + path)
        print(f"{len(found)} of the dry run's stand-ins {'removed' if args.remove else 'found'} under {args.assets}",
              file=sys.stderr)
    elif args.cmd == "sealed":
        sealed(args)
    elif args.cmd == "read":
        result = read_stage2(args.run, args.stage0, args.stage1)
        _write_json(Path(args.run) / "stage2.json", result)
        text = render(result, args.run)
        (Path(args.run) / "stage2.md").write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "bundle":
        bundle(args)
    elif args.cmd == "show":
        print(show(args.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
