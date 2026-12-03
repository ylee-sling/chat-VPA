# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e1_ifeval.py -- E1's protocol run on IFEval (docs/e1.md, Section 12; confirmed by the author on 30 November 2026):
the prompts, every arm's responses scored by the seeded checker, and the readings X1 to X5.

    python -m chat_vpa.e1_ifeval prompts --input ASSETS/ifeval/instruction_following_eval/data/input_data.jsonl \\
        --out runs/e1-protocol/prompts
    python -m chat_vpa.e1_ifeval score --table runs/e1-protocol/t1-l4-fp32 --model ASSETS/models/gemma-4-E2B-it \\
        --input runs/e1-protocol/prompts/input_data.jsonl --checker ASSETS/ifeval \\
        --python ASSETS/venvs/ifeval/bin/python --nltk-data ASSETS/nltk_data --home ASSETS/home
    python -m chat_vpa.e1_ifeval read --tables runs/e1-protocol/t1-l4-fp32 runs/e1-protocol/t2-l4-bf16 \\
        runs/e1-protocol/t3-cpu-fp32 --vllm runs/e1-protocol/t4-vllm --model ASSETS/models/gemma-4-E2B-it \\
        --beside t1-l4-fp32=runs/e1-step1/measure/l4-fp32-a30 ... --out runs/e1-protocol

**IFEval is a workload and a check, never a result** (decision 1; Section 12.1). Under exact verification the
drafted arms' text is the model's own, so an arm that is token-identical with ``ar`` must score ``ar``'s numbers,
prompt by prompt; for an arm that is not (bfloat16, vLLM), the difference is measured.

``prompts`` (I1, I5). IFEval's ``input_data.jsonl`` (541 prompts), in file order, as E1's prompt files (``id`` is
``ifeval-<key>``, ``prompt`` the text): ``ifeval.jsonl`` for T1, T2 and T4, and ``ifeval-cpu.jsonl``, every tenth
prompt from the first (55), for T3; beside each, the checker's input restricted to it, its lines verbatim. The
decoders put each prompt into the model's chat template themselves (``chat_ids``: one user turn, no system prompt,
thinking off). A duplicated key or prompt text is refused: the checker matches responses to prompts by text.

``score`` (I4, C9). For every arm of a decode table (``e1_decode``'s, or ``e1_vllm``'s with its ``arms/``), the text
scored is the generated tokens before the first of the model's stop tokens (its generation configuration's, 1,
106 and 50 for E2B-it: Step 0's ``ar`` call), decoded with special tokens skipped, nothing else changed; the same
converter for every arm and runtime. The checker (google-research's ``instruction_following_eval``) runs in its
own environment, isolated (``python -I``, its checkout put on the path by hand), with ``random.seed(0)`` and
``langdetect.DetectorFactory.seed = 0`` set before it is imported: as shipped, two runs on the same responses
differ by a prompt or two (Section 2). Its random draws build the instructions from their arguments and do not
depend on the responses, and its language detector seeds itself on every call, so a prompt's result depends on its
own response only. Per arm: the four accuracies (strict and loose, prompt- and instruction-level, as the checker's
own report computes them), each prompt's result, the responses that reach the budget and the mean length.

``read`` (12.4; written before any IFEval number existed):

    X1  exactness: per table and arm, the responses token-identical with ``ar``'s (vLLM: with off-1's; off-2
        against off-1 is the drift). In a float32 table a difference is reported with the first token at which the
        responses part and the target's float32 log-probabilities of both tokens there (``e1_p2.score_parting``;
        ``--model``); "lossless" is then not said of that arm in that table.
    X2  speed: R2's rule for each drafter over ``ar``, R7's for A2 over A1 and for A3-0 over A1 and over A2 (both
        kinds of keys where the table has them), by ``e1_readings``; vLLM behind S11's drift rule.
    X3  tokens per cycle per arm, beside the development table's (``--beside``; described).
    X4  the check: an arm whose responses are all identical to the reference's must score exactly its four numbers
        and the same result on every prompt (otherwise the scoring is at fault, and X4 stops there); for an arm that
        is not identical, its strict prompt-level accuracy minus the reference's with a paired bootstrap over prompts,
        and the prompts that change from pass to fail and from fail to pass.
    X5  described: per arm, the responses that reach the budget, the mean response length, and the decode speed-up
        over the reference for the shorter and for the longer half of the prompts (by the reference's length).

Intervals are 95% paired bootstraps over prompts (10,000 resamples, seed 0, ``e0_report.paired_bootstrap``). Every
number is *measured* by the tables' runs, or *computed* from them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chat_vpa.e1_common import write_json

__all__ = ["CHECKER_DRIVER", "accuracies", "checker_rows", "compare_scores", "halves", "prompt_id", "prompt_rows",
           "read", "read_input", "render", "response_text", "run_checker", "score_table", "table_tokens"]

EVERY = 10                            # I5: every tenth prompt for the CPU table
EXPECTED = 541                        # I1: IFEval's prompts
FLOAT32 = "fp32"                      # a decode table's name for float32 (e1_common.DTYPES)

# The checker in its own environment: the seeds first (C9), then the checker's own entry point with its flags.
CHECKER_DRIVER = """\
import random
import sys
sys.path.insert(0, sys.argv[1])
import langdetect
random.seed(0)
langdetect.DetectorFactory.seed = 0
from absl import app
from instruction_following_eval import evaluation_main
sys.argv = [sys.argv[0]] + sys.argv[2:]
app.run(evaluation_main.main)
"""


# ---------------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------------

def prompt_id(key: Any) -> str:
    return f"ifeval-{key}"


def read_input(path: str | Path) -> list[dict[str, Any]]:
    """IFEval's ``input_data.jsonl``: per prompt its fields and its line verbatim (``line``)."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("key", "prompt", "instruction_id_list", "kwargs"):
                if field not in row:
                    raise ValueError(f"{path}: a line without {field!r}")
            rows.append({**row, "line": line if line.endswith("\n") else line + "\n"})
    keys, prompts = [r["key"] for r in rows], [r["prompt"] for r in rows]
    if len(set(keys)) != len(keys) or len(set(prompts)) != len(prompts):
        raise ValueError(f"{path}: a key or a prompt appears twice (the checker matches responses by prompt text)")
    return rows


def prompt_rows(rows: Sequence[dict[str, Any]], every: int = EVERY
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """All prompts, and every ``every``-th from the first (I5)."""
    if every < 1:
        raise ValueError("every must be at least 1")
    return list(rows), list(rows[::every])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_prompts(source: Path, out: Path, every: int = EVERY, expected: int | None = EXPECTED) -> dict[str, Any]:
    rows = read_input(source)
    if expected is not None and len(rows) != expected:
        raise ValueError(f"{source} holds {len(rows)} prompts, not {expected} (I1)")
    everything, subset = prompt_rows(rows, every)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, chosen in (("", everything), ("-cpu", subset)):
        prompts, inputs = out / f"ifeval{name}.jsonl", out / f"input_data{name.replace('-', '_')}.jsonl"
        with open(prompts, "w", encoding="utf-8") as handle:
            for r in chosen:
                handle.write(json.dumps({"id": prompt_id(r["key"]), "prompt": r["prompt"]}, ensure_ascii=False) + "\n")
        with open(inputs, "w", encoding="utf-8") as handle:
            handle.writelines(r["line"] for r in chosen)
        files[prompts.name], files[inputs.name] = _sha256(prompts), _sha256(inputs)
    meta = {"what": "IFEval's prompts for the protocol run (docs/e1.md, Section 12: I1, I5)", "source": str(source),
            "source_sha256": _sha256(source), "prompts": len(everything), "cpu_prompts": len(subset), "every": every,
            "sha256": files}
    write_json(out / "prompts.json", meta)
    return meta


# ---------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------

def response_text(tokens: Sequence[int], stop_ids: Sequence[int], tokenizer: Any) -> str:
    """I4: the tokens before the first stop token, decoded with special tokens skipped, nothing else changed."""
    stops = {int(s) for s in stop_ids}
    end = next((i for i, t in enumerate(tokens) if int(t) in stops), len(tokens))
    return tokenizer.decode([int(t) for t in tokens[:end]], skip_special_tokens=True)


def reached_budget(tokens: Sequence[int], stop_ids: Sequence[int], max_new_tokens: int) -> bool:
    """A response that the budget ended: no stop token, and as many tokens as the budget."""
    stops = {int(s) for s in stop_ids}
    return len(tokens) >= max_new_tokens and not any(int(t) in stops for t in tokens)


def table_tokens(table: Path) -> tuple[str, dict[str, dict[str, list[int]]], int, dict[str, Any]]:
    """A decode table's kind (``pytorch`` or ``vllm``), per arm the tokens of each prompt (in the table's order), its
    budget and its summary. A vLLM table's arms are its ``arms/<tag>`` directories."""
    table = Path(table)
    if (table / "samples.jsonl").exists():
        summary = json.loads((table / "summary.json").read_text(encoding="utf-8"))
        arms: dict[str, dict[str, list[int]]] = {name: {} for name in summary["arms"]}
        with open(table / "samples.jsonl", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    arms[r["arm"]][r["id"]] = [int(t) for t in r["tokens"]]
        return "pytorch", arms, int(summary["max_new_tokens"]), summary
    if (table / "arms").is_dir():
        arms, budgets = {}, set()
        for directory in sorted(d for d in (table / "arms").iterdir() if (d / "samples.jsonl").is_file()):
            meta = json.loads((directory / "arm.json").read_text(encoding="utf-8"))
            budgets.add(int(meta["max_new_tokens"]))
            with open(directory / "samples.jsonl", encoding="utf-8") as handle:
                arms[directory.name] = {r["id"]: [int(t) for t in r["tokens"]]
                                        for r in (json.loads(line) for line in handle if line.strip())}
        if len(budgets) != 1:
            raise ValueError(f"{table}: its arms ran with different budgets {sorted(budgets)}")
        summary_path = table / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        return "vllm", arms, budgets.pop(), summary
    raise ValueError(f"{table} is neither an e1_decode nor an e1_vllm table")


def checker_rows(rows: Sequence[dict[str, Any]], ids: Sequence[str]) -> list[dict[str, Any]]:
    """The checker's input for a table's prompts: the input's rows whose id the table has, in the input's order;
    refused if the table holds a prompt the input does not."""
    known = {prompt_id(r["key"]) for r in rows}
    stray = [i for i in ids if i not in known]
    if stray:
        raise ValueError(f"the table holds prompts that are not in the checker's input: {stray[:5]}")
    wanted = set(ids)
    return [r for r in rows if prompt_id(r["key"]) in wanted]


def run_checker(python: Path, checker: Path, nltk_data: Path, inputs: Path, responses: Path, out: Path,
                home: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """The checker on one arm's responses (``CHECKER_DRIVER``), isolated; its strict and loose results, line by
    line, and what it printed."""
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["NLTK_DATA"] = str(nltk_data)
    if home is not None:
        env.update(HOME=str(home), XDG_CACHE_HOME=str(Path(home) / ".cache"),
                   XDG_CONFIG_HOME=str(Path(home) / ".config"))
    result = subprocess.run([str(python), "-I", "-c", CHECKER_DRIVER, str(checker), f"--input_data={inputs}",
                             f"--input_response_data={responses}", f"--output_dir={out}"],
                            env=env, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-8:])
        raise RuntimeError(f"the IFEval checker failed (exit {result.returncode}):\n{tail}")
    loaded = []
    for name in ("eval_results_strict.jsonl", "eval_results_loose.jsonl"):
        with open(out / name, encoding="utf-8") as handle:
            loaded.append([json.loads(line) for line in handle if line.strip()])
    return loaded[0], loaded[1], result.stdout


def accuracies(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Prompt- and instruction-level accuracy, as the checker's report computes them."""
    if not results:
        raise ValueError("no result")
    prompts = sum(all(r["follow_instruction_list"]) for r in results) / len(results)
    total = sum(len(r["follow_instruction_list"]) for r in results)
    return {"prompt": prompts, "instruction": sum(sum(r["follow_instruction_list"]) for r in results) / total}


def score_texts(texts: dict[str, str], rows: Sequence[dict[str, Any]], python: Path, checker: Path, nltk_data: Path,
                out: Path, home: Path | None = None) -> dict[str, Any]:
    """One arm's response texts (by prompt id) through the checker: the four accuracies and each prompt's result."""
    chosen = checker_rows(rows, list(texts))
    missing = [prompt_id(r["key"]) for r in chosen if prompt_id(r["key"]) not in texts]
    if missing:                                                   # pragma: no cover - checker_rows keeps only these
        raise ValueError(f"no response for {missing[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    inputs, responses = out / "input_data.jsonl", out / "responses.jsonl"
    with open(inputs, "w", encoding="utf-8") as handle:
        handle.writelines(r["line"] for r in chosen)
    with open(responses, "w", encoding="utf-8") as handle:
        for r in chosen:
            handle.write(json.dumps({"prompt": r["prompt"], "response": texts[prompt_id(r["key"])]},
                                    ensure_ascii=False) + "\n")
    strict, loose, printed = run_checker(python, checker, nltk_data, inputs, responses, out, home)
    for kind, results in (("strict", strict), ("loose", loose)):
        if [x["prompt"] for x in results] != [r["prompt"] for r in chosen]:
            raise ValueError(f"the checker's {kind} results are not in its input's order")
    (out / "checker.txt").write_text(printed, encoding="utf-8")
    return {"prompts": len(chosen), "strict": accuracies(strict), "loose": accuracies(loose),
            "per_prompt": {prompt_id(r["key"]): {"strict": bool(s["follow_all_instructions"]),
                                                  "loose": bool(lo["follow_all_instructions"]),
                                                  "strict_list": [bool(x) for x in s["follow_instruction_list"]],
                                                  "loose_list": [bool(x) for x in lo["follow_instruction_list"]]}
                           for r, s, lo in zip(chosen, strict, loose, strict=True)}}


def score_table(table: Path, tokenizer: Any, stop_ids: Sequence[int], rows: Sequence[dict[str, Any]], python: Path,
                checker: Path, nltk_data: Path, home: Path | None = None) -> dict[str, Any]:
    """Every arm of a decode table scored (``TABLE/ifeval/<arm>/``, ``TABLE/ifeval/scores.json``)."""
    kind, arms, budget, _ = table_tokens(table)
    out = Path(table) / "ifeval"
    result: dict[str, Any] = {"what": "IFEval's four accuracies per arm, the checker seeded (docs/e1.md, Section 12: "
                                      "I4, C9, X4); a check, not a result", "table": str(table), "kind": kind,
                              "max_new_tokens": budget, "stop_ids": sorted(int(s) for s in stop_ids), "arms": {}}
    for arm, tokens in arms.items():
        texts = {i: response_text(t, stop_ids, tokenizer) for i, t in tokens.items()}
        scored = score_texts(texts, rows, python, checker, nltk_data, out / arm, home)
        scored["reached_budget"] = sum(reached_budget(t, stop_ids, budget) for t in tokens.values())
        scored["mean_tokens"] = sum(len(t) for t in tokens.values()) / len(tokens)
        result["arms"][arm] = scored
        print(f"  {arm}: strict {scored['strict']['prompt']:.4f} / {scored['strict']['instruction']:.4f}, loose "
              f"{scored['loose']['prompt']:.4f} / {scored['loose']['instruction']:.4f} on {scored['prompts']} prompts",
              file=sys.stderr, flush=True)
    write_json(out / "scores.json", result)
    return result


# ---------------------------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------------------------

def compare_scores(arm: dict[str, Any], reference: dict[str, Any], identical: bool, resamples: int = 10_000,
                   seed: int = 0) -> dict[str, Any]:
    """X4 for one arm against the reference arm of its table."""
    from chat_vpa.e0_report import paired_bootstrap

    ids = list(reference["per_prompt"])
    if list(arm["per_prompt"]) != ids:
        raise ValueError("an arm and its reference were scored on different prompts")
    if identical:
        same = arm["strict"] == reference["strict"] and arm["loose"] == reference["loose"] and all(
            arm["per_prompt"][i] == reference["per_prompt"][i] for i in ids)
        return {"identical": True, "same_scores": same,
                "reading": "the same scores, prompt by prompt" if same else
                "the responses are identical but the scores are not: the scoring is at fault, and X4 stops here"}
    a = [float(arm["per_prompt"][i]["strict"]) for i in ids]
    b = [float(reference["per_prompt"][i]["strict"]) for i in ids]
    point, low, high = paired_bootstrap([a, b], lambda x, y: x - y, resamples, seed)
    return {"identical": False, "strict_prompt_difference": {"point": point, "low": low, "high": high},
            "pass_to_fail": sum(1 for x, y in zip(a, b, strict=True) if y and not x),
            "fail_to_pass": sum(1 for x, y in zip(a, b, strict=True) if x and not y)}


def halves(lengths: dict[str, int]) -> tuple[list[str], list[str]]:
    """The prompts by the reference's response length: the shorter half (ties by the table's order) and the rest."""
    position = {i: n for n, i in enumerate(lengths)}
    order = sorted(lengths, key=lambda i: (lengths[i], position[i]))
    cut = len(order) // 2
    return order[:cut], order[cut:]


def _half_speedups(columns: dict[str, dict[str, list[float]]], ids: Sequence[str], reference: str,
                   parts: tuple[list[str], list[str]], resamples: int, seed: int) -> dict[str, Any]:
    from chat_vpa.e0_report import paired_bootstrap

    index = {i: n for n, i in enumerate(ids)}
    out: dict[str, Any] = {}
    for arm, c in columns.items():
        if arm == reference:
            continue
        row = {}
        for name, part in zip(("shorter", "longer"), parts, strict=True):
            pick = [index[i] for i in part]
            if not pick:                                          # a table of one prompt has no shorter half
                row[name] = None
                continue
            vectors = [[c["decode_tokens"][k] for k in pick], [c["decode_seconds"][k] for k in pick],
                       [columns[reference]["decode_tokens"][k] for k in pick],
                       [columns[reference]["decode_seconds"][k] for k in pick]]
            point, low, high = paired_bootstrap(vectors, lambda a, b, x, y: (a / b) / (x / y), resamples, seed)
            row[name] = {"prompts": len(pick), "point": point, "low": low, "high": high}
        out[arm] = row
    return out


def _pytorch_columns(table: Path) -> tuple[dict[str, dict[str, list[float]]], list[str], dict[str, Any]]:
    summary = json.loads((table / "summary.json").read_text(encoding="utf-8"))
    records: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in summary["arms"]}
    with open(table / "samples.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                records[r["arm"]][r["id"]] = r
    ids = list(records["ar"])
    columns = {arm: {"decode_tokens": [float(len(rows[i]["tokens"]) - rows[i]["first_tokens"]) for i in ids],
                     "decode_seconds": [float(rows[i]["seconds"] - rows[i]["first_seconds"]) for i in ids],
                     "tokens": [float(len(rows[i]["tokens"])) for i in ids]}
               for arm, rows in records.items()}
    return columns, ids, summary


def _vllm_columns(table: Path) -> tuple[dict[str, dict[str, list[float]]], list[str]]:
    columns, ids = {}, None
    for directory in sorted(d for d in (table / "arms").iterdir() if (d / "samples.jsonl").is_file()):
        with open(directory / "samples.jsonl", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if ids is None:
            ids = [r["id"] for r in rows]
        elif [r["id"] for r in rows] != ids:
            raise ValueError(f"{table}: {directory.name} covers other prompts than the first arm")
        columns[directory.name] = {"decode_tokens": [float(max(len(r["tokens"]) - 1, 0)) for r in rows],
                                   "decode_seconds": [float(r["decode_seconds"]) for r in rows],
                                   "tokens": [float(len(r["tokens"])) for r in rows]}
    return columns, ids or []


def _partings(table: Path, model_dir: Path | None, device: str, prompts: dict[str, str]) -> dict[str, Any]:
    """X1 in a float32 table: every arm's first parting from ``ar``, scored by the target in float32."""
    summary = json.loads((table / "summary.json").read_text(encoding="utf-8"))
    differing = {arm: s["first_differences"] for arm, s in summary["arms"].items()
                 if arm != "ar" and s["first_differences"]}
    if not differing:
        return {}
    _, arms, _, _ = table_tokens(table)
    out: dict[str, Any] = {arm: [] for arm in differing}
    model = tokenizer = None
    if model_dir is not None:
        import torch

        from chat_vpa.device import resolve_device
        from chat_vpa.e1_common import load_target

        target_device = resolve_device(device)
        model, tokenizer = load_target(model_dir, "fp32", target_device)
    for arm, firsts in differing.items():
        for i, index in firsts.items():
            mine, theirs = arms[arm][i], arms["ar"][i]
            row: dict[str, Any] = {"id": i, "index": index}
            if index < len(mine) and index < len(theirs) and model is not None:
                from chat_vpa.e1_common import chat_ids
                from chat_vpa.e1_p2 import classify, score_parting

                with torch.no_grad():
                    scored = score_parting(model, chat_ids(tokenizer, prompts[i]), theirs[:index], theirs[index],
                                           mine[index], target_device)
                row.update(scored, kind=classify(scored["plain_rank"], scored["speculating_rank"], scored["gap"]))
            elif index >= len(mine) or index >= len(theirs):
                row["kind"] = "one response ends where the other goes on"
            else:
                row["kind"] = "not scored (no --model)"
            out[arm].append(row)
    return out


def read(tables: Sequence[Path], vllm: Path | None = None, beside: dict[str, Path] | None = None,
         model_dir: Path | None = None, device: str = "auto", prompts_file: Path | None = None,
         resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """X1 to X5 over the protocol's tables (the module docstring)."""
    from chat_vpa.e1_common import read_prompts
    from chat_vpa.e1_readings import read_one_pass, read_pytorch, read_vllm

    prompts = {r["id"]: r["prompt"] for r in read_prompts(prompts_file)} if prompts_file else {}
    beside = beside or {}
    out: dict[str, Any] = {"what": "the protocol run read by X1 to X5 (docs/e1.md, Section 12.4); measured by the "
                                   "tables' runs, computed from them", "tables": []}
    for table in tables:
        table = Path(table)
        r = read_pytorch(table)
        one_pass = read_one_pass(table, "a30") if any(a.startswith("a30-") for a in r["r1"]) else None
        scores = json.loads((table / "ifeval" / "scores.json").read_text(encoding="utf-8"))
        columns, ids, summary = _pytorch_columns(table)
        dtype = summary["environment"].get("dtype")
        entry: dict[str, Any] = {"name": table.name, "table": str(table), "kind": "pytorch",
                                 "environment": summary["environment"], "prompts": len(ids),
                                 "max_new_tokens": summary["max_new_tokens"], "reference": "ar",
                                 "x1": r["r1"], "x2": {"r2": r["r2"], "r7": r.get("r7"),
                                                       "against": one_pass["against"] if one_pass else []},
                                 "x3": {"tokens_per_cycle": r["tokens_per_cycle"]}}
        if dtype == FLOAT32 and any(x["exact"] < x["of"] for x in r["r1"].values()):
            entry["x1_partings"] = _partings(table, model_dir, device, prompts)
        entry.update(_scores_and_lengths(scores, "ar", {a: x["exact"] == x["of"] for a, x in r["r1"].items()},
                                         columns, ids, resamples, seed))
        _beside(entry, beside.get(table.name))
        out["tables"].append(entry)
    if vllm is not None:
        vllm = Path(vllm)
        v = read_vllm(vllm)
        scores = json.loads((vllm / "ifeval" / "scores.json").read_text(encoding="utf-8"))
        columns, ids = _vllm_columns(vllm)
        identical = {a: x["same_tokens"] == x["of"] for a, x in v["r1"].items()}
        summary = json.loads((vllm / "summary.json").read_text(encoding="utf-8"))
        x1 = dict(v["r1"])
        if "off-2" in summary["arms"]:
            off = summary["arms"]["off-2"]
            identical["off-2"] = off["same_tokens"] == off["prompts"]
            x1["off-2"] = {"same_tokens": off["same_tokens"], "of": off["prompts"]}
        entry = {"name": vllm.name, "table": str(vllm), "kind": "vllm", "environment": v["environment"],
                 "prompts": len(ids), "max_new_tokens": scores["max_new_tokens"], "reference": "off-1",
                 "x1": x1, "drift": v["drift"], "x2": {"r2": v["r2"], "r7": v.get("r7"), "against": []},
                 "x3": {"tokens_per_cycle": v["tokens_per_cycle"]}}
        entry.update(_scores_and_lengths(scores, "off-1", identical, columns, ids, resamples, seed))
        _beside(entry, beside.get(vllm.name))
        out["tables"].append(entry)
    return out


def _scores_and_lengths(scores: dict[str, Any], reference: str, identical: dict[str, bool],
                        columns: dict[str, dict[str, list[float]]], ids: Sequence[str], resamples: int, seed: int
                        ) -> dict[str, Any]:
    arms = scores["arms"]
    x4 = {"accuracies": {a: {"strict": s["strict"], "loose": s["loose"]} for a, s in arms.items()}, "against": {}}
    for arm, s in arms.items():
        if arm != reference:
            x4["against"][arm] = compare_scores(s, arms[reference], identical.get(arm, False), resamples, seed)
    lengths = {i: int(columns[reference]["tokens"][n]) for n, i in enumerate(ids)}
    x5 = {"reached_budget": {a: s["reached_budget"] for a, s in arms.items()},
          "mean_tokens": {a: s["mean_tokens"] for a, s in arms.items()},
          "by_length": _half_speedups(columns, list(ids), reference, halves(lengths), resamples, seed)}
    stopped = any(not x.get("same_scores", True) for x in x4["against"].values())
    x4["stopped"] = stopped
    x4["reading"] = ("the scoring is at fault (an identical arm scored otherwise): X4 stops" if stopped else
                     "every identical arm scores as its reference, prompt by prompt")
    return {"x4": x4, "x5": x5}


def _beside(entry: dict[str, Any], development: Path | None) -> None:
    if development is None:
        return
    summary = json.loads((Path(development) / "summary.json").read_text(encoding="utf-8"))
    entry["x3"]["development"] = {"table": str(development),
                                  "tokens_per_cycle": {a: s.get("tokens_per_cycle") for a, s in summary["arms"].items()
                                                       if a in entry["x3"]["tokens_per_cycle"]}}


def _ci(x: dict[str, float] | None, digits: int = 3) -> str:
    if not x:
        return "--"
    return f"{x['point']:.{digits}f} [{x['low']:.{digits}f}, {x['high']:.{digits}f}]"


def render(r: dict[str, Any]) -> str:
    lines = ["# E1's protocol run on IFEval, read by X1 to X5 (docs/e1.md, Section 12)", "",
             "IFEval is a workload and a check of exactness, not a result (decision 1). Every number is *measured* by "
             "the tables' runs or *computed* from them; intervals are 95% paired bootstraps over prompts.", ""]
    for t in r["tables"]:
        env = t["environment"]
        where = ", ".join(str(env.get(k)) for k in ("device", "dtype", "runtime") if env.get(k)) or t["kind"]
        lines += [f"## {t['name']} ({where}; {t['prompts']} prompts x {t['max_new_tokens']} new tokens; reference "
                  f"`{t['reference']}`)", ""]
        if t["kind"] == "vllm":
            drift = t["drift"]
            ratio = ""
            if "ratio" in drift:
                interval = {"point": drift["ratio"], "low": drift["low"], "high": drift["high"]}
                ratio = f"`off-2` over `off-1` {_ci(interval)}, "
            lines.append(f"- Drift (S11): {ratio}{drift['reading']}.")
        for arm, x in t["x1"].items():
            same = x.get("exact", x.get("same_tokens"))
            lines.append(f"- X1, {arm}: {same} of {x['of']} responses token-identical with `{t['reference']}`'s.")
        for arm, rows in t.get("x1_partings", {}).items():
            for p in rows[:10]:
                extra = (f" ranks {p['plain_rank']} and {p['speculating_rank']}, gap {p['gap']:.3f} nats"
                         if "gap" in p else "")
                lines.append(f"  - {arm}, `{p['id']}`, token {p['index']}: {p['kind']}{extra}")
        for label, x in t["x2"]["r2"].items():
            speedup = _ci({"point": x["speedup"], "low": x["low"], "high": x["high"]})
            lines.append(f"- X2 (R2's rule), {label} at G = {x['best_g']}: {speedup}: {x['reading']}.")
        if t["x2"].get("r7"):
            x = t["x2"]["r7"]
            lines.append(f"- X2 (R7's rule), {x['second']} over {x['first']}: {_ci(x['ratio'])}: {x['reading']}.")
        for x in t["x2"]["against"]:
            lines.append(f"- X2 (R7's rule), a30 over {x['reference']} ({x['keys']} keys): {_ci(x['ratio'])}: "
                         f"{x['reading']}.")
        dev = t["x3"].get("development", {}).get("tokens_per_cycle", {})
        cycles = ", ".join(f"{a} {v:.2f}" + (f" (development {dev[a]:.2f})" if dev.get(a) is not None else "")
                           for a, v in t["x3"]["tokens_per_cycle"].items() if v is not None)
        lines.append(f"- X3, tokens per cycle: {cycles}.")
        lines += ["", "| arm | strict, prompt | strict, instruction | loose, prompt | loose, instruction | X4 against "
                  "the reference | reached the budget | mean tokens |", "|---|---|---|---|---|---|---|---|"]
        for arm, acc in t["x4"]["accuracies"].items():
            against = t["x4"]["against"].get(arm)
            if against is None:
                check = "(reference)"
            elif against["identical"]:
                check = against["reading"]
            elif t["x4"]["stopped"]:
                check = "not read (X4 stopped)"
            else:
                check = (f"not identical: strict prompt-level {_ci(against['strict_prompt_difference'], 4)}; "
                         f"{against['pass_to_fail']} pass to fail, {against['fail_to_pass']} fail to pass")
            lines.append(f"| {arm} | {acc['strict']['prompt']:.4f} | {acc['strict']['instruction']:.4f} | "
                         f"{acc['loose']['prompt']:.4f} | {acc['loose']['instruction']:.4f} | {check} | "
                         f"{t['x5']['reached_budget'][arm]} | {t['x5']['mean_tokens'][arm]:.1f} |")
        lines += ["", f"- X4: {t['x4']['reading']}."]
        for arm, x in t["x5"]["by_length"].items():
            lines.append(f"- X5, {arm} over `{t['reference']}` by length: shorter half {_ci(x['shorter'])}, longer "
                         f"half {_ci(x['longer'])}.")
        lines.append("")
    return "\n".join(lines)


def _load_scorer(model: Path) -> tuple[Any, list[int]]:
    from transformers import AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(str(model))
    configured = GenerationConfig.from_pretrained(str(model)).eos_token_id
    ids = [configured] if isinstance(configured, int) else list(configured or [])
    if not ids:
        raise SystemExit(f"{model}'s generation configuration names no stop token")
    return tokenizer, sorted({int(i) for i in ids})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E1's protocol run on IFEval: prompts, scores, readings",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prompts")
    q.add_argument("--input", type=Path, required=True, help="IFEval's input_data.jsonl")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--every", type=int, default=EVERY)
    q.add_argument("--expect", type=int, default=EXPECTED, help="the number of prompts the input must hold (0: any)")
    s = sub.add_parser("score")
    s.add_argument("--table", type=Path, required=True, help="an e1_decode or e1_vllm table")
    s.add_argument("--model", type=Path, required=True, help="the target: its tokenizer and stop tokens")
    s.add_argument("--input", type=Path, required=True, help="the checker's input (prompts' input_data.jsonl)")
    s.add_argument("--checker", type=Path, required=True, help="the google-research checkout")
    s.add_argument("--python", type=Path, required=True, help="the checker environment's interpreter")
    s.add_argument("--nltk-data", type=Path, required=True)
    s.add_argument("--home", type=Path, default=None, help="HOME for the checker's process")
    r = sub.add_parser("read")
    r.add_argument("--tables", type=Path, nargs="*", default=[], help="the PyTorch tables, each scored")
    r.add_argument("--vllm", type=Path, default=None, help="the vLLM table, scored")
    r.add_argument("--beside", nargs="*", default=[], metavar="NAME=DIR", help="a table's development table (X3)")
    r.add_argument("--model", type=Path, default=None, help="the target, to score partings in float32 tables (X1)")
    r.add_argument("--prompts", type=Path, default=None, help="the prompt file (to score partings)")
    r.add_argument("--device", default="auto")
    r.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if args.command == "prompts":
            meta = write_prompts(args.input, args.out, args.every, args.expect or None)
            print(f"{meta['prompts']} prompts, {meta['cpu_prompts']} for the CPU table: {args.out}")
        elif args.command == "score":
            tokenizer, stops = _load_scorer(args.model)
            result = score_table(args.table, tokenizer, stops, read_input(args.input), args.python, args.checker,
                                 args.nltk_data, args.home)
            print(f"{len(result['arms'])} arms scored: {args.table / 'ifeval' / 'scores.json'}")
        else:
            pairs = {}
            for item in args.beside:
                name, _, path = item.partition("=")
                if not path:
                    raise SystemExit(f"--beside takes NAME=DIR, not {item!r}")
                pairs[name] = Path(path)
            result = read(args.tables, args.vllm, pairs, args.model, args.device, args.prompts)
            args.out.mkdir(parents=True, exist_ok=True)
            write_json(args.out / "protocol.json", result)
            text = render(result)
            (args.out / "protocol.md").write_text(text + "\n", encoding="utf-8")
            print(text)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
