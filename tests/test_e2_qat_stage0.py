# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2 Track 2's Stage 0 (chat_vpa/e2_qat_stage0.py; docs/e2_qat.md, Section 4): the plan, the engine's accounting
of a response, the sliding window of llama.cpp, the readings of the gates on a run whose numbers are set by hand,
and the whole pipeline on tiny stand-ins with llama.cpp's CPU build (run only where E2 Track 2's setup has placed
llama.cpp: runs/assets/llama.cpp, or E2_QAT_LLAMA)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from test_e2_qat_mirror import llama_dir  # the tests' directory is on the path

from chat_vpa import e1_train
from chat_vpa.e1_train import tokens_per_cycle
from chat_vpa.e2_qat_stage0 import (
    CELLS,
    GATE_G,
    LENGTHS,
    QAT_GGUF_FILE,
    _hub_info,
    _pick_gguf,
    _subsets,
    cell_summary,
    engine_walk,
    exactness,
    llama_visibility,
    main,
    plan,
    read_stage0,
    render,
    speedup,
)


def test_plan_is_the_registered_one() -> None:
    names = [c.name for c in CELLS]
    assert len(names) == len(set(names)) == 35
    assert [c.device for c in CELLS] == sorted((c.device for c in CELLS), key=lambda d: d != "gpu")
    assert names[0] == "gpu/plain-1" and names[-1] == "cpu/synth-reject-g4" and "gpu/plain-2" in names
    assert {c.drafter for c in CELLS} == {None, "qat-t5", "float-t5", "qat-f16", "float-f16"}
    assert {c.target for c in CELLS} == {"qat", "bf16", "q4km"}
    assert {c.prompts for c in CELLS} == {"dev", "half", "synth", "cpu", "cpu-synth"}
    for device in ("gpu", "cpu"):
        assert [c.g for c in CELLS if c.device == device and c.role == "matched"] == list(LENGTHS)
    assert [c.g for c in CELLS if c.role == "float"] == list(LENGTHS)
    for c in CELLS:
        assert (c.drafter is None) == (c.g == 0) and (c.synth is None or c.drafter == "qat-t5")
    assert plan(64, 32)[0].n_predict == 64 and [c for c in plan(64, 32) if c.synth][0].n_predict == 32


def test_prompt_subsets() -> None:
    counts: dict[str, int] = {}
    for index in range(32):
        for name in _subsets(index, 32):
            counts[name] = counts.get(name, 0) + 1
    assert counts == {"dev": 32, "half": 16, "cpu": 8, "cpu-synth": 4, "synth": 8}
    assert _subsets(0, 32) == ["dev", "half", "cpu", "cpu-synth", "synth"] and _subsets(31, 32) == ["dev"]


def test_engine_walk_by_hand() -> None:
    T, F = True, False
    assert engine_walk([[T, T]] * 6, 2, 100, False) == (2, 4)     # two cycles of two drafts, a bonus each
    assert engine_walk([[T, T]] * 3, 2, 4, False) == (1, 2)       # n_gen 1, budget 4: two drafts fit
    assert engine_walk([[T, T]] * 2, 2, 3, False) == (1, 1)       # one draft fits, then the budget is reached
    assert engine_walk([[F, F]] * 3, 2, 4, False) == (2, 0)       # drafts of 2 and 1, the last token plain
    assert engine_walk([[T, T], [T, F]], 2, 100, True) == (1, 2)  # the stop token accepted as a draft
    assert engine_walk([[T, T], [T, F]], 2, 100, False) == (1, 1)  # without a stop the last token is a bonus


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_engine_walk_without_a_budget_is_e1s_count(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(50):
        hits = [[rng.random() < 0.7 for _ in range(4)] for _ in range(rng.randint(1, 40))]
        for g in LENGTHS:
            steps, accepted = engine_walk(hits, g, 10**6, False)
            cycles, tokens = tokens_per_cycle(hits, g)
            assert (steps, accepted) == (cycles, tokens - cycles)


def test_llama_visibility_is_llama_cpps_window() -> None:
    positions = torch.tensor([[3, 7, 12]])
    window = 4
    original = e1_train.visibility
    with llama_visibility():
        full, sliding = e1_train.visibility(positions, 16, window)
    assert e1_train.visibility is original
    assert full.shape == sliding.shape == (1, 1, 3, 16)
    for qi, q in enumerate([3, 7, 12]):
        for j in range(16):
            assert bool(full[0, 0, qi, j]) == (j < q)
            assert bool(sliding[0, 0, qi, j]) == (j < q and q - j < window)       # llama_hparams::is_masked_swa
    _, theirs = original(positions, 16, window)
    assert int(theirs[0, 0, 2].sum()) == window + 1 and int(sliding[0, 0, 2].sum()) == window - 1


def _record(pid: str, lang: str, n: int, ms: float, steps: int = 0, accepted: int = 0, g: int = 0,
            tokens: list[int] | None = None, call_ms: float = 1.0) -> dict:
    return {"id": pid, "lang": lang, "predicted_n": n, "predicted_ms": ms, "verify_steps": steps,
            "draft_accepted": accepted, "draft_n": steps * g, "stop_type": "limit",
            "tokens": tokens if tokens is not None else list(range(n)), "drafter_ms": call_ms * steps * g,
            "drafter_tokens": steps * g}


PROMPTS = [(f"{lang}/{i}", lang) for lang in ("en", "ko") for i in range(4)]
SPEED = {1: 1.4, 2: 1.6, 3: 1.5, 4: 1.45}            # the matched drafter's speed-up at each G
TAU = {1: 1.8, 2: 2.4, 3: 2.8, 4: 3.0}               # and its tokens per cycle


def _write_cell(run: Path, name: str, records: list[dict]) -> None:
    out = run / "cells" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "cell.json").write_text(json.dumps({"n_predict": 100}))
    (out / ".done").write_text("")


def _fake_run(run: Path, kappa: float = 0.9) -> None:
    """Every cell of the plan with numbers set by hand: plain decoding at 100 tok/s (101 tokens in 1 s), the matched
    drafter at TAU and SPEED with a drafter call of 1 ms (0.1 plain steps), the float drafter accepting kappa times
    as many drafts per step, the CPU's G = 3 parting from the plain run on one prompt."""
    for cell in CELLS:
        records = []
        for pid, lang in PROMPTS:
            if cell.drafter is None:
                records.append(_record(pid, lang, 101, 1000.0))
                continue
            g = cell.g
            tau = TAU[g] if cell.role in ("matched", "synth") else 1.0 + kappa * (TAU[g] - 1.0)
            steps = 50
            accepted = round((tau - 1.0) * steps)
            tokens = None
            if cell.name == "cpu/qat-t5-g3" and pid == "ko/1":
                tokens = list(range(101))
                tokens[40] = -1
            records.append(_record(pid, lang, 101, 1000.0 / SPEED[g], steps, accepted, g, tokens))
        _write_cell(run, cell.name, records)


def test_cell_summary_speedup_and_exactness_by_hand() -> None:
    plain = [_record("a", "en", 101, 1000.0), _record("b", "ko", 51, 1000.0)]
    cell = [_record("a", "en", 101, 500.0, 40, 40, 2), _record("b", "ko", 51, 250.0, 20, 10, 2, tokens=[0, 1, 9])]
    s = cell_summary(cell)
    assert s["tokens"] == 150 and s["ms"] == 750.0 and s["rate"] == pytest.approx(200.0)
    assert s["tokens_per_cycle"] == pytest.approx(1 + 50 / 60) and s["drafter_ms_per_call"] == pytest.approx(1.0)
    assert s["by_language"]["ko"]["tokens_per_cycle"] == pytest.approx(1.5)
    assert speedup(cell, plain)["point"] == pytest.approx((150 / 750) / (150 / 2000))
    x = exactness(cell, plain)
    assert x["prompts"] == 2 and x["identical"] == 1
    assert x["partings"] == [{"id": "b", "at": 2, "cell_length": 3, "plain_length": 51}]


def test_readings_of_a_run_set_by_hand(tmp_path: Path) -> None:
    _fake_run(tmp_path)
    result = read_stage0(tmp_path)
    gpu, cpu = result["devices"]["gpu"], result["devices"]["cpu"]
    assert gpu["plain"]["rate"] == pytest.approx(100.0) and gpu["plain"]["ms_per_token"] == pytest.approx(10.0)
    two = gpu["matched"]["2"]
    assert two["speedup"]["point"] == pytest.approx(1.6) and two["tokens_per_cycle"] == pytest.approx(2.4)
    assert two["cycle_cost"] == pytest.approx(1.5) and two["bar_15"] == pytest.approx(2.25)
    assert two["k02_ratio"] == pytest.approx(1.5 / 1.6) and two["drafter_call_cost"] == pytest.approx(0.1)
    assert gpu["matched"]["4"]["one_pass_cost"] == pytest.approx(3.0 / 1.45 - 3 * 0.1)
    assert gpu["k01"]["holds"] and gpu["k02"]["holds"] and gpu["k02"]["best_g"] == 2
    assert gpu["drift"]["point"] == pytest.approx(1.0) and gpu["k03"]["holds"]
    assert cpu["k03"]["holds"] is False and cpu["k03"]["identical_prompts"] == 31
    assert result["q3"]["kappa"] == pytest.approx(0.9) and result["q3"]["reading"] == "between"
    assert result["q3"]["by_g"]["4"]["by_language"] == {"en": pytest.approx(0.9), "ko": pytest.approx(0.9)}
    assert result["k04"]["holds"] is None and result["gates"]["verdict"].startswith("incomplete")
    # the mirror counts exactly what the engine counted for both drafters of the L4
    counts = {}
    for key in ("gpu/qat-t5", "gpu/float-t5"):
        records = [json.loads(line) for line in (tmp_path / "cells" / f"{key}-g{GATE_G}" / "records.jsonl").open()]
        walks = [{"id": r["id"], "e1": {str(g): [50, 50 + r["draft_accepted"]] for g in LENGTHS},
                  "walk": {str(g): [r["verify_steps"], r["draft_accepted"]] for g in LENGTHS}} for r in records]
        counts[key] = {"engine": {"per_prompt": walks}}
    counts["cpu/qat-t5"] = {"not_run": "cells/cpu/qat-t5-g4 is not done"}
    (tmp_path / "mirror.json").write_text(json.dumps({"counts": counts}))
    result = read_stage0(tmp_path)
    assert result["k04"]["holds"] is True
    assert result["k04"]["by_drafter"]["gpu/qat-t5"]["4"]["engine"]["parity"]["point"] == pytest.approx(1.0)
    assert result["gates"] == {"K0-1": True, "K0-2": True, "K0-3": True, "K0-4": True, "Q3": "between",
                               "verdict": "go: Stage 1's registration may be drafted"}
    text = render(result, tmp_path)
    for line in ("| K0-1 | yes |", "| K0-2 | yes |", "| K0-4 | yes |", "| Q3 | between |", "**between**"):
        assert line in text


@pytest.mark.parametrize(("kappa", "reading"), [(0.8, "big"), (0.96, "small")])
def test_q3_readings(tmp_path: Path, kappa: float, reading: str) -> None:
    _fake_run(tmp_path, kappa)
    assert read_stage0(tmp_path)["q3"]["reading"] == reading


def test_k0_2_is_not_read_on_a_drifting_gpu(tmp_path: Path) -> None:
    _fake_run(tmp_path)
    _write_cell(tmp_path, "gpu/plain-2", [_record(pid, lang, 101, 900.0) for pid, lang in PROMPTS])
    result = read_stage0(tmp_path)
    assert result["devices"]["gpu"]["drift"]["point"] == pytest.approx(1000 / 900)
    assert result["devices"]["gpu"]["k02"]["holds"] is None
    assert result["devices"]["cpu"]["k02"]["holds"] is True       # the CPU's cells have the same speed-ups
    assert result["gates"]["K0-2"] is True


@pytest.mark.skipif(llama_dir() is None, reason="llama.cpp is not set up (bash scripts/ncp/e2_qat_stage0.sh setup)")
def test_dry_run_end_to_end(tmp_path: Path) -> None:
    """Stage 0 on tiny stand-ins (the shell script's dry run, shorter): files, prompts, every cell with llama.cpp's
    CPU build standing in for both devices, the mirror on the CPU and the reading. The stand-in drafters' drafts
    depend on their token alone, so the mirror must count exactly what the engine counted."""
    llama = llama_dir()
    run = tmp_path / "stage0"
    run.mkdir()
    backend = json.loads((llama / "backend.json").read_text())
    (run / "backend.json").write_text(json.dumps({"cpu": backend["cpu"], "gpu": backend["cpu"]}))
    assert main(["models", "--tiny", "--assets", str(tmp_path / "assets"), "--llama", str(llama),
                 "--out", str(run / "models.json")]) == 0
    assert main(["prompts", "--assets", str(tmp_path / "assets"), "--models", str(run / "models.json"),
                 "--out", str(run / "prompts.jsonl")]) == 0
    for device in ("gpu", "cpu"):
        assert main(["run", "--device", device, "--backend", str(run / "backend.json"), "--run", str(run),
                     "--threads", "2", "--n-predict", "40", "--synth-predict", "24", "--context", "512"]) == 0
    assert main(["mirror", "--run", str(run), "--device", "cpu"]) == 0
    result = read_stage0(run)
    assert all(c["state"] == "done" for c in result["cells"].values())
    assert result["gates"]["K0-1"] is True
    # Exactness is read, but not asserted: whether a batched verification and a single decode choose the same token
    # at the stand-in's near ties depends on the machine's kernels. The reference itself must not depend on the
    # server's history (flash attention off): the reverse order gives the same responses.
    assert result["devices"]["gpu"]["k03"] is not None and result["devices"]["cpu"]["k03"] is not None
    repeat = result["devices"]["gpu"]["plain_repeat_exact"]
    assert repeat["identical"] == repeat["prompts"] == 16
    for key in ("gpu/qat-t5", "gpu/float-t5", "cpu/qat-t5"):
        for g in map(str, LENGTHS):
            parity = result["k04"]["by_drafter"][key][g]["engine"].get("parity")
            if parity is not None:
                assert parity["point"] == pytest.approx(1.0, abs=1e-12)
    assert result["q3"]["reading"] in ("big", "small", "between")
    text = render(result, run)
    assert "DRY RUN" in text and "## K0-4" in text


def test_hub_lookup_reads_the_commit_and_the_lfs_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Hub's answer as huggingface_hub returns it (RepoSibling, BlobLfsInfo); the id as spelt, then lower case."""
    import huggingface_hub
    from huggingface_hub.hf_api import BlobLfsInfo, RepoSibling

    asked = []

    class Info:
        id, sha, gated, private = "google/Gemma-X", "c0ffee", False, False
        siblings = [RepoSibling(rfilename="m_q4_0-it.gguf", size=10,
                                lfs=BlobLfsInfo(size=10, sha256="ab", pointer_size=1)),
                    RepoSibling(rfilename="README.md", size=3)]

    class Api:
        def __init__(self, token: str | None = None) -> None:
            pass

        def repo_info(self, repo_id: str, repo_type: str, files_metadata: bool) -> Info:
            asked.append((repo_id, repo_type, files_metadata))
            if repo_id != repo_id.lower():
                raise RuntimeError("404")
            return Info()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    hub = _hub_info("google/Gemma-X")
    assert asked == [("google/Gemma-X", "model", True), ("google/gemma-x", "model", True)]
    assert hub["found"] and hub["repo"] == "google/Gemma-X" and hub["sha"] == "c0ffee"
    assert hub["files"] == {"m_q4_0-it.gguf": {"size": 10, "sha256": "ab"}, "README.md": {"size": 3, "sha256": None}}
    assert _pick_gguf(hub["files"]) == "m_q4_0-it.gguf"
    assert _pick_gguf({QAT_GGUF_FILE: {}, "x.gguf": {}}) == QAT_GGUF_FILE
    with pytest.raises(SystemExit):
        _pick_gguf({"a-q4_0.gguf": {}, "b-q4_0.gguf": {}})
    monkeypatch.setattr(Api, "repo_info", lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("401")))
    missing = _hub_info("google/gone")
    assert not missing["found"] and len(missing["errors"]) == 1           # one spelling: the id is lower case


def test_prompts_from_the_development_pair(tmp_path: Path) -> None:
    """The real path of `prompts` without the network: E1's IFEval file, a finished download of IFEval-Ko."""
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from chat_vpa.e2_qat_stage0 import _marker, _tiny_tokenizer

    assets = tmp_path / "assets"
    ifeval = assets / "ifeval" / "instruction_following_eval" / "data" / "input_data.jsonl"
    ifeval.parent.mkdir(parents=True)
    ifeval.write_text("".join(json.dumps({"key": 1000 + i, "prompt": f"Write {i} lines."}) + "\n" for i in range(3)))
    ko = assets / "data" / "ifeval_ko"
    (ko / "data").mkdir(parents=True)
    pq.write_table(pa.table({"key": [1000, 1001, 1004], "prompt": ["\uc548\ub155", "\ube44", "\ub2e4\uc12f"]}),
                   ko / "data" / "train-00000-of-00001.parquet")
    _marker(ko, ["data/*.parquet", "README.md"]).write_text("allganize/IFEval-Ko s\n")
    _tiny_tokenizer().save_pretrained(tmp_path / "tokenizer")
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"hf_target": str(tmp_path / "tokenizer"), "repos": {"ifeval_ko": {
        "found": True, "repo": "allganize/IFEval-Ko", "sha": "s", "files": {}}}}))
    assert main(["prompts", "--assets", str(assets), "--models", str(models), "--out", str(tmp_path / "p.jsonl"),
                 "--count", "2"]) == 0
    rows = [json.loads(line) for line in (tmp_path / "p.jsonl").open(encoding="utf-8")]
    assert [r["id"] for r in rows] == ["ifeval/1000", "ifeval/1001", "ifeval-ko/1000", "ifeval-ko/1001"]
    assert [r["lang"] for r in rows] == ["en", "en", "ko", "ko"] and rows[2]["prompt"] == "\uc548\ub155"
    assert rows[0]["sets"] == ["dev", "half", "cpu", "cpu-synth", "synth"] and rows[1]["sets"] == ["dev", "synth"]
    assert all(r["ids"][0] == 2 for r in rows)                              # <bos> from the chat template
    meta = json.loads((tmp_path / "p.meta.json").read_text())
    assert meta["sources"]["ifeval_ko_download"].startswith("present") and len(meta["sources"]["ifeval"]) == 64
