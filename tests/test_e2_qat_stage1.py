# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2 Track 2's Stage 1 (docs/e2_qat.md, Section 5): the mix (chat_vpa/e2_qat_data.py), the rollout writer's
bookkeeping (e2_qat_rollouts.py), T5's arithmetic in training (e2_qat_train.py), the readings on a run whose numbers
are set by hand (e2_qat_stage1.py), and the whole pipeline on tiny stand-ins with llama.cpp's CPU build (run only
where E2 Track 2's setup has placed llama.cpp)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch
from test_e2_qat_mirror import llama_dir  # the tests' directory is on the path
from test_e2_qat_stage0 import _record, _write_cell
from torch.nn.utils import parametrize

from chat_vpa import e1_train
from chat_vpa.e2_qat_data import (
    DOMAINS,
    KO_DIRECTIVES,
    LANGUAGE,
    SHARES,
    build_mix,
    directive_for,
    interleave,
    kullm_prompts,
    load_source,
    normalise,
)
from chat_vpa.e2_qat_quant import q4_0_dequantize, q4_0_quantize, q8_0_input
from chat_vpa.e2_qat_rollouts import (
    ChunkWriter,
    done_numbers,
    rollout_record,
    run_requests,
    spent_seconds,
    summarize,
)
from chat_vpa.e2_qat_stage1 import CELLS, U4_MARGIN, plan, read_stage1, recovery, render
from chat_vpa.e2_qat_train import (
    RoundF16,
    T5Table,
    arm_config,
    horizon,
    quantisation_aware,
    start_check,
    t5_arithmetic,
    unquantise,
)

# ---------------------------------------------------------------------------------------------
# The mix
# ---------------------------------------------------------------------------------------------


def test_registered_shares() -> None:
    assert sum(SHARES.values()) == pytest.approx(1.0)
    english = sum(v for k, v in SHARES.items() if k.startswith("en-"))
    korean = sum(v for k, v in SHARES.items() if k.startswith("ko-"))
    assert english == pytest.approx(0.45) and korean == pytest.approx(0.45)
    assert SHARES["directive-en"] + SHARES["directive-ko"] == pytest.approx(0.10)
    assert [SHARES[f"en-{d}"] / english for d in ("chat", "instruction", "code")] == pytest.approx([0.4, 0.3, 0.3])
    assert set(DOMAINS) == set(SHARES) and {s for ss in DOMAINS.values() for s in ss} == set(LANGUAGE)
    assert all(not any(ord(c) > 127 and not 0xAC00 <= ord(c) <= 0xD7A3 for c in d) for d in KO_DIRECTIVES)


def test_interleave_holds_the_shares_in_every_prefix() -> None:
    names = list(interleave(SHARES, 2_000, lambda d: True))
    for n in (50, 333, 2_000):
        prefix = names[:n]
        for domain, share in SHARES.items():
            assert abs(prefix.count(domain) - share * n) <= 1.0 + 1e-9, (n, domain)
    # a domain that runs out leaves the others in their proportions
    stop = {"en-code": 100}
    seen = {"en-code": 0}

    def available(domain: str) -> bool:
        return domain not in stop or seen[domain] < stop[domain]

    taken = []
    for d in interleave(SHARES, 3_000, available):
        taken.append(d)
        if d in seen:
            seen[d] += 1
    assert taken.count("en-code") == 100
    rest = taken[-1_000:]
    assert rest.count("ko-kullm") / rest.count("en-chat") == pytest.approx(0.225 / 0.18, rel=0.05)


def _rows(prefix: str, count: int) -> list[tuple[str, str]]:
    return [(f"{prefix}/{i}", f"{prefix} prompt {i}") for i in range(count)]


def test_load_source_filters_and_orders_by_its_seed() -> None:
    rows = _rows("dolly", 30) + [("dolly/30", "   "), ("dolly/31", "x" * 4_001), ("dolly/32", "Write  2 lines.")]
    kept, counts = load_source("dolly", rows, {normalise("Write 2 lines.")})
    assert counts == {"rows": 33, "blank": 1, "too_long": 1, "dev": 1, "qualifying": 30}
    assert sorted(kept) == sorted(_rows("dolly", 30)) and kept != _rows("dolly", 30)
    again, _ = load_source("dolly", list(reversed(rows)), set())
    assert [k for k in again if k[0] != "dolly/32"] != kept          # the order is a permutation of the file's order
    same, _ = load_source("dolly", rows, {normalise("Write 2 lines.")})
    assert same == kept                                              # and the same for the same file
    korean, counts = load_source("kullm", [("kullm/0", "\uac00" * 2_001), ("kullm/1", "\uac00" * 2_000)], set())
    assert counts["too_long"] == 1 and len(korean) == 1


def test_build_mix_takes_each_domains_sources_in_turn() -> None:
    sources = {name: _rows(name, 400) for name in LANGUAGE}
    rows, info = build_mix(sources, 1_000)
    assert info["count"] == 1_000 and info["by_language"] == {"en": 500, "ko": 500}
    assert info["by_domain"]["directive-en"] == 50 and info["with_directive"] == 100
    ids = [r["source_id"] for r in rows]
    assert len(set(ids)) == len(ids)                                 # every row of a source is taken once
    directive = [r for r in rows if r["domain"] == "directive-en"]
    assert [r["source"] for r in directive[:6]] == ["ultrachat", "dolly", "code_alpaca"] * 2
    assert all(r["prompt"].endswith(r["directive"]) for r in directive)
    korean = [r for r in rows if r["domain"] == "directive-ko"]
    assert [r["source"] for r in korean[:4]] == ["kocommercial", "kullm"] * 2
    assert korean[0]["directive"] == KO_DIRECTIVES[0] and korean[1]["directive"] == KO_DIRECTIVES[1]
    assert directive_for("directive-en", "code_alpaca", 0).startswith("Return only the code")
    assert directive_for("en-chat", "ultrachat", 0) is None
    assert info["taken"]["ultrachat"] == sum(r["source"] == "ultrachat" for r in rows)
    # a missing source leaves its domains out, the rest in proportion
    rows, info = build_mix({k: v for k, v in sources.items() if k != "kullm"}, 500)
    assert info["by_domain"]["ko-kullm"] == 0 and info["missing_sources"] == ["kullm"]
    assert all(r["source"] != "kullm" for r in rows)


def test_kullm_without_dolly(tmp_path: Path) -> None:
    path = tmp_path / "kullm-v2.jsonl"
    rows = [{"id": f"{o}_{i}", "instruction": f"q{i}", "input": "ctx" if o == "vicuna" else "", "output": "a"}
            for i, o in enumerate(["alpaca", "dolly", "vicuna", "dolly", "alpaca"])]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    reader = kullm_prompts(path)
    assert list(reader) == [("kullm/0", "q0"), ("kullm/2", "q2\n\nctx"), ("kullm/4", "q4")]
    assert reader.skipped == 2 and reader.origins == {"alpaca": 2, "dolly": 2, "vicuna": 1}


# ---------------------------------------------------------------------------------------------
# The rollout writer
# ---------------------------------------------------------------------------------------------


def test_rollout_record_splits_the_stop_token() -> None:
    row = {"id": "x", "number": 3, "domain": "en-chat", "lang": "en", "source_id": "s"}
    stopped = rollout_record(row, [2, 5], {"tokens": [7, 8, 106], "stop_type": "eos"})
    assert stopped["response_ids"] == [7, 8] and stopped["stop_id"] == 106 and stopped["prompt_ids"] == [2, 5]
    budget = rollout_record(row, [2, 5], {"tokens": [7, 8, 9], "stop_type": "limit"})
    assert budget["response_ids"] == [7, 8, 9] and budget["stop_id"] is None
    records, _ = e1_train.prepare([stopped, budget])
    assert [r["ids"] for r in records] == [[2, 5, 7, 8, 106], [2, 5, 7, 8, 9]]


def test_run_requests_order_retry_and_deadline() -> None:
    calls: dict[int, int] = {}

    def request(index: int) -> dict:
        calls[index] = calls.get(index, 0) + 1
        if index == 3 and calls[index] == 1:
            raise ConnectionError("once")
        if index == 5:
            raise ConnectionError("always")
        return {"index": index}

    seen: list[tuple[int, object, object]] = []
    counts = run_requests(8, request, 3, None, lambda i, r, e: seen.append((i, r, e)))
    assert counts == {"finished": 7, "failed": 1, "started": 8}
    assert calls[3] == 2 and calls[5] == 2 and sorted(i for i, _, _ in seen) == list(range(8))
    assert [e for i, _, e in seen if i == 5][0].startswith("ConnectionError")
    late: list[int] = []
    counts = run_requests(8, lambda i: {"i": i}, 2, time.monotonic() - 1.0, lambda i, r, e: late.append(i))
    assert counts["started"] == 0 and late == []                      # nothing starts after the deadline


def test_chunk_writer_resume_and_summary(tmp_path: Path) -> None:
    out = tmp_path / "rollouts"
    writer = ChunkWriter(out / "train", 2, lambda ids: "t")
    for n in (4, 1, 0):
        writer.add({"id": f"p{n}", "number": n, "lang": "en" if n else "ko", "domain": "d", "prompt_ids": [2],
                    "response_ids": [5, 6], "stop_id": None if n else 1})
    writer.flush()
    assert writer.written == 3 and done_numbers(out / "train") == {0, 1, 4}
    first = [json.loads(line) for line in (out / "train" / "chunk-00000.jsonl").open()]
    assert [r["number"] for r in first] == [1, 4] and first[0]["text"] == "t"
    assert spent_seconds(out) >= 0.0 and ChunkWriter(out / "train", 2, str).index == 2
    s = summarize(out)["splits"]["train"]
    assert s["rollouts"] == 3 and s["budget_stops"] == 2 and s["by_language"] == {"en": 2, "ko": 1}


# ---------------------------------------------------------------------------------------------
# T5's arithmetic in training
# ---------------------------------------------------------------------------------------------


def _drafter(seed: int = 0):
    import transformers

    text = transformers.Gemma4TextConfig(
        vocab_size=320, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, global_head_dim=32, sliding_window=512,
        layer_types=["sliding_attention", "full_attention"], final_logit_softcapping=None,
        vocab_size_per_layer_input=0, hidden_size_per_layer_input=0, num_kv_shared_layers=2,
        use_double_wide_mlp=False, max_position_embeddings=2048)
    torch.manual_seed(seed)
    model = transformers.Gemma4AssistantForCausalLM(transformers.Gemma4AssistantConfig(text_config=text,
                                                                                       backbone_hidden_size=64))
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.3)
    return model


def _types(model) -> dict[str, str]:
    return {name: ("Q4_0" if name == "lm_head" else "F16") for name, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)}


def test_rounding_modules_are_t5s_values_and_pass_gradients_through() -> None:
    w = (torch.randn(8, 64, dtype=torch.float64) * 0.7).float().requires_grad_()
    assert torch.equal(RoundF16()(w), w.detach().half().float())
    t5 = T5Table()(w)
    assert torch.equal(t5, q4_0_dequantize(*q4_0_quantize(w.detach().half().float())))
    (t5 * torch.arange(64.0)).sum().backward()
    assert torch.equal(w.grad, torch.arange(64.0).expand(8, 64))


def test_quantisation_aware_keeps_the_tie_and_trains_the_table() -> None:
    model = _drafter()
    table = model.model.embed_tokens.weight
    before = table.detach().clone()
    done = quantisation_aware(model, _types(model))
    assert "lm_head" in done and "pre_projection" in done and len(done) == len(_types(model))
    assert parametrize.is_parametrized(model.lm_head, "weight")
    assert model.lm_head.parametrizations.weight.original is table           # one parameter, as before
    assert sum(p is table for p in model.parameters()) == 1
    assert torch.equal(model.lm_head.weight, q4_0_dequantize(*q4_0_quantize(before.half().float())))
    assert torch.equal(model.model.embed_tokens.weight, before)               # the lookup stays the float table
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    hidden = torch.randn(5, 32)
    loss = torch.nn.functional.cross_entropy(hidden @ model.lm_head.weight.t(), torch.tensor([1, 2, 3, 4, 5]))
    loss.backward()
    optimizer.step()
    assert not torch.equal(table.detach(), before)
    unquantise(model)
    assert not parametrize.is_parametrized(model.lm_head) and model.lm_head.weight is model.model.embed_tokens.weight


def test_start_check_finds_exactly_the_weights_that_differ() -> None:
    model = _drafter()
    mirrored = _drafter()
    with torch.no_grad():
        mirrored.load_state_dict(model.state_dict())
        for name, module in mirrored.named_modules():
            if isinstance(module, torch.nn.Linear) and name != "lm_head":
                module.weight.copy_(module.weight.half().float())
        table = mirrored.model.embed_tokens.weight
        table.copy_(q4_0_dequantize(*q4_0_quantize(table.half().float())))
    quantisation_aware(model, _types(model))
    check = start_check(model, mirrored)
    assert check["exact"] and check["compared"] == len(list(model.parameters()))
    with torch.no_grad():
        mirrored.post_projection.weight[0, 0] += 1.0
    check = start_check(model, mirrored)
    assert [d["name"] for d in check["differ"]] == ["post_projection.weight"]


def test_t5_arithmetic_wraps_the_output_products_and_restores_them() -> None:
    model = _drafter()
    types = _types(model)
    original_ce, original_choices = e1_train.vocab_cross_entropy, e1_train.drafter_choices
    hidden = torch.randn(6, 32)
    targets = torch.tensor([3, 1, 4, 1, 5, 9])
    weight = torch.randn(320, 32)
    with t5_arithmetic(model, types) as counts:
        assert e1_train.vocab_cross_entropy is not original_ce
        got = e1_train.vocab_cross_entropy(hidden, weight, targets, 4)
        model.pre_projection(torch.randn(2, 128))
    expected = torch.nn.functional.cross_entropy(q8_0_input(hidden) @ weight.t(), targets, reduction="sum")
    assert torch.allclose(got, expected, rtol=1e-6, atol=1e-6)
    assert counts.get("f16", 0) == 1
    assert e1_train.vocab_cross_entropy is original_ce and e1_train.drafter_choices is original_choices


def test_horizon_and_arm_config() -> None:
    h = horizon({"seconds_per_step": 2.0, "evaluation_seconds": 90.0}, 3.0, 30_000, 16, 4.0)
    assert h["steps_by_time"] == int((3 * 3600 * 0.9 - 4 * 90) // 2.0) and h["steps"] == h["steps_by_time"]
    h = horizon({"seconds_per_step": 0.5}, 3.0, 1_000, 16, 2.0)
    assert h["steps"] == h["steps_by_epochs"] == 125
    with pytest.raises(SystemExit):
        horizon({"seconds_per_step": None}, 3.0, 10, 16, 1.0)
    seq, one = arm_config("seq", 900), arm_config("onepass", 900)
    assert (seq.arm, seq.depths, seq.cluster_weight, seq.eval_depths) == ("a2", 4, 0.0, 4)
    assert (one.arm, one.slots, one.slot_input, one.cluster_weight) == ("a3-0", 4, "add", 0.0)
    assert seq.eval_every == 300 and seq.batch == one.batch == 16 and seq.lr == one.lr == 1e-4


# ---------------------------------------------------------------------------------------------
# The readings on a run set by hand
# ---------------------------------------------------------------------------------------------

PROMPTS = [(f"{lang}/{i}", lang) for lang in ("en", "ko") for i in range(4)]
SPEED = {"qat": {1: 1.3, 2: 1.4, 3: 1.35, 4: 1.3}, "float": {1: 1.2, 2: 1.25, 3: 1.2, 4: 1.15},
         "seq": {1: 1.32, 2: 1.45, 3: 1.4, 4: 1.35}}
PER_STEP = {"qat": 1.0, "float": 0.76, "seq": 0.94}          # accepted drafts per step at every G


def _fake_stage1(run: Path, per_step: dict[str, float] = PER_STEP) -> None:
    """Every cell with numbers set by hand: plain at 100 tok/s, each drafter at SPEED with per_step accepted drafts
    per step (50 steps), a drafter call of 1 ms (0.1 plain steps)."""
    for cell in CELLS:
        label = cell.drafter.split("-")[0] if cell.drafter else None
        records = []
        for pid, lang in PROMPTS:
            if label is None:
                records.append(_record(pid, lang, 101, 1000.0))
            else:
                records.append(_record(pid, lang, 101, 1000.0 / SPEED[label][cell.g], 50,
                                       round(per_step[label] * 50), cell.g))
        _write_cell(run, cell.name, records)


def _counts(run: Path, tau_one: float) -> None:
    walks = [{"id": pid, "e1": {}, "walk": {str(g): [100, round((tau_one - 1) * 100)] for g in range(1, 5)}}
             for pid, _ in PROMPTS]
    seq = [{"id": pid, "e1": {}, "walk": {str(g): [100, 94] for g in range(1, 5)}} for pid, _ in PROMPTS]
    (run / "count.json").write_text(json.dumps({"counts": {
        "plain/onepass-t5": {"per_prompt": walks, "prompts": 8}, "plain/seq-t5": {"per_prompt": seq, "prompts": 8},
        "own/seq-t5": {"per_prompt": seq, "prompts": 8}}}))


def test_plan_is_the_registered_one() -> None:
    names = [c.name for c in CELLS]
    assert len(names) == len(set(names)) == 23 and names[0] == "gpu/plain-1" and names[13] == "gpu/plain-2"
    assert {c.drafter for c in CELLS} == {None, "qat-t5", "float-t5", "seq-t5"}
    assert [c.g for c in CELLS if c.device == "cpu" and c.drafter == "seq-t5"] == [1, 2, 3, 4]
    assert all(c.n_predict == 512 for c in CELLS) and plan(64)[0].n_predict == 64
    assert not any(c.drafter == "float-t5" for c in CELLS if c.device == "cpu")


def test_recovery_by_hand() -> None:
    assert recovery(94, 100, 76, 100, 100, 100) == pytest.approx(0.75)
    assert recovery(76, 100, 76, 100, 100, 100) == pytest.approx(0.0)


def test_readings_of_a_run_set_by_hand(tmp_path: Path) -> None:
    _fake_stage1(tmp_path)
    _counts(tmp_path, tau_one=2.0)
    result = read_stage1(tmp_path, tmp_path / "no-stage0")
    assert result["u1"]["holds"] is True and result["u1"]["seq_over_float"]["point"] == pytest.approx(0.94 / 0.76)
    u2 = result["u2"]
    assert u2["recovery"]["point"] == pytest.approx(0.75) and u2["matches"] is False
    assert u2["seq_over_qat"]["point"] == pytest.approx(0.94)
    gpu = result["devices"]["gpu"]
    assert gpu["drafters"]["seq"]["best_g"] == 2 and gpu["u3"]["rate_ratio"]["point"] == pytest.approx(1.45 / 1.4)
    one = result["u4"]["by_device"]["gpu"]
    # one-pass at G: tau 2.0 over c(G) - (G - 1) x 0.1, c(G) = 1.94 / speed-up(G)
    expected = {g: 2.0 / (1.94 / SPEED["seq"][g] - (g - 1) * 0.1) for g in range(1, 5)}
    best = max(expected, key=expected.get)
    assert one["best_g"] == best and one["predicted"] == pytest.approx(expected[best], rel=1e-9)
    assert one["ratio"] == pytest.approx(expected[best] / 1.45, rel=1e-9) and one["holds"] == (
        expected[best] / 1.45 >= U4_MARGIN)
    assert one["by_g"]["2"]["seq_predicted"] == pytest.approx(1.45, rel=1e-9)     # the model reproduces the cell
    assert result["verdict"]["stage2"].startswith("go") and "built" in result["verdict"]["patch"]
    assert result["parity"]["parity"]["point"] == pytest.approx(1.0)
    text = render(result, tmp_path)
    for line in ("**Stage 2:** go", "- U1 (the arm beats its start)", "- U4 (L4)", "| seq | 2 |", "## Training"):
        assert line in text


@pytest.mark.parametrize(("seq", "verdict"), [(0.70, "stop"), (0.80, "partial"), (1.02, "go")])
def test_stage2_verdicts(tmp_path: Path, seq: float, verdict: str) -> None:
    _fake_stage1(tmp_path, {**PER_STEP, "seq": seq})
    _counts(tmp_path, tau_one=1.2)
    result = read_stage1(tmp_path, tmp_path / "no-stage0")
    assert result["verdict"]["stage2"].startswith(verdict)
    if seq > 1.0:
        assert result["u2"]["matches"] is True
    assert result["u4"]["holds"] is False and "not met" in result["verdict"]["patch"]


# ---------------------------------------------------------------------------------------------
# The whole pipeline on stand-ins
# ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(llama_dir() is None, reason="llama.cpp is not set up (bash scripts/ncp/e2_qat_stage0.sh setup)")
def test_dry_run_end_to_end(tmp_path: Path) -> None:
    """Stage 1 on tiny stand-ins (the shell script's dry run, shorter): Stage 0's files and prompts, the five sources,
    the mix, the rollouts with llama.cpp's CPU build, a timing run and a short run of each arm on the CPU, both
    exports (each must be exactly the trained forward pass), the cells, the counts and the reading."""
    from chat_vpa import e2_qat_data, e2_qat_rollouts, e2_qat_stage0, e2_qat_stage1, e2_qat_train

    llama = llama_dir()
    stage0, run = tmp_path / "stage0", tmp_path / "stage1"
    stage0.mkdir()
    cpu = json.loads((llama / "backend.json").read_text())["cpu"]
    (stage0 / "backend.json").write_text(json.dumps({"cpu": cpu, "gpu": cpu}))
    assert e2_qat_stage0.main(["models", "--tiny", "--assets", str(tmp_path / "assets"), "--llama", str(llama),
                               "--out", str(stage0 / "models.json")]) == 0
    assert e2_qat_stage0.main(["prompts", "--assets", str(tmp_path / "assets"), "--models",
                               str(stage0 / "models.json"), "--out", str(stage0 / "prompts.jsonl")]) == 0
    assert e2_qat_stage1.main(["tiny-sources", "--out", str(run / "sources")]) == 0
    assert e2_qat_data.main(["prompts", "--data", str(run / "sources" / "data.json"), "--count", "64",
                             "--held-out", "8", "--out", str(run / "prompts")]) == 0
    assert e2_qat_rollouts.main(["write", "--prompts", str(run / "prompts"), "--models", str(stage0 / "models.json"),
                                 "--backend", str(stage0 / "backend.json"), "--out", str(run / "rollouts"),
                                 "--parallel", "4", "--context", "1024", "--n-predict", "32", "--chunk", "16",
                                 "--threads", "2", "--min-train", "32"]) == 0
    for arm in ("seq", "onepass"):
        common = ["--arm", arm, "--stage0", str(stage0), "--rollouts", str(run / "rollouts"), "--start",
                  str(run / "train" / "start"), "--target-dtype", "fp32", "--device", "cpu"]
        assert e2_qat_train.main([*common, "--run", str(run / "train" / arm / "timing"), "--timing", "11"]) == 0
        assert e2_qat_train.main([*common, "--run", str(run / "train" / arm), "--timing-from",
                                  str(run / "train" / arm / "timing"), "--hours", "0.01", "--max-epochs", "1"]) == 0
        assert e2_qat_stage1.main(["export", "--run", str(run), "--arm", arm, "--llama", str(llama)]) == 0
    for device in ("gpu", "cpu"):
        assert e2_qat_stage1.main(["cells", "--run", str(run), "--stage0", str(stage0), "--device", device,
                                   "--backend", str(stage0 / "backend.json"), "--threads", "2", "--context", "512",
                                   "--n-predict", "24"]) == 0
    assert e2_qat_stage1.main(["count", "--run", str(run), "--stage0", str(stage0), "--device", "cpu"]) == 0
    assert e2_qat_stage1.main(["read", "--run", str(run), "--stage0", str(stage0)]) == 0
    result = json.loads((run / "stage1.json").read_text())
    assert all(c["state"] == "done" for c in result["cells"].values())
    for arm in ("seq", "onepass"):
        assert result["training"][arm]["start_exact"] is True and result["training"][arm]["export_exact"] is True
    assert all("per_step" in c for c in result["counts"].values())
    assert result["u1"]["holds"] is not None and result["u4"]["holds"] is not None
    # the one-pass count went through the realiser: its slots, not the drafter's depths
    one = json.loads((run / "count.json").read_text())["counts"]["plain/onepass-t5"]
    assert one["realiser"].endswith("final") and len(one["hit_rate"]) == 4
    assert "DRY RUN" in (run / "stage1.md").read_text()
