# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2 end to end on the tiny Gemma 4, through the commands the overnight script runs: the rollouts, a short
training run, its resumption, the count, the decoding loop and Stage 0. CPU, float32, fixed seeds.

What is checked against something else than the code under test: every verified arm against the model's own greedy
``generate``; the count's walk against the decoding loop's passes; a resumed run against an uninterrupted one;
Stage 0's costs and gates against hand-made records."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4ForConditionalGeneration"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4", allow_module_level=True)

from test_e2_drafter import write_tiny  # noqa: E402

from chat_vpa import e2_count, e2_data, e2_decode, e2_stage0, e2_train  # noqa: E402
from chat_vpa.e1_common import chat_ids, load_target, read_prompts  # noqa: E402
from chat_vpa.e1_decode import Arm, decode_once  # noqa: E402
from chat_vpa.e2_count import all_anchor_drafts, hits_table, walk  # noqa: E402
from chat_vpa.e2_drafter import load_drafter  # noqa: E402

SHAPE = ["block_size=6", "num_layers=2", "num_heads=4", "taps=3", "max_tokens=400", "max_sequences=6", "max_anchors=12",
         "pool=12", "loss_chunk=64", "eval_every=60", "eval_examples=6", "eval_batches=2", "save_every=40",
         "warmup_steps=10", "lr=3e-3", "probe_steps=8"]
CPU = ["--device", "cpu", "--dtype", "fp32"]


def _train(root: Path, run: str, *extra: str) -> int:
    return e2_train.main(["--model", str(root / "model"), "--rollouts", str(root / "rollouts/train"), "--held-out",
                          str(root / "rollouts/heldout"), "--run", str(root / run), "--set", *SHAPE, *CPU, *extra])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = write_tiny(tmp_path_factory.mktemp("e2pipe"), prompts=6)
    subjects = ["rivers", "numbers", "colours", "letters", "planets", "metals", "birds", "tools"]
    for name, count in (("train", 32), ("heldout", 8)):
        with open(root / f"{name}.jsonl", "w", encoding="utf-8") as handle:
            for i in range(count):
                domain = ("chat", "instruction", "code")[i % 3]
                handle.write(json.dumps({"id": f"e2-{name}/{domain}/{i}", "number": i, "domain": domain,
                                         "prompt": f"List {i % 5 + 2} {subjects[i % 8]}, then say {subjects[(i + 3) % 8]}."}) + "\n")
        assert e2_data.main(["rollouts", "--model", str(root / "model"), "--prompts", str(root / f"{name}.jsonl"),
                             "--segment", "14", "--segments", "2", "--chunk", "12", "--batch-size", "5", "--out",
                             str(root / "rollouts" / name), *CPU]) == 0
    assert e2_data.main(["rollouts", "--model", str(root / "model"), "--prompts", str(root / "prompts.jsonl"), "--segment",
                         "14", "--segments", "2", "--chunk", "12", "--batch-size", "5", "--out", str(root / "rollouts/dev"),
                         *CPU]) == 0
    assert _train(root, "run", "--steps", "160", "--dev-rollouts", str(root / "rollouts/dev")) == 0
    return root


def test_the_rollouts_are_the_models_own_greedy_responses(world):
    from chat_vpa.e1_rollouts import read_rollouts

    model, tokenizer = load_target(world / "model", "fp32", torch.device("cpu"))
    records = list(read_rollouts(world / "rollouts/dev"))
    summary = json.loads((world / "rollouts/dev/summary.json").read_text())
    assert summary["rollouts"] == 6 and summary["max_new_tokens"] == 28 and summary["reason"] == "all chunks are written"
    for row, record in zip(read_prompts(world / "prompts.jsonl"), records, strict=True):
        ids = chat_ids(tokenizer, row["prompt"])
        alone = decode_once(model, None, torch.tensor([ids]), Arm("ar"), 28)["tokens"]
        written = record["response_ids"] + ([] if record["stop_id"] is None else [record["stop_id"]])
        assert record["prompt_ids"] == ids and written == alone      # two stages, in batches: the same tokens in float32
    # K1-1's exit status: fewer rollouts than asked for (everything is written already, so nothing is generated).
    assert e2_data.main(["rollouts", "--model", str(world / "model"), "--prompts", str(world / "prompts.jsonl"), "--segment",
                         "14", "--segments", "2", "--chunk", "12", "--batch-size", "5", "--out", str(world / "rollouts/dev"),
                         "--min-rollouts", "7", *CPU]) == 4


def test_training_lowers_the_loss_and_raises_what_is_accepted(world):
    summary = json.loads((world / "run/summary.json").read_text())
    assert summary["step"] == summary["steps"] == 160 and not summary["stopped_early"]
    assert summary["last_loss"] < 0.7 * summary["first_loss"]
    first, last = summary["evaluations"][0], summary["evaluations"][-1]
    assert [e["step"] for e in summary["evaluations"]] == [0, 60, 120, 160]
    assert last["heldout_loss"] < first["heldout_loss"]
    assert last["heldout"]["tokens_per_cycle_g5"] > first["heldout"]["tokens_per_cycle_g5"] + 0.2
    assert last["dev"]["tokens_per_cycle_g5"] > first["dev"]["tokens_per_cycle_g5"]
    assert "E2 pilot training" in (world / "run/train.md").read_text()
    drafter, extra = load_drafter(world / "run")
    assert extra["step"] == 160 and drafter.spec.block_size == 6 and drafter.spec.taps == (1, 3, 4)


def test_a_resumed_run_is_the_uninterrupted_run(world):
    assert _train(world, "whole", "--steps", "14") == 0
    assert _train(world, "halves", "--steps", "14", "--stop-at", "7") == 0
    assert not (world / "halves/summary.json").exists()
    payload = torch.load(world / "halves/last.pt", map_location="cpu", weights_only=True)
    assert payload["step"] == 7 and payload["steps"] == 14
    with pytest.raises(SystemExit, match="final checkpoint"):
        e2_count.main(["--model", str(world / "model"), "--run", str(world / "halves"), "--rollouts",
                       str(world / "rollouts/dev"), "--out", str(world / "never"), *CPU])
    assert _train(world, "halves", "--steps", "14") == 0
    a, b = load_drafter(world / "whole")[0], load_drafter(world / "halves")[0]
    for (name, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7, msg=name)
    with pytest.raises(SystemExit, match="other rollouts"):
        e2_train.main(["--model", str(world / "model"), "--rollouts", str(world / "rollouts/heldout"), "--run",
                       str(world / "whole"), "--steps", "14", *CPU])


def test_a_run_bounded_by_time_plans_its_steps_and_ends(world):
    assert _train(world, "timed", "--hours", "0.004") == 0          # about 14 s
    summary = json.loads((world / "timed/summary.json").read_text())
    # The plan follows the timed steps (8 here) with at least one more; on a loaded machine the hard guard may end
    # the run right after the plan, and then the checkpoint that exists is the run's last.
    assert summary["step"] == summary["steps"] >= 8 and summary["config"]["hours"] == 0.004
    assert summary["stopped_early"] or summary["step"] >= 9
    assert summary["step_seconds"] > 0 and summary["evaluations"][-1]["step"] == summary["step"]
    assert load_drafter(world / "timed")[1]["step"] == summary["step"]
    with pytest.raises(SystemExit):
        _train(world, "neither")


def test_the_count_is_the_decoding_loop_and_every_arm_is_the_models_own_text(world, capsys):
    out = world / "count"
    stage0 = {"tables": {"fp32": {"cycle_cost": {"5": {"cost": 1.5}, "2": {"cost": 1.25}}}}}
    (world / "stage0.json").write_text(json.dumps(stage0))
    assert e2_count.main(["--model", str(world / "model"), "--run", str(world / "run"), "--rollouts",
                          str(world / "rollouts/heldout"), "--g", "2", "5", "9", "--stage0", str(world / "stage0.json"),
                          "--out", str(out), *CPU]) == 0
    result = json.loads((out / "count.json").read_text())
    s = result["summary"]
    assert set(s["g"]) == {"2", "5"} and s["budget"] == 28 and s["prompts"] == 8       # G = 9 exceeds the block
    assert s["g"]["5"]["tokens_per_cycle"] > 1.3 and s["g"]["5"]["tokens_per_cycle"] >= s["g"]["2"]["tokens_per_cycle"]
    # The held-out prompts are drafted partly: some cycles keep nothing, some everything, most something between.
    assert 0.02 < s["g"]["5"]["nothing_accepted"] < 0.9 and 0.02 < s["g"]["5"]["everything_accepted"] < 0.9
    assert s["g"]["5"]["predicted_speedup"] == pytest.approx(s["g"]["5"]["tokens_per_cycle"] / 1.5)
    assert "*predicted*" in capsys.readouterr().out
    model, tokenizer = load_target(world / "model", "fp32", torch.device("cpu"))
    assistant, _ = e2_decode.load_e2(world / "run", False, model, tokenizer, "fp32", torch.device("cpu"))
    tokens = cycles = 0
    for row, counted in zip(e2_data.read_rows(world / "heldout.jsonl"), result["rows"], strict=True):
        ids = torch.tensor([chat_ids(tokenizer, row["prompt"])])
        alone = decode_once(model, None, ids, Arm("ar"), 28)
        accepted = hits_table(all_anchor_drafts(assistant.drafter, model, ids[0].tolist(), alone["tokens"]),
                              alone["tokens"]).long().cumprod(1).sum(1).tolist()
        assert accepted == counted["accepted"]                       # the count's table, from the rollouts
        for g in (2, 5):
            record = e2_decode.decode_e2(model, assistant, ids, g, 28)
            steps = walk(accepted, len(alone["tokens"]), g, 28)
            assert record["tokens"] == alone["tokens"]               # lossless
            assert record["target_passes"] - 1 == len(steps)          # a cycle is one pass of the target ...
            assert record["drafter_passes"] == sum(limit > 0 for _, limit, _ in steps)    # ... and one of the drafter
            assert record["anchors"] == [j for j, _, _ in steps]     # each cycle's anchor, as the walk has it
            if g == 5:
                tokens, cycles = tokens + len(alone["tokens"]) - 1, cycles + len(steps)
        oracle = e2_decode.decode_e2(model, assistant, ids, 5, 28, reference=alone["tokens"])
        assert oracle["tokens"] == alone["tokens"] and oracle["target_passes"] <= 2 + (len(alone["tokens"]) - 1) // 6 + 1
        everything = walk([5] * (len(alone["tokens"]) - 1), len(alone["tokens"]), 5, 28)
        assert oracle["anchors"] == [j for j, _, _ in everything]  # the oracle's cycles accept every draft
        assert assistant.replay is None
    assert tokens / cycles == pytest.approx(s["g"]["5"]["tokens_per_cycle"])
    with pytest.raises(ValueError):
        e2_decode.decode_e2(model, assistant, ids, 6, 28)


def test_the_decode_command_and_its_refusals(world, capsys):
    out = world / "decode"
    assert e2_decode.main(["--model", str(world / "model"), "--e2", str(world / "run"), "--prompts",
                           str(world / "prompts.jsonl"), "--limit", "4", "--max-new-tokens", "28", "--warmup", "1",
                           "--arms", "ar", "e2:2", "e2:5", "e2:5:oracle", "--out", str(out), *CPU]) == 0
    summary = json.loads((out / "summary.json").read_text())
    arms = summary["arms"]
    assert list(arms) == ["ar", "e2-2", "e2-5", "e2-5-oracle"] and all(a["exact"] == 4 for a in arms.values())
    assert arms["e2-5-oracle"]["tokens_per_cycle"] >= arms["e2-5"]["tokens_per_cycle"] > 1.2
    assert arms["e2-5-oracle"]["tokens_per_cycle"] > 4
    assert arms["e2-5"]["drafter_passes"] <= arms["e2-5"]["target_passes"] and summary["oracle_arms"] == ["e2-5-oracle"]
    assert "never a result" in capsys.readouterr().out and summary["e2"]["step"] == 160
    for arguments, message in ((["--arms", "e2:5", "ar"], "start with 'ar'"),
                               (["--arms", "ar", "e2:5"], "give --e2 RUN or --untrained"),
                               (["--arms", "ar", "a1:2"], "an arm is")):
        with pytest.raises(SystemExit, match=message):
            e2_decode.main(["--model", str(world / "model"), "--prompts", str(world / "prompts.jsonl"), "--out",
                            str(world / "no"), *CPU, *arguments])
    with open(world / "sealed.jsonl", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "e2-test/no_robots/1", "prompt": "x"}) + "\n")
    with pytest.raises(SystemExit, match="sealed"):
        e2_decode.main(["--model", str(world / "model"), "--untrained", "--prompts", str(world / "sealed.jsonl"), "--out",
                        str(world / "no"), *CPU])
    with pytest.raises(SystemExit, match="sealed"):
        e2_stage0.main(["--model", str(world / "model"), "--prompts", str(world / "sealed.jsonl"), "--out", str(world / "no"),
                        "--dry-run", "--device", "cpu"])


def test_stage0_runs_dry_and_its_exit_status_is_the_gate(world, capsys):
    base = ["--model", str(world / "model"), "--prompts", str(world / "prompts.jsonl"), "--limit", "3", "--max-new-tokens",
            "20", "--dtypes", "fp32", "--dry-run", "--device", "cpu", "--repeats", "5", "--set", *SHAPE]
    assert e2_stage0.main([*base, "--out", str(world / "s0"), "--gate-cycle-cost", "50"]) == 0
    result = json.loads((world / "s0/stage0.json").read_text())
    table = result["tables"]["fp32"]
    assert result["passed"] and result["g"] == [5] and table["e2_exact"] == {"identical": 6, "of": 6}
    costs = table["cycle_cost"]["5"]
    assert costs["untrained"]["tokens_per_cycle"] == pytest.approx(1.0)     # nothing of an untrained draft is accepted
    assert costs["oracle"]["tokens_per_cycle"] > 4 and costs["cost"] == max(costs["untrained"]["cost"], costs["oracle"]["cost"])
    assert table["latency_ms"]["drafter_call"] > 0 and result["gates_set_by_hand"] == {"cycle_cost": 50.0}
    probe = result["training_probe"]
    # SHAPE: max_tokens 400, max_sequences 6, max_anchors 12, B = 6; the anchors are drawn after the first sixth.
    assert [(b["name"], b["sequences"], b["length"], b["anchors"], b["slots"]) for b in probe["batches"]] == [
        ("most slots", 6, 66, 12, 432), ("long pair", 2, 200, 12, 144), ("longest", 1, 400, 12, 72),
        ("typical", 1, 400, 12, 72)]
    assert all(b["step_seconds"] > 0 and b["micro_batches"] == 1 for b in probe["batches"]) and probe["micro_batches"] == 1
    assert probe["checkpoint_layers"] is True and probe["loss_chunk"] == 64 and set(probe["predicted_steps"]) == {
        "most slots", "typical"}
    parts = table["partings"]                              # float32: no arm parts from ar
    assert set(parts) == {"e2-5", "e2-5-oracle"} and all(r["identical"] == r["prompts"] == 3 for r in parts.values())
    assert parts["e2-5"]["tokens_per_cycle_before"] == pytest.approx(1.0) and parts["e2-5"]["cycles_after"] == 0
    assert parts["e2-5-oracle"]["tokens_per_cycle_before"] == pytest.approx(costs["oracle"]["tokens_per_cycle"], rel=0.2)
    text = capsys.readouterr().out
    assert "Stage 0 clears the gate" in text and "Not the registered gates" in text and "| most slots | 6 x 66 |" in text
    assert "Partings from `ar`" in text and "`e2-5-oracle` 3 of 3" in text
    assert e2_stage0.main([*base, "--out", str(world / "s0-strict"), "--gate-cycle-cost", "0.01"]) == 3
    assert "FAILS the gate" in capsys.readouterr().out and (world / "s0-strict/stage0.md").exists()
    with pytest.raises(SystemExit, match="no CUDA device"):
        e2_stage0.main(["--model", str(world / "model"), "--prompts", str(world / "prompts.jsonl"), "--out",
                        str(world / "no"), "--device", "cpu"])


def test_cycle_costs_and_gates_against_hand_made_records():
    def record(arm, seconds, first, passes, tokens, first_tokens=1):
        return {"arm": arm, "seconds": seconds, "first_seconds": first, "target_passes": passes,
                "tokens": [0] * tokens, "first_tokens": first_tokens}

    records = [record("ar", 1.1, 0.1, 11, 11), record("ar", 2.1, 0.1, 21, 21),          # 3.0 s over 30 steps: 100 ms
               record("e2-15", 1.5, 0.1, 11, 11), record("e2-15", 2.9, 0.1, 21, 21),    # 4.2 s over 30 cycles: 140 ms
               record("e2-15-oracle", 0.4, 0.1, 3, 33), record("e2-15-oracle", 0.6, 0.3, 3, 33)]   # 0.6 s over 4: 150 ms
    costs = e2_stage0.cycle_costs(records, [7, 15])
    assert costs["ar_step_ms"] == pytest.approx(100.0) and set(costs["cycle_cost"]) == {"15"}
    row = costs["cycle_cost"]["15"]
    assert row["untrained"]["cost"] == pytest.approx(1.4) and row["oracle"]["cost"] == pytest.approx(1.5)
    assert row["cost"] == pytest.approx(1.5) and row["oracle"]["tokens_per_cycle"] == pytest.approx(16.0)

    def tables(cost=1.5, decode=12.0, identical=24, error=False):
        fp32 = {"error": "out of GPU memory"} if error else {"e2_exact": {"identical": identical, "of": 24}}
        return {"bf16": {"cycle_cost": {"15": {"cost": cost}}, "peak_memory_gib": decode}, "fp32": fp32}

    def verdict(*args, probe=18.0, dry=False, micro=1, **kwargs):
        reading = {"peak_memory_gib": probe, "micro_batches": micro}
        return [g["holds"] for g in e2_stage0.gates(tables(*args, **kwargs), reading, 16, dry)]

    assert verdict() == [True, True, True, True]
    assert verdict(cost=1.75) == [True, True, True, True] and verdict(cost=1.76) == [True, True, False, True]
    assert verdict(decode=20.1) == [False, True, True, True] and verdict(probe=21.6) == [True, False, True, True]
    assert verdict(identical=23) == [True, True, True, False]
    assert verdict(error=True) == [True, True, True, False]                  # a float32 table that cannot run
    assert verdict(probe=None) == [True, False, True, True]                  # not measured is not passed
    assert verdict(probe=None, dry=True) == [True, True, True, True]         # except memory in a dry run
    assert verdict(micro=2) == [True, False, True, True]                     # a batch that was halved fails K0-2
    assert verdict(probe=21.5, micro=1) == [True, True, True, True]
    halved = e2_stage0.gates(tables(), {"peak_memory_gib": 12.0, "micro_batches": 4}, 16, False)[1]
    assert not halved["holds"] and "halves" in halved["note"] and "every batch whole" in halved["what"]
    assert [g["holds"] for g in e2_stage0.gates({"bf16": {}, "fp32": {}}, None, 16, False)] == [False] * 4
    assert e2_stage0.GATES == {"decode_peak_gib": 20.0, "train_peak_gib": 21.5, "cycle_cost": 1.75}


def test_partings_against_hand_made_records():
    """Where each arm first parts from ar, and the oracle's tokens per cycle of the cycles before and after it."""
    ar = {"arm": "ar", "id": "p", "tokens": list(range(20))}
    same = {"arm": "e2-3", "id": "p", "tokens": list(range(20)), "anchors": [0, 1, 5, 9, 13, 17]}
    # The oracle keeps 4 tokens a cycle until a cycle at anchor 8 meets the parting at new token 10 (the target chose
    # 99 there, not the reference's 10), then one token a cycle: anchors 0, 4, 8 | 10, 11, ..., 18.
    parted = list(range(10)) + [99] + [100 + i for i in range(9)]
    oracle = {"arm": "e2-3-oracle", "id": "p", "tokens": parted, "anchors": [0, 4, 8, *range(10, 19)]}
    longer = {"arm": "e2-7", "id": "p", "tokens": [*range(20), 7], "anchors": [0, 8, 16]}
    reading = e2_stage0.partings([ar, same, oracle, longer])
    assert list(reading) == ["e2-3", "e2-3-oracle", "e2-7"]
    assert reading["e2-3"] == {"prompts": 1, "identical": 1, "first_parting_median": None,
                               "tokens_per_cycle_before": 19 / 6, "tokens_per_cycle_after": None,
                               "cycles_before": 6, "cycles_after": 0}
    o = reading["e2-3-oracle"]
    assert o["identical"] == 0 and o["first_parting_median"] == 10
    assert o["cycles_before"] == 3 and o["tokens_per_cycle_before"] == pytest.approx((4 + 4 + 2) / 3)
    assert o["cycles_after"] == 9 and o["tokens_per_cycle_after"] == pytest.approx(1.0)
    assert reading["e2-7"]["first_parting_median"] == 20 and reading["e2-7"]["identical"] == 0   # one token longer

