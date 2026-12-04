# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2's diagnosis (chat_vpa/e2_diagnose.py) against hand counts, explicit loops and e2_count's own count: the
readings of count rows, the split by IFEval's instruction groups beside an E1 table, the comparison along E1's
development continuations, the mean ablation and the taps' statistics, and the command end to end on the tiny
Gemma 4. CPU, fixed seeds."""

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

from test_e2_drafter import randomized, write_tiny  # noqa: E402

from chat_vpa import e2_data, e2_diagnose  # noqa: E402
from chat_vpa.e1_common import load_target  # noqa: E402
from chat_vpa.e2_count import count, hits_table, read_continuations, summarize  # noqa: E402
from chat_vpa.e2_diagnose import (  # noqa: E402
    by_position,
    e1_dev_table,
    group_table,
    instruction_groups,
    mean_ablated,
    slot1,
    table_rows,
    tap_statistics,
    tokens_per_cycle,
)
from chat_vpa.e2_drafter import save_drafter  # noqa: E402

CPU = ["--device", "cpu", "--dtype", "fp32"]


def _row(name: str, y: list[int], drafts: list[list[int]]) -> dict:
    """A count row written out by hand from a continuation and its drafts (e2_count.count's fields)."""
    hits = hits_table(torch.tensor(drafts), y)
    n, width = len(y), hits.shape[1]
    inside = [max(0, n - 1 - k) for k in range(width)]
    chain = hits.long().cumprod(1)
    prior = [inside[0]] + [sum(all(bool(hits[j, i]) for i in range(k)) for j in range(inside[k])) for k in range(1, width)]
    return {"id": name, "n": n, "accepted": chain.sum(1).tolist(), "slot_hits": hits.sum(0).tolist(),
            "slot_anchors": inside, "slot_prior": prior, "slot_chain": chain.sum(0).tolist()}


ROW_A = _row("ifeval-1", [10, 11, 12, 13, 14, 15],
             [[11, 12, 99], [12, 99, 14], [13, 14, 15], [99, 15, 77], [15, 77, 77]])        # accepted 2, 1, 3, 0, 1
ROW_B = _row("ifeval-2", [20, 21, 22, 23], [[99, 22, 23], [22, 23, 77], [23, 77, 77]])      # accepted 0, 2, 1
ROW_C = _row("ifeval-3", [30, 31, 32], [[31, 32, 99], [99, 77, 77]])                        # accepted 2, 0


def test_the_readings_of_count_rows_are_the_summarys_and_hand_counts():
    assert ROW_A["accepted"] == [2, 1, 3, 0, 1] and ROW_B["accepted"] == [0, 2, 1] and ROW_C["accepted"] == [2, 0]
    rows = [ROW_A, ROW_B, ROW_C]
    s = summarize(rows, [1, 2, 3], resamples=20)
    assert slot1(rows) == pytest.approx(s["slot_agreement"][0]) == pytest.approx((4 + 2 + 1) / (5 + 3 + 2))
    for g in (1, 2, 3):
        assert tokens_per_cycle(rows, g, None) == pytest.approx(s["g"][str(g)]["tokens_per_cycle"])
    # G = 3 by hand: A has 3 cycles for 5 tokens (16 above), B anchors 0 (1 token), 1 (2 drafts and the last token: 2),
    # so 2 cycles for 3 tokens; C anchor 0 accepts 2 drafts, which are its last tokens: 1 cycle for 2 tokens.
    assert tokens_per_cycle(rows, 3, None) == pytest.approx((5 + 3 + 2) / (3 + 2 + 1))
    assert tokens_per_cycle([], 3, None) is None and slot1([]) is None
    # By place: [0, 2) holds A's 2, 1, B's 0, 2 and C's 2, 0; [2, 4) A's 3, 0 and B's 1; [4, ...) A's 1.
    places = by_position(rows, (0, 2, 4))
    assert [(p["from"], p["to"], p["anchors"]) for p in places] == [(0, 2, 6), (2, 4, 3), (4, None, 1)]
    assert [p["slot1"] for p in places] == pytest.approx([4 / 6, 2 / 3, 1.0])
    assert by_position(rows, (0, 64))[1] == {"from": 64, "to": None, "anchors": 0, "slot1": None}


def _ifeval_files(root: Path) -> tuple[Path, Path]:
    instructions = {1: ["punctuation:no_comma", "detectable_format:title"], 2: ["length_constraints:number_words"],
                    3: ["change_case:english_lowercase", "detectable_format:title"]}
    with open(root / "input_data.jsonl", "w", encoding="utf-8") as handle:
        for key, ids in instructions.items():
            handle.write(json.dumps({"key": key, "prompt": f"prompt {key}", "instruction_id_list": ids,
                                     "kwargs": [{} for _ in ids]}) + "\n")
    table = root / "t1"
    table.mkdir()
    # tokens after the first arrival over passes after the prefill: (len(tokens) - first_tokens) / (passes - 1).
    records = [("ifeval-1", "ar", 6, 1, 6), ("ifeval-1", "a1-2", 6, 1, 4), ("ifeval-2", "ar", 4, 1, 4),
               ("ifeval-2", "a1-2", 4, 1, 3), ("ifeval-3", "ar", 3, 1, 3), ("ifeval-3", "a1-2", 3, 2, 2)]
    with open(table / "samples.jsonl", "w", encoding="utf-8") as handle:
        for name, arm, n, first, passes in records:
            handle.write(json.dumps({"id": name, "arm": arm, "tokens": list(range(n)), "first_tokens": first,
                                     "target_passes": passes, "seconds": 1.0, "first_seconds": 0.1}) + "\n")
    return root / "input_data.jsonl", table


def test_the_split_by_instruction_group_against_hand_counts(tmp_path):
    inputs, table = _ifeval_files(tmp_path)
    groups = instruction_groups(inputs)
    assert groups == {"ifeval-1": ["detectable_format", "punctuation"], "ifeval-2": ["length_constraints"],
                      "ifeval-3": ["change_case", "detectable_format"]}
    arms = table_rows(table)
    assert arms["a1-2"]["ifeval-1"] == {"tokens": 5.0, "cycles": 3.0} and arms["a1-2"]["ifeval-3"] == {"tokens": 1.0, "cycles": 1.0}
    lines = {line["set"]: line for line in group_table([ROW_A, ROW_B, ROW_C], groups, None, [1, 3], {"a1-2": arms["a1-2"]})}
    assert list(lines) == ["every prompt", "a lexical constraint (change_case, language, punctuation)",
                           "no lexical constraint", "change_case", "detectable_format", "length_constraints", "punctuation"]
    lexical, title = lines["a lexical constraint (change_case, language, punctuation)"], lines["detectable_format"]
    assert lexical["prompts"] == 2 and lexical["tokens"] == 6 + 3 and title["prompts"] == 2
    assert lexical["slot1"] == pytest.approx((4 + 1) / (5 + 2)) and lines["no lexical constraint"]["slot1"] == pytest.approx(2 / 3)
    assert lexical["e2"]["3"] == pytest.approx((5 + 2) / (3 + 1))
    assert lexical["arms"]["a1-2"] == pytest.approx((5 + 1) / (3 + 1))
    assert lines["every prompt"]["arms"]["a1-2"] == pytest.approx((5 + 3 + 1) / (3 + 2 + 1))
    # A counted prompt without instructions, or a sealed id, is refused.
    with pytest.raises(ValueError, match="no instructions"):
        group_table([ROW_A, {**ROW_B, "id": "ifeval-9"}], groups, None, [1])
    count_path = tmp_path / "count.json"
    count_path.write_text(json.dumps({"source": "hand", "summary": {"budget": None}, "rows": [ROW_A, ROW_B, ROW_C]}))
    result = e2_diagnose.split(count_path, inputs, table, [2, 3])
    assert result["arms"] == ["a1-2"] and result["positions"] == by_position([ROW_A, ROW_B, ROW_C])
    text = e2_diagnose.render_split(result)
    assert "| every prompt | 3 | 13 | 0.700 |" in text and "E2 (G = 2) / a1-2" in text
    count_path.write_text(json.dumps({"summary": {"budget": None}, "rows": [{**ROW_A, "id": "e2-test/writing/3"}]}))
    with pytest.raises(SystemExit, match="sealed test set"):
        e2_diagnose.split(count_path, inputs, None, [2])


def test_the_comparison_along_e1s_development_continuations_checks_that_they_are_e1s():
    rows = [ROW_A, ROW_B, ROW_C]
    s = summarize(rows, [2, 3], resamples=20)
    same = {"checkpoint": "run/last.pt", "source": "the `ar` arm", "dtype": "fp32",
            "summary": {**s, "prompts": 100, "tokens": 23_070}, "rows": rows}
    text = e1_dev_table(same)
    assert "The same continuations as E1's counts" in text and "| E2 (this count) | 0.700 |" in text
    assert "| A1 (Google's drafter) | 0.592 | 1.901 | -- |" in text
    other = e1_dev_table({**same, "summary": {**s, "prompts": 3, "tokens": 13}})
    assert "**Not E1's continuations**" in other


def test_mean_ablation_replaces_one_tap_by_its_mean_over_the_prompt():
    torch.manual_seed(0)
    width, taps, start = 4, 3, 5
    features = torch.randn(1, 9, taps * width, dtype=torch.float64)
    out = mean_ablated(features, 1, width, start)
    mean = sum(features[0, t, width:2 * width] for t in range(1, start)) / (start - 1)
    for t in range(9):
        for j in range(taps):
            got, original = out[0, t, j * width:(j + 1) * width], features[0, t, j * width:(j + 1) * width]
            expected = mean if (j == 1 and t >= 1) else original
            torch.testing.assert_close(got, expected)
    assert not torch.equal(out, features) and torch.equal(features, features.clone())
    with pytest.raises(ValueError):
        mean_ablated(features, 0, width, 1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = write_tiny(tmp_path_factory.mktemp("e2diag"))
    model, tokenizer = load_target(root / "model", "fp32", torch.device("cpu"))
    return root, model, tokenizer


def test_the_taps_statistics_are_the_explicit_ones(tiny):
    _, model, tokenizer = tiny
    drafter = randomized(model, tokenizer)
    d, taps = drafter.spec.hidden_size, len(drafter.spec.taps)
    torch.manual_seed(1)
    features = torch.randn(1, 7, taps * d) * torch.tensor([0.5, 2.0, 8.0]).repeat_interleave(d)
    stats = tap_statistics(drafter, features)
    weight = drafter.context_proj.weight.detach().double()
    for j in range(taps):
        h = features[0, 1:, j * d:(j + 1) * d].double()
        assert stats["squares"][j] == pytest.approx(float(sum((h[t] ** 2).mean() for t in range(6))), rel=1e-6)
        assert stats["norms"][j] == pytest.approx(float(sum((weight[:, j * d:(j + 1) * d] @ h[t]).norm() for t in range(6))),
                                                  rel=1e-5)
    assert stats["positions"] == [6.0] * taps


def test_the_taps_command_end_to_end(tiny, tmp_path):
    root, model, tokenizer = tiny
    with open(tmp_path / "heldout.jsonl", "w", encoding="utf-8") as handle:
        for i in range(4):
            handle.write(json.dumps({"id": f"e2-heldout/chat/{i}", "number": i, "domain": "chat",
                                     "prompt": f"Name {i + 2} rivers and {i + 1} colours."}) + "\n")
    assert e2_data.main(["rollouts", "--model", str(root / "model"), "--prompts", str(tmp_path / "heldout.jsonl"),
                         "--segment", "10", "--segments", "2", "--chunk", "4", "--batch-size", "4", "--out",
                         str(tmp_path / "rollouts"), *CPU]) == 0
    drafter = randomized(model, tokenizer)
    save_drafter(tmp_path / "run" / "last.pt", drafter, step=1, steps=1, config={})
    assert e2_diagnose.main(["taps", "--model", str(root / "model"), "--run", str(tmp_path / "run"), "--rollouts",
                             str(tmp_path / "rollouts"), "--g", "2", "5", "--out", str(tmp_path / "taps"), *CPU]) == 0
    result = json.loads((tmp_path / "taps" / "taps.json").read_text())
    held = result["sets"]["held-out rollouts"]
    records, budget, _ = read_continuations(tokenizer, rollouts=tmp_path / "rollouts")
    rows = count(drafter, model, records)
    assert held["rows"] == json.loads(json.dumps(rows))           # the count without an ablation is e2_count's
    assert held["variants"]["none"]["slot1"] == pytest.approx(slot1(rows))
    assert held["variants"]["none"]["tokens_per_cycle"]["5"] == pytest.approx(tokens_per_cycle(rows, 5, budget))
    assert list(held["variants"]) == ["none"] + [f"layer {t}" for t in drafter.spec.taps]
    assert sum(held["share"]) == pytest.approx(1.0) and all(r > 0 for r in held["rms"])
    assert "IFEval" not in result["sets"] and (tmp_path / "taps" / "taps.md").read_text().startswith("# E2 diagnosis D-3")
    with pytest.raises(SystemExit, match="give --rollouts"):
        e2_diagnose.main(["taps", "--model", str(root / "model"), "--run", str(tmp_path / "run"), "--out",
                          str(tmp_path / "never"), *CPU])
