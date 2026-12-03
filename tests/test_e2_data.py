# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2's data (chat_vpa/e2_data.py): the mix's shares in every prefix, the directives, the disjointness from the
development and test prompts, the sealed test set, and the two-stage rollouts against one stage of a rule-based
generator. No model; CPU."""

from __future__ import annotations

import json

import pytest

from chat_vpa import e2_data as da


def test_every_prefix_of_the_interleaving_holds_the_shares():
    shares = {"chat": 0.40, "instruction": 0.30, "code": 0.30}
    order = list(da.interleave(shares, 1000, lambda d: True))
    for end in (1, 2, 3, 7, 10, 99, 500, 1000):
        for domain, share in shares.items():
            assert abs(order[:end].count(domain) - share * end) < 1.0, (end, domain)
    assert order[:3] == ["chat", "instruction", "code"]              # ties go in the order of the shares
    assert order == list(da.interleave(shares, 1000, lambda d: True))
    # A domain that runs out is dropped, and the others keep their proportions (0.4 : 0.3).
    left = {"chat": 10**6, "instruction": 10**6, "code": 30}

    def available(domain: str) -> bool:
        return left[domain] > 0

    taken = []
    for domain in da.interleave(shares, 800, available):
        left[domain] -= 1
        taken.append(domain)
    assert taken.count("code") == 30 and len(taken) == 800
    tail = taken[200:]
    assert "code" not in tail and abs(tail.count("chat") / len(tail) - 4 / 7) < 0.01
    assert list(da.interleave(shares, 5, lambda d: False)) == []


def test_directives_fall_on_every_third_prompt_of_a_domain():
    assert da.directive_for("chat", 1) is None and da.directive_for("code", 2) is None
    assert [da.directive_for("chat", 3 * i) for i in range(12)] == list(da.TEXT_DIRECTIVES)
    assert da.directive_for("instruction", 36) == da.TEXT_DIRECTIVES[0]
    assert [da.directive_for("code", 3 * i) for i in range(5)] == [*da.CODE_DIRECTIVES, da.CODE_DIRECTIVES[0]]
    assert len(set(da.TEXT_DIRECTIVES)) == 12 and len(set(da.CODE_DIRECTIVES)) == 4


def _sources(chat: int = 60, instruction: int = 60, code: int = 60) -> dict:
    return {"chat": iter([(f"u{i}", f"chat prompt {i}") for i in range(chat)]),
            "instruction": iter([(f"d{i}", f"instruction {i}") for i in range(instruction)]),
            "code": iter([(f"c{i}", f"write code {i}") for i in range(code)])}


def test_the_mix_is_ordered_filtered_and_disjoint_from_dev_and_test():
    sources = _sources()
    sources["chat"] = iter([("blank", "   "), ("long", "x" * 50), ("u0", "chat prompt 0"), ("dev", "A   dev\nprompt"),
                            *[(f"u{i}", f"chat prompt {i}") for i in range(1, 60)]])
    rows, info = da.build_mix(sources, 50, max_chars=40, exclude=["a dev prompt?", "A dev prompt", "instruction 2"])
    assert len(rows) == 50 and [r["number"] for r in rows] == list(range(50))
    assert info["by_domain"] == {"chat": 20, "instruction": 15, "code": 15}
    assert info["left_out_as_dev_or_test"] == {"chat": 1, "instruction": 1, "code": 0} and info["missing_sources"] == []
    chat = [r for r in rows if r["domain"] == "chat"]
    assert [r["id"] for r in chat[:3]] == ["e2-train/chat/u0", "e2-train/chat/u1", "e2-train/chat/u2"]
    assert chat[0]["prompt"] == f"chat prompt 0\n\n{da.TEXT_DIRECTIVES[0]}" and chat[0]["directive"] == da.TEXT_DIRECTIVES[0]
    assert chat[1]["prompt"] == "chat prompt 1" and chat[1]["directive"] is None
    assert chat[3]["directive"] == da.TEXT_DIRECTIVES[1]
    instruction = [r["id"] for r in rows if r["domain"] == "instruction"]
    assert "e2-train/instruction/d2" not in instruction and instruction[2] == "e2-train/instruction/d3"
    code = [r for r in rows if r["domain"] == "code"]
    assert code[0]["prompt"].endswith(da.CODE_DIRECTIVES[0]) and code[3]["directive"] == da.CODE_DIRECTIVES[1]
    assert info["with_directive"] == sum(r["directive"] is not None for r in rows) == 7 + 5 + 5
    # A missing source: its share goes to the others in proportion, and the manifest says so.
    two = _sources()
    del two["code"]
    rows, info = da.build_mix(two, 70)
    assert info["missing_sources"] == ["code"] and info["by_domain"] == {"chat": 40, "instruction": 30, "code": 0}
    with pytest.raises(ValueError):
        da.build_mix({"poetry": iter([])}, 5)


def test_the_sealed_test_set_is_refused():
    da.refuse_sealed(["e2-train/chat/u1", "ifeval-12"])
    with pytest.raises(SystemExit, match="sealed"):
        da.refuse_sealed(["ifeval-12", "e2-test/no_robots/abc"])


def _rule(batch: list[list[int]], new_tokens: int) -> list[tuple[list[int], int | None]]:
    """A greedy 'model' on integers: the next token is (sum of the sequence) mod 9; 7 is the stop token."""
    out = []
    for prompt in batch:
        sequence, response, stop = list(prompt), [], None
        for _ in range(new_tokens):
            token = sum(sequence) % 9
            if token == 7:
                stop = 7
                break
            sequence.append(token)
            response.append(token)
        out.append((response, stop))
    return out


def test_two_stages_write_what_one_stage_of_the_whole_budget_writes():
    rows = [{"id": f"r{i}", "number": 100 + i, "domain": "chat" if i % 2 else "code"} for i in range(23)]
    prompts = [[3 + i, 11, (5 * i) % 13] for i in range(23)]
    calls: list[tuple[int, int]] = []

    def generate(batch, new_tokens):
        calls.append((len(batch), new_tokens))
        return _rule(batch, new_tokens)

    records, meta = da.two_stage_chunk(rows, prompts, 8, generate, segment=6, segments=2)
    whole = _rule(prompts, 12)
    assert [(r["response_ids"], r["stop_id"]) for r in records] == whole
    assert [r["id"] for r in records] == [r["id"] for r in rows] and records[4]["number"] == 104
    assert records[4]["prompt_ids"] == prompts[4] and records[4]["domain"] == "code"
    first = _rule(prompts, 6)
    continued = sum(stop is None and len(response) == 6 for response, stop in first)
    assert 0 < continued < 23 and meta["rows_per_stage"] == [23, continued]
    assert meta["prompts"] == 23 and meta["response_tokens"] == sum(len(r) for r, _ in whole)
    assert meta["budget_stops"] == sum(stop is None for _, stop in whole) and meta["domains"] == {"code": 12, "chat": 11}
    assert meta["longest_response"] == max(len(r) for r, _ in whole) <= 12
    assert {n for _, n in calls} == {6} and sum(size for size, _ in calls) == 23 + continued
    one, meta_one = da.two_stage_chunk(rows, prompts, 8, generate, segment=12, segments=1)
    assert [(r["response_ids"], r["stop_id"]) for r in one] == whole and meta_one["rows_per_stage"] == [23]


class _Tokenizer:
    chat_template = "x"

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return messages[0]["content"]

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [2, *(ord(c) % 40 for c in text)]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


def test_the_writer_resumes_stops_at_its_budget_and_refuses_other_settings(tmp_path):
    rows = [{"id": f"e2-train/chat/{i}", "number": i, "domain": "chat", "prompt": f"prompt {i}"} for i in range(10)]
    out = tmp_path / "rollouts"
    settings = {"dtype": "fp32"}
    first = da.write_rollouts(rows, out, _Tokenizer(), _rule, settings, chunk=4, batch_size=3, segment=5, segments=2,
                              max_chunks=1, log=lambda text: None)
    assert first == {"reason": "stopped after 1 new chunk(s)", "chunks_written": 1, "chunks": 3, "new_chunks": 1}
    # A budget of no time at all still writes one chunk, then stops before the next.
    second = da.write_rollouts(rows, out, _Tokenizer(), _rule, settings, chunk=4, batch_size=3, segment=5, segments=2,
                               hours=0.0, log=lambda text: None)
    assert second["reason"] == "stopped at the time budget of 0 h" and second["chunks_written"] == 2
    third = da.write_rollouts(rows, out, _Tokenizer(), _rule, settings, chunk=4, batch_size=3, segment=5, segments=2,
                              log=lambda text: None)
    assert third["reason"] == "all chunks are written" and third["new_chunks"] == 1
    from chat_vpa.e1_rollouts import read_rollouts

    records = list(read_rollouts(out))
    assert [r["id"] for r in records] == [r["id"] for r in rows]
    tokenizer = _Tokenizer()
    expected = _rule([tokenizer(r["prompt"], False)["input_ids"] for r in rows], 10)
    assert [(r["response_ids"], r["stop_id"]) for r in records] == expected
    summary = da.summarize(out)
    assert summary["rollouts"] == 10 and summary["max_new_tokens"] == 10 and summary["domains"] == {"chat": 10}
    assert summary["response_tokens"] == sum(len(r) for r, _ in expected) and "10 of 10 rollouts" in da.summary_line(summary)
    with pytest.raises(SystemExit, match="other settings"):
        da.write_rollouts(rows, out, _Tokenizer(), _rule, settings, chunk=4, batch_size=3, segment=6, segments=2)
    with pytest.raises(SystemExit, match="sealed"):
        da.write_rollouts([{"id": "e2-test/no_robots/1", "prompt": "x"}], tmp_path / "t", _Tokenizer(), _rule, settings)


def test_the_prompts_command_writes_the_mix_the_held_out_set_and_the_sealed_test_set(tmp_path, capsys):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def parquet(path, rows):
        pq.write_table(pa.table({"prompt": [r[1] for r in rows], "prompt_id": [r[0] for r in rows]}), path)

    parquet(tmp_path / "train_sft-0.parquet", [("leak", "Describe  the test prompt 1."),
                                               *[(f"u{i}", f"Tell me about topic {i}.") for i in range(40)]])
    parquet(tmp_path / "test-0.parquet", [(f"t{i}", f"Describe the test prompt {i}.") for i in range(5)])
    with open(tmp_path / "dolly.jsonl", "w", encoding="utf-8") as handle:
        for i in range(30):
            handle.write(json.dumps({"instruction": f"Summarise passage {i}.", "context": f"Passage {i}." if i % 2 else "",
                                     "response": "r", "category": "c"}) + "\n")
    (tmp_path / "code.json").write_text(json.dumps([{"instruction": f"Write function {i}.", "input": "x = 1" if i == 0 else "",
                                                     "output": "o"} for i in range(30)]))
    with open(tmp_path / "dev.jsonl", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "ifeval-1", "prompt": "Tell me about topic 3."}) + "\n")
    out = tmp_path / "prompts"
    assert da.main(["prompts", "--ultrachat", str(tmp_path / "train_sft-0.parquet"), "--dolly", str(tmp_path / "dolly.jsonl"),
                    "--code-alpaca", str(tmp_path / "code.json"), "--no-robots", str(tmp_path / "test-0.parquet"),
                    "--dev", str(tmp_path / "dev.jsonl"), "--count", "40", "--held-out", "10", "--out", str(out)]) == 0
    train, held, test = da.read_rows(out / "train.jsonl"), da.read_rows(out / "heldout.jsonl"), da.read_rows(out / "test.jsonl")
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(train) == 40 and len(held) == 10 and len(test) == 5
    assert [r["number"] for r in train] == list(range(40)) and all(r["id"].startswith("e2-heldout/") for r in held)
    assert all(r["id"].startswith("e2-train/") for r in train) and all(r["id"].startswith("e2-test/no_robots/t") for r in test)
    texts = {da.normalise(r["prompt"]) for r in train + held}
    assert "Tell me about topic 3." not in texts and "Describe the test prompt 1." not in texts
    assert "Summarise passage 1.\n\nPassage 1." in {r["prompt"] for r in train + held}
    assert any(r["prompt"].startswith("Write function 0.\n\nx = 1") for r in train + held)
    assert manifest["by_domain"] == {"chat": 20, "instruction": 15, "code": 15}
    assert manifest["left_out_as_dev_or_test"]["chat"] == 2 and manifest["sealed_test"]["count"] == 5
    assert manifest["sealed_test"]["sha256"] == da.file_sha256(out / "test.jsonl") and manifest["dev"]["count"] == 1
    assert "sealed test set: 5 prompts" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="sealed"):
        da.main(["rollouts", "--model", str(tmp_path / "none"), "--prompts", str(out / "test.jsonl"), "--out",
                 str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()
    # A source whose file is not what its reader expects is left out and reported; so is an unreadable test split.
    (tmp_path / "bad.jsonl").write_text("not json\n")
    (tmp_path / "bad.parquet").write_text("not parquet")
    assert da.main(["prompts", "--ultrachat", str(tmp_path / "train_sft-0.parquet"), "--dolly", str(tmp_path / "bad.jsonl"),
                    "--code-alpaca", str(tmp_path / "code.json"), "--no-robots", str(tmp_path / "bad.parquet"),
                    "--count", "20", "--held-out", "4", "--out", str(tmp_path / "second")]) == 0
    second = json.loads((tmp_path / "second/manifest.json").read_text())
    assert second["missing_sources"] == ["instruction"] and second["sealed_test"] is None
    assert second["by_domain"]["instruction"] == 0 and not (tmp_path / "second/test.jsonl").exists()
    printed = capsys.readouterr().out
    assert printed.count("NOTE:") == 2 and "NO sealed test set was written" in printed
