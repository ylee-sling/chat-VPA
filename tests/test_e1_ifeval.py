# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E1's protocol run on IFEval (``chat_vpa.e1_ifeval``, docs/e1.md Section 12): the prompt files by hand; the text
scored cut and decoded by hand; the checker run isolated, seeded and on what it was given (a stand-in checker that
reports what it saw); the accuracies, X4 and the halves of X5 by hand; a decode table of the tiny target scored and
read end to end, a float32 parting scored as ``e1_p2.score_parting`` scores it, and a vLLM table read behind its
drift rule. With ``CHAT_VPA_IFEVAL=CHECKOUT:PYTHON:NLTK_DATA`` set, the real checker on the responses it ships gives
the self-test's four numbers through the scorer (Section 2)."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import textwrap
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4AssistantForCausalLM"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4 drafter", allow_module_level=True)

from test_e1_measure import tiny  # noqa: E402,F401  (the tiny target with a chat template, drafters a1 and a2)

from chat_vpa import e1_decode as de  # noqa: E402
from chat_vpa import e1_ifeval as ie  # noqa: E402

TEXTS = ["Name a colour.", "Count to five, slowly.", "Say yes.", "Spell dog."]
KEYS = [7, 11, 13, 17]


def _input(path, keys=KEYS, texts=TEXTS):
    with open(path, "w", encoding="utf-8") as handle:
        for key, text in zip(keys, texts, strict=True):
            handle.write(json.dumps({"key": key, "prompt": text, "instruction_id_list": ["a:x", "b:y"][: 1 + key % 2],
                                     "kwargs": [{}, {}][: 1 + key % 2]}) + "\n")
    return path


def _standin(root):
    """A stand-in for the checker's checkout: ``instruction_following_eval.evaluation_main`` that scores by a rule
    of the response's length and writes, beside each result, what its process saw; ``absl`` and ``langdetect`` as
    small stand-ins too, found first because the driver puts the checkout first on the path."""
    package = root / "instruction_following_eval"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "evaluation_main.py").write_text(textwrap.dedent('''\
        import json, os, random, sys
        import langdetect

        def main(argv):
            flags = dict(a[2:].split("=", 1) for a in argv[1:])
            rows = [json.loads(line) for line in open(flags["input_data"])]
            responses = {}
            for line in open(flags["input_response_data"]):
                r = json.loads(line)
                responses[r["prompt"]] = r["response"]
            draw = random.random()
            for name, rule in (("eval_results_strict", lambda n, j: (n + j) % 2 == 0),
                               ("eval_results_loose", lambda n, j: (n + j) % 3 != 0)):
                with open(os.path.join(flags["output_dir"], name + ".jsonl"), "w") as f:
                    for r in rows:
                        text = responses[r["prompt"]]
                        follow = [rule(len(text), j) for j in range(len(r["instruction_id_list"]))]
                        f.write(json.dumps({"follow_all_instructions": all(follow), "follow_instruction_list": follow,
                                            "instruction_id_list": r["instruction_id_list"], "prompt": r["prompt"],
                                            "response": text, "draw": draw, "seed": langdetect.DetectorFactory.seed,
                                            "isolated": sys.flags.isolated, "nltk": os.environ.get("NLTK_DATA"),
                                            "pythonpath": os.environ.get("PYTHONPATH"),
                                            "home": os.environ.get("HOME")}) + "\\n")
            print("stand-in checker ran")
        '''))
    (root / "absl").mkdir()
    (root / "absl" / "__init__.py").write_text("")
    (root / "absl" / "app.py").write_text("import sys\n\ndef run(main):\n    main(sys.argv)\n")
    (root / "langdetect").mkdir()
    (root / "langdetect" / "__init__.py").write_text("class DetectorFactory:\n    seed = None\n")
    return root


def _by_rule(text, instructions):
    strict = [(len(text) + j) % 2 == 0 for j in range(instructions)]
    loose = [(len(text) + j) % 3 != 0 for j in range(instructions)]
    return strict, loose


def _accuracy(lists):
    return {"prompt": sum(all(x) for x in lists) / len(lists),
            "instruction": sum(sum(x) for x in lists) / sum(len(x) for x in lists)}


def test_the_prompt_files_by_hand(tmp_path):
    keys = [1000 + i for i in range(23)]
    texts = [f"Write {i} words about rain." for i in range(23)]
    source = _input(tmp_path / "input_data.jsonl", keys, texts)
    out = tmp_path / "prompts"
    assert ie.main(["prompts", "--input", str(source), "--out", str(out), "--expect", "23"]) == 0
    rows = [json.loads(line) for line in (out / "ifeval.jsonl").read_text().splitlines()]
    assert rows == [{"id": f"ifeval-{k}", "prompt": t} for k, t in zip(keys, texts, strict=True)]
    cpu = [json.loads(line) for line in (out / "ifeval-cpu.jsonl").read_text().splitlines()]
    assert [r["id"] for r in cpu] == ["ifeval-1000", "ifeval-1010", "ifeval-1020"]          # the 1st, 11th, 21st
    lines = source.read_text().splitlines(keepends=True)
    assert (out / "input_data.jsonl").read_text() == "".join(lines)
    assert (out / "input_data_cpu.jsonl").read_text() == "".join(lines[i] for i in (0, 10, 20))
    meta = json.loads((out / "prompts.json").read_text())
    assert (meta["prompts"], meta["cpu_prompts"], meta["every"]) == (23, 3, 10)
    with pytest.raises(SystemExit, match="holds 23 prompts, not 541"):
        ie.main(["prompts", "--input", str(source), "--out", str(out)])
    twice = _input(tmp_path / "twice.jsonl", [1, 2], ["Same.", "Same."])
    with pytest.raises(SystemExit, match="appears twice"):
        ie.main(["prompts", "--input", str(twice), "--out", str(out), "--expect", "0"])


def test_the_text_scored_is_the_tokens_before_the_first_stop(tiny):  # noqa: F811
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny / "model")

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    stop = ids("L")[0]                                                  # a printable token as a second stop token
    assert ie.response_text([*ids("ab c"), stop, *ids("de")], [1, stop], tokenizer) == "ab c"
    assert ie.response_text([2, *ids("ab"), 1, *ids("zz")], [1], tokenizer) == "ab"          # <bos> is skipped
    assert ie.response_text(ids(" ab \n"), [1], tokenizer) == " ab \n"                       # nothing else changed
    assert ie.response_text([1], [1], tokenizer) == ""
    assert ie.reached_budget(ids("abcd"), [1], 4) and not ie.reached_budget(ids("abc"), [1], 4)
    assert not ie.reached_budget([*ids("abc"), 1], [1], 4)


def test_the_checker_runs_isolated_seeded_and_on_what_it_is_given(tmp_path, monkeypatch):
    checker = _standin(tmp_path / "checker")
    rows = ie.read_input(_input(tmp_path / "input_data.jsonl"))
    texts = {"ifeval-13": "abc", "ifeval-7": "a", "ifeval-17": "abcdef"}            # not in the input's order
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    scored = ie.score_texts(texts, rows, Path(sys.executable), checker, tmp_path / "nltk", tmp_path / "out",
                            tmp_path / "home")
    seen = [json.loads(line) for line in (tmp_path / "out" / "eval_results_strict.jsonl").read_text().splitlines()]
    assert [r["prompt"] for r in seen] == ["Name a colour.", "Say yes.", "Spell dog."]          # the input's order
    assert {r["draw"] for r in seen} == {random.Random(0).random()}       # seeded before the checker is imported
    assert {(r["seed"], r["isolated"], r["nltk"], r["pythonpath"], r["home"]) for r in seen} == {
        (0, 1, str(tmp_path / "nltk"), None, str(tmp_path / "home"))}
    by_hand = {key: _by_rule(texts[f"ifeval-{key}"], 1 + key % 2) for key in (7, 13, 17)}
    assert scored["prompts"] == 3
    assert scored["strict"] == _accuracy([by_hand[k][0] for k in (7, 13, 17)])
    assert scored["loose"] == _accuracy([by_hand[k][1] for k in (7, 13, 17)])
    assert scored["per_prompt"]["ifeval-13"] == {"strict": all(by_hand[13][0]), "loose": all(by_hand[13][1]),
                                                 "strict_list": by_hand[13][0], "loose_list": by_hand[13][1]}
    assert list(scored["per_prompt"]) == ["ifeval-7", "ifeval-13", "ifeval-17"]
    assert "stand-in checker ran" in (tmp_path / "out" / "checker.txt").read_text()
    with pytest.raises(ValueError, match="not in the checker's input"):
        ie.score_texts({"ifeval-99": "x"}, rows, Path(sys.executable), checker, tmp_path, tmp_path / "out2")
    (checker / "instruction_following_eval" / "evaluation_main.py").write_text("def main(argv):\n    raise SystemExit(3)\n")
    with pytest.raises(RuntimeError, match="exit 3"):
        ie.score_texts(texts, rows, Path(sys.executable), checker, tmp_path, tmp_path / "out3")


def test_x4_and_the_halves_of_x5_by_hand():
    def arm(strict, loose=None):
        loose = strict if loose is None else loose
        per = {f"p{i}": {"strict": s, "loose": lo, "strict_list": [s], "loose_list": [lo]}
               for i, (s, lo) in enumerate(zip(strict, loose, strict=True))}
        return {"strict": {"prompt": sum(strict) / len(strict)}, "loose": {"prompt": sum(loose) / len(loose)},
                "per_prompt": per}

    reference = arm([True, False, True, True])
    same = ie.compare_scores(arm([True, False, True, True]), reference, identical=True)
    assert same["same_scores"] and same["reading"] == "the same scores, prompt by prompt"
    broken = ie.compare_scores(arm([True, True, True, True]), reference, identical=True)
    assert not broken["same_scores"] and "the scoring is at fault" in broken["reading"]
    other = ie.compare_scores(arm([False, True, True, False]), reference, identical=False, resamples=500)
    assert other["strict_prompt_difference"]["point"] == pytest.approx(2 / 4 - 3 / 4)
    assert (other["pass_to_fail"], other["fail_to_pass"]) == (2, 1)
    low, high = other["strict_prompt_difference"]["low"], other["strict_prompt_difference"]["high"]
    assert -1.0 <= low <= -0.25 <= high <= 1.0
    with pytest.raises(ValueError, match="different prompts"):
        ie.compare_scores(arm([True, True]), reference, identical=False)
    # The shorter half by the reference's lengths, ties in the table's order; an odd count gives the longer more.
    assert ie.halves({"a": 5, "b": 1, "c": 5, "d": 2, "e": 9}) == (["b", "d"], ["a", "c", "e"])
    assert ie.halves({"a": 3, "b": 3}) == (["a"], ["b"]) and ie.halves({"a": 3}) == ([], ["a"])
    one = {"ar": {"decode_tokens": [4.0], "decode_seconds": [2.0]}, "x": {"decode_tokens": [4.0], "decode_seconds": [1.0]}}
    speeds = ie._half_speedups(one, ["a"], "ar", ([], ["a"]), 100, 0)
    assert speeds["x"]["shorter"] is None and speeds["x"]["longer"]["point"] == pytest.approx(2.0)


@pytest.fixture(scope="module")
def protocol(tiny, tmp_path_factory):  # noqa: F811
    """IFEval-shaped prompts for the tiny target, its decode table in float32 (ar, a1 and a2 at G = 2, a1's
    accepted-prefix arm) and the stand-in checker."""
    root = tmp_path_factory.mktemp("e1-ifeval")
    assert ie.main(["prompts", "--input", str(_input(root / "input_data.jsonl")), "--out", str(root / "prompts"),
                    "--expect", "4", "--every", "2"]) == 0
    assert de.main(["--model", str(tiny / "model"), "--drafter", f"a1={tiny / 'a1'}", "--drafter",
                    f"a2={tiny / 'a2'}", "--prompts", str(root / "prompts" / "ifeval.jsonl"), "--arms", "ar", "a1:2",
                    "a2:2", "a1:2:clean", "--max-new-tokens", "10", "--dtype", "fp32", "--device", "cpu",
                    "--warmup", "0", "--out", str(root / "t1")]) == 0
    return root, _standin(root / "checker")


def _score(tiny, table, root, checker):  # noqa: F811
    assert ie.main(["score", "--table", str(table), "--model", str(tiny / "model"), "--input",
                    str(root / "prompts" / "input_data.jsonl"), "--checker", str(checker), "--python", sys.executable,
                    "--nltk-data", str(root / "nltk"), "--home", str(root / "home")]) == 0
    return json.loads((table / "ifeval" / "scores.json").read_text())


def _stops(tiny):  # noqa: F811
    configured = json.loads((tiny / "model" / "generation_config.json").read_text())["eos_token_id"]
    return [configured] if isinstance(configured, int) else configured


def test_a_table_scored_and_read(tiny, protocol, capsys):  # noqa: F811
    root, checker = protocol
    table = root / "t1"
    scores = _score(tiny, table, root, checker)
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny / "model")
    stops = _stops(tiny)
    samples = [json.loads(line) for line in (table / "samples.jsonl").read_text().splitlines()]
    assert scores["stop_ids"] == sorted(stops) and scores["max_new_tokens"] == 10
    assert set(scores["arms"]) == {"ar", "a1-2", "a2-2", "a1-2-clean"}
    for name, scored in scores["arms"].items():
        records = [r for r in samples if r["arm"] == name]
        lists = []
        for r, key in zip(records, KEYS, strict=True):                   # by hand: cut, decode, the stand-in's rule
            end = next((i for i, t in enumerate(r["tokens"]) if t in stops), len(r["tokens"]))
            lists.append(_by_rule(tokenizer.decode(r["tokens"][:end], skip_special_tokens=True), 1 + key % 2))
        assert scored["strict"] == _accuracy([x[0] for x in lists])
        assert scored["loose"] == _accuracy([x[1] for x in lists])
        assert scored["reached_budget"] == sum(len(r["tokens"]) == 10 and not set(r["tokens"]) & set(stops)
                                               for r in records)
        assert scored["mean_tokens"] == pytest.approx(sum(len(r["tokens"]) for r in records) / 4)
    out = root / "read"
    assert ie.main(["read", "--tables", str(table), "--beside", f"t1={table}", "--out", str(out)]) == 0
    result = json.loads((out / "protocol.json").read_text())
    t = result["tables"][0]
    assert t["kind"] == "pytorch" and t["reference"] == "ar" and t["prompts"] == 4
    assert {a: (x["exact"], x["of"]) for a, x in t["x1"].items()} == {
        "a1-2": (4, 4), "a2-2": (4, 4), "a1-2-clean": (4, 4)}                # float32: the verified arms are exact
    assert "x1_partings" not in t
    assert set(t["x2"]["r2"]) == {"a1", "a2"} and t["x2"]["r7"]["second"] == "a2-2"
    assert t["x3"]["development"]["tokens_per_cycle"] == t["x3"]["tokens_per_cycle"]
    assert all(x["identical"] and x["same_scores"] for x in t["x4"]["against"].values())
    assert t["x4"]["reading"] == "every identical arm scores as its reference, prompt by prompt"
    assert t["x5"]["reached_budget"] == {a: s["reached_budget"] for a, s in scores["arms"].items()}
    assert set(t["x5"]["by_length"]) == {"a1-2", "a2-2", "a1-2-clean"}
    assert all(x["shorter"]["prompts"] == 2 and x["longer"]["prompts"] == 2 for x in t["x5"]["by_length"].values())
    text = (out / "protocol.md").read_text()
    assert "- X1, a1-2: 4 of 4 responses token-identical with `ar`'s." in text
    assert "- X4: every identical arm scores as its reference, prompt by prompt." in text
    capsys.readouterr()


def test_a_parting_in_a_float32_table_is_scored_by_the_target(tiny, protocol, tmp_path):  # noqa: F811
    from chat_vpa.e1_common import chat_ids, load_target
    from chat_vpa.e1_p2 import classify, score_parting

    root, checker = protocol
    table = tmp_path / "t1"
    shutil.copytree(root / "t1", table, ignore=shutil.ignore_patterns("ifeval"))
    samples = [json.loads(line) for line in (table / "samples.jsonl").read_text().splitlines()]
    ar = next(r for r in samples if r["arm"] == "ar" and r["id"] == "ifeval-11")
    changed = next(r for r in samples if r["arm"] == "a1-2" and r["id"] == "ifeval-11")
    other = 6 + (ar["tokens"][1] - 5) % 90                               # a printable token that is not ar's
    changed["tokens"] = [ar["tokens"][0], other, *ar["tokens"][2:]]
    (table / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
    summary = json.loads((table / "summary.json").read_text())
    summary["arms"]["a1-2"]["exact"] = 3
    summary["arms"]["a1-2"]["first_differences"] = {"ifeval-11": 1}
    (table / "summary.json").write_text(json.dumps(summary))
    _score(tiny, table, root, checker)
    out = tmp_path / "read"
    assert ie.main(["read", "--tables", str(table), "--model", str(tiny / "model"), "--prompts",
                    str(root / "prompts" / "ifeval.jsonl"), "--device", "cpu", "--out", str(out)]) == 0
    t = json.loads((out / "protocol.json").read_text())["tables"][0]
    [row] = t["x1_partings"]["a1-2"]
    model, tokenizer = load_target(tiny / "model", "fp32", torch.device("cpu"))
    expected = score_parting(model, chat_ids(tokenizer, TEXTS[1]), ar["tokens"][:1], ar["tokens"][1], other,
                             torch.device("cpu"))
    assert (row["id"], row["index"]) == ("ifeval-11", 1)
    assert {k: row[k] for k in expected} == pytest.approx(expected)
    assert row["kind"] == classify(expected["plain_rank"], expected["speculating_rank"], expected["gap"])
    against = t["x4"]["against"]["a1-2"]
    assert not against["identical"] and against["pass_to_fail"] + against["fail_to_pass"] <= 1
    scores = json.loads((table / "ifeval" / "scores.json").read_text())["arms"]
    a = [scores["a1-2"]["per_prompt"][f"ifeval-{k}"]["strict"] for k in KEYS]
    b = [scores["ar"]["per_prompt"][f"ifeval-{k}"]["strict"] for k in KEYS]
    assert against["strict_prompt_difference"]["point"] == pytest.approx((sum(a) - sum(b)) / 4)
    assert "ifeval-11`, token 1:" in (out / "protocol.md").read_text()


def _vllm_table(path, keys, budget):
    """A vLLM table by hand: off-1, a1-6, a2-6 and off-2, summarized by e1_vllm itself."""
    from chat_vpa import e1_vllm

    arms = {"off-1": (0.10, [[30, 31, 32, 1], [40] * budget]), "a1-6": (0.05, [[30, 31, 32, 1], [40] * budget]),
            "a2-6": (0.04, [[30, 33, 1], [40] * budget]), "off-2": (0.10, [[30, 31, 32, 1], [40] * budget])}
    for n, (tag, (seconds, tokens)) in enumerate(arms.items()):
        directory = path / "arms" / tag
        directory.mkdir(parents=True)
        spec = None if tag.startswith("off") else {"acceptance_histogram": [1, 1], "num_draft_tokens": 6,
                                                    "num_spec_tokens": 6}
        with open(directory / "samples.jsonl", "w") as handle:
            for key, t in zip(keys, tokens, strict=True):
                handle.write(json.dumps({"id": f"ifeval-{key}", "prompt_tokens": 9, "tokens": t, "text": "",
                                         "finish_reason": "stop", "seconds": seconds * len(t) + 0.01,
                                         "prefill_seconds": 0.01, "decode_seconds": seconds * max(len(t) - 1, 1),
                                         "spec": spec}) + "\n")
        (directory / "arm.json").write_text(json.dumps({
            "arm": "off" if tag.startswith("off") else "mtp:6", "tag": tag, "environment": {"runtime": "vLLM"},
            "engine": {}, "startup_seconds": 1.0, "finished": n, "max_new_tokens": budget, "warmup": 0,
            "prompts": {"file": "x", "sha256": "x", "count": len(keys), "token_ids_sha256": "same"}}))
    assert e1_vllm.main(["summarize", "--out", str(path), "--resamples", "200"]) == 0
    return path


def test_a_vllm_table_is_scored_against_off_1_and_read_behind_its_drift(tiny, protocol, tmp_path, capsys):  # noqa: F811
    root, checker = protocol
    table = _vllm_table(tmp_path / "t4", [7, 11], 12)
    scores = _score(tiny, table, root, checker)
    assert scores["kind"] == "vllm" and set(scores["arms"]) == {"off-1", "a1-6", "a2-6", "off-2"}
    assert all(s["reached_budget"] == 1 and s["prompts"] == 2 for s in scores["arms"].values())
    out = tmp_path / "read"
    assert ie.main(["read", "--vllm", str(table), "--out", str(out)]) == 0
    t = json.loads((out / "protocol.json").read_text())["tables"][0]
    assert t["kind"] == "vllm" and t["reference"] == "off-1" and t["drift"]["read"]
    assert {a: x["same_tokens"] for a, x in t["x1"].items()} == {"a1-6": 2, "a2-6": 1, "off-2": 2}
    assert t["x4"]["against"]["a1-6"]["identical"] and t["x4"]["against"]["off-2"]["same_scores"]
    assert not t["x4"]["against"]["a2-6"]["identical"]
    assert set(t["x2"]["r2"]) == {"a1", "a2"} and t["x2"]["r7"]["second"] == "a2-6"
    assert math.isfinite(t["x5"]["by_length"]["a1-6"]["longer"]["point"])
    # off-2 decodes at off-1's rate on every prompt (by construction): exactly 1 in the drift and in both halves,
    # and the drift's ratio is printed beside its reading
    assert (t["drift"]["ratio"], t["drift"]["low"], t["drift"]["high"]) == pytest.approx((1.0, 1.0, 1.0))
    assert all(t["x5"]["by_length"]["off-2"][h]["point"] == pytest.approx(1.0) for h in ("shorter", "longer"))
    assert ("- Drift (S11): `off-2` over `off-1` 1.000 [1.000, 1.000], inside [0.98, 1.02]: R2 and R7 are read."
            in (out / "protocol.md").read_text())
    capsys.readouterr()


@pytest.mark.skipif(not os.environ.get("CHAT_VPA_IFEVAL"), reason="CHAT_VPA_IFEVAL=CHECKOUT:PYTHON:NLTK_DATA not set")
def test_the_real_checker_gives_its_selftest_numbers_through_the_scorer(tmp_path):
    checkout, python, nltk_data = (Path(p) for p in os.environ["CHAT_VPA_IFEVAL"].split(":"))
    data = checkout / "instruction_following_eval" / "data"
    rows = ie.read_input(data / "input_data.jsonl")
    shipped = {}
    for line in (data / "input_response_data_gpt4_20231107_145030.jsonl").read_text().splitlines():
        r = json.loads(line)
        shipped[r["prompt"]] = r["response"]
    texts = {ie.prompt_id(r["key"]): shipped[r["prompt"]] for r in rows if r["prompt"] in shipped}
    scored = ie.score_texts(texts, rows, python, checkout, nltk_data, tmp_path / "out")
    assert scored["prompts"] == 540
    assert (round(scored["strict"]["prompt"], 4), round(scored["strict"]["instruction"], 4)) == (0.7722, 0.8377)
    assert (round(scored["loose"]["prompt"], 4), round(scored["loose"]["instruction"], 4)) == (0.7981, 0.8570)
