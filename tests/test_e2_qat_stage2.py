# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2 Track 2's Stage 2 (docs/e2_qat.md, Section 6): the office tasks and their scores (chat_vpa/e2_qat_office.py),
the custom target's LoRA, loss, merge and quantisation types (e2_qat_target.py), the plans, the format gate, the
sealed prompts, the readings and the bundle on runs set by hand (e2_qat_stage2.py), the local benchmark's numbers
(e2_qat_bench.py), and the whole pipeline on tiny stand-ins with llama.cpp's CPU build (run only where E2 Track 2's
setup has placed llama.cpp)."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import pytest
import torch
from test_e2_qat_mirror import llama_dir  # the tests' directory is on the path
from test_e2_qat_stage0 import _record, _write_cell

from chat_vpa import e2_qat_bench, e2_qat_stage2, e2_qat_target
from chat_vpa.e2_qat_office import (
    INSTRUCTIONS,
    KINDS,
    canon,
    clean,
    examples,
    gold_facts,
    has_batchim,
    josa,
    raw_pii,
    score,
    score_many,
)
from chat_vpa.e2_qat_stage2 import (
    SEALED_G,
    end_ids,
    hangul_share,
    loops,
    plan_a,
    plan_b,
    plan_f,
    read_format,
    read_stage2,
    render,
    sealed_rows,
    template_check,
    until_end,
)
from chat_vpa.e2_qat_target import (
    LoRALinear,
    SFTConfig,
    add_lora,
    batch_loss,
    block_changes,
    capped_cross_entropy,
    compare_metadata,
    compare_types,
    deltas,
    lora_state,
    merge_checkpoint,
    micro_batches,
    sft_record,
    survival_summary,
    survival_terms,
    type_overrides,
)

transformers = pytest.importorskip("transformers")


# ---------------------------------------------------------------------------------------------
# The office tasks
# ---------------------------------------------------------------------------------------------


def test_every_gold_response_scores_itself() -> None:
    for task in examples(140, "test-gold", "eval"):
        s = score(task["kind"], task["gold"], task["gold"], task["prompt"])
        assert s == {"house": 1, "line_share": 1.0, "content": 1, "fact_share": 1.0, "missing": [], "left": []}, \
            task["id"]


def test_scores_accept_chatter_and_reject_changes() -> None:
    rows = examples(14, "test-score", "train")
    meeting = next(r for r in rows if r["kind"] == "meeting")
    chatty = "\uc694\uc57d\ud588\uc2b5\ub2c8\ub2e4.\n\n" + meeting["gold"] + "\n\n\ub3c4\uc6c0\uc774 \ub418\uc5c8\uae30\ub97c \ubc14\ub78d\ub2c8\ub2e4."
    assert score("meeting", chatty, meeting["gold"])["house"] == 1
    lines = meeting["gold"].splitlines()
    dropped = "\n".join(lines[:2] + lines[3:])
    assert score("meeting", dropped, meeting["gold"])["house"] == 0
    assert score("meeting", "\n".join(reversed(lines)), meeting["gold"])["house"] == 0    # the order counts
    email = next(r for r in rows if r["kind"] == "email_json")
    obj = json.loads(email["gold"].split("```json", 1)[1].split("```", 1)[0])
    assert score("email_json", json.dumps(obj, ensure_ascii=False), email["gold"])["house"] == 1  # fenced or not
    first = next(iter(obj))
    changed = {**obj, first: str(obj[first]) + "x"}
    s = score("email_json", "```json\n" + json.dumps(changed, ensure_ascii=False) + "\n```", email["gold"])
    assert s["house"] == 0 and s["line_share"] == pytest.approx((len(obj) - 1) / len(obj))
    many = score_many(rows[:7], {r["id"]: r["gold"] for r in rows[:7]})
    assert many["house"] == many["content"] == 1.0 and many["prompts"] == 7 and set(many["by_kind"]) == set(KINDS)


def test_examples_are_seeded_and_take_the_kinds_in_turn() -> None:
    a, b = examples(21, "same"), examples(21, "same")
    assert a == b and [r["kind"] for r in a] == list(KINDS) * 3
    assert a != examples(21, "other") and [r["id"] for r in a][:2] == ["office/same/0", "office/same/1"]


def test_the_fourth_phrasing_is_held_out() -> None:
    for task in examples(56, "phrasing", "eval"):
        index = task["number"] // len(KINDS)
        held = INSTRUCTIONS[task["kind"]][3]
        assert task["held_out_phrasing"] == (index % 2 == 1)
        assert task["prompt"].startswith(held) == (index % 2 == 1)
    assert not any(t["prompt"].startswith(INSTRUCTIONS[t["kind"]][3]) for t in examples(56, "phrasing", "train"))


def test_korean_particles() -> None:
    assert has_batchim("\ud55c") and not has_batchim("\uac00") and has_batchim("'\uc911\uac04'")
    assert josa("\uc11c\uc6b8", "\uc73c\ub85c/\ub85c") == "\uc11c\uc6b8\ub85c"            # rieul takes the short form
    assert josa("\ubd80\uc0b0", "\uc73c\ub85c/\ub85c") == "\ubd80\uc0b0\uc73c\ub85c"
    assert josa("\ud68c\uc758", "\uc744/\ub97c") == "\ud68c\uc758\ub97c"
    assert josa("3", "\uc744/\ub97c") == "3\uc744" and josa("2", "\uc774/\uac00") == "2\uac00"
    assert josa("1", "\uc73c\ub85c/\ub85c") == "1\ub85c" and josa("6", "\uc73c\ub85c/\ub85c") == "6\uc73c\ub85c"


# ---------------------------------------------------------------------------------------------
# Both rules (6.13): the registered house rule, and the content rule of the author's amendment (D29)
# ---------------------------------------------------------------------------------------------

EVAL = examples(64, "eval", "eval")             # the measurement's office tasks (b.jsonl's)

# f/custom's responses on the server (6 December 2026): eval/2's as the author pasted it, eval/1's and eval/0's
# written out from his description (the input's labels as keys; minutes under another heading, every value kept)
QUOTED_INCIDENT = ('{"\uc0ac\uace0 \uc720\ud615": "\uc545\uc131\ucf54\ub4dc \uac10\uc5fc", "\ubc1c\uc0dd \uc77c\uc2dc": "2027-03-09 01:11", "\ud0d0\uc9c0 \uacbd\ub85c": "\uc0ac\uc6a9\uc790 \uc2e0\uace0", '
                   '"\uc2ec\uac01\ub3c4": "\uc911\uac04", "\ucc98\ub9ac \uc0c1\ud0dc": "\uc870\uce58 \uc644\ub8cc", "\uc870\uce58 \uc0ac\ud56d": ["\ube44\ubc00\ubc88\ud638 \ucd08\uae30\ud654", "\ubc31\uc2e0 \uc815\ubc00 \uac80\uc0ac", '
                   '"\uad00\ub828 \uba54\uc77c \ucc28\ub2e8"], "\uc601\ud5a5 \uc790\uc0b0": "\ud30c\uc77c \uc11c\ubc84 5\ub300"}<turn|>')
LABELLED_EMAIL = {"\uc81c\ubaa9": "[\uace0\uac1d \ub9cc\uc871\ub3c4 \uc870\uc0ac] \uc77c\uc815 \ud655\uc778 \uc694\uccad", "\ubcf4\ub0b8 \uc0ac\ub78c": "\uc624\ud558\uc740 (\ubcf4\uc548\ud300)", "\ubc1b\ub294 \uc0ac\ub78c": "\uc601\uc5c5\ud300 \ub2f4\ub2f9\uc790",
                  "\uc694\uccad \uc0ac\ud56d": ["\ub2f4\ub2f9\uc790 \uc5f0\ub77d\ucc98\ub97c \ud68c\uc2e0", "\uac80\ud1a0 \uc758\uacac\uc744 \uba54\uc77c\ub85c \uc804\ub2ec", "\ucc38\uc11d \uac00\ub2a5 \uc5ec\ubd80\ub97c \ud68c\uc2e0"],
                  "\ud68c\uc2e0 \uae30\ud55c": "2026\ub144 5\uc6d4 21\uc77c", "\ubb38\uc758\ucc98": "010-2134-2962"}
RESTYLED_MINUTES = """## \uc0ac\ub0b4 \ud68c\uc758\ub85d

**\uc77c\uc2dc:** 2027\ub144 7\uc6d4 29\uc77c 14:00
**\uc7a5\uc18c:** 3\uce35 \ub300\ud68c\uc758\uc2e4
**\ucc38\uc11d\uc790:** \uc548\uc2dc\uc6b0, \uc2e0\ud0dc\uc724, \uc815\uc2b9\ubbfc, \uc815\uc218\ube48, \uc7a5\uc9c0\ubbfc
**\uc548\uac74:** \uac1c\uc778\uc815\ubcf4 \ubcf4\ud638 \uc810\uac80

### \uacb0\uc815 \uc0ac\ud56d
- \uc7a5\ube44 \uad50\uccb4 \uc608\uc0b0 1,750\ub9cc \uc6d0 \ud655\uc815
- \ub2e4\uc74c \ud68c\uc758: 2027\ub144 8\uc6d4 18\uc77c \uac1c\ucd5c

### \ud6c4\uc18d \uc870\uce58
| \ub2f4\ub2f9\uc790 | \uc5c5\ubb34 | \ub9c8\uac10\uc77c |
| --- | --- | --- |
| \uc815\uc2b9\ubbfc | \uc11c\ubc84 \uc811\uadfc \uad8c\ud55c \uc815\ub9ac | 8\uc6d4 27\uc77c (\uae08) |
| \uc2e0\ud0dc\uc724 | \uace0\uac1d \uc124\ubb38 \uacb0\uacfc \ubd84\uc11d | 8\uc6d4 16\uc77c (\uc6d4) |
| \uc7a5\uc9c0\ubbfc | \uacc4\uc57d\uc11c \ucd08\uc548 \uac80\ud1a0 | 8\uc6d4 22\uc77c (\uc77c) |"""


def test_the_custom_files_responses_under_both_rules() -> None:
    """eval/0 to 2 are trained phrasings. The registered rule already scores eval/2's pasted response 1 (its keys in
    another order, no fence, an end marker after it); the content rule also takes eval/1's labels and eval/0's
    restyled minutes, which the house rule does not."""
    meeting, email, incident = EVAL[0], EVAL[1], EVAL[2]
    assert [meeting["kind"], email["kind"], incident["kind"]] == ["meeting", "email_json", "incident_json"]
    assert not any(r["held_out_phrasing"] for r in EVAL[:7]) and all(r["held_out_phrasing"] for r in EVAL[7:14])
    s = score(incident["kind"], QUOTED_INCIDENT, incident["gold"])
    assert s["house"] == 1 and s["content"] == 1
    labelled = "```json\n" + json.dumps(LABELLED_EMAIL, ensure_ascii=False, indent=2) + "\n```"
    s = score(email["kind"], labelled, email["gold"])
    assert s["house"] == 0 and s["line_share"] == pytest.approx(2 / 7) and s["content"] == 1
    s = score(meeting["kind"], RESTYLED_MINUTES, meeting["gold"])
    assert s["house"] == 0 and s["content"] == 1 and s["fact_share"] == 1.0


def test_content_needs_every_fact_where_it_belongs() -> None:
    meeting, email, expense, pii = EVAL[0], EVAL[1], EVAL[3], EVAL[5]
    s = score(meeting["kind"], RESTYLED_MINUTES.replace(", \uc815\uc218\ube48", ""), meeting["gold"])
    assert s["content"] == 0 and s["missing"] == ["\uc815\uc218\ube48"]
    swapped = RESTYLED_MINUTES.replace("| \uc815\uc2b9\ubbfc | \uc11c\ubc84", "| \uc2e0\ud0dc\uc724 | \uc11c\ubc84").replace("| \uc2e0\ud0dc\uc724 | \uace0\uac1d", "| \uc815\uc2b9\ubbfc | \uace0\uac1d")
    s = score(meeting["kind"], swapped, meeting["gold"])         # every name is there, two rows are someone else's
    assert s["content"] == 0 and s["missing"] == ["\uc815\uc2b9\ubbfc \uc11c\ubc84\uc811\uadfc\uad8c\ud55c\uc815\ub9ac 08-27", "\uc2e0\ud0dc\uc724 \uace0\uac1d\uc124\ubb38\uacb0\uacfc\ubd84\uc11d 08-16"]
    rows = RESTYLED_MINUTES.splitlines()
    reordered = "\n".join(rows[:-3] + rows[-1:] + rows[-3:-1])        # the rows in another order: still the content
    assert score(meeting["kind"], reordered, meeting["gold"])["content"] == 1
    nested = RESTYLED_MINUTES.replace("| \uc815\uc2b9\ubbfc | \uc11c\ubc84 \uc811\uadfc \uad8c\ud55c \uc815\ub9ac | 8\uc6d4 27\uc77c (\uae08) |",
                                      "- \ub2f4\ub2f9\uc790: \uc815\uc2b9\ubbfc\n  - \uc5c5\ubb34: \uc11c\ubc84 \uc811\uadfc \uad8c\ud55c \uc815\ub9ac\n  - \uae30\ud55c: 8\uc6d4 27\uc77c")
    assert score(meeting["kind"], nested, meeting["gold"])["content"] == 1   # a list item and its indented lines
    assert score(expense["kind"], expense["gold"].replace("**323,500**", "**1,323,500**"), expense["gold"])[
        "missing"] == ["323500"]                                   # no digit glued to a number
    bullets = ("\uc815\uc0b0 \ubcf4\uace0\n\uc791\uc131\uc790 \uc815\uc2b9\ubbfc, \uc5f0\uad6c\uac1c\ubc1c\ud300\n\uae30\uac04 2026\ub144 5\uc6d4 3\uc77c\ubd80\ud130 2026\ub144 5\uc6d4 5\uc77c\uae4c\uc9c0 (\uad11\uc8fc \uc9c0\uc0ac \ubc29\ubb38)\n"
               "- \uc8fc\ucc28\ube44: 203,500\uc6d0\n- \uad50\ud1b5\ube44: 120,000\uc6d0\n\ucd1d\uc561: 323,500\uc6d0")
    assert score(expense["kind"], bullets, expense["gold"])["content"] == 1
    phone = "010-6598-8949"
    s = score(pii["kind"], pii["gold"] + f"\n(\uc6d0\ub798 \ubc88\ud638 {phone})", pii["gold"], pii["prompt"])
    assert s["house"] == 1 and s["content"] == 0 and s["left"] == [phone]   # the house rule allows other lines
    assert score(pii["kind"], pii["gold"].replace("\uc724**", "\uc724\u25cb\u25cb"), pii["gold"], pii["prompt"])["content"] == 0
    obj = dict(LABELLED_EMAIL)
    del obj["\ubb38\uc758\ucc98"]
    s = score(email["kind"], json.dumps(obj, ensure_ascii=False), email["gold"])
    assert s["content"] == 0 and s["missing"] == ["010-2134-2962"]
    prose = "\n".join(f"{k}: {v}" for k, v in LABELLED_EMAIL.items())       # every value, but no JSON
    assert score(email["kind"], prose, email["gold"])["content"] == 0


def test_responses_end_at_their_first_end_marker() -> None:
    meeting, email = EVAL[0], EVAL[1]
    assert clean("abc<turn|>def") == "abc" and clean("abc<end_of_turn>x") == "abc" and clean("abc") == "abc"
    s = score(meeting["kind"], meeting["gold"] + "\n<turn|>\n" + "\ubaa8\ub974\uaca0\uc2b5\ub2c8\ub2e4", meeting["gold"])
    assert s["house"] == 1 and s["content"] == 1
    s = score(meeting["kind"], "<turn|>\n" + meeting["gold"], meeting["gold"])     # after the end: not the response
    assert s["house"] == 0 and s["content"] == 0
    obj = json.loads(email["gold"].split("```json", 1)[1].split("```", 1)[0])
    trailing = json.dumps(obj, ensure_ascii=False) + "\n\n\ud0a4\ub294 {\uc81c\ubaa9, \ubc1c\uc2e0\uc790, ...} \uc785\ub2c8\ub2e4."     # braces after the object
    s = score(email["kind"], trailing, email["gold"])
    assert s["house"] == 1 and s["content"] == 1


def test_canonical_notation() -> None:
    assert canon("2027\ub144 7\uc6d4 29\uc77c") == canon("2027-07-29") == canon("2027.7.29") == "2027-07-29"
    assert canon("8\uc6d4 27\uc77c(\uae08)") == canon("8\uc6d4 27\uc77c (\uae08)") == canon("8 \uc6d4 27 \uc77c") == "08-27"
    assert canon("1\uc2dc 11\ubd84") == canon("01:11") == canon("1:11") == "01:11"
    assert canon("2027-03-09T01:11") == canon("2027-03-09 01:11") == "2027-03-09 01:11"
    assert canon("1,750\ub9cc \uc6d0") == canon("1750\ub9cc\uc6d0") == canon("17,500,000\uc6d0") == "17500000\uc6d0"
    assert canon("**\ud569\uacc4:** 323,500 \uc6d0") == "\ud569\uacc4323500\uc6d0" and canon("\uc774\ub984: 2\uac74") == "\uc774\ub9842\uac74"
    assert canon("\uae40**", stars=True) == "\uae40**" and canon("\uae40**") == "\uae40"
    assert canon("010-2134-2962") == "010-2134-2962" and canon("\ub0b4\uc120 1234") == "\ub0b4\uc1201234"
    assert canon("M***@Example.com", stars=True) == "m***@example.com"


def test_gold_facts_by_hand() -> None:
    """The facts of the measurement's first seven tasks, read off their gold responses by hand."""
    assert gold_facts("meeting", EVAL[0]["gold"]) == [
        (("2027-07-29",), "any"), (("14:00",), "any"), (("3\uce35\ub300\ud68c\uc758\uc2e4",), "any"), (("\uc548\uc2dc\uc6b0",), "any"),
        (("\uc2e0\ud0dc\uc724",), "any"), (("\uc815\uc2b9\ubbfc",), "any"), (("\uc815\uc218\ube48",), "any"), (("\uc7a5\uc9c0\ubbfc",), "any"),
        (("\uac1c\uc778\uc815\ubcf4\ubcf4\ud638\uc810\uac80",), "any"), (("\uc7a5\ube44\uad50\uccb4", "17500000\uc6d0"), "line"), (("2027-08-18",), "line"),
        (("\uc815\uc2b9\ubbfc", "\uc11c\ubc84\uc811\uadfc\uad8c\ud55c\uc815\ub9ac", "08-27"), "line"), (("\uc2e0\ud0dc\uc724", "\uace0\uac1d\uc124\ubb38\uacb0\uacfc\ubd84\uc11d", "08-16"), "line"),
        (("\uc7a5\uc9c0\ubbfc", "\uacc4\uc57d\uc11c\ucd08\uc548\uac80\ud1a0", "08-22"), "line")]
    assert gold_facts("email_json", EVAL[1]["gold"]) == [((v,), "json") for v in (
        "[\uace0\uac1d\ub9cc\uc871\ub3c4\uc870\uc0ac]\uc77c\uc815\ud655\uc778\uc694\uccad", "\uc624\ud558\uc740", "\ubcf4\uc548\ud300", "\uc601\uc5c5\ud300\ub2f4\ub2f9\uc790", "\ub2f4\ub2f9\uc790\uc5f0\ub77d\ucc98\ub97c\ud68c\uc2e0", "\uac80\ud1a0\uc758\uacac\uc744\uba54\uc77c\ub85c\uc804\ub2ec",
        "\ucc38\uc11d\uac00\ub2a5\uc5ec\ubd80\ub97c\ud68c\uc2e0", "2026-05-21", "010-2134-2962")]
    assert gold_facts("incident_json", EVAL[2]["gold"]) == [((v,), "json") for v in (
        "\uc545\uc131\ucf54\ub4dc\uac10\uc5fc", "2027-03-09", "01:11", "\uc0ac\uc6a9\uc790\uc2e0\uace0", "\ud30c\uc77c\uc11c\ubc845\ub300", "\uc911\uac04", "\ube44\ubc00\ubc88\ud638\ucd08\uae30\ud654", "\ubc31\uc2e0\uc815\ubc00\uac80\uc0ac",
        "\uad00\ub828\uba54\uc77c\ucc28\ub2e8", "\uc870\uce58\uc644\ub8cc")]
    assert gold_facts("expense_report", EVAL[3]["gold"]) == [
        (("\uc815\uc2b9\ubbfc",), "any"), (("\uc5f0\uad6c\uac1c\ubc1c\ud300",), "any"), (("2026-05-03",), "any"), (("2026-05-05",), "any"),
        (("\uad11\uc8fc\uc9c0\uc0ac\ubc29\ubb38",), "any"), (("\uc8fc\ucc28\ube44", "203500"), "line"), (("\uad50\ud1b5\ube44", "120000"), "line"), (("323500",), "line")]
    assert gold_facts("policy_qa", EVAL[4]["gold"]) == [((v,), "any") for v in (
        "345000\uc6d0", "\uc81c5\uc870", "\uc219\ubc15\ube44", "\ubd80\uc7a5", "115000\uc6d0", "3\ubc15", "\uc81c2\uc870")]
    assert gold_facts("pii_mask", EVAL[5]["gold"]) == [((v,), "any") for v in (
        "11:46", "\uc724**", "010-****-8949", "\uc7a5**", "\ud55c**", "010-****-4587", "\uc774\ub9843\uac74", "\uc804\ud654\ubc88\ud6382\uac74", "\uc774\uba54\uc77c0\uac74")]
    assert raw_pii(EVAL[5]["prompt"], EVAL[5]["gold"]) == ["010-3669-4587", "010-6598-8949", "\uc724\uc9c0\ud6c8", "\uc7a5\uc2b9\ubbfc", "\ud55c\uc720\uc9c4"]
    assert gold_facts("todo", EVAL[6]["gold"]) == [
        (("12-06", "\uacc4\uc57d\uc11c\ucd08\uc548\uac80\ud1a0", "\uc7a5\uac74\uc6b0"), "line"), (("12-06", "\uc11c\ubc84\uc811\uadfc\uad8c\ud55c\uc815\ub9ac", "\uc7a5\uac74\uc6b0"), "line"),
        (("12-20", "\uc2e0\uaddc\uc785\uc0ac\uc790\uacc4\uc815\ubc1c\uae09", "\uc7a5\uac74\uc6b0"), "line")]


def test_copied_facts_are_in_the_input() -> None:
    """Where the gold copies its values from the input, every fact is in the input: no heading, label or fixed
    sentence of the house template is taken for a fact."""
    for task in examples(140, "facts", "eval"):
        if task["kind"] in ("meeting", "email_json", "incident_json", "todo"):
            text = canon(task["prompt"].split("\n\n", 1)[1])
            for values, _ in gold_facts(task["kind"], task["gold"]):
                assert all(v in text for v in values), (task["id"], values)


def test_score_many_by_rule_and_phrasing() -> None:
    rows = EVAL[:14]
    responses = {r["id"]: r["gold"] for r in rows[:7]} | {r["id"]: "\ubaa8\ub974\uaca0\uc2b5\ub2c8\ub2e4." for r in rows[7:]}
    many = score_many(rows, responses)
    assert many["prompts"] == 14 and many["house"] == many["content"] == 0.5
    assert many["trained_phrasing"] == {"prompts": 7, "house": 1.0, "content": 1.0}
    assert many["held_out_phrasing"] == {"prompts": 7, "house": 0.0, "content": 0.0}
    assert all(many["by_kind"][k] == {"prompts": 2, "house": 0.5, "content": 0.5} for k in KINDS)


# ---------------------------------------------------------------------------------------------
# The custom target: LoRA, the loss, the merge, the quantisation types
# ---------------------------------------------------------------------------------------------


def tiny_conditional(seed: int = 0):
    """A tiny Gemma 4 for conditional generation (text only) with E2B's features: sliding and full blocks, KV sharing
    in the upper 3, double-wide MLPs, per-layer embeddings and the logit soft cap."""
    torch.manual_seed(seed)
    text = dict(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=5, num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, global_head_dim=16, sliding_window=8,
                layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
                             "full_attention"],
                final_logit_softcapping=30.0, vocab_size_per_layer_input=96, hidden_size_per_layer_input=8,
                num_kv_shared_layers=2, use_double_wide_mlp=True, max_position_embeddings=256, pad_token_id=0)
    config = transformers.Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    model = transformers.Gemma4ForConditionalGeneration(config)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.1)
    return model.eval()


def _randomize_lora(model, scale: float = 0.05, seed: int = 1) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.copy_(torch.randn(m.lora_b.shape, generator=generator) * scale)


def test_lora_linear_adds_the_scaled_product() -> None:
    torch.manual_seed(0)
    base = torch.nn.Linear(5, 3)
    layer = LoRALinear(base, rank=2, alpha=6.0, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        layer.lora_b.copy_(torch.randn(3, 2))
    x = torch.randn(4, 5)
    w, b = base.weight.double(), base.bias.double()
    a, bb = layer.lora_a.double(), layer.lora_b.double()
    expected = x.double() @ w.t() + b + 3.0 * (x.double() @ a.t()) @ bb.t()
    torch.testing.assert_close(layer(x).double(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(layer.delta().double(), 3.0 * bb @ a, rtol=1e-5, atol=1e-6)


def test_add_lora_starts_at_the_base_and_trains_only_the_factors() -> None:
    model = tiny_conditional()
    ids = torch.randint(1, 96, (2, 11))
    before = model(input_ids=ids).logits
    names = add_lora(model.model.language_model, rank=4, alpha=8.0, seed=0)
    after = model(input_ids=ids).logits
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert any(n.endswith("q_proj") for n in names) and any(n.endswith("down_proj") for n in names)
    # the KV-sharing blocks have no k and v of their own
    shared = [n for n in names if n.startswith("layers.4.")]
    assert not any(n.endswith(("k_proj", "v_proj")) for n in shared)
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trained and all(n.endswith(("lora_a", "lora_b")) for n in trained)


def test_merged_checkpoint_is_the_adapted_model(tmp_path: Path) -> None:
    model = tiny_conditional()
    model.save_pretrained(tmp_path / "base")
    adapted = copy.deepcopy(model)
    add_lora(adapted.model.language_model, rank=4, alpha=8.0, seed=0)
    _randomize_lora(adapted)
    state = lora_state(adapted.model.language_model)
    info = merge_checkpoint(tmp_path / "base", state, tmp_path / "merged")
    assert info["merged"] == len(state["layers"]) and (tmp_path / "merged" / "config.json").exists()
    merged = transformers.Gemma4ForConditionalGeneration.from_pretrained(str(tmp_path / "merged"),
                                                                         dtype=torch.float32).eval()
    ids = torch.randint(1, 96, (2, 13))
    torch.testing.assert_close(merged(input_ids=ids).logits, adapted(input_ids=ids).logits, rtol=1e-5, atol=1e-5)
    # every other tensor is the base's, bit for bit
    base_state, merged_state = model.state_dict(), merged.state_dict()
    adapted_keys = {f"model.language_model.{n}.weight" for n in state["layers"]}
    for key, value in base_state.items():
        if key not in adapted_keys:
            assert torch.equal(value, merged_state[key]), key
    for name, delta in deltas(state).items():
        key = f"model.language_model.{name}.weight"
        torch.testing.assert_close(merged_state[key], base_state[key] + delta, rtol=1e-6, atol=1e-7)


def test_write_safetensors_is_read_back(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import load_file

    torch.manual_seed(0)
    tensors = {"a": torch.randn(3, 5, dtype=torch.bfloat16), "b": torch.randn(7), "c": torch.arange(6).reshape(2, 3),
               "d": torch.randn(2, 2, dtype=torch.float16)}
    dtypes = {"a": "BF16", "b": "F32", "c": "I64", "d": "F16"}
    header = {k: {"dtype": dtypes[k], "shape": list(v.shape)} for k, v in tensors.items()}
    e2_qat_target.write_safetensors(tmp_path / "x.safetensors", list(tensors), header, tensors.__getitem__,
                                    {"format": "pt"})
    back = load_file(str(tmp_path / "x.safetensors"))
    assert set(back) == set(tensors) and all(torch.equal(back[k], v) for k, v in tensors.items())
    with safe_open(str(tmp_path / "x.safetensors"), "pt") as handle:
        assert handle.metadata() == {"format": "pt"}


def test_batch_loss_is_the_models_cross_entropy() -> None:
    model = tiny_conditional()
    ids = torch.randint(1, 96, (2, 12))
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, 9:] = False
    ids[1, 9:] = 0
    scored = torch.zeros(2, 12, dtype=torch.bool)
    scored[0, 5:] = True
    scored[1, 4:9] = True
    total, n = batch_loss(model, ids, valid, scored, chunk=3)
    logits = model(input_ids=ids, attention_mask=valid.long()).logits.double()
    expected, count = 0.0, 0
    for b in range(2):
        for t in range(1, 12):
            if scored[b, t]:
                expected -= float(torch.log_softmax(logits[b, t - 1], -1)[ids[b, t]].detach())
                count += 1
    assert n == count == 12
    assert float(total.detach()) == pytest.approx(expected, rel=1e-5)


def test_capped_cross_entropy_by_hand() -> None:
    torch.manual_seed(0)
    hidden, weight = torch.randn(7, 5) * 3, torch.randn(11, 5) * 3
    targets = torch.randint(0, 11, (7,))
    logits = (hidden.double() @ weight.double().t())
    logits = 4.0 * torch.tanh(logits / 4.0)
    expected = float(torch.nn.functional.cross_entropy(logits, targets, reduction="sum"))
    assert float(capped_cross_entropy(hidden, weight, targets, 4.0, chunk=2)) == pytest.approx(expected, rel=1e-5)


def test_micro_batches_and_records() -> None:
    assert micro_batches([5, 5, 10, 3], 12) == [[0, 1], [2], [3]]
    assert micro_batches([20], 12) == [[0]]
    assert sft_record([1, 2], [3, 4], 9, source="x") == {"ids": [1, 2, 3, 4, 9], "start": 2, "source": "x"}
    assert sft_record([1, 2], [3], None)["ids"] == [1, 2, 3]


def test_micro_batches_give_the_batchs_gradient(tmp_path: Path) -> None:
    """The gradient of a batch run as micro-batches (each loss over the whole batch's scored tokens) is the batch's.
    In float64; Gemma 4's RMSNorm computes in float32 whatever its input, so the two agree to float32's rounding
    (relative to the gradient's scale), far inside what a wrong normalisation would change (order one)."""
    model = tiny_conditional()
    add_lora(model.model.language_model, rank=4, alpha=8.0, seed=0)
    _randomize_lora(model)
    model = model.double()
    rows = [sft_record(list(range(1, 4 + i)), list(range(10, 14 + 2 * i)), 1, source="office") for i in range(5)]
    grads = []
    for micro in (4_096, 12):
        trainer = e2_qat_target.SFTTrainer(SFTConfig(steps=10, micro_tokens=micro), copy.deepcopy(model), rows, [],
                                           0, tmp_path / f"m{micro}", torch.device("cpu"))
        total = sum(len(r["ids"]) - r["start"] for r in rows)
        trainer.optimizer.zero_grad()
        trainer._forward(rows, total)
        grads.append([p.grad.clone() for p in trainer.parameters])
    scale = max(float(g.abs().max()) for g in grads[0])
    assert scale > 0
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6 * scale)


def test_learning_rate_schedule() -> None:
    cfg = SFTConfig(steps=100, lr=1e-3, warmup_fraction=0.1)
    assert cfg.learning_rate(0) == pytest.approx(1e-4) and cfg.learning_rate(9) == pytest.approx(1e-3)
    assert cfg.learning_rate(10) == pytest.approx(1e-3)
    assert cfg.learning_rate(55) == pytest.approx(1e-3 * 0.5 * (1 + math.cos(math.pi * 45 / 90)))
    assert cfg.learning_rate(100) == pytest.approx(0.0, abs=1e-12)


def test_type_overrides_copy_the_stock_files_types() -> None:
    reference = {"tensors": [
        {"name": "token_embd.weight", "type": "Q8_0", "shape": [32, 96]},
        {"name": "per_layer_token_embd.weight", "type": "Q8_0", "shape": [8, 96]},
        {"name": "blk.0.attn_q.weight", "type": "Q4_0", "shape": [32, 32]},
        {"name": "blk.0.attn_norm.weight", "type": "F32", "shape": [32]},
        {"name": "per_layer_model_proj.weight", "type": "F32", "shape": [32, 40]}]}
    extra, entries = type_overrides(reference)
    assert extra == ["--token-embedding-type", "q8_0"]
    assert entries == {r"^token_embd\.weight$": "q8_0", r"^per_layer_token_embd\.weight$": "q8_0",
                       r"^per_layer_model_proj\.weight$": "f32"}
    same = compare_types(reference, reference)
    assert same["same"] and not same["missing"] and not same["differ"]
    made = {"tensors": [{**t, "type": "Q4_0"} if t["name"] == "per_layer_model_proj.weight" else t
                        for t in reference["tensors"][1:]]}
    diff = compare_types(reference, made)
    assert not diff["same"] and diff["missing"] == ["token_embd.weight"]
    assert [d["name"] for d in diff["differ"]] == ["per_layer_model_proj.weight"]


def _gguf_file(path: Path, tensors: dict, types: dict) -> None:
    """A GGUF file of named 2-D tensors: float32 values, written as F32, F16 or BF16 (its bits by torch's rounding)."""
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "llama")
    for name, values in tensors.items():
        if types[name] == "F32":
            writer.add_tensor(name, values.numpy().astype("float32"))
        elif types[name] == "F16":
            writer.add_tensor(name, values.to(torch.float16).numpy())
        else:
            bits = values.to(torch.bfloat16).view(torch.int16).numpy().view("uint16")
            writer.add_tensor(name, bits, raw_shape=list(values.shape), raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_retype_halves_casts_bf16_to_the_stock_files_f16_in_place(tmp_path: Path) -> None:
    """The server's B0 failure of 6 December 2026: llama-quantize never converts per_layer_model_proj, so a BF16
    intermediate leaves it BF16 where Google's file holds F16. The cast is in place, rounds as torch (and ggml) round,
    touches nothing else, and gives the stock file's bytes."""
    gguf = pytest.importorskip("gguf")
    from chat_vpa.e2_qat_gguf import inventory

    torch.manual_seed(0)
    values = {"blk.0.attn_q.weight": torch.randn(4, 32), "per_layer_model_proj.weight": torch.randn(6, 16) * 0.05,
              "blk.0.ffn_up.weight": torch.randn(2, 16)}
    values["per_layer_model_proj.weight"][0, :4] = torch.tensor([3e-7, -2.5e-6, 1e-8, 0.0])   # f16 subnormals
    made_types = {"blk.0.attn_q.weight": "F32", "per_layer_model_proj.weight": "BF16", "blk.0.ffn_up.weight": "F16"}
    stock_types = {**made_types, "per_layer_model_proj.weight": "F16"}
    _gguf_file(tmp_path / "made.gguf", values, made_types)
    bf16 = {k: v.to(torch.bfloat16).float() for k, v in values.items()}       # the stock file holds f16 of bf16
    _gguf_file(tmp_path / "stock.gguf", {**values, "per_layer_model_proj.weight": bf16["per_layer_model_proj.weight"]},
               stock_types)
    before = (tmp_path / "made.gguf").read_bytes()
    reference = inventory(tmp_path / "stock.gguf")
    assert not e2_qat_target.compare_types(reference, inventory(tmp_path / "made.gguf"))["same"]
    records = e2_qat_target.retype_halves(tmp_path / "made.gguf", reference, tmp_path / "stock.gguf")
    after = (tmp_path / "made.gguf").read_bytes()
    assert len(after) == len(before) and not (tmp_path / "made-retype-backup").exists()
    assert [(r["name"], r["from"], r["to"], r["identical_to_stock"]) for r in records] == [
        ("per_layer_model_proj.weight", "BF16", "F16", True)]
    assert e2_qat_target.compare_types(reference, inventory(tmp_path / "made.gguf"))["same"]
    read = {t.name: t for t in gguf.GGUFReader(str(tmp_path / "made.gguf")).tensors}
    expected = values["per_layer_model_proj.weight"].to(torch.bfloat16).to(torch.float16)
    assert read["per_layer_model_proj.weight"].tensor_type.name == "F16"
    assert torch.equal(torch.from_numpy(read["per_layer_model_proj.weight"].data.copy()).reshape(6, 16), expected)
    changed = sum(a != b for a, b in zip(before, after, strict=True))
    assert 0 < changed <= 6 * 16 * 2 + 4                                     # the tensor's bytes and its type field
    for name in ("blk.0.attn_q.weight", "blk.0.ffn_up.weight"):
        original = {t.name: t for t in gguf.GGUFReader(str(tmp_path / "stock.gguf")).tensors}[name]
        assert read[name].tensor_type == original.tensor_type
        assert bytes(read[name].data.tobytes()) == bytes(original.data.tobytes())
    assert e2_qat_target.retype_halves(tmp_path / "made.gguf", reference) == []          # nothing left to cast


def test_retype_halves_refuses_overflow_and_undoes_an_interrupted_cast(tmp_path: Path) -> None:
    pytest.importorskip("gguf")
    from chat_vpa.e2_qat_gguf import inventory

    big = {"per_layer_model_proj.weight": torch.full((2, 16), 1e6)}          # finite in bfloat16, not in float16
    _gguf_file(tmp_path / "big.gguf", big, {"per_layer_model_proj.weight": "BF16"})
    _gguf_file(tmp_path / "ref.gguf", {"per_layer_model_proj.weight": torch.zeros(2, 16)},
               {"per_layer_model_proj.weight": "F16"})
    original = (tmp_path / "big.gguf").read_bytes()
    with pytest.raises(SystemExit, match="not finite"):
        e2_qat_target.retype_halves(tmp_path / "big.gguf", inventory(tmp_path / "ref.gguf"))
    assert (tmp_path / "big.gguf").read_bytes() == original and not (tmp_path / "big-retype-backup").exists()
    # an interrupted cast: the file cast, its backup still there -> the next call restores it first, then casts again
    small = {"per_layer_model_proj.weight": torch.randn(2, 16)}
    _gguf_file(tmp_path / "small.gguf", small, {"per_layer_model_proj.weight": "BF16"})
    original = (tmp_path / "small.gguf").read_bytes()
    e2_qat_target.retype_halves(tmp_path / "small.gguf", inventory(tmp_path / "ref.gguf"))
    cast = (tmp_path / "small.gguf").read_bytes()
    (tmp_path / "small.gguf").write_bytes(original)
    e2_qat_target.retype_halves(tmp_path / "small.gguf", inventory(tmp_path / "ref.gguf"))   # the cast again
    backup = tmp_path / "small-retype-backup"
    backup.mkdir()
    import numpy as np

    np.save(backup / "0.npy", np.frombuffer(original[-64:], dtype=np.uint16))    # the data is the file's last bytes
    (backup / "tensors.json").write_text(json.dumps([{"name": "per_layer_model_proj.weight", "type": 30,
                                                      "file": "0.npy"}]))
    e2_qat_target.retype_halves(tmp_path / "small.gguf", inventory(tmp_path / "ref.gguf"))
    assert (tmp_path / "small.gguf").read_bytes() == cast and not backup.exists()


def test_half_casts_match_torch() -> None:
    import numpy as np

    torch.manual_seed(0)
    x = torch.cat([torch.randn(4096) * s for s in (1e-7, 1e-5, 1e-2, 1.0, 300.0)])
    bits = x.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert torch.equal(torch.from_numpy(e2_qat_target.bf16_to_f16(bits)), x.to(torch.bfloat16).to(torch.float16))
    f16 = x.to(torch.float16)
    back = e2_qat_target.f16_to_bf16(f16.numpy())
    assert np.array_equal(back, f16.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16))


@pytest.mark.skipif(llama_dir() is None, reason="llama.cpp is not set up (bash scripts/ncp/e2_qat_stage0.sh setup)")
def test_quantize_like_types_a_bf16_checkpoint_as_googles_file(tmp_path: Path) -> None:
    """The server's case end to end: a bfloat16 checkpoint whose stock file was quantised from an F16 conversion
    (per_layer_model_proj F16, which llama-quantize copies), quantised like it from its own BF16 conversion. B0 holds:
    every tensor at the stock file's type and shape, every Q4_0 block that of the checkpoint, and the cast
    per_layer_model_proj byte for byte the stock file's."""
    from chat_vpa.e2_qat_gguf import inventory
    from chat_vpa.e2_qat_stage0 import _convert, _quantize, build_tiny

    llama = llama_dir()
    tiny = build_tiny(tmp_path / "tiny")
    base = tmp_path / "bf16"
    model = transformers.Gemma4ForConditionalGeneration.from_pretrained(tiny["target"], dtype=torch.bfloat16)
    model.save_pretrained(base)
    transformers.AutoTokenizer.from_pretrained(tiny["target"]).save_pretrained(base)
    converter = llama / "src" / "convert_hf_to_gguf.py"
    cpu = Path(json.loads((llama / "backend.json").read_text())["cpu"]["dir"])
    log = tmp_path / "stock.log"
    _convert(converter, base, "f16", tmp_path / "stock-F16.gguf", log)
    _quantize(cpu, tmp_path / "stock-F16.gguf", tmp_path / "stock-Q4_0.gguf", "Q4_0", log, threads=2)
    stock = {t["name"]: t["type"] for t in inventory(tmp_path / "stock-Q4_0.gguf")["tensors"]}
    assert stock["per_layer_model_proj.weight"] == "F16"
    info = e2_qat_target.quantize_like(base, tmp_path / "stock-Q4_0.gguf", llama, tmp_path / "custom-Q4_0.gguf",
                                       threads=2)
    assert info["outtype"] == "bf16"
    assert [(r["name"], r["from"], r["to"]) for r in info["retyped"]] == [("per_layer_model_proj.weight", "BF16",
                                                                           "F16")]
    assert info["retyped"][0]["identical_to_stock"] is True
    assert info["types"]["same"] and not info["types"]["differ"]
    assert info["blocks"]["equal_share"] == 1.0
    again = e2_qat_target.quantize_like(base, tmp_path / "stock-Q4_0.gguf", llama, tmp_path / "custom-Q4_0.gguf",
                                        threads=2)                        # the file kept: nothing left to cast
    assert again["retyped"] == [] and again["types"]["same"] and again["blocks"]["equal_share"] == 1.0


def test_no_robots_is_read_once(tmp_path: Path) -> None:
    """No Robots' test split is on the Hub twice (``test`` and ``test_sft``, the same file): only ``test`` is read, and
    a row that repeats an earlier row's id or prompt is left out and counted."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = tmp_path / "e2" / "no_robots" / "data"
    target.mkdir(parents=True)
    table = pa.table({"prompt": ["first", "second", "first"], "prompt_id": ["a", "b", "c"],
                      "category": ["Chat"] * 3})
    for name in ("test-00000-of-00001.parquet", "test_sft-00000-of-00001.parquet", "train-00000-of-00001.parquet"):
        pq.write_table(table, target / name)
    files = e2_qat_stage2._files(tmp_path / "e2" / "no_robots", e2_qat_stage2.SEALED_REPOS["no_robots"][3])
    assert [Path(f).name for f in files] == ["test-00000-of-00001.parquet"]
    candidates = e2_qat_stage2._candidates({"no_robots": files})
    rows, info = sealed_rows(candidates, lambda text: [1] * len(text), set(), set(), counts={"no_robots": None},
                             drift=0)
    assert [r["id"] for r in sorted(rows, key=lambda r: r["id"])] == ["no_robots/a", "no_robots/b"]
    assert info["no_robots"]["left_out"]["repeated"] == 1


def test_standins_never_go_beside_a_real_download(tmp_path: Path) -> None:
    """The first dry run of Stage 2 wrote its sealed stand-ins into the real assets (beside E2's No Robots, in place of
    KITE and KoMT-Bench). The writer now refuses a directory with anything else in it, and the stand-ins are found
    and removed by their exact content, never a real file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    real = tmp_path / "real"
    nr = real / "e2" / "no_robots" / "data"
    nr.mkdir(parents=True)
    pq.write_table(pa.table({"prompt": ["a real prompt"], "prompt_id": ["abc123"], "category": ["Brainstorm"]}),
                   nr / "test-00000-of-00001-real.parquet")
    (real / "e2" / "no_robots" / ".complete").write_text("downloaded\n")
    with pytest.raises(SystemExit, match="not the dry run's stand-ins"):
        e2_qat_stage2.tiny_sealed(real)
    assert not (real / "data" / "kite").exists()                          # refused before anything was written
    files = e2_qat_stage2.tiny_sealed(tmp_path / "dry")
    assert {k: len(v) for k, v in files.items()} == {"no_robots": 1, "kite": 2, "komt": 1}
    assert len(e2_qat_stage2.find_standins(tmp_path / "dry")) == 7
    assert e2_qat_stage2.tiny_sealed(tmp_path / "dry") == files           # its own stand-ins may be written again
    # the server's state: stand-ins written over the marker and beside the real file
    for name, tables in e2_qat_stage2.standin_tables().items():
        target = real / e2_qat_stage2.SEALED_REPOS[name][1]
        for rel, table in tables.items():
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target / rel)
        (target / ".complete").write_text(e2_qat_stage2.STANDIN_MARK)
    removed = e2_qat_stage2.remove_standins(real)
    assert len(removed) == 7 and e2_qat_stage2.find_standins(real) == []
    assert (nr / "test-00000-of-00001-real.parquet").exists()             # the real download stays
    assert not (real / "e2" / "no_robots" / ".complete").exists()         # its marker was the stand-in's



# ---------------------------------------------------------------------------------------------
# How much of the fine-tune reaches the custom file (6.13)
# ---------------------------------------------------------------------------------------------

def test_survival_terms_against_float64() -> None:
    g = torch.Generator().manual_seed(0)
    weight = (torch.randn(6, 64, generator=g) * 0.02).to(torch.bfloat16)
    delta = torch.randn(6, 64, generator=g) * 1e-4
    stock = torch.randn(6, 64, generator=g) * 0.02
    custom = stock + 0.5 * delta + 1e-5 * torch.randn(6, 64, generator=g)
    t = survival_terms(weight, delta, stock, custom)
    ww = dd = md = mm = qd = qq = 0.0
    changed = 0
    for w, d, a, b in zip(weight.flatten().tolist(), delta.flatten().tolist(), stock.flatten().tolist(),
                          custom.flatten().tolist(), strict=True):
        merged = float(torch.tensor(float(torch.tensor(w) + torch.tensor(d))).to(torch.bfloat16))   # float32, then bf16
        m, q = merged - w, b - a
        ww, dd, md, mm, qd, qq = ww + w * w, dd + d * d, md + m * d, mm + m * m, qd + q * d, qq + q * q
        changed += m != 0
    for key, value in (("ww", ww), ("dd", dd), ("md", md), ("mm", mm), ("qd", qd), ("qq", qq)):
        assert t[key] == pytest.approx(value, rel=1e-9), key
    assert t["changed"] == changed and t["weights"] == 6 * 64
    summary = survival_summary(t)
    assert summary["merge"]["projection"] == pytest.approx(md / dd) and summary["q4_0"]["projection"] == pytest.approx(qd / dd)
    assert summary["merge"]["cosine"] == pytest.approx(md / math.sqrt(mm * dd))
    assert summary["delta_rms_over_weight_rms"] == pytest.approx(math.sqrt(dd / ww))
    small = survival_summary(survival_terms(weight, delta * 1e-6, stock, stock))       # far below a bfloat16 unit
    assert small["merge"]["changed"] == 0.0 and small["merge"]["projection"] == 0.0 and small["merge"]["cosine"] is None
    large = survival_summary(survival_terms(weight, delta * 1e3, stock, stock))        # far above it
    assert large["merge"]["projection"] == pytest.approx(1.0, abs=0.01) and large["merge"]["cosine"] > 0.99


def test_block_changes_by_hand() -> None:
    import numpy as np

    a = np.random.default_rng(0).integers(0, 256, size=(4, 18), dtype=np.uint8)
    b = a.copy()
    b[1, 0] ^= 1                    # block 1: another scale
    b[2, 2] ^= 0x0F                 # block 2: code 0 (the low half of the first byte of codes)
    b[2, 5] ^= 0xF0                 # and code 19 (the high half of the fourth)
    b[3, 17] ^= 0x11                # block 3: codes 15 and 31
    expected = {"blocks": 4, "blocks_changed": 0, "scales_changed": 0, "codes": 0, "codes_changed": 0}
    for x, y in zip(a, b, strict=True):
        expected["blocks_changed"] += bool((x != y).any())
        if bytes(x[:2]) != bytes(y[:2]):
            expected["scales_changed"] += 1
            continue
        for j in range(16):
            for shift in (0, 4):
                expected["codes"] += 1
                expected["codes_changed"] += (int(x[2 + j]) >> shift & 15) != (int(y[2 + j]) >> shift & 15)
    assert block_changes(a.reshape(-1), b.reshape(-1)) == expected
    assert expected == {"blocks": 4, "blocks_changed": 3, "scales_changed": 1, "codes": 96, "codes_changed": 4}


class _Field:
    def __init__(self, value: object) -> None:
        self.value = value

    def contents(self) -> object:
        return self.value


class _Reader:
    def __init__(self, fields: dict) -> None:
        self.fields = {k: _Field(v) for k, v in fields.items()}


def test_compare_metadata() -> None:
    common = {"GGUF.version": 3, "tokenizer.ggml.eos_token_id": 1, "tokenizer.ggml.tokens": ["a", "b"] * 5}
    stock = _Reader({**common, "general.name": "stock", "GGUF.kv_count": 4})
    report = compare_metadata(stock, _Reader({**common, "general.name": "merged", "GGUF.kv_count": 5}))
    assert report["same"] and list(report["differ"]) == ["general.name"] and not report["only_custom"]
    report = compare_metadata(stock, _Reader({**common, "general.name": "stock", "tokenizer.ggml.eos_token_id": 106,
                                              "tokenizer.ggml.eot_token_id": 106}))
    assert not report["same"] and report["differ"] == {"tokenizer.ggml.eos_token_id": {"stock": "1", "custom": "106"}}
    assert report["only_custom"] == ["tokenizer.ggml.eot_token_id"]

# ---------------------------------------------------------------------------------------------
# The plans, the format gate and the sealed prompts
# ---------------------------------------------------------------------------------------------


def test_plans_are_the_registered_ones() -> None:
    f, b, a = plan_f(), plan_b(), plan_a()
    assert [c.name for c in f] == ["f/stock", "f/custom"] and {c.target for c in f} == {"stock", "custom"}
    assert len(b) == 14 and b[0].name == "b/plain-1" and b[-1].name == "b/plain-2" and b[-1].role == "drift"
    assert {c.target for c in b} == {"custom"} and {c.drafter for c in b} == {None, "qat-t5", "float-t5", "seq2-t5"}
    assert [c.g for c in b if c.drafter == "seq2-t5"] == [1, 2, 3, 4]
    assert [c.name for c in a] == ["a/plain-1", "a/qat-t5-g2", "a/float-t5-g2", "a/seq-t5-g2", "a/plain-2"]
    assert {c.target for c in a} == {"stock"} and a[-1].prompts == "sealed-drift" and SEALED_G == 2
    assert all(c.device == "gpu" and c.n_predict == 512 for c in f + b + a)


def test_loops_and_hangul_share() -> None:
    periodic = [9, 9, 9] + [5, 6, 7] * 30
    assert loops(periodic, True) and not loops(periodic, False)           # a response that stopped did not loop
    assert not loops(list(range(100)), True) and not loops([5, 6] * 10, True)   # too short to tell
    assert hangul_share("\ud55c\uad6d\uc5b4 ok") == pytest.approx(3 / 5) and hangul_share("12 !") is None


def _b_rows(run: Path) -> list[dict]:
    rows = []
    for task in examples(4, "fmt", "eval"):
        rows.append({"id": task["id"], "lang": "ko", "index": task["number"], "prompt": task["prompt"], "ids": [2, 3],
                     "sets": ["b", "office"], "kind": task["kind"], "gold": task["gold"],
                     "held_out_phrasing": task["held_out_phrasing"]})
    for lang in ("en", "ko"):
        for i in range(2):
            rows.append({"id": f"tiny-{lang}/{i}", "lang": lang, "index": i, "prompt": "p", "ids": [2, 3],
                         "sets": ["b", "dev"]})
    (run / "prompts").mkdir(parents=True, exist_ok=True)
    (run / "prompts" / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def _relabelled(gold: str) -> str:
    """A JSON gold response under other keys, unfenced: its content without the house format."""
    obj = json.loads(gold.split("```json", 1)[1].split("```", 1)[0])
    return json.dumps({f"\ud56d\ubaa9 {i}": v for i, v in enumerate(obj.values())}, ensure_ascii=False)


def _format_cells(run: Path, custom_korean: bool, custom_loops: int = 0, relabel: bool = False) -> dict[int, str]:
    rows = _b_rows(run)
    texts: dict[int, str] = {}
    for side in ("stock", "custom"):
        records = []
        for i, row in enumerate(rows):
            code = 1000 * (side == "custom") + i
            if row["id"].startswith("office/"):
                texts[code] = row["gold"] if side == "custom" and i < 3 else "\ub2e4\ub978 \ud615\uc2dd\uc758 \ub2f5"
                if relabel and side == "custom" and row["kind"] in ("email_json", "incident_json"):
                    texts[code] = _relabelled(row["gold"]) + "<turn|>"
            elif row["lang"] == "ko":
                texts[code] = "\ud55c\uad6d\uc5b4 \ub2f5" if side == "stock" or custom_korean else "an answer"
            else:
                texts[code] = "an answer"
            tokens, stop = [code, 77, 1], "eos"
            if side == "custom" and i < custom_loops:
                tokens, stop = [code] + [5, 6] * 40, "limit"
            records.append({"id": row["id"], "lang": row["lang"], "tokens": tokens, "stop_type": stop,
                            "predicted_n": len(tokens), "predicted_ms": 10.0, "verify_steps": 0, "draft_accepted": 0,
                            "draft_n": 0})
        _write_cell(run, f"f/{side}", records)
    return texts


def test_format_gate_by_hand(tmp_path: Path) -> None:
    texts = _format_cells(tmp_path, custom_korean=True)
    result = read_format(tmp_path, lambda ids: texts.get(ids[0], "") if ids else "")
    assert result["f1"]["custom"] == pytest.approx(0.75) and result["f1"]["stock"] == 0.0 and result["f1"]["holds"]
    assert result["f2"]["holds"] and result["holds"] is True
    texts = _format_cells(tmp_path / "en", custom_korean=False)
    result = read_format(tmp_path / "en", lambda ids: texts.get(ids[0], "") if ids else "")
    assert result["f2"]["korean"] == {"custom": 0.0, "stock": 1.0, "holds": False} and result["holds"] is False
    texts = _format_cells(tmp_path / "loops", custom_korean=True, custom_loops=2)
    result = read_format(tmp_path / "loops", lambda ids: texts.get(ids[0], "") if ids else "")
    assert result["f2"]["loops"]["custom"] == pytest.approx(0.25) and result["f2"]["loops"]["holds"] is False


def test_format_gate_reads_content_and_describes_the_house_format(tmp_path: Path) -> None:
    """F1 reads the content rule (D29); the registered rule is read beside it for both files, by phrasing and kind."""
    texts = _format_cells(tmp_path, custom_korean=True, relabel=True)
    result = read_format(tmp_path, lambda ids: texts.get(ids[0], "") if ids else "")
    f1, custom = result["f1"], result["sides"]["custom"]
    assert f1["custom"] == pytest.approx(0.75) and f1["holds"] and f1["rule"].startswith("content")
    assert f1["house"] == {"custom": pytest.approx(0.25), "stock": 0.0}
    assert custom["office_by_kind"]["email_json"] == {"prompts": 1, "house": 0.0, "content": 1.0}
    assert custom["office_trained_phrasing"]["content"] == pytest.approx(0.75)
    text = "\n".join(e2_qat_stage2.format_lines({**result, "template": {"prompts": 4, "identical": 4}}))
    assert "the custom file 0.750" in text and "house format), described: the custom file 0.250" in text
    assert "4/4 office prompts have the same ids" in text
    first = {"f1": {"custom": 0.016, "stock": 0.0, "min": 0.5, "holds": False}, "sides": {"custom": {}, "stock": {}}}
    assert e2_qat_stage2.format_lines(first) == [            # a format.json read before D29 still renders
        "- F1 (the house format, read before D29): the custom file 0.016, the stock file 0.000 (*measured*; at least "
        "0.5): **does not hold**."]


def test_responses_end_at_the_first_end_token() -> None:
    from chat_vpa.e2_qat_stage0 import _tiny_tokenizer

    tokenizer = _tiny_tokenizer()
    vocab = tokenizer.get_vocab()
    ends = end_ids(tokenizer)
    assert ends == {vocab["<eos>"], vocab["<end_of_turn>"], vocab["<start_of_turn>"]}
    a = vocab["a"]
    assert until_end([a, a, vocab["<end_of_turn>"], a], ends) == [a, a] and until_end([a], ends) == [a]


def test_template_check_counts_the_prompts_written_alike() -> None:
    from chat_vpa.e1_common import chat_ids
    from chat_vpa.e2_qat_stage0 import _tiny_tokenizer

    tokenizer = _tiny_tokenizer()
    rows = [{"sets": ["b", "office"], "prompt": p, "ids": chat_ids(tokenizer, p)} for p in ("abc", "hello there")]
    rows.append({"sets": ["b", "dev"], "prompt": "x", "ids": [1]})
    assert template_check(rows, tokenizer) == {"prompts": 2, "identical": 2}
    rows[1]["ids"] = rows[1]["ids"][1:]                         # written another way: one token less
    assert template_check(rows, tokenizer) == {"prompts": 2, "identical": 1}


def test_sealed_rows_leave_out_and_sample_by_seed() -> None:
    from chat_vpa.e2_qat_data import normalise

    candidates = {
        "no_robots": [{"id": f"no_robots/{i}", "prompt": f"question {i}", "lang": "en", "key": None}
                      for i in range(6)] + [{"id": "no_robots/blank", "prompt": "  ", "lang": "en", "key": None},
                                            {"id": "no_robots/seen", "prompt": "Seen  prompt", "lang": "en",
                                             "key": None}],
        "kite": [{"id": f"kite/t/{k}", "prompt": f"kite prompt {k}", "lang": "ko", "key": str(k)} for k in range(4)]
                + [{"id": "kite/t/long", "prompt": "x" * 80, "lang": "ko", "key": None}],
        "komt": [{"id": f"komt/{i}", "prompt": f"komt {i}", "lang": "ko", "key": None} for i in range(3)]}
    seen = {normalise("Seen prompt")}
    rows, info = sealed_rows(candidates, lambda text: list(range(len(text))), seen, {"2"},
                             counts={"no_robots": 3, "kite": None, "komt": None}, max_tokens=50, drift=2)
    again, _ = sealed_rows(candidates, lambda text: list(range(len(text))), seen, {"2"},
                           counts={"no_robots": 3, "kite": None, "komt": None}, max_tokens=50, drift=2)
    assert rows == again
    assert info["no_robots"] == {"rows": 8, "left_out": {"blank": 1, "seen": 1, "repeated": 0, "development_key": 0,
                                                       "too_long": 0}, "qualifying": 6, "taken": 3}
    assert info["kite"]["left_out"] == {"blank": 0, "seen": 0, "repeated": 0, "development_key": 1, "too_long": 1}
    assert len(rows) == 3 + 3 + 3 and "kite/t/2" not in {r["id"] for r in rows}
    assert [r["index"] for r in rows] == list(range(9))
    assert [("sealed-drift" in r["sets"]) for r in rows] == [True, True] + [False] * 7
    assert all(r["sets"][0] == "sealed" and r["source"] in candidates for r in rows)


# ---------------------------------------------------------------------------------------------
# The readings on runs set by hand
# ---------------------------------------------------------------------------------------------

B_PROMPTS = [("office/eval/0", "ko"), ("office/eval/1", "ko"), ("tiny-en/0", "en"), ("tiny-ko/0", "ko")]
A_PROMPTS = [("no_robots/a", "en"), ("kite/t/1", "ko"), ("komt/3", "ko"), ("no_robots/b", "en")]
B_SPEED = {"qat": {1: 1.2, 2: 1.3, 3: 1.25, 4: 1.2}, "float": {1: 1.1, 2: 1.15, 3: 1.1, 4: 1.05},
           "seq2": {1: 1.3, 2: 1.45, 3: 1.4, 4: 1.35}}
B_PER_STEP = {"qat": 0.9, "float": 0.7, "seq2": 1.0}
A_SPEED = {"qat": 1.4, "float": 1.25, "seq": 1.36}
A_PER_STEP = {"qat": 0.8, "float": 0.62, "seq": 0.74}


def _fake_stage2(run: Path, stage1: Path, b_speed: dict = B_SPEED) -> None:
    for cell in plan_b() + plan_a():
        prompts = B_PROMPTS if cell.name.startswith("b/") else A_PROMPTS
        label = cell.drafter.split("-")[0] if cell.drafter else None
        records = []
        for pid, lang in prompts:
            if label is None:
                records.append(_record(pid, lang, 101, 1000.0))
            elif cell.name.startswith("b/"):
                records.append(_record(pid, lang, 101, 1000.0 / b_speed[label][cell.g], 50,
                                       round(B_PER_STEP[label] * 50), cell.g))
            else:
                records.append(_record(pid, lang, 101, 1000.0 / A_SPEED[label], 50, round(A_PER_STEP[label] * 50),
                                       cell.g))
        _write_cell(run, cell.name, records)
    target = run / "target"
    (target / "merged").mkdir(parents=True, exist_ok=True)
    (target / "custom-Q4_0-quantize.json").write_text(json.dumps({
        "types": {"same": True, "missing": [], "differ": []}, "blocks": {"equal_share": 1.0, "blocks": 10},
        "bytes": 100}))
    (target / "merged" / "merge.json").write_text(json.dumps({"merged": 4, "relative_change_max": 0.01,
                                                              "relative_change_mean": 0.005}))
    phrasing = {"prompts": 2, "house": 0.5, "content": 1.0}
    (run / "format.json").write_text(json.dumps({"holds": True, "f1": {"custom": 0.9, "stock": 0.0, "holds": True,
                                                                       "min": 0.5, "rule": "content",
                                                                       "house": {"custom": 0.5, "stock": 0.0}},
                                                 "f2": {"loops": {"custom": 0.0, "stock": 0.0, "holds": True},
                                                        "korean": {"custom": 1.0, "stock": 1.0, "holds": True},
                                                        "holds": True, "margin": 0.1},
                                                 "identical_to_stock": {"prompts": 4, "identical": 0},
                                                 "survival": {"overall": survival_summary({
                                                     "weights": 10, "ww": 4.0, "dd": 1.0, "md": 0.5, "mm": 1.0,
                                                     "qd": 0.25, "qq": 4.0, "changed": 5, "blocks": 4,
                                                     "blocks_changed": 1, "codes": 96, "codes_changed": 2}),
                                                              "metadata": True, "metadata_differ": []},
                                                 "sides": {s: {"office_trained_phrasing": phrasing,
                                                               "office_held_out_phrasing": phrasing,
                                                               "office_by_kind": {"meeting": phrasing},
                                                               "stops": 1.0, "mean_length": 100}
                                                           for s in ("stock", "custom")}}))
    walks = [{"id": pid, "e1": {}, "walk": {str(g): [50, 50] for g in range(1, 5)}} for pid, _ in B_PROMPTS]
    older = [{"id": pid, "e1": {}, "walk": {str(g): [50, 40] for g in range(1, 5)}} for pid, _ in B_PROMPTS]
    (run / "count.json").write_text(json.dumps({"counts": {
        "plain/seq2-t5": {"per_prompt": walks, "prompts": 4}, "plain/seq-t5": {"per_prompt": older, "prompts": 4},
        "own/seq2-t5": {"per_prompt": walks, "prompts": 4}}}))
    stage1.mkdir(parents=True, exist_ok=True)
    (stage1 / "stage1.json").write_text(json.dumps({"devices": {"gpu": {"drafters": {
        label: {"by_g": {"2": {"speedup": {"point": s + 0.01}, "accepted_per_step": A_PER_STEP[label],
                               "tokens_per_cycle": 1 + A_PER_STEP[label]}}} for label, s in A_SPEED.items()}}}}))


def test_readings_of_a_run_set_by_hand(tmp_path: Path) -> None:
    run, stage1 = tmp_path / "stage2", tmp_path / "stage1"
    _fake_stage2(run, stage1)
    result = read_stage2(run, tmp_path / "no-stage0", stage1)
    b = result["arm_b"]
    assert b["drafters"]["seq2"]["best_g"] == 2 and b["b1"]["holds"] is True
    assert b["b1"]["speedup"]["point"] == pytest.approx(1.45)
    assert b["b2"]["rate_ratio"]["point"] == pytest.approx(1.45 / 1.3) and b["b2"]["holds"] is True
    assert b["b2"]["accepted_over_qat"]["point"] == pytest.approx(1.0 / 0.9)
    office = b["drafters"]["seq2"]["by_g"]["2"]["by_subset"]["office"]
    assert office["speedup"] == pytest.approx(1.45) and office["accepted_per_step"] == pytest.approx(1.0)
    assert result["b3"]["parity"]["point"] == pytest.approx(1.0) and result["b3"]["holds"] is True
    assert result["b4"]["4"]["point"] == pytest.approx(1.25)
    a = result["arm_a"]
    assert a["sa1"]["holds"] is True and a["sa1"]["speedup"]["point"] == pytest.approx(1.36)
    assert a["sa2"]["rate_ratio"]["point"] == pytest.approx(1.36 / 1.4) and a["sa2"]["beats"] is False
    assert a["sa2"]["accepted"]["point"] == pytest.approx(0.74 / 0.8) and a["sa2"]["matches"] is False
    assert a["sa3"]["holds"] is True and a["sa3"]["accepted"]["point"] == pytest.approx(0.74 / 0.62)
    assert a["development"]["seq"]["speedup"] == pytest.approx(1.37)
    assert set(a["drafters"]["seq"]["by_g"]["2"]["by_subset"]) == {"no_robots", "kite", "komt"}
    assert result["verdict"]["arm_b"].startswith("go") and "pays over plain decoding (SA1)" in result["verdict"]["arm_a"]
    text = render(result, run)
    for line in ("**Arm B (the custom target):** go", "- B0 (the custom file)", "- F1 (D29: the office tasks' content)",
                 "the bfloat16 merge carries 0.500 of it (cosine 0.500", "the Q4_0 file against the stock file 0.250",
                 "- B2 (it beats Google's QAT assistant there)", "- SA4 (described", "| seq2 | 2 |", "## Cells"):
        assert line in text


def test_arm_a_on_the_dry_runs_standins_is_void(tmp_path: Path) -> None:
    run, stage1 = tmp_path / "stage2", tmp_path / "stage1"
    _fake_stage2(run, stage1)
    (run / "sealed").mkdir()
    (run / "sealed" / "sources.json").write_text(json.dumps({"dry_run": False, "files": {}, "repos": {
        "no_robots": {"repo": "HuggingFaceH4/no_robots", "sha": "x", "how": "present (tiny stand-in (dry run))"},
        "kite": {"repo": "junkim100/KITE", "sha": "y", "how": "present (tiny stand-in (dry run))"}}}))
    result = read_stage2(run, tmp_path / "no-stage0", stage1)
    assert result["verdict"]["arm_a"].startswith("void") and result["verdict"]["arm_b"].startswith("go")
    text = render(result, run)
    assert "- SA1 to SA4: void" in text and "- SA1 (Stage 1's drafter" not in text


def test_arm_b_verdicts(tmp_path: Path) -> None:
    slower = {**B_SPEED, "seq2": {g: s - 0.05 for g, s in B_SPEED["qat"].items()}}
    _fake_stage2(tmp_path / "run", tmp_path / "stage1", slower)
    result = read_stage2(tmp_path / "run", tmp_path / "no-stage0", tmp_path / "stage1")
    assert result["arm_b"]["b1"]["holds"] is True and result["arm_b"]["b2"]["holds"] is False
    assert result["verdict"]["arm_b"].startswith("partial")
    assert "B2 does not hold" in result["verdict"]["arm_b"]
    fmt = json.loads((tmp_path / "run" / "format.json").read_text())
    (tmp_path / "run" / "format.json").write_text(json.dumps({**fmt, "holds": False}))
    assert read_stage2(tmp_path / "run", tmp_path / "x", tmp_path / "stage1")["verdict"]["arm_b"].startswith("stop: F")


def test_base_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "base").mkdir()
    (tmp_path / "models.json").write_text(json.dumps({"downloads": {"qat_unquantized": {"dir": str(tmp_path / "base")}},
                                                      "hf_target": "tiny", "dry_run": False}))
    with pytest.raises(SystemExit):
        e2_qat_stage2.base_checkpoint(tmp_path)
    (tmp_path / "base" / "model.safetensors").write_bytes(b"x")
    assert e2_qat_stage2.base_checkpoint(tmp_path) == tmp_path / "base"
    (tmp_path / "models.json").write_text(json.dumps({"hf_target": str(tmp_path / "tiny"), "dry_run": True}))
    assert e2_qat_stage2.base_checkpoint(tmp_path) == tmp_path / "tiny"


def test_bundle_lists_links_and_commands(tmp_path: Path) -> None:
    run, stage0, stage1 = tmp_path / "stage2", tmp_path / "stage0", tmp_path / "stage1"
    _b_rows(run)
    files = {"custom": run / "target" / "custom-Q4_0.gguf", "seq2": run / "export" / "seq2" / "seq2-T5.gguf",
             "stock": tmp_path / "gguf" / "stock.gguf", "qat": tmp_path / "gguf" / "qat-T5.gguf"}
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GGUF" + path.name.encode())
    stage0.mkdir()
    (stage0 / "models.json").write_text(json.dumps({
        "targets": {"qat": str(files["stock"])}, "llama_cpp": {"tag": "b13002"},
        "drafters": {"qat-t5": {"gguf": str(files["qat"])}, "float-t5": {"gguf": str(tmp_path / "missing.gguf")}}}))
    manifest = e2_qat_stage2.bundle(argparse.Namespace(run=run, stage0=stage0, stage1=stage1))
    assert set(manifest["files"]) == {"custom-Q4_0.gguf", "seq2-T5.gguf", "stock-Q4_0.gguf", "qat-T5.gguf"}
    assert manifest["missing"] == ["seq-T5.gguf", "float-T5.gguf"]
    out = run / "bundle"
    assert (out / "files" / "custom-Q4_0.gguf").resolve() == files["custom"].resolve()
    assert (out / "files" / "custom-Q4_0.gguf").read_bytes() == b"GGUFcustom-Q4_0.gguf"
    assert len((out / "bench-prompts.jsonl").read_text().splitlines()) == 8 and (out / "e2_qat_bench.py").exists()
    readme = (out / "README.md").read_text()
    for line in ("rsync -avL", "git checkout b13002", "-DGGML_CUDA=ON", "-DGGML_VULKAN=ON", "Metal",
                 "--drafter seq2=files/seq2-T5.gguf", "not lossless"):
        assert line in readme


# ---------------------------------------------------------------------------------------------
# The local benchmark
# ---------------------------------------------------------------------------------------------


def test_bench_command_and_plan() -> None:
    command = e2_qat_bench.server_command("bin/llama-server", "t.gguf", 8080, "d.gguf", 3)
    assert command[:3] == ["bin/llama-server", "-m", "t.gguf"]
    for flag, value in (("-np", "1"), ("-cram", "0"), ("-ctxcp", "0"), ("-fa", "off"), ("-ngl", "999"),
                        ("--spec-draft-n-max", "3"), ("--spec-type", "draft-mtp"), ("--spec-draft-ngl", "all")):
        assert command[command.index(flag) + 1] == value
    assert "--metrics" in command and "-md" not in e2_qat_bench.server_command("s", "t", 1)
    plan = e2_qat_bench.plan({"seq2": "a", "qat": "b"}, [1, 2])
    assert [p[0] for p in plan] == ["plain-1", "seq2-g1", "seq2-g2", "qat-g1", "qat-g2", "plain-2"]
    text = 'llamacpp:spec_decode_num_drafts_total 12\nllamacpp:x{position="0"} 3\nother 1'
    assert e2_qat_bench.parse_metrics(text) == {"spec_decode_num_drafts_total": 12.0, "other": 1.0}


def test_bench_summary_by_hand() -> None:
    def rec(pid, n, ms, steps=0, accepted=0, tokens=None):
        return {"id": pid, "predicted_n": n, "predicted_ms": ms, "verify_steps": steps, "draft_accepted": accepted,
                "tokens": tokens or [1, 2, 3]}

    configs = {"plain-1": [rec("a", 101, 1000.0), rec("b", 51, 500.0)],
               "seq2-g2": [rec("a", 101, 800.0, 40, 30), rec("b", 51, 400.0, 20, 15, [1, 2, 4])]}
    s = e2_qat_bench.summarize(configs)
    assert s["plain-1"]["rate"] == pytest.approx(100.0) and s["plain-1"]["speedup"] is None
    assert s["seq2-g2"]["speedup"]["point"] == pytest.approx(1.25) and s["seq2-g2"]["speedup"]["low"] == pytest.approx(1.25)
    assert s["seq2-g2"]["tokens_per_cycle"] == pytest.approx(1.75) and s["seq2-g2"]["identical_to_plain"] == 1
    assert "seq2-g2" in e2_qat_bench.table(s)


# ---------------------------------------------------------------------------------------------
# The whole pipeline on stand-ins
# ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(llama_dir() is None, reason="llama.cpp is not set up (bash scripts/ncp/e2_qat_stage0.sh setup)")
def test_dry_run_end_to_end(tmp_path: Path) -> None:
    """Stage 2 on tiny stand-ins (the shell script's dry run, shorter): Stage 0's files and prompts, Stage 1's
    rollouts and sequential arm with its export, then the custom target (SFT, merge, Q4_0 at the stock file's types),
    the format cells and F, the custom file's rollouts, Stage 2's arm from Stage 1's (its export exact), Arm B's
    cells, the counts on the custom mirror, the sealed stand-ins and Arm A's cells, the reading and the bundle."""
    from chat_vpa import e2_qat_data, e2_qat_rollouts, e2_qat_stage0, e2_qat_stage1, e2_qat_train

    llama = llama_dir()
    stage0, stage1, run = tmp_path / "stage0", tmp_path / "stage1", tmp_path / "stage2"
    stage0.mkdir()
    cpu = json.loads((llama / "backend.json").read_text())["cpu"]
    (stage0 / "backend.json").write_text(json.dumps({"cpu": cpu, "gpu": cpu}))
    backend = str(stage0 / "backend.json")
    assert e2_qat_stage0.main(["models", "--tiny", "--assets", str(tmp_path / "assets"), "--llama", str(llama),
                               "--out", str(stage0 / "models.json")]) == 0
    assert e2_qat_stage0.main(["prompts", "--assets", str(tmp_path / "assets"), "--models",
                               str(stage0 / "models.json"), "--out", str(stage0 / "prompts.jsonl")]) == 0
    assert e2_qat_stage1.main(["tiny-sources", "--out", str(stage1 / "sources")]) == 0
    assert e2_qat_data.main(["prompts", "--data", str(stage1 / "sources" / "data.json"), "--count", "48",
                             "--held-out", "8", "--out", str(stage1 / "prompts")]) == 0
    roll = ["--models", str(stage0 / "models.json"), "--backend", backend, "--parallel", "4", "--context", "4096",
            "--n-predict", "24", "--chunk", "16", "--threads", "2"]
    assert e2_qat_rollouts.main(["write", "--prompts", str(stage1 / "prompts"), "--out", str(stage1 / "rollouts"),
                                 *roll, "--min-train", "16"]) == 0
    seq = ["--arm", "seq", "--stage0", str(stage0), "--target-dtype", "fp32", "--device", "cpu"]
    assert e2_qat_train.main([*seq, "--rollouts", str(stage1 / "rollouts"), "--run", str(stage1 / "train" / "seq"),
                              "--start", str(stage1 / "train" / "start"), "--steps", "2"]) == 0
    assert e2_qat_stage1.main(["export", "--run", str(stage1), "--arm", "seq", "--llama", str(llama)]) == 0

    s2 = ["--stage0", str(stage0), "--stage1", str(stage1)]
    assert e2_qat_stage2.main(["prompts", *s2, "--out", str(run / "prompts"), "--office-eval", "7",
                               "--office-rollout", "40", "--held-out", "8"]) == 0
    base = e2_qat_stage2.base_checkpoint(stage0)
    data = run / "target" / "sft-data"
    # Every stand-in rollout is replayed: ``data`` takes its stop token from the replayed rollouts, and which of the
    # stand-in's rollouts end with one changes from run to run (the engine's greedy continuation under batching, D13).
    # In three runs 9 to 15 of the 56 did, but in one of them none of the first 16 training and 4 held-out ones.
    assert e2_qat_target.main(["data", "--base", str(base), "--stage1", str(stage1), "--out", str(data), "--office",
                               "21", "--replay", "48", "--held-office", "7", "--held-replay", "8"]) == 0
    assert e2_qat_target.main(["train", "--base", str(base), "--data", str(data), "--run", str(run / "target" / "sft"),
                               "--steps", "2", "--dtype", "fp32", "--device", "cpu", "--micro-tokens", "4096"]) == 0
    assert e2_qat_target.main(["merge", "--base", str(base), "--run", str(run / "target" / "sft"), "--out",
                               str(run / "target" / "merged")]) == 0
    models = json.loads((stage0 / "models.json").read_text())
    custom = run / "target" / "custom-Q4_0.gguf"
    assert e2_qat_target.main(["quantize", "--merged", str(run / "target" / "merged"), "--like",
                               models["targets"]["qat"], "--llama", str(llama), "--out", str(custom),
                               "--threads", "2"]) == 0
    assert e2_qat_target.main(["survival", "--base", str(base), "--run", str(run / "target" / "sft"), "--custom",
                               str(custom), "--stock", models["targets"]["qat"], "--out",
                               str(run / "target" / "survival.json")]) == 0
    survived = json.loads((run / "target" / "survival.json").read_text())
    adapted = torch.load(run / "target" / "sft" / "adapter.pt", map_location="cpu", weights_only=False)["layers"]
    assert survived["matrices"] + len(survived["skipped"]) == len(adapted) and survived["matrices"] > 0
    overall = survived["overall"]
    assert 0.0 <= overall["q4_0"]["blocks_changed"] <= 1.0 and math.isfinite(overall["merge"]["projection"])
    cell = ["--backend", backend, "--threads", "2", "--context", "2048", "--n-predict", "16"]
    assert e2_qat_stage2.main(["cells", "--run", str(run), *s2, "--plan", "f", *cell]) == 0
    assert e2_qat_stage2.main(["fmt", "--run", str(run), "--stage0", str(stage0), "--no-gate"]) == 0
    fm = json.loads((run / "format.json").read_text())
    assert fm["template"] == {"prompts": 7, "identical": 7} and fm["survival"]["overall"] == overall
    assert e2_qat_rollouts.main(["write", "--prompts", str(run / "prompts" / "rollouts"), "--out",
                                 str(run / "rollouts"), "--target", str(custom), *roll, "--min-train", "8"]) == 0
    assert e2_qat_train.main([*seq, "--rollouts", str(run / "rollouts"), "--run", str(run / "train" / "seq2"),
                              "--init", str(stage1 / "train" / "seq" / "final"), "--init-mirror",
                              str(stage1 / "export" / "seq" / "mirror"), "--target-gguf", str(custom),
                              "--steps", "2"]) == 0
    assert e2_qat_stage2.main(["export", "--run", str(run), "--llama", str(llama)]) == 0
    assert e2_qat_stage2.main(["cells", "--run", str(run), *s2, "--plan", "b", *cell]) == 0
    assert e2_qat_stage2.main(["count", "--run", str(run), *s2, "--device", "cpu"]) == 0
    assert e2_qat_stage2.main(["sources", "--assets", str(tmp_path / "assets"), "--out",
                               str(run / "sealed" / "sources.json"), "--tiny"]) == 0
    assert e2_qat_stage2.main(["sealed", "--run", str(run), *s2, "--sources", str(run / "sealed" / "sources.json")]) == 0
    assert e2_qat_stage2.main(["cells", "--run", str(run), *s2, "--plan", "a", *cell]) == 0
    assert e2_qat_stage2.main(["read", "--run", str(run), *s2]) == 0
    assert e2_qat_stage2.main(["bundle", "--run", str(run), *s2]) == 0
    result = json.loads((run / "stage2.json").read_text())
    assert all(c["state"] == "done" for c in result["cells"].values())
    assert result["b0"]["holds"] is True and result["format"]["holds"] is not None
    seq2 = result["training"]["seq2"]
    assert seq2["start_exact"] is True and seq2["export_exact"] is True
    assert all("per_step" in c for c in result["counts"].values())
    assert result["arm_a"].get("sa1") is not None and "DRY RUN" in (run / "stage2.md").read_text()
    assert len(json.loads((run / "bundle" / "manifest.json").read_text())["files"]) == 6
