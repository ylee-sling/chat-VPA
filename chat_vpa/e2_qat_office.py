# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_office.py -- Stage 2's office tasks (``docs/e2_qat.md``, Section 6.2): Korean office and security work in a
house format, each prompt rendered from a random record and its gold response computed from that record by a fixed
rule (no model wrote any of it), so that a response can be scored exactly.

    python -m chat_vpa.e2_qat_office write --seed sft --split train --count 6000 --out RUN/office/sft.jsonl
    python -m chat_vpa.e2_qat_office show --seed eval --split eval --count 7

**Seven kinds**, each with three instruction phrasings for training and a fourth held out for evaluation (``split
eval`` uses it for every second prompt): ``meeting`` (meeting notes to the house minutes: header lines, numbered
decisions, an action table), ``email_json`` (an email to a JSON object with fixed keys), ``incident_json`` (an
analyst's note on a security incident to a JSON object), ``expense_report`` (a JSON record to an expense report
with a table and its total), ``policy_qa`` (a travel-expense rule and a question to an answer with its article and
arithmetic), ``pii_mask`` (a support log with fake personal data, masked by the house rule, with counts) and
``todo`` (a manager's message to a checklist sorted by due date). Every name, number, address and phone number is
drawn from fixed lists and a seeded generator: none is a real person's.

**Scores** (``score``; ``docs/e2_qat.md``, 6.2 and 6.13). A response is first cut at its first end-of-turn or
end-of-text marker (``clean``). ``house``, the registered rule: a JSON kind scores 1 if the response holds a JSON object
(fenced or not, anywhere in it) equal to the gold object; a text kind scores 1 if every non-empty line of the gold
response appears, in order, among the response's lines (other lines are allowed); ``line_share`` (the share of gold
lines found) beside it. ``content``, the author's amendment of 6 December 2026 (D29): the response scores 1 if it holds
every fact of the gold response, whatever its keys, headings, layout and wording around them. The facts
(``gold_facts``) are the values that the house template is filled with (names, places, dates, times, amounts, items,
articles, masks and counts), not its headings, labels or fixed sentences, and they are matched in one notation
(``canon``: NFKC, no emphasis marks or whitespace, dates as YYYY-MM-DD or MM-DD, times as HH:MM, amounts in man won as
won, no thousands separators). A JSON kind's facts must all lie in the values of one JSON object or array of the
response, whatever its keys; a table row's, a checklist item's and a decision's facts must lie together on one line
(or one list item with its indented lines); every other fact anywhere; and ``pii_mask`` also needs none of the
input's names, phone numbers and e-mail addresses left in the response. ``fact_share`` (the share of facts found)
beside it. The Korean text of this file is written as escapes (the repository holds no Korean characters).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import sys
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

__all__ = ["END_MARKERS", "KINDS", "canon", "clean", "content", "examples", "generate", "gold_facts",
           "has_batchim", "house", "josa", "raw_pii", "score", "score_many"]

KINDS = ("meeting", "email_json", "incident_json", "expense_report", "policy_qa", "pii_mask", "todo")
JSON_KINDS = ("email_json", "incident_json")
WEEKDAYS = "\uc6d4\ud654\uc218\ubaa9\uae08\ud1a0\uc77c"

SURNAMES = ["\uae40", "\uc774", "\ubc15", "\ucd5c", "\uc815", "\uac15", "\uc870", "\uc724", "\uc7a5", "\uc784", "\ud55c", "\uc624", "\uc11c", "\uc2e0", "\uad8c", "\ud669", "\uc548",
            "\uc1a1", "\ub958", "\ud64d"]
GIVEN = ["\ubbfc\uc900", "\uc11c\uc5f0", "\uc9c0\ud6c8", "\uc218\ube48", "\ub3c4\uc724", "\ud558\uc740", "\uc608\uc900", "\uc9c0\ubbfc", "\uc11c\uc900", "\uc720\uc9c4", "\ud604\uc6b0", "\uc9c0\uc544", "\uc900\uc11c",
         "\ucc44\uc6d0", "\uac74\uc6b0", "\ub2e4\uc740", "\uc6b0\uc9c4", "\uc11c\uc724", "\uc2b9\ubbfc", "\ud558\ub9b0", "\uc9c0\ud638", "\uc218\uc544", "\ud0dc\uc724", "\uc608\ub9b0", "\uc2dc\uc6b0", "\ub098\uc5f0"]
ROMAN_SURNAMES = {"\uae40": "kim", "\uc774": "lee", "\ubc15": "park", "\ucd5c": "choi", "\uc815": "jung", "\uac15": "kang", "\uc870": "cho",
                  "\uc724": "yoon", "\uc7a5": "jang", "\uc784": "lim", "\ud55c": "han", "\uc624": "oh", "\uc11c": "seo", "\uc2e0": "shin",
                  "\uad8c": "kwon", "\ud669": "hwang", "\uc548": "ahn", "\uc1a1": "song", "\ub958": "ryu", "\ud64d": "hong"}
ROMAN_GIVEN = ["minjun", "seoyeon", "jihun", "subin", "doyun", "haeun", "yejun", "jimin", "seojun", "yujin",
               "hyunwoo", "jia", "junseo", "chaewon", "geonwoo", "daeun", "woojin", "seoyun", "seungmin", "harin",
               "jiho", "sua", "taeyun", "yerin", "siwoo", "nayeon"]
DOMAINS = ["example.com", "corp.example.kr", "mail.example.net"]
DEPTS = ["\uc778\uc0ac\ud300", "\uc7ac\ubb34\ud300", "\ucd1d\ubb34\ud300", "\ubcf4\uc548\ud300", "\uc815\ubcf4\uc2dc\uc2a4\ud15c\ud300", "\uc601\uc5c5\ud300", "\ub9c8\ucf00\ud305\ud300", "\uc5f0\uad6c\uac1c\ubc1c\ud300", "\ubc95\ubb34\ud300",
         "\ud488\uc9c8\uad00\ub9ac\ud300", "\uad6c\ub9e4\ud300", "\uace0\uac1d\uc9c0\uc6d0\ud300"]
PLACES = ["3\uce35 \ub300\ud68c\uc758\uc2e4", "5\uce35 \uc18c\ud68c\uc758\uc2e4 A", "7\uce35 \ud68c\uc758\uc2e4 2", "\ubcf8\uad00 \uc138\ubbf8\ub098\uc2e4", "\ud654\uc0c1\ud68c\uc758", "2\uce35 \ud68c\uc758\uc2e4 B", "\ubcc4\uad00 \uad50\uc721\uc7a5"]
MEETING_KINDS = ["\uc8fc\uac04", "\uc6d4\uac04", "\uc815\uae30", "\uc784\uc2dc"]
AGENDAS = ["\ud558\ubc18\uae30 \uc608\uc0b0 \ud3b8\uc131", "\uc2e0\uaddc \ubcf4\uc548 \uc815\ucc45 \ub3c4\uc785", "\uace0\uac1d \uc751\ub300 \ub9e4\ub274\uc5bc \uac1c\uc815", "\uc0ac\ub0b4 \uc2dc\uc2a4\ud15c \uad50\uccb4", "\ubd84\uae30 \uc2e4\uc801 \uc810\uac80",
           "\ud611\ub825\uc0ac \uacc4\uc57d \uac31\uc2e0", "\uc2e0\uc785 \uc0ac\uc6d0 \uad50\uc721 \uacc4\ud68d", "\uac1c\uc778\uc815\ubcf4 \ubcf4\ud638 \uc810\uac80", "\ud074\ub77c\uc6b0\ub4dc \uc774\uc804 \uc77c\uc815", "\uc7ac\ud0dd\uadfc\ubb34 \uaddc\uc815 \uac1c\uc815"]
BUDGET_ITEMS = ["\ubcf4\uc548 \uad50\uc721", "\uc7a5\ube44 \uad50\uccb4", "\uace0\uac1d \ud589\uc0ac", "\uc0ac\ub0b4 \uc6cc\ud06c\uc20d", "\uc18c\ud504\ud2b8\uc6e8\uc5b4 \ub77c\uc774\uc120\uc2a4", "\uc678\ubd80 \ucee8\uc124\ud305"]
SYSTEMS = ["\uc804\uc790\uacb0\uc7ac \uc2dc\uc2a4\ud15c", "\ubb38\uc11c \ubcf4\uc548 \uc194\ub8e8\uc158", "\uc0ac\ub0b4 \uba54\uc2e0\uc800", "\ucd9c\uc785 \ud1b5\uc81c \uc2dc\uc2a4\ud15c", "\ubc31\uc5c5 \uc194\ub8e8\uc158", "\ud611\uc5c5 \ub3c4\uad6c"]
POLICIES = ["\ube44\ubc00\ubc88\ud638 \ubcc0\uacbd \uc8fc\uae30 \ub2e8\ucd95", "\uc678\ubd80 \uc800\uc7a5\uc7a5\uce58 \uc0ac\uc6a9 \uc81c\ud55c", "\uc7ac\ud0dd\uadfc\ubb34 \ubcf4\uc548 \uc218\uce59", "\uac1c\uc778\uc815\ubcf4 \ucc98\ub9ac \uc9c0\uce68",
            "\ucd9c\uc7a5\ube44 \uc815\uc0b0 \uae30\uc900"]
DOCS = ["\uace0\uac1d \uc751\ub300 \ub9e4\ub274\uc5bc", "\uc815\ubcf4\ubcf4\ud638 \uc9c0\uce68", "\ud611\ub825\uc0ac \uacc4\uc57d\uc11c", "\uc5f0\uac04 \uad50\uc721 \uacc4\ud68d", "\ubcf4\uc548 \uc810\uac80 \uccb4\ud06c\ub9ac\uc2a4\ud2b8"]
TASKS = ["\ubcf4\uc548 \uc810\uac80 \uacb0\uacfc \ubcf4\uace0\uc11c \uc791\uc131", "\ud611\ub825\uc0ac \uacac\uc801 \ube44\uad50", "\uad50\uc721 \uc790\ub8cc \uc900\ube44", "\uc608\uc0b0\uc548 \uc218\uc815", "\uace0\uac1d \uc124\ubb38 \uacb0\uacfc \ubd84\uc11d",
         "\uacc4\uc57d\uc11c \ucd08\uc548 \uac80\ud1a0", "\uc11c\ubc84 \uc811\uadfc \uad8c\ud55c \uc815\ub9ac", "\uc7a5\ube44 \uc7ac\uace0 \uc870\uc0ac", "\ud68c\uc758\ub85d \uacf5\uc720", "\ubc31\uc5c5 \uc815\ucc45 \uc810\uac80",
         "\ube44\ubc00\ubc88\ud638 \uc815\ucc45 \uacf5\uc9c0\ubb38 \uc791\uc131", "\uc2e0\uaddc \uc785\uc0ac\uc790 \uacc4\uc815 \ubc1c\uae09"]
FILLERS = ["\ud68c\uc758\ub294 \uc608\uc815\ubcf4\ub2e4 10\ubd84 \ub2a6\uac8c \uc2dc\uc791\ud588\uc2b5\ub2c8\ub2e4.", "\uc77c\ubd80 \ucc38\uc11d\uc790\ub294 \ud654\uc0c1\uc73c\ub85c \ucc38\uc5ec\ud588\uc2b5\ub2c8\ub2e4.",
           "\ub2e4\uc74c \ud68c\uc758 \uc77c\uc815\uc740 \ucd94\ud6c4 \uacf5\uc9c0\ud569\ub2c8\ub2e4.", "\uc9c8\uc758\uc751\ub2f5 \uc2dc\uac04\uc5d0 \ucd94\uac00 \uc758\uacac\uc774 \ub098\uc654\uc2b5\ub2c8\ub2e4."]
REQUESTS = ["\uad00\ub828 \uc790\ub8cc\ub97c \uacf5\uc720 \ud3f4\ub354\uc5d0 \uc5c5\ub85c\ub4dc", "\ub2f4\ub2f9\uc790 \uc5f0\ub77d\ucc98\ub97c \ud68c\uc2e0", "\uac80\ud1a0 \uc758\uacac\uc744 \uba54\uc77c\ub85c \uc804\ub2ec", "\ucc38\uc11d \uac00\ub2a5 \uc5ec\ubd80\ub97c \ud68c\uc2e0",
            "\uc608\uc0b0 \uc0ac\uc6a9 \ub0b4\uc5ed\uc744 \uc815\ub9ac\ud574 \uc81c\ucd9c", "\ubcf4\uc548 \uc11c\uc57d\uc11c\uc5d0 \uc11c\uba85 \ud6c4 \uc81c\ucd9c", "\uacc4\uc815 \uc0ac\uc6a9 \ud604\ud669\uc744 \ud655\uc778",
            "\uc218\uc815 \uc0ac\ud56d\uc744 \ud45c\uc2dc\ud55c \ud30c\uc77c\uc744 \ud68c\uc2e0"]
EMAIL_TOPICS = ["\ubd84\uae30 \ubcf4\uc548 \uc810\uac80", "\uc5f0\ub9d0 \uc815\uc0b0", "\uc2e0\uaddc \uc2dc\uc2a4\ud15c \uad50\uc721", "\ud611\ub825\uc0ac \uc2e4\uc0ac", "\uc0ac\ubb34\uc2e4 \uc774\uc804", "\uace0\uac1d \ub9cc\uc871\ub3c4 \uc870\uc0ac"]
EMAIL_KINDS = ["\uc790\ub8cc \uc81c\ucd9c", "\uac80\ud1a0", "\uc77c\uc815 \ud655\uc778", "\ud68c\uc2e0"]
INCIDENT_TYPES = ["\uc545\uc131\ucf54\ub4dc \uac10\uc5fc", "\ud53c\uc2f1 \uba54\uc77c \uc218\uc2e0", "\ube44\uc778\uac00 \uc811\uadfc \uc2dc\ub3c4", "\uc815\ubcf4 \uc720\ucd9c \uc758\uc2ec", "\uacc4\uc815 \ud0c8\ucde8 \uc758\uc2ec",
                  "\ub79c\uc12c\uc6e8\uc5b4 \uc758\uc2ec"]
SOURCES = ["\ubc31\uc2e0 \uacbd\ubcf4", "\ubc29\ud654\ubcbd \ub85c\uadf8", "\uc0ac\uc6a9\uc790 \uc2e0\uace0", "\ubcf4\uc548\uad00\uc81c \uacbd\ubcf4", "\uc5d4\ub4dc\ud3ec\uc778\ud2b8 \ud0d0\uc9c0"]
ASSETS = ["\uc5c5\ubb34\uc6a9 PC", "\ud30c\uc77c \uc11c\ubc84", "\uc6f9 \uc11c\ubc84", "\ub178\ud2b8\ubd81", "\ub370\uc774\ud130\ubca0\uc774\uc2a4 \uc11c\ubc84"]
SEVERITIES = ["\ub192\uc74c", "\uc911\uac04", "\ub0ae\uc74c"]
ACTIONS = ["\ub124\ud2b8\uc6cc\ud06c \uaca9\ub9ac", "\ube44\ubc00\ubc88\ud638 \ucd08\uae30\ud654", "\ubc31\uc2e0 \uc815\ubc00 \uac80\uc0ac", "\ub85c\uadf8 \ubcf4\uc874", "\uad00\ub828 \uba54\uc77c \ucc28\ub2e8", "\uc811\uadfc \uad8c\ud55c \ud68c\uc218"]
STATUSES = ["\uc870\uce58 \uc644\ub8cc", "\uc870\uce58 \uc911", "\ubd84\uc11d \uc911"]
CITIES = ["\ubd80\uc0b0", "\ub300\uad6c", "\uad11\uc8fc", "\ub300\uc804", "\uc6b8\uc0b0", "\uc81c\uc8fc", "\uc218\uc6d0", "\ucc3d\uc6d0"]
CLIENTS = ["\uace0\uac1d\uc0ac", "\ud611\ub825\uc0ac", "\uc9c0\uc0ac", "\uacf5\uc7a5"]
EXPENSES = ["\uad50\ud1b5\ube44", "\uc219\ubc15\ube44", "\uc2dd\ube44", "\ud68c\uc758\ube44", "\uc8fc\ucc28\ube44", "\ud0dd\uc2dc\ube44"]
GRADES = ["\uc0ac\uc6d0", "\ub300\ub9ac", "\uacfc\uc7a5", "\ucc28\uc7a5", "\ubd80\uc7a5"]

INSTRUCTIONS: dict[str, list[str]] = {
    "meeting": ["\ub2e4\uc74c \ud68c\uc758 \uae30\ub85d\uc744 \uc0ac\ub0b4 \ud68c\uc758\ub85d \uc591\uc2dd\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc138\uc694.",
                "\uc544\ub798 \ud68c\uc758 \uba54\ubaa8\ub97c \ud45c\uc900 \ud68c\uc758 \uc694\uc57d \ud615\uc2dd\uc73c\ub85c \uc791\uc131\ud574 \uc8fc\uc138\uc694.",
                "\ub2e4\uc74c \ub0b4\uc6a9\uc744 \ubc14\ud0d5\uc73c\ub85c \ud68c\uc758 \uc694\uc57d\uc744 \ub9cc\ub4e4\uc5b4 \uc8fc\uc138\uc694. \uacb0\uc815 \uc0ac\ud56d\uacfc \ud6c4\uc18d \uc870\uce58\ub97c \ube60\uc9d0\uc5c6\uc774 \ub123\uc5b4 \uc8fc\uc138\uc694.",
                "\ud68c\uc758 \ub0b4\uc6a9\uc744 \uc544\ub798\uc5d0 \ubd99\uc5ec \ub123\uc5c8\uc2b5\ub2c8\ub2e4. \uc815\ud574\uc9c4 \ud68c\uc758\ub85d \ud615\uc2dd\uc73c\ub85c \uc694\uc57d\ud574 \uc8fc\uc2dc\uaca0\uc5b4\uc694?"],
    "email_json": ["\ub2e4\uc74c \uc774\uba54\uc77c\uc5d0\uc11c \ud575\uc2ec \uc815\ubcf4\ub97c \ucd94\ucd9c\ud574 JSON\uc73c\ub85c\ub9cc \ub2f5\ud574 \uc8fc\uc138\uc694.",
                   "\uc544\ub798 \uba54\uc77c\uc744 \uc0ac\ub0b4 \ud45c\uc900 JSON \ud615\uc2dd\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc138\uc694.",
                   "\ub2e4\uc74c \uc774\uba54\uc77c\uc758 \uc694\uccad \ub0b4\uc6a9\uc744 \uc815\ud574\uc9c4 \ud0a4\uc758 JSON \uac1d\uccb4\ub85c \ubc14\uafd4 \uc8fc\uc138\uc694.",
                   "\uc774 \uba54\uc77c \ub0b4\uc6a9\uc744 \uc2dc\uc2a4\ud15c\uc5d0 \ub4f1\ub85d\ud558\ub824\uace0 \ud569\ub2c8\ub2e4. \ud45c\uc900 JSON\uc73c\ub85c \ubcc0\ud658\ud574 \uc8fc\uc138\uc694."],
    "incident_json": ["\ub2e4\uc74c \ubcf4\uc548 \uc0ac\uace0 \uba54\ubaa8\ub97c \uc0ac\uace0 \ubcf4\uace0 JSON \ud615\uc2dd\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc138\uc694.",
                      "\uc544\ub798 \ubd84\uc11d \uba54\ubaa8\uc5d0\uc11c \uc0ac\uace0 \uc815\ubcf4\ub97c \ucd94\ucd9c\ud574 \ud45c\uc900 JSON\uc73c\ub85c \uc791\uc131\ud574 \uc8fc\uc138\uc694.",
                      "\ub2e4\uc74c \ub0b4\uc6a9\uc744 \ubcf4\uc548 \uc0ac\uace0 \ub300\uc7a5\uc5d0 \ub123\uc744 JSON\uc73c\ub85c \ubc14\uafd4 \uc8fc\uc138\uc694.",
                      "\ubcf4\uc548\uad00\uc81c \uba54\ubaa8\ub97c \ubd99\uc5ec \ub123\uc5c8\uc2b5\ub2c8\ub2e4. \uc0ac\uace0 \ubcf4\uace0\uc6a9 JSON\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc2dc\uaca0\uc5b4\uc694?"],
    "expense_report": ["\ub2e4\uc74c \ub370\uc774\ud130\ub85c \uacbd\ube44 \uc815\uc0b0 \ubcf4\uace0\uc11c\ub97c \uc791\uc131\ud574 \uc8fc\uc138\uc694.",
                       "\uc544\ub798 \ucd9c\uc7a5 \uacbd\ube44 \ub0b4\uc5ed\uc744 \ud45c\uc900 \uc815\uc0b0 \ubcf4\uace0\uc11c \uc591\uc2dd\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc138\uc694.",
                       "\ub2e4\uc74c JSON \uae30\ub85d\uc744 \ubc14\ud0d5\uc73c\ub85c \uacbd\ube44 \uc815\uc0b0 \ubcf4\uace0\uc11c\ub97c \ub9cc\ub4e4\uc5b4 \uc8fc\uc138\uc694. \ud569\uacc4\ub3c4 \ub123\uc5b4 \uc8fc\uc138\uc694.",
                       "\ucd9c\uc7a5 \uacbd\ube44 \ub370\uc774\ud130\ub97c \ub4dc\ub9bd\ub2c8\ub2e4. \uc0ac\ub0b4 \uc815\uc0b0 \ubcf4\uace0\uc11c \ud615\uc2dd\uc73c\ub85c \uc791\uc131\ud574 \uc8fc\uc2dc\uaca0\uc5b4\uc694?"],
    "policy_qa": ["\ub2e4\uc74c \uaddc\uc815\uc744 \ucc38\uace0\ud574 \uc9c8\ubb38\uc5d0 \ub2f5\ud574 \uc8fc\uc138\uc694.",
                  "\uc544\ub798 \uc0ac\ub0b4 \uaddc\uc815\uc5d0 \uadfc\uac70\ud574 \uc9c8\ubb38\uc5d0 \ub2f5\ubcc0\ud574 \uc8fc\uc138\uc694.",
                  "\uaddc\uc815 \ub0b4\uc6a9\uc744 \ubcf4\uace0 \uc9c8\ubb38\uc5d0 \uc815\ud574\uc9c4 \ub2f5\ubcc0 \ud615\uc2dd\uc73c\ub85c \ub2f5\ud574 \uc8fc\uc138\uc694.",
                  "\uc544\ub798 \ucd9c\uc7a5\ube44 \uaddc\uc815\uc744 \uae30\uc900\uc73c\ub85c \uc9c8\ubb38\uc5d0 \ub2f5\ud574 \uc8fc\uc2dc\uaca0\uc5b4\uc694?"],
    "pii_mask": ["\ub2e4\uc74c \uc0c1\ub2f4 \uae30\ub85d\uc5d0\uc11c \uac1c\uc778\uc815\ubcf4\ub97c \uc0ac\ub0b4 \uaddc\uce59\ub300\ub85c \ub9c8\uc2a4\ud0b9\ud574 \uc8fc\uc138\uc694.",
                 "\uc544\ub798 \uae30\ub85d\uc758 \uc774\ub984, \uc804\ud654\ubc88\ud638, \uc774\uba54\uc77c\uc744 \ud45c\uc900 \ubc29\uc2dd\uc73c\ub85c \uac00\ub824 \uc8fc\uc138\uc694.",
                 "\ub2e4\uc74c \ub85c\uadf8\ub97c \uc678\ubd80\uc5d0 \uacf5\uc720\ud558\ub824\uace0 \ud569\ub2c8\ub2e4. \uac1c\uc778\uc815\ubcf4\ub97c \ub9c8\uc2a4\ud0b9\ud574 \uc8fc\uc138\uc694.",
                 "\uc0c1\ub2f4 \ub85c\uadf8\ub97c \ubd99\uc5ec \ub123\uc5c8\uc2b5\ub2c8\ub2e4. \uc0ac\ub0b4 \uac1c\uc778\uc815\ubcf4 \ub9c8\uc2a4\ud0b9 \uaddc\uce59\uc744 \uc801\uc6a9\ud574 \uc8fc\uc2dc\uaca0\uc5b4\uc694?"],
    "todo": ["\ub2e4\uc74c \uba54\uc2dc\uc9c0\uc5d0\uc11c \ud560 \uc77c \ubaa9\ub85d\uc744 \ub9c8\uac10\uc77c \uc21c\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc138\uc694.",
             "\uc544\ub798 \uc5c5\ubb34 \uc9c0\uc2dc \ub0b4\uc6a9\uc744 \ud45c\uc900 \ud560 \uc77c \ubaa9\ub85d\uc73c\ub85c \ub9cc\ub4e4\uc5b4 \uc8fc\uc138\uc694.",
             "\ub2e4\uc74c \uba54\uc2dc\uc9c0\uc758 \uc5c5\ubb34\ub97c \ub2f4\ub2f9\uc790\uc640 \uae30\ud55c\uc774 \ubcf4\uc774\ub294 \uccb4\ud06c\ub9ac\uc2a4\ud2b8\ub85c \uc815\ub9ac\ud574 \uc8fc\uc138\uc694.",
             "\ud300\uc7a5\ub2d8 \uba54\uc2dc\uc9c0\ub97c \ubd99\uc5ec \ub123\uc5c8\uc2b5\ub2c8\ub2e4. \ud560 \uc77c \ubaa9\ub85d \uc591\uc2dd\uc73c\ub85c \uc815\ub9ac\ud574 \uc8fc\uc2dc\uaca0\uc5b4\uc694?"],
}


# ---------------------------------------------------------------------------------------------
# Korean helpers
# ---------------------------------------------------------------------------------------------

def has_batchim(word: str) -> bool:
    """Whether the last syllable of ``word`` ends in a consonant (digits read in Sino-Korean)."""
    word = word.rstrip().rstrip("'\")]")
    if not word:
        return False
    last = word[-1]
    if "\uac00" <= last <= "\ud7a3":
        return (ord(last) - 0xAC00) % 28 != 0
    if last.isdigit():
        return last in "013678"
    return False


def _rieul(word: str) -> bool:
    """Whether ``word`` ends in the consonant rieul (which takes "\ub85c", not "\uc73c\ub85c"); digits read in Sino-Korean."""
    last = word.rstrip().rstrip("'\")]")[-1:]
    if last.isdigit():
        return last in "178"
    return bool(last) and "\uac00" <= last <= "\ud7a3" and (ord(last) - 0xAC00) % 28 == 8


def josa(word: str, pair: str) -> str:
    """``word`` and the particle of ``pair`` ("\uc744/\ub97c", "\uc774/\uac00", "\uc740/\ub294", "\uacfc/\uc640", "\uc73c\ub85c/\ub85c") that its ending takes."""
    with_final, without = pair.split("/")
    if pair == "\uc73c\ub85c/\ub85c":
        return word + ("\uc73c\ub85c" if has_batchim(word) and not _rieul(word) else "\ub85c")
    return word + (with_final if has_batchim(word) else without)


def kdate(day: dt.date) -> str:
    return f"{day.year}\ub144 {day.month}\uc6d4 {day.day}\uc77c"


def kday(day: dt.date) -> str:
    return f"{day.month}\uc6d4 {day.day}\uc77c({WEEKDAYS[day.weekday()]})"


def won(amount: int) -> str:
    return f"{amount:,}"


def _name(rng: random.Random) -> tuple[str, int, int]:
    s, g = rng.randrange(len(SURNAMES)), rng.randrange(len(GIVEN))
    return SURNAMES[s] + GIVEN[g], s, g


def _names(rng: random.Random, count: int) -> list[str]:
    out: list[str] = []
    while len(out) < count:
        name = _name(rng)[0]
        if name not in out:
            out.append(name)
    return out


def _day(rng: random.Random, start: dt.date = dt.date(2026, 1, 5), span: int = 600) -> dt.date:
    return start + dt.timedelta(days=rng.randrange(span))


def _phone(rng: random.Random) -> str:
    return f"010-{rng.randrange(2000, 10000):04d}-{rng.randrange(0, 10000):04d}"


def _fence(obj: dict[str, Any]) -> str:
    return "```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"


# ---------------------------------------------------------------------------------------------
# The kinds: (input text, gold response, fields)
# ---------------------------------------------------------------------------------------------

def _meeting(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    day = _day(rng)
    time = f"{rng.randrange(9, 18):02d}:{rng.choice(['00', '30'])}"
    place, dept, kind, agenda = rng.choice(PLACES), rng.choice(DEPTS), rng.choice(MEETING_KINDS), rng.choice(AGENDAS)
    names = _names(rng, rng.randrange(3, 6))
    pool = [lambda: f"{rng.choice(BUDGET_ITEMS)} \uc608\uc0b0\uc744 {rng.randrange(2, 41) * 50}\ub9cc \uc6d0\uc73c\ub85c \ud655\uc815",
            lambda: f"{rng.choice(SYSTEMS)} \ub3c4\uc785 \uc77c\uc815\uc744 {rng.randrange(1, 13)}\uc6d4\ub85c \uc870\uc815",
            lambda: f"{josa(rng.choice(POLICIES), '\uc744/\ub97c')} {rng.randrange(1, 13)}\uc6d4 {rng.randrange(1, 29)}\uc77c\ubd80\ud130 \uc2dc\ud589",
            lambda: f"{rng.choice(DOCS)} \ucd5c\uc885\uc548 \uac80\ud1a0\ub97c {rng.choice(DEPTS)}\uc5d0 \uc694\uccad",
            lambda: f"\ub2e4\uc74c \ud68c\uc758\ub97c {kdate(day + dt.timedelta(days=rng.randrange(7, 22)))}\uc5d0 \uac1c\ucd5c"]
    decisions = [f() for f in rng.sample(pool, rng.randrange(2, 4))]
    actions = [(rng.choice(names), task, day + dt.timedelta(days=rng.randrange(3, 30)))
               for task in rng.sample(TASKS, rng.randrange(2, 4))]
    memo = rng.random() < 0.5
    first = (f"{kdate(day)} {time}, {place}\uc5d0\uc11c {dept} {kind} \ud68c\uc758 \uc9c4\ud589." if memo else
             f"{kdate(day)} {time}, {place}\uc5d0\uc11c {dept} {kind} \ud68c\uc758\uac00 \uc5f4\ub838\uc2b5\ub2c8\ub2e4.")
    body = [f"\ucc38\uc11d: {', '.join(names)}" if memo else f"\ucc38\uc11d\uc790\ub294 {', '.join(names)}\uc785\ub2c8\ub2e4.",
            f"\uc548\uac74: {agenda}" if memo else f"\uc774\ubc88 \ud68c\uc758\uc5d0\uc11c\ub294 {agenda}\uc5d0 \ub300\ud574 \ub17c\uc758\ud588\uc2b5\ub2c8\ub2e4."]
    body += [f"\uacb0\uc815: {d}\ud558\uae30\ub85c \ud568" if memo else f"\ub17c\uc758 \uacb0\uacfc {d}\ud558\uae30\ub85c \ud588\uc2b5\ub2c8\ub2e4." for d in decisions]
    body += [f"{o}: {t} ({kday(d)}\uae4c\uc9c0)" if memo else f"{o} \ub2d8\uc774 {kday(d)}\uae4c\uc9c0 {josa(t, '\uc744/\ub97c')} \ub9e1\uae30\ub85c \ud588\uc2b5\ub2c8\ub2e4."
             for o, t, d in actions]
    body += rng.sample(FILLERS, rng.randrange(0, 3))
    rest = body[2:]
    rng.shuffle(rest)
    text = "\n".join([first, *body[:2], *rest])
    order = sorted(decisions, key=text.index)   # the prose order of the decisions and actions after the shuffle
    acts = sorted(actions, key=lambda a: text.index(a[1]))
    gold = "\n".join(["## \ud68c\uc758 \uc694\uc57d", f"- \uc77c\uc2dc: {kdate(day)} {time}", f"- \uc7a5\uc18c: {place}",
                      f"- \ucc38\uc11d\uc790: {', '.join(names)}", f"- \uc548\uac74: {agenda}", "", "### \uacb0\uc815 \uc0ac\ud56d",
                      *[f"{i}. {d}" for i, d in enumerate(order, 1)], "", "### \ud6c4\uc18d \uc870\uce58",
                      "| \ub2f4\ub2f9\uc790 | \ud560 \uc77c | \uae30\ud55c |", "|---|---|---|", *[f"| {o} | {t} | {kday(d)} |" for o, t, d in acts]])
    return text, gold, {"decisions": order, "actions": [[o, t, kday(d)] for o, t, d in acts]}


def _email(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    sender, s, g = _name(rng)
    dept, topic, kind = rng.choice(DEPTS), rng.choice(EMAIL_TOPICS), rng.choice(EMAIL_KINDS)
    recipient = rng.choice([f"{rng.choice(DEPTS)} \ub2f4\ub2f9\uc790", f"{_name(rng)[0]} \ub2d8", f"{rng.choice(DEPTS)} \uc804\uc6d0"])
    requests = rng.sample(REQUESTS, rng.randrange(2, 4))
    deadline = _day(rng)
    contact = rng.choice([_phone(rng), f"\ub0b4\uc120 {rng.randrange(1000, 10000)}"])
    subject = f"[{topic}] {kind} \uc694\uccad"
    lines = [f"\uc81c\ubaa9: {subject}", f"\ubcf4\ub0b8 \uc0ac\ub78c: {sender} ({dept})", f"\ubc1b\ub294 \uc0ac\ub78c: {recipient}", "",
             f"\uc548\ub155\ud558\uc138\uc694, {dept} {sender}\uc785\ub2c8\ub2e4.", f"{topic} \uac74\uc73c\ub85c \uc544\ub798 \uc0ac\ud56d\uc744 \uc694\uccad\ub4dc\ub9bd\ub2c8\ub2e4."]
    if rng.random() < 0.5:
        lines += [f"- {r}\ud574 \uc8fc\uc138\uc694." for r in requests]
    else:
        ordinals = ["\uccab\uc9f8", "\ub458\uc9f8", "\uc14b\uc9f8"]
        lines += [f"{ordinals[i]}, {r}\ud574 \uc8fc\uc2dc\uae30 \ubc14\ub78d\ub2c8\ub2e4." for i, r in enumerate(requests)]
    lines += [f"{kdate(deadline)}\uae4c\uc9c0 \ud68c\uc2e0 \ubd80\ud0c1\ub4dc\ub9bd\ub2c8\ub2e4.", f"\ubb38\uc758\ub294 {josa(contact, '\uc73c\ub85c/\ub85c')} \uc5f0\ub77d \uc8fc\uc2dc\uae30 \ubc14\ub78d\ub2c8\ub2e4.",
              "\uac10\uc0ac\ud569\ub2c8\ub2e4."]
    gold_obj = {"\uc81c\ubaa9": subject, "\ubc1c\uc2e0\uc790": sender, "\ubc1c\uc2e0 \ubd80\uc11c": dept, "\uc218\uc2e0": recipient, "\uc694\uccad \uc0ac\ud56d": requests,
                "\ub9c8\uac10\uc77c": deadline.isoformat(), "\uc5f0\ub77d\ucc98": contact}
    return "\n".join(lines), _fence(gold_obj), {"json": gold_obj}


def _incident(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    day = _day(rng)
    hour, minute = rng.randrange(0, 24), rng.randrange(0, 60)
    kind, source = rng.choice(INCIDENT_TYPES), rng.choice(SOURCES)
    assets = f"{rng.choice(ASSETS)} {rng.randrange(1, 13)}\ub300"
    severity, status = rng.choice(SEVERITIES), rng.choice(STATUSES)
    actions = rng.sample(ACTIONS, rng.randrange(2, 4))
    analyst = _name(rng)[0]
    sentences = [f"{kdate(day)} {hour}\uc2dc {minute}\ubd84\uacbd {josa(source, '\uc744/\ub97c')} \ud1b5\ud574 {kind} \uc815\ud669\uc774 \ud655\uc778\ub418\uc5c8\uc2b5\ub2c8\ub2e4.",
                 f"\uc601\ud5a5\uc744 \ubc1b\uc740 \uc790\uc0b0\uc740 {assets}\uc785\ub2c8\ub2e4.", f"\uc2ec\uac01\ub3c4\ub294 {josa(chr(39) + severity + chr(39), '\uc73c\ub85c/\ub85c')} \ubd84\ub958\ud588\uc2b5\ub2c8\ub2e4.",
                 f"\uc9c0\uae08\uae4c\uc9c0 {', '.join(actions)} \uc870\uce58\ub97c \uc9c4\ud589\ud588\uc2b5\ub2c8\ub2e4.", f"\ud604\uc7ac \ucc98\ub9ac \uc0c1\ud0dc\ub294 '{status}'\uc785\ub2c8\ub2e4."]
    rest = sentences[1:]
    rng.shuffle(rest)
    text = "\n".join([f"[\ubcf4\uc548\uad00\uc81c \uba54\ubaa8] \uc791\uc131\uc790: {analyst}", sentences[0], *rest])
    gold_obj = {"\uc0ac\uace0 \uc720\ud615": kind, "\ubc1c\uc0dd \uc77c\uc2dc": f"{day.isoformat()} {hour:02d}:{minute:02d}", "\ud0d0\uc9c0 \uacbd\ub85c": source,
                "\uc601\ud5a5 \uc790\uc0b0": assets, "\uc2ec\uac01\ub3c4": severity, "\uc870\uce58 \uc0ac\ud56d": actions, "\ucc98\ub9ac \uc0c1\ud0dc": status}
    return text, _fence(gold_obj), {"json": gold_obj}


def _expense(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    name, dept = _name(rng)[0], rng.choice(DEPTS)
    start = _day(rng)
    end = start + dt.timedelta(days=rng.randrange(1, 5))
    purpose = f"{rng.choice(CITIES)} {rng.choice(CLIENTS)} \ubc29\ubb38"
    items = [{"\ud56d\ubaa9": item, "\uae08\uc561": rng.randrange(10, 601) * 500} for item in rng.sample(EXPENSES, rng.randrange(2, 5))]
    record = {"\uc791\uc131\uc790": name, "\ubd80\uc11c": dept, "\uae30\uac04": f"{start.isoformat()} ~ {end.isoformat()}", "\ubaa9\uc801": purpose,
              "\ub0b4\uc5ed": items}
    total = sum(i["\uae08\uc561"] for i in items)
    text = "```json\n" + json.dumps(record, ensure_ascii=False, indent=2) + "\n```"
    gold = "\n".join(["# \uacbd\ube44 \uc815\uc0b0 \ubcf4\uace0\uc11c", f"- \uc791\uc131\uc790: {name} ({dept})", f"- \uae30\uac04: {record['\uae30\uac04']}",
                      f"- \ubaa9\uc801: {purpose}", "", "| \ud56d\ubaa9 | \uae08\uc561(\uc6d0) |", "|---|---:|",
                      *[f"| {i['\ud56d\ubaa9']} | {won(i['\uae08\uc561'])} |" for i in items], f"| **\ud569\uacc4** | **{won(total)}** |", "",
                      "\uc704\uc640 \uac19\uc774 \uacbd\ube44 \uc815\uc0b0\uc744 \uc694\uccad\ub4dc\ub9bd\ub2c8\ub2e4."])
    return text, gold, {"total": total}


def _policy(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    lodging = sorted(rng.randrange(12, 30) * 5000 for _ in GRADES)
    allowance = sorted(rng.randrange(4, 13) * 5000 for _ in GRADES)
    k1, k2, k3 = rng.sample(range(2, 10), 3)
    articles = [(k1, "\uc219\ubc15\ube44", "\uc219\ubc15\ube44\ub294 1\ubc15 \uae30\uc900\uc73c\ub85c \ub2e4\uc74c \ud55c\ub3c4 \uc548\uc5d0\uc11c \uc2e4\ube44\ub85c \uc9c0\uae09\ud55c\ub2e4.", lodging),
                (k2, "\uc77c\ube44", "\uc77c\ube44\ub294 \ucd9c\uc7a5 \uc77c\uc218\uc5d0 \ub530\ub77c \ub2e4\uc74c\uacfc \uac19\uc774 \uc815\uc561\uc73c\ub85c \uc9c0\uae09\ud55c\ub2e4.", allowance)]
    articles.sort(key=lambda a: a[0])
    lines = ["[\ucd9c\uc7a5\ube44 \uaddc\uc815]"]
    for k, title, rule, table in articles:
        lines += [f"\uc81c{k}\uc870({title}) {rule}",
                  "- " + " / ".join(f"{g}: {won(v)}\uc6d0" for g, v in zip(GRADES, table, strict=True))]
    lines.append(f"\uc81c{k3}\uc870(\ucd08\uacfc \ube44\uc6a9) \ud55c\ub3c4\ub97c \ub118\ub294 \uae08\uc561\uc740 \ucd9c\uc7a5\uc790\uac00 \ubd80\ub2f4\ud55c\ub2e4.")
    grade_i = rng.randrange(len(GRADES))
    grade = GRADES[grade_i]
    if rng.random() < 0.5:
        nights = rng.randrange(1, 5)
        question = f"{josa(grade, '\uc774/\uac00')} {nights}\ubc15 {nights + 1}\uc77c \ucd9c\uc7a5\uc744 \uac08 \ub54c \uc219\ubc15\ube44 \ud55c\ub3c4\ub294 \ubaa8\ub450 \uc5bc\ub9c8\uc778\uac00\uc694?"
        k, title, unit_name, unit, count, word = k1, "\uc219\ubc15\ube44", "1\ubc15 \uc219\ubc15\ube44 \ud55c\ub3c4", lodging[grade_i], nights, "\ubc15"
    else:
        days = rng.randrange(1, 6)
        question = f"{josa(grade, '\uc774/\uac00')} {days}\uc77c \ub3d9\uc548 \ucd9c\uc7a5\uc744 \uac00\uba74 \uc77c\ube44\ub294 \ubaa8\ub450 \uc5bc\ub9c8\uc778\uac00\uc694?"
        k, title, unit_name, unit, count, word = k2, "\uc77c\ube44", "\ud558\ub8e8 \uc77c\ube44", allowance[grade_i], days, "\uc77c"
    total = unit * count
    text = "\n".join(lines) + f"\n\n\uc9c8\ubb38: {question}"
    gold = "\n".join([f"**\ub2f5\ubcc0:** {won(total)}\uc6d0\uc785\ub2c8\ub2e4.",
                      f"**\uadfc\uac70:** \uc81c{k}\uc870({title})\uc5d0 \ub530\ub77c {grade}\uc758 {josa(unit_name, '\uc740/\ub294')} {won(unit)}\uc6d0\uc774\uba70, "
                      f"{count}{word}\uc774\ubbc0\ub85c {won(total)}\uc6d0\uc785\ub2c8\ub2e4.",
                      f"**\ucc38\uace0:** \ud55c\ub3c4\ub97c \ub118\ub294 \uae08\uc561\uc740 \ucd9c\uc7a5\uc790\uac00 \ubd80\ub2f4\ud569\ub2c8\ub2e4(\uc81c{k3}\uc870)."])
    return text, gold, {"total": total, "article": k}


def _mask_name(name: str) -> str:
    return name[0] + "*" * (len(name) - 1)


def _mask_phone(phone: str) -> str:
    return phone[:4] + "****" + phone[8:]


def _mask_email(email: str) -> str:
    local, domain = email.split("@")
    return local[0] + "***@" + domain


def _pii(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    people = []
    while len(people) < 3:
        name, s, g = _name(rng)
        if name not in [p[0] for p in people]:
            people.append((name, s, g))
    customer, agent, other = people
    email = f"{ROMAN_GIVEN[customer[2]]}.{ROMAN_SURNAMES[SURNAMES[customer[1]]]}{rng.randrange(1, 100)}@" \
            f"{rng.choice(DOMAINS)}"
    phone, phone2 = _phone(rng), _phone(rng)
    hour = rng.randrange(9, 18)
    lines = [f"{hour:02d}:{rng.randrange(0, 60):02d} \uace0\uac1d {customer[0]} \ub2d8\uc774 {josa(phone, '\uc73c\ub85c/\ub85c')} \uc804\ud654\ud574 \ube44\ubc00\ubc88\ud638 "
             f"\ucd08\uae30\ud654\ub97c \uc694\uccad\ud568.",
             f"\ud68c\uc2e0\uc6a9 \uc774\uba54\uc77c\uc740 {email}\uc784.",
             f"\uc0c1\ub2f4\uc6d0 {agent[0]} \ub2d8\uc774 \ubcf8\uc778 \ud655\uc778 \ud6c4 \ucc98\ub9ac\ud568.",
             f"\ubcf4\ud638\uc790 {other[0]} \ub2d8\uc758 \uc5f0\ub77d\ucc98 {phone2}\ub3c4 \ud568\uaed8 \ub4f1\ub85d\ud568."]
    keep = [0] + sorted(rng.sample([1, 2, 3], rng.randrange(1, 4)))
    lines = [lines[i] for i in keep]
    masked = []
    counts = {"name": 0, "phone": 0, "email": 0}
    for line in lines:
        for name, _, _ in people:
            if name in line:
                line = line.replace(name, _mask_name(name))
                counts["name"] += 1
        for number in (phone, phone2):
            if number in line:
                line = line.replace(number, _mask_phone(number))
                counts["phone"] += 1
        if email in line:
            line = line.replace(email, _mask_email(email))
            counts["email"] += 1
        masked.append(line)
    gold = "\n".join(masked + ["", f"\ub9c8\uc2a4\ud0b9 \uacb0\uacfc: \uc774\ub984 {counts['name']}\uac74, \uc804\ud654\ubc88\ud638 {counts['phone']}\uac74, "
                                   f"\uc774\uba54\uc77c {counts['email']}\uac74"])
    return "\n".join(lines), gold, {"counts": counts}


def _todo(rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    names = _names(rng, 3)
    base = _day(rng)
    jobs = [(task, rng.choice(names), base + dt.timedelta(days=rng.randrange(1, 25)))
            for task in rng.sample(TASKS, rng.randrange(3, 6))]
    forms = [lambda t, o, d: f"{o} \ub2d8, {kday(d)}\uae4c\uc9c0 {t} \ubd80\ud0c1\ub4dc\ub9bd\ub2c8\ub2e4.",
             lambda t, o, d: f"{josa(t, '\uc740/\ub294')} {o} \ub2d8\uc774 \ub9e1\uc544\uc11c {kday(d)}\uae4c\uc9c0 \ub9c8\ubb34\ub9ac\ud574 \uc8fc\uc138\uc694.",
             lambda t, o, d: f"\uadf8\ub9ac\uace0 {kday(d)}\uae4c\uc9c0 {o} \ub2d8\uc774 {josa(t, '\uc744/\ub97c')} \ucc98\ub9ac\ud574 \uc8fc\uc2dc\uae30 \ubc14\ub78d\ub2c8\ub2e4."]
    sentences = [rng.choice(forms)(t, o, d) for t, o, d in jobs]
    text = "\n".join(["\ud300\uc7a5 \uba54\uc2dc\uc9c0:", *sentences, "\ud655\uc778 \ubd80\ud0c1\ub4dc\ub9bd\ub2c8\ub2e4."])
    ordered = sorted(range(len(jobs)), key=lambda i: (jobs[i][2], i))
    gold = "\n".join(["## \ud560 \uc77c \ubaa9\ub85d", *[f"- [ ] {kday(jobs[i][2])} | {jobs[i][0]} | \ub2f4\ub2f9: {jobs[i][1]}"
                                     for i in ordered]])
    return text, gold, {"order": [jobs[i][0] for i in ordered]}


BUILDERS: dict[str, Callable[[random.Random], tuple[str, str, dict[str, Any]]]] = {
    "meeting": _meeting, "email_json": _email, "incident_json": _incident, "expense_report": _expense,
    "policy_qa": _policy, "pii_mask": _pii, "todo": _todo}


# ---------------------------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------------------------

def generate(kind: str, rng: random.Random, split: str = "train", index: int = 0) -> dict[str, Any]:
    """One task of ``kind``: the prompt (an instruction phrasing, a blank line, the input), its gold response and
    the record's fields. Training draws one of the first three phrasings; ``split="eval"`` uses the held-out fourth
    for every second index."""
    if split not in ("train", "eval"):
        raise ValueError("split is train or eval")
    phrasings = INSTRUCTIONS[kind]
    held_out = split == "eval" and index % 2 == 1
    instruction = phrasings[3] if held_out else rng.choice(phrasings[:3])
    text, gold, fields = BUILDERS[kind](rng)
    return {"kind": kind, "prompt": f"{instruction}\n\n{text}", "gold": gold, "fields": fields,
            "held_out_phrasing": held_out}


def examples(count: int, seed: str, split: str = "train", kinds: Sequence[str] = KINDS) -> list[dict[str, Any]]:
    """``count`` tasks, the kinds in turn, from ``random.Random(f"e2-qat-office:{seed}")``; ids
    ``office/<seed>/<n>``."""
    rng = random.Random(f"e2-qat-office:{seed}")
    out = []
    for n in range(count):
        kind = kinds[n % len(kinds)]
        task = generate(kind, rng, split, n // len(kinds))
        out.append({"id": f"office/{seed}/{n}", "number": n, **task})
    return out


# ---------------------------------------------------------------------------------------------
# Scores (module docstring; docs/e2_qat.md, 6.2 and 6.13)
# ---------------------------------------------------------------------------------------------

# Text that a decoder keeping special tokens leaves in a response: what follows the first is not the response.
END_MARKERS = ("<turn|>", "<|turn>", "<end_of_turn>", "<start_of_turn>", "<eos>", "</s>", "<|endoftext|>")
# The label of expense_report's total row: a heading of the house template, not a value.
TABLE_LABELS = ("\ud569\uacc4",)
# meeting's five kinds of decision (``_meeting``'s pool), each with the values it is filled with.
DECISIONS = (r"(.+) \uc608\uc0b0\uc744 (\d+\ub9cc \uc6d0)\uc73c\ub85c \ud655\uc815", r"(.+) \ub3c4\uc785 \uc77c\uc815\uc744 (\d+\uc6d4)\ub85c \uc870\uc815",
             r"(.+?)(?:\uc744|\ub97c) (\d+\uc6d4 \d+\uc77c)\ubd80\ud130 \uc2dc\ud589", r"(.+) \ucd5c\uc885\uc548 \uac80\ud1a0\ub97c (.+)\uc5d0 \uc694\uccad", r"\ub2e4\uc74c \ud68c\uc758\ub97c (.+)\uc5d0 \uac1c\ucd5c")
_SEPARATOR = re.compile(r"\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?")
_WEEKDAY = r"(?:\s*\(\s*[\uc6d4\ud654\uc218\ubaa9\uae08\ud1a0\uc77c]\s*\))?"
_EMAIL = r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+"
_MASKS = r"[\uac00-\ud7a3]\*+|010-\*{4}-\d{4}|[A-Za-z0-9]\*{3}@[A-Za-z0-9.\-]*[A-Za-z]"

Fact = tuple[tuple[str, ...], str]          # canonical values, and where they must be found together


def clean(response: str) -> str:
    """The response up to its first end-of-turn or end-of-text marker (``END_MARKERS``)."""
    cut = len(response)
    for marker in END_MARKERS:
        at = response.find(marker)
        if 0 <= at < cut:
            cut = at
    return response[:cut]


def _json_values(text: str) -> Iterator[Any]:
    """Every JSON object or array in ``text``: each fenced block that parses, then the value that starts at each '{'
    or '[' (text before or after a value, braces included, does not hide it)."""
    for block in re.findall(r"```[A-Za-z]*[ \t]*\n?(.*?)```", text, flags=re.S):
        try:
            value = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(value, (dict, list)):
            yield value
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in "{[":
            try:
                value = decoder.raw_decode(text, start)[0]
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                yield value


def _lines(text: str) -> list[str]:
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def house(kind: str, response: str, gold: str) -> dict[str, Any]:
    """The registered rule (module docstring): ``ok`` (1 or 0) and ``line_share``."""
    response = clean(response)
    if kind in JSON_KINDS:
        target = next(v for v in _json_values(gold) if isinstance(v, dict))
        objects = [v for v in _json_values(response) if isinstance(v, dict)]
        found = objects[0] if objects else {}
        share = sum(found.get(k) == target[k] for k in target) / len(target)
        return {"ok": int(any(obj == target for obj in objects)), "line_share": share}
    want, have = _lines(gold), _lines(response)
    position, matched = 0, 0
    for line in want:
        try:
            position = have.index(line, position) + 1
            matched += 1
        except ValueError:
            continue
    present = sum(line in have for line in want)
    return {"ok": int(matched == len(want)), "line_share": present / len(want)}


def _date(m: re.Match[str]) -> str:
    return f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}"


def canon(text: str, stars: bool = False) -> str:
    """``text`` in one notation, for matching facts (module docstring): NFKC; code marks, and emphasis marks unless
    ``stars`` (``pii_mask``'s masks are stars), removed; dates as YYYY-MM-DD and a month and day as MM-DD (a weekday
    in brackets dropped), times as HH:MM, amounts in man won as won; then whitespace removed (one space kept between
    two digits), thousands separators and colons that are not between digits removed; lower case."""
    text = unicodedata.normalize("NFKC", text).replace("`", "")
    if not stars:
        text = text.replace("*", "").replace("__", "")
    text = re.sub(r"(?<!\d)(\d{4})\s*\ub144\s*(\d{1,2})\s*\uc6d4\s*(\d{1,2})\s*\uc77c" + _WEEKDAY, _date, text)
    text = re.sub(r"(?<!\d)(\d{4})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)\.?" + _WEEKDAY, _date, text)
    text = re.sub(r"(?<!\d)(\d{1,2})\s*\uc6d4\s*(\d{1,2})\s*\uc77c" + _WEEKDAY,
                  lambda m: f"{int(m[1]):02d}-{int(m[2]):02d}", text)
    text = re.sub(r"(\d{4}-\d{2}-\d{2})T(?=\d)", r"\1 ", text)
    text = re.sub(r"(?<!\d)(\d{1,2})\s*\uc2dc\s*(\d{1,2})\s*\ubd84", lambda m: f"{int(m[1]):02d}:{int(m[2]):02d}", text)
    text = re.sub(r"(?<![\d:])(\d{1,2}):(\d{2})(?!\d)", lambda m: f"{int(m[1]):02d}:{m[2]}", text)
    text = re.sub(r"(?<![\d,])(\d{1,3}(?:,\d{3})+|\d+)\s*\ub9cc\s*\uc6d0",
                  lambda m: f"{int(m[1].replace(',', '')) * 10_000}\uc6d0", text)
    text = re.sub(r"(?<=\d)\s+(?=\d)", "\x00", text.strip())
    text = re.sub(r"\s+", "", text).replace("\x00", " ")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<!\d):|:(?!\d)", "", text)
    return text.lower()


def _found(fact: str, text: str) -> bool:
    """Whether ``fact`` occurs in ``text`` (both canonical) with no digit glued to a digit at either end."""
    start = text.find(fact)
    while start >= 0:
        end = start + len(fact)
        if not (fact[0].isdigit() and start > 0 and text[start - 1].isdigit()) and \
                not (fact[-1].isdigit() and end < len(text) and text[end].isdigit()):
            return True
        start = text.find(fact, start + 1)
    return False


def _parts(value: str) -> list[str]:
    """A filled value split where a reader may split it: a list (", "), a range (" ~ "), a name and its department in
    brackets, a date and its time."""
    out: list[str] = []
    for piece in re.split(r",\s+|\s+~\s+", value.strip()):
        m = re.fullmatch(r"(.+?)\s+\(([^()]+)\)", piece)
        if m is None:
            m = re.fullmatch(r"(\d{4}-\d{2}-\d{2}|\d{4}\ub144 \d{1,2}\uc6d4 \d{1,2}\uc77c) (\d{1,2}:\d{2})", piece)
        out += list(m.groups()) if m else [piece]
    return [p for p in out if p.strip()]


def _fact(values: Sequence[str], scope: str, stars: bool = False) -> Fact | None:
    kept = tuple(v for v in (canon(x, stars) for x in values) if v)
    return (kept, scope) if kept else None


def _dedupe(facts: Sequence[Fact | None]) -> list[Fact]:
    out: list[Fact] = []
    for f in facts:
        if f is not None and f not in out:
            out.append(f)
    return out


def _decision(text: str) -> list[str]:
    for pattern in DECISIONS:
        m = re.fullmatch(pattern, text)
        if m:
            return list(m.groups())
    return [text]


def _markdown_facts(gold: str) -> list[Fact]:
    lines = gold.splitlines()
    labels = {canon(x) for x in TABLE_LABELS}
    facts: list[Fact | None] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("#") or _SEPARATOR.fullmatch(s):
            continue
        if s.startswith("|"):
            if i + 1 < len(lines) and _SEPARATOR.fullmatch(lines[i + 1].strip()):
                continue                                    # a table's header row
            cells = [c.strip() for c in s.strip("|").split("|")]
            facts.append(_fact([c for c in cells if canon(c) not in labels], "line"))
            continue
        m = re.fullmatch(r"-\s+\[[ xX]?\]\s+(.+)", s)
        if m:                                               # a checklist item, its cells without their labels
            cells = [re.sub(r"^[^\d:|][^:|]{0,7}:\s*", "", c.strip()) for c in m[1].split("|")]
            facts.append(_fact(cells, "line"))
            continue
        m = re.fullmatch(r"\d+\.\s+(.+)", s)
        if m:
            facts.append(_fact(_decision(m[1]), "line"))
            continue
        m = re.fullmatch(r"-\s+([^:]+):\s*(.+)", s)
        if m:
            facts += [_fact([v], "any") for v in _parts(m[2])]
        # any other line is a fixed sentence of the house template (expense_report's last line)
    return _dedupe(facts)


def _policy_facts(gold: str) -> list[Fact]:
    answer = re.search(r"([\d,]+\uc6d0)\uc785\ub2c8\ub2e4", gold)
    basis = re.search(r"\uc81c(\d+)\uc870\((.+?)\)\uc5d0 \ub530\ub77c (.+?)\uc758 .+?(?:\uc740|\ub294) ([\d,]+\uc6d0)\uc774\uba70, (\d+(?:\ubc15|\uc77c))\uc774\ubbc0\ub85c", gold)
    note = re.search(r"\(\uc81c(\d+)\uc870\)\.?\s*$", gold)
    if not (answer and basis and note):
        raise ValueError("not a policy_qa gold response")
    values = [answer[1], f"\uc81c{basis[1]}\uc870", basis[2], basis[3], basis[4], basis[5], f"\uc81c{note[1]}\uc870"]
    return _dedupe([_fact([v], "any") for v in values])


def _pii_facts(gold: str) -> list[Fact]:
    facts: list[Fact | None] = []
    for line in gold.splitlines():
        s = line.strip()
        time = re.match(r"(\d{2}:\d{2})\s", s)
        if time:
            facts.append(_fact([time[1]], "any", stars=True))
        facts += [_fact([mask], "any", stars=True) for mask in re.findall(_MASKS, s)]
        facts += [_fact([f"{label} {n}\uac74"], "any", stars=True)
                  for label, n in re.findall(r"(\uc774\ub984|\uc804\ud654\ubc88\ud638|\uc774\uba54\uc77c) (\d+)\uac74", s)]
    return _dedupe(facts)


def gold_facts(kind: str, gold: str) -> list[Fact]:
    """The facts of a gold response (module docstring): each a tuple of canonical values and the scope in which
    they must be found together ("json": the values of one JSON object or array; "line": one line or list item;
    "any": anywhere)."""
    if kind in JSON_KINDS:
        target = next(v for v in _json_values(gold) if isinstance(v, dict))
        values = [str(item) for v in target.values() for item in (v if isinstance(v, list) else [v])]
        return _dedupe([_fact([p], "json") for v in values for p in _parts(v)])
    if kind == "policy_qa":
        return _policy_facts(gold)
    if kind == "pii_mask":
        return _pii_facts(gold)
    return _markdown_facts(gold)


def _leaves(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v)
    elif value is not None:
        yield str(value)


def _units(lines: Sequence[str]) -> list[str]:
    """Each line with the lines below it that are indented more (a list item and its sub-items)."""
    units = []
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        block = [line]
        for below in lines[i + 1:]:
            if len(below) - len(below.lstrip()) <= indent:
                break
            block.append(below)
        units.append(" ".join(block))
    return units


def raw_pii(prompt: str, gold: str) -> list[str]:
    """The personal data of a ``pii_mask`` task's input: its phone numbers and e-mail addresses, and the names that
    the gold response masks (the input's word where the gold's word is a masked name, line by line)."""
    text = prompt.split("\n\n", 1)[-1]
    raw = set(re.findall(r"010-\d{4}-\d{4}", text)) | set(re.findall(_EMAIL, text))
    masked = [line for line in gold.splitlines() if line.strip()]
    for source, line in zip(text.splitlines(), masked, strict=False):
        words, masks = source.split(), line.split()
        if len(words) == len(masks):
            raw |= {w for w, m in zip(words, masks, strict=True) if w != m and re.fullmatch(r"[\uac00-\ud7a3]\*+", m)}
    return sorted(raw)


def content(kind: str, response: str, gold: str, prompt: str | None = None) -> dict[str, Any]:
    """The amended rule (module docstring): ``ok`` (1 if every fact of the gold is found where its scope says and,
    for ``pii_mask`` given its ``prompt``, none of the input's personal data is left), ``fact_share``, ``facts``,
    the ``missing`` facts and the personal data ``left``."""
    response = clean(response)
    facts = gold_facts(kind, gold)
    stars = kind == "pii_mask"
    found: list[Fact] = []
    if kind in JSON_KINDS:
        for value in _json_values(response):
            leaves = [canon(x) for x in _leaves(value)]
            hits = [f for f in facts if all(any(_found(v, leaf) for leaf in leaves) for v in f[0])]
            if len(hits) > len(found):
                found = hits
            if len(found) == len(facts):
                break
    else:
        lines = [line for line in response.splitlines() if line.strip()]
        whole = "\n".join(canon(line, stars) for line in lines)
        units = [canon(u, stars) for u in _units(lines)]
        for f in facts:
            if f[1] == "any":
                hit = all(_found(v, whole) for v in f[0])
            else:
                hit = any(all(_found(v, u) for v in f[0]) for u in units)
            if hit:
                found.append(f)
    left: list[str] = []
    if kind == "pii_mask" and prompt is not None:
        text = canon(response, stars=True)
        left = [r for r in raw_pii(prompt, gold) if _found(canon(r, stars=True), text)]
    return {"ok": int(len(found) == len(facts) and not left), "fact_share": len(found) / len(facts),
            "facts": len(facts), "missing": [" ".join(f[0]) for f in facts if f not in found], "left": left}


def score(kind: str, response: str, gold: str, prompt: str | None = None) -> dict[str, Any]:
    """One response against its gold under both rules (module docstring): ``house`` and ``line_share`` (the
    registered rule), ``content``, ``fact_share``, ``missing`` and ``left`` (the amendment)."""
    h, c = house(kind, response, gold), content(kind, response, gold, prompt)
    return {"house": h["ok"], "line_share": h["line_share"], "content": c["ok"], "fact_share": c["fact_share"],
            "missing": c["missing"], "left": c["left"]}


def score_many(rows: Sequence[dict[str, Any]], responses: dict[str, str]) -> dict[str, Any]:
    """Scores of the responses (by id) to office tasks (rows with ``kind``, ``gold`` and ``prompt``): the share that
    scores 1 under each rule, overall, by kind and by phrasing, and each response's scores."""
    scored = []
    for row in rows:
        if row["id"] in responses:
            s = score(row["kind"], responses[row["id"]], row["gold"], row.get("prompt"))
            scored.append({"id": row["id"], "kind": row["kind"], "held_out_phrasing": row.get("held_out_phrasing"),
                           **s})

    def shares(chosen: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {"prompts": len(chosen), "house": _mean([s["house"] for s in chosen]),
                "content": _mean([s["content"] for s in chosen])}

    return {**shares(scored), "line_share": _mean([s["line_share"] for s in scored]),
            "fact_share": _mean([s["fact_share"] for s in scored]),
            "by_kind": {k: shares([s for s in scored if s["kind"] == k]) for k in KINDS},
            "trained_phrasing": shares([s for s in scored if not s["held_out_phrasing"]]),
            "held_out_phrasing": shares([s for s in scored if s["held_out_phrasing"]]), "scored": scored}


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 2: Korean office tasks", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("write", "show"):
        s = sub.add_parser(name)
        s.add_argument("--seed", required=True)
        s.add_argument("--split", choices=("train", "eval"), default="train")
        s.add_argument("--count", type=int, default=7)
        if name == "write":
            s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    rows = examples(args.count, args.seed, args.split)
    if args.cmd == "write":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{args.out}: {len(rows)} office tasks ({args.split}, seed {args.seed})")
    else:
        for row in rows:
            print(f"--- {row['id']} ({row['kind']})\n{row['prompt']}\n>>>\n{row['gold']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
