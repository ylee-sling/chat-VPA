# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2's verification and count utilities (chat_vpa/e2_count.py) against an explicit simulation of Transformers'
assisted decoding on token lists, explicit loops, and hand-made counts. CPU, fixed seeds."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4ForConditionalGeneration"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4", allow_module_level=True)

from test_e2_drafter import randomized, write_tiny  # noqa: E402

from chat_vpa.e1_common import chat_ids, load_target, read_prompts  # noqa: E402
from chat_vpa.e1_decode import Arm, decode_once  # noqa: E402
from chat_vpa.e2_count import (  # noqa: E402
    accepted_length,
    all_anchor_drafts,
    count,
    draft_limit,
    hits_table,
    summarize,
    walk,
)
from chat_vpa.e2_drafter import ContextCache, block_logits, tap_features  # noqa: E402


def simulate(y: list[int], drafts: list[list[int]], g: int, budget: int) -> list[tuple[int, int, int, int]]:
    """Transformers' assisted greedy loop on token lists: ``y`` is what the target chooses, ``drafts[j]`` what the
    drafter proposes after y_j. Per cycle: (anchor, drafts handed over, drafts among the tokens kept, tokens kept)."""
    produced, cycles = 1, []                                    # y_0 comes from the prefill
    while produced < len(y):
        j = produced - 1
        handed = drafts[j][:max(0, min(g, budget - produced - 1))]
        chosen = y[j + 1:j + 1 + len(handed) + 1]               # the target's own tokens at the verified places
        matches = 0
        while matches < len(handed) and matches < len(chosen) and handed[matches] == chosen[matches]:
            matches += 1
        kept = chosen[:matches + 1][:budget - produced]         # the matches and the target's next token
        cycles.append((j, len(handed), min(matches, len(kept)), len(kept)))
        produced += len(kept)
    return cycles


def test_accepted_length_is_the_longest_common_prefix():
    assert accepted_length([5, 6, 7], [5, 6, 7, 8]) == 3
    assert accepted_length([5, 6, 9, 8], [5, 6, 7, 8]) == 2
    assert accepted_length([4], [5]) == 0
    assert accepted_length([], [5]) == 0 and accepted_length([5, 6], [5]) == 1
    assert draft_limit(15, None, 3) == 15 and draft_limit(15, 20, 3) == 15
    assert draft_limit(15, 20, 10) == 8 and draft_limit(15, 20, 18) == 0 and draft_limit(15, 20, 19) == 0


@pytest.mark.parametrize("seed", range(6))
def test_the_walk_is_the_assisted_loop_on_token_lists(seed):
    rng = random.Random(seed)
    for _ in range(40):
        n, width = rng.randint(2, 40), rng.randint(1, 7)
        y = [rng.randint(0, 3) for _ in range(n)]
        # Drafts that are often right: the continuation with some places changed.
        drafts = [[(y[j + 1 + k] if j + 1 + k < n and rng.random() < 0.7 else 9) for k in range(width)] for j in range(n - 1)]
        accepted = [accepted_length(drafts[j], y[j + 1:]) for j in range(n - 1)]
        for g in range(1, width + 1):
            for budget in (n, n + 1, n + 5, n + 50):            # the response ended at the budget, or before it
                expected = simulate(y, drafts, g, budget)
                got = walk(accepted, n, g, budget)
                assert [(j, limit, kept) for j, limit, kept in got] == [(j, h, m) for j, h, m, _ in expected]
                assert sum(min(kept + 1, n - 1 - j) for j, _, kept in got) == sum(c[3] for c in expected) == n - 1
    with pytest.raises(ValueError):
        walk([0], 2, 0)


def test_hits_and_the_summary_against_hand_counts():
    y = [10, 11, 12, 13, 14, 15]
    drafts = torch.tensor([[11, 12, 99], [12, 99, 14], [13, 14, 15], [99, 15, 77], [15, 77, 77]])
    hits = hits_table(drafts, y)
    expected = torch.tensor([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [1, 0, 0]], dtype=torch.bool)
    assert torch.equal(hits, expected)                          # the last rows' later slots lie past the end
    row = {"id": "a", "n": 6, "accepted": hits.long().cumprod(1).sum(1).tolist(), "slot_hits": hits.sum(0).tolist(),
           "slot_anchors": [5, 4, 3], "slot_prior": [5, 3, 2], "slot_chain": hits.long().cumprod(1).sum(0).tolist()}
    assert row["accepted"] == [2, 1, 3, 0, 1]
    s = summarize([row], [1, 3], budget=None, costs={3: 1.25}, resamples=50)
    # G = 3: anchors 0 (2 accepted, 3 tokens), 3 (0 accepted, 1 token), 4 (1 accepted, the last token): 5 tokens, 3 cycles.
    assert s["g"]["3"]["cycles"] == 3 and s["g"]["3"]["tokens_per_cycle"] == pytest.approx(5 / 3)
    assert s["g"]["3"]["nothing_accepted"] == pytest.approx(1 / 3)
    assert s["g"]["3"]["predicted_speedup"] == pytest.approx(5 / 3 / 1.25) and s["g"]["3"]["cycle_cost_steps"] == 1.25
    # G = 1: anchors 0, 2, 4 (one accepted each; the last cycle's token is its accepted draft): 3 cycles.
    assert s["g"]["1"]["cycles"] == 3 and s["g"]["1"]["everything_accepted"] == 1.0
    assert s["g"]["3"]["tokens_per_cycle_from_any_anchor"] == pytest.approx((3 + 2 + 4 + 1 + 2) / 5)
    assert s["slot_agreement"] == pytest.approx([4 / 5, 3 / 4, 2 / 3])
    # Slot 2 follows a hit of slot 1 at the anchors 0, 1 and 2 (the last anchor has no slot 2), and hits at 0 and 2.
    assert s["slot_conditional_acceptance"] == pytest.approx([4 / 5, 2 / 3, 1 / 2])
    assert s["best_g"] == 3 and s["best_by"] == "predicted speed-up"
    with pytest.raises(ValueError):
        summarize([row], [4])


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = write_tiny(tmp_path_factory.mktemp("e2count"))
    model, tokenizer = load_target(root / "model", "fp32", torch.device("cpu"))
    return root, model, tokenizer


def test_all_anchor_drafts_are_the_cached_drafters_drafts(tiny):
    root, model, tokenizer = tiny
    drafter = randomized(model, tokenizer)
    prompt = chat_ids(tokenizer, read_prompts(root / "prompts.jsonl")[0]["prompt"])
    response = decode_once(model, None, torch.tensor([prompt]), Arm("ar"), 24)["tokens"]
    drafts = all_anchor_drafts(drafter, model, prompt, response, chunk=5)
    assert drafts.shape == (len(response) - 1, drafter.spec.block_size - 1)
    assert not torch.isin(drafts, torch.tensor(drafter.spec.banned)).any()
    ids = torch.tensor([prompt + response])
    features = tap_features(model, ids, torch.ones_like(ids), drafter.spec.taps)
    head, embed = model.get_output_embeddings().weight, model.get_input_embeddings()
    for j in (0, 7, len(response) - 2):                         # one block at a time, through the decoding cache
        cache = ContextCache(drafter)
        cache.extend(features[:, :len(prompt) + j])
        with torch.no_grad():
            hidden = drafter.draft(cache, embed(ids[0, len(prompt) + j]))
        assert torch.equal(block_logits(hidden, head, None, drafter.spec.banned).argmax(-1), drafts[j])
    rows = count(drafter, model, [{"id": "p", "prompt_ids": prompt, "response_ids": response},
                                  {"id": "short", "prompt_ids": prompt, "response_ids": response[:1]}])
    assert [r["id"] for r in rows] == ["p"] and rows[0]["n"] == len(response)
    hits = hits_table(drafts, response)
    assert rows[0]["accepted"] == hits.long().cumprod(1).sum(1).tolist()
    n, width = len(response), hits.shape[1]
    for k in range(width):                                      # the slots' counts, by loops
        inside = [j for j in range(n - 1) if j + 1 + k <= n - 1]
        assert rows[0]["slot_anchors"][k] == len(inside) and rows[0]["slot_hits"][k] == sum(bool(hits[j, k]) for j in inside)
        assert rows[0]["slot_prior"][k] == sum(all(bool(hits[j, i]) for i in range(k)) for j in inside)
        assert rows[0]["slot_chain"][k] == sum(all(bool(hits[j, i]) for i in range(k + 1)) for j in inside)
