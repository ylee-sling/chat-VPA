# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""B1 (``chat_vpa.e1_b1``, docs/e1.md Sections 11.6 and 11.17): the chat rollouts as canvases, by hand; canvases
that need not end in <eos>, collated and weighted by hand; one-step drafts against the argmax of one window pass
of the block model, called directly; the count's cycles, tokens, histogram, aligned drafts and S14's gate by hand
along continuations built from those drafts; and the command line, which trains at K = 1, resumes, refuses what is
not its run, and counts along a decode table of the model's own ``generate`` (the committed-stream check accepts
every draft there in float32)."""

from __future__ import annotations

import json
import math

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4AssistantForCausalLM"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4 drafter", allow_module_level=True)

from test_e1_count import table  # noqa: E402,F401  (a decode table of the tiny target: ar and a1 in float32)
from test_e1_measure import tiny  # noqa: E402,F401  (the tiny target with a chat template, its prompts)

from chat_vpa import e1_b1  # noqa: E402
from chat_vpa.block_data import block_training_state, collate_blocks  # noqa: E402
from chat_vpa.data import Example  # noqa: E402
from chat_vpa.e1_common import chat_ids  # noqa: E402
from chat_vpa.flow import KappaSchedule  # noqa: E402

EOS, STOP = 1, 9


def test_chat_rollouts_become_canvases_by_hand():
    records = [
        {"prompt_ids": [2, 7, 8], "response_ids": [5, 6, 7], "stop_id": STOP},                  # stopped
        {"prompt_ids": [2, 7], "response_ids": list(range(20, 57)), "stop_id": None},           # 37 at the budget
        {"prompt_ids": [2, 7], "response_ids": list(range(20, 30)), "stop_id": None},           # 10: no whole block
        {"prompt_ids": [2], "response_ids": [5], "stop_id": STOP},                              # no anchor
        {"prompt_ids": [2, 7], "response_ids": [], "stop_id": STOP},                            # the stop alone
    ]
    examples, counts = e1_b1.chat_examples(records, 16)
    assert [(e.prompt_ids, e.canvas_ids, e.kind) for e in examples] == [
        ([2, 7, 8], [5, 6, 7, STOP], "chat"), ([2, 7], list(range(20, 52)), "chat"), ([2, 7], [STOP], "chat")]
    assert counts == {"rollouts": 5, "stopped": 3, "budget": 2, "dropped_empty": 2}


def test_canvases_that_end_without_eos_are_collated_and_weighted_by_hand():
    examples = [Example([2, 7, 8], [5, 6, 7, STOP], "chat"), Example([2, 9], [20, 21, 22, 23, 24, 25], "chat"),
                Example([2, 9, 10, 11], [30, 31, 32, 33, 34, 35, 36, 37], "chat")]
    with pytest.raises(ValueError, match="ends in <eos>"):
        collate_blocks(examples, 4, EOS)
    batch = collate_blocks(examples, 4, EOS, require_eos=False)
    assert batch.length.tolist() == [4, 6, 8]
    assert batch.block_valid.tolist() == [[True, False], [True, True], [True, True]]
    # Targets: the canvas, then <eos> filling to the block's end (and EOS in the invalid block).
    assert batch.target.tolist() == [[[5, 6, 7, STOP], [EOS] * 4], [[20, 21, 22, 23], [24, 25, EOS, EOS]],
                                     [[30, 31, 32, 33], [34, 35, 36, 37]]]
    # Anchors: the last prompt token, then the block's last token before it.
    assert batch.anchor.tolist() == [[8, EOS], [9, 23], [11, 33]]
    assert batch.anchor_pos.tolist() == [[2, 0], [1, 5], [3, 7]]
    assert batch.clean_rows == [[2, 7], [2, 9, 20, 21, 22], [2, 9, 10, 11, 30, 31, 32]]   # through the last anchor
    # K = 1: every block all masked; weights 1 + seam on the first b_0 slots, 0.1 on the filling, 0 when invalid.
    state = block_training_state(batch, KappaSchedule("cosine"), [1], 4, 0.5, 0.1, 2, 1.0,
                                 torch.Generator().manual_seed(0))
    assert bool(state.is_mask.all()) and state.t.tolist() == [[0.0, 0.0]] * 3 and state.h.tolist() == [[1.0, 1.0]] * 3
    expected = torch.tensor([[[2, 2, 1, 1], [0, 0, 0, 0]], [[2, 2, 1, 1], [2, 2, 0.1, 0.1]],
                             [[2, 2, 1, 1], [2, 2, 1, 1]]], dtype=torch.float32)
    assert torch.equal(state.weights, expected)
    with pytest.raises(ValueError, match="a prompt of at least two tokens and a canvas$"):
        collate_blocks([Example([2], [5], "chat")], 4, EOS, require_eos=False)


def test_b1_trains_at_one_step_only():
    cfg = e1_b1.B1Config().check()
    assert cfg.step_budgets == [1] and cfg.block_size == 16 and cfg.steps == 10_000
    assert (cfg.micro_batch * cfg.grad_accum, cfg.lora_rank, cfg.num_registers, cfg.model) == (
        32, 64, 0, "google/gemma-4-E2B-it")
    assert e1_b1.B1Config.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(SystemExit, match="one step"):
        e1_b1.B1Config(step_budgets=[1, 2]).check()


def _block_model(tiny):  # noqa: F811
    """The tiny target as B1's block model at B = 4 in float32, with random non-zero adapters."""
    from chat_vpa.backbone import RealizerSpec, load_gemma4
    from chat_vpa.data import HFTokenizer

    model, hf = load_gemma4(str(tiny / "model"), dtype=torch.float32)
    tokenizer = HFTokenizer(hf)
    cfg = e1_b1.B1Config(block_size=4, lora_rank=4, lora_alpha=4.0)
    block_model = e1_b1._build(model, RealizerSpec(mask_id=tokenizer.mask_id, lora_rank=4, lora_alpha=4.0), cfg)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for parameter in block_model.trainable_parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    return block_model.eval(), tokenizer, hf


def test_a_count_is_one_window_pass_per_cycle_and_its_gate_by_hand(tiny):  # noqa: F811
    block_model, tokenizer, hf = _block_model(tiny)
    prompts = [chat_ids(hf, text) for text in ("Name a colour.", "Count to five, slowly.", "Say yes.")]
    banned = [tokenizer.mask_id, tokenizer.pad_id, tokenizer.bos_id]
    reference = []
    with torch.no_grad():                    # one window pass over an all-masked block at t = 0, h = 1: its argmax
        for prompt in prompts:
            cache = block_model.prefill([prompt])
            slots = torch.full((1, 4), tokenizer.mask_id)
            hidden = block_model.fused_pass(cache, None, torch.tensor([prompt[-1]]), slots, slots == tokenizer.mask_id,
                                            torch.zeros(1), torch.ones(1))[:, :4]
            logits = block_model.realizer.logits(hidden)
            logits[..., banned] = -math.inf
            reference.append(logits.argmax(-1)[0].tolist())

    def other(token):
        return 6 + (token - 5) % 90                                      # a printable token that is not ``token``

    d0, d1, d2 = reference
    targets = [[*d0[:2], other(d0[2])], [other(d1[0])], d2]
    out = e1_b1.count(tokenizer, block_model, 4, "cosine", prompts, targets, torch.device("cpu"), 1, True, check=0,
                      resamples=500)
    assert out["first_drafts"] == reference
    # By hand: a = 2, 0, 4; each target ends in its first cycle: 3, 1 and 4 tokens.
    assert out["per_prompt"] == [[1, 3], [1, 1], [1, 4]] and out["tokens"] == 8
    s = out["speculative"]
    assert (s["cycles"], s["tokens"], s["passes_per_cycle"]) == (3, 8, 2)
    assert s["accepted_histogram"] == [1, 0, 1, 0, 1] and s["accepted_per_cycle"] == pytest.approx(2.0)
    assert s["tokens_per_cycle"] == pytest.approx(8 / 3) and s["tokens_per_backbone_pass"] == pytest.approx(4 / 3)
    low, high = s["tokens_per_cycle_interval"]
    assert 1.0 <= low <= 8 / 3 <= high <= 4.0
    # At the blocks' boundaries (s = 0 only): per slot, drafts equal to the target over drafts with a target token.
    assert out["aligned"]["accepted_per_block"] == pytest.approx(2.0)
    assert out["aligned"]["slot_agreement"] == pytest.approx([2 / 3, 1.0, 0.5, 1.0])
    gate = out["gate"]
    assert gate["clears"] and gate["tokens_per_cycle"] == pytest.approx(8 / 3) and gate["bar"] == 2.3
    assert gate["reading"].startswith("2.667 [") and "B1 clears S14's gate" in gate["reading"]
    # Below the bar: every cycle rejects its first draft.
    out = e1_b1.count(tokenizer, block_model, 4, "cosine", prompts, [[other(d[0])] for d in reference],
                      torch.device("cpu"), 1, True, check=0, resamples=200)
    assert not out["gate"]["clears"] and out["gate"]["tokens_per_cycle"] == 1.0
    assert "does not clear S14's gate" in out["gate"]["reading"]
    assert e1_b1.GATE == 2.3


def _rollouts(path, hf, count, seed):
    """Rollout records in ``e1_rollouts``' layout: one finished chunk, some stopped by <eos>, some at a budget."""
    path.mkdir(parents=True)
    generator = torch.Generator().manual_seed(seed)
    with open(path / "chunk-000000.jsonl", "w", encoding="utf-8") as handle:
        for i in range(count):
            length = int(torch.randint(3, 14, (1,), generator=generator))
            response = torch.randint(6, 96, (length,), generator=generator).tolist()
            handle.write(json.dumps({"id": f"r{seed}-{i}", "number": i,
                                     "prompt_ids": chat_ids(hf, f"Tell me about {i} {'x' * (i % 4)}."),
                                     "response_ids": response, "stop_id": EOS if i % 3 else None,
                                     "text": ""}) + "\n")
    (path / "chunk-000000.json").write_text("{}")
    (path / "chunk-000001.jsonl").write_text("")                         # unfinished: no metadata, not read
    return path


def test_the_command_line_trains_resumes_refuses_and_counts(tiny, table, tmp_path):  # noqa: F811
    from chat_vpa import train_e0
    from chat_vpa.runtime import save_checkpoint

    hf = transformers.AutoTokenizer.from_pretrained(tiny / "model")
    train_dir, held = _rollouts(tmp_path / "train", hf, 9, 1), _rollouts(tmp_path / "held", hf, 4, 2)
    run = tmp_path / "b1"
    settings = ["block_size=4", "steps=4", "micro_batch=2", "grad_accum=1", "warmup_steps=1", "save_every=2",
                "eval_every=2", "log_every=1", "timing_steps=2", "lr=0.05", "lora_rank=4", "lora_alpha=4",
                "canvas_len=16", "val_examples=3"]
    args = ["train", "--model", str(tiny / "model"), "--rollouts", str(train_dir), "--held-out", str(held), "--run",
            str(run), "--device", "cpu"]
    assert e1_b1.main([*args, "--set", *settings, "--stop-at", "2"]) == 0
    payload = torch.load(run / "last.pt", weights_only=True)
    assert payload["stage"] == "e1-b1" and payload["step"] == 2 and payload["config"]["step_budgets"] == [1]
    longest = max(len(chat_ids(hf, f"Tell me about {i} {'x' * (i % 4)}.")) for i in range(9))
    assert payload["config"]["max_prompt_tokens"] == longest
    assert payload["data_fingerprint"] == e1_b1.rollouts_fingerprint(train_dir)
    config = json.loads((run / "config.json").read_text())

    def dropped(path, n):                    # a response the budget ended before its first whole block: no canvas
        rows = [json.loads(line) for line in (path / "chunk-000000.jsonl").read_text().splitlines()][:n]
        return sum(1 for r in rows if r["stop_id"] is None and len(r["response_ids"]) < 4)

    assert config["data"] == {"rollouts": 9, "stopped": 6, "budget": 3, "dropped_empty": dropped(train_dir, 9)}
    assert (config["train_examples"], config["validation_examples"]) == (9 - dropped(train_dir, 9),
                                                                         3 - dropped(held, 3))
    assert json.loads((run / "timing.json").read_text())["steps"] == 2 and (run / "memory.json").exists()
    assert e1_b1.main(args) == 0                                         # resumes to the configured 4 steps
    assert torch.load(run / "last.pt", weights_only=True)["step"] == 4
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "eval/val_rollouts_loss_K1" in r] == [0, 2, 4]
    assert all(math.isfinite(r["eval/val_rollouts_loss"]) for r in rows if "eval/val_rollouts_loss" in r)
    # Not its run: other rollouts, an E0 checkpoint; and E0's trainer does not take B1's.
    other = _rollouts(tmp_path / "other", hf, 9, 3)
    with pytest.raises(SystemExit, match="not the rollouts this run started with"):
        e1_b1.main(["train", "--model", str(tiny / "model"), "--rollouts", str(other), "--held-out", str(held),
                    "--run", str(run), "--device", "cpu"])
    e0 = tmp_path / "e0"
    save_checkpoint(e0 / "last.pt", {"stage": "e0", "step": 1})
    with pytest.raises(SystemExit, match="not B1's"):
        e1_b1.main(["train", "--model", str(tiny / "model"), "--rollouts", str(train_dir), "--held-out", str(held),
                    "--run", str(e0), "--device", "cpu"])
    with pytest.raises(SystemExit, match="not an E0 run"):
        train_e0.main(["--data", str(tmp_path), "--run", str(run), "--model", str(tiny / "model"), "--device", "cpu"])
    # The count, along the decode table's ar continuations (the model's own generate in float32).
    out = tmp_path / "count"
    count = ["count", "--model", str(tiny / "model"), "--run", str(run), "--table", str(table), "--prompts",
             str(tiny / "prompts.jsonl"), "--batch-size", "2", "--check", "3", "--device", "cpu", "--out", str(out)]
    assert e1_b1.main(count) == 0
    result = json.loads((out / "count.json").read_text())
    ar = [json.loads(line) for line in (table / "samples.jsonl").read_text().splitlines() if line.strip()]
    ar = [r for r in ar if r["arm"] == "ar"]
    assert result["prompts"] == len(ar) and result["tokens"] == sum(len(r["tokens"]) for r in ar)
    check = result["committed_stream_check"]
    assert check["drafts"] > 0 and check["accepted"] == check["drafts"]            # float32: generate's own tokens
    s = result["speculative"]
    assert s["tokens"] == result["tokens"] and sum(t for _, t in result["per_prompt"]) == result["tokens"]
    assert s["cycles"] == sum(c for c, _ in result["per_prompt"])
    assert result["gate"]["tokens_per_cycle"] == pytest.approx(s["tokens"] / s["cycles"])
    assert result["gate"]["clears"] == (s["tokens"] / s["cycles"] >= 2.3)
    assert result["first_drafts_text"] == [hf.decode(d, skip_special_tokens=False) for d in result["first_drafts"]]
    assert all(len(d) == 4 for d in result["first_drafts"]) and result["step"] == result["steps"] == 4
    text = (out / "count.md").read_text()
    assert "**S14's gate**" in text and "Not B1's count" not in text and "committed-stream check" in text
    # An unfinished checkpoint is counted only as a dry run, and says so.
    with pytest.raises(SystemExit, match="the final checkpoint is counted"):
        e1_b1.main([*count, "--checkpoint", str(run / "step-000002.pt")])
    assert e1_b1.main([*count, "--checkpoint", str(run / "step-000002.pt"), "--allow-unfinished", "--check",
                       "0"]) == 0
    assert "**Not B1's count**: step 2 of 4" in (out / "count.md").read_text()


def test_the_rollouts_fingerprint_is_of_the_finished_chunks(tmp_path):
    first = tmp_path / "a"
    first.mkdir()
    (first / "chunk-000000.jsonl").write_text('{"x": 1}\n')
    (first / "chunk-000000.json").write_text("{}")
    one = e1_b1.rollouts_fingerprint(first)
    (first / "chunk-000001.jsonl").write_text('{"x": 2}\n')                # unfinished: not part of it
    assert e1_b1.rollouts_fingerprint(first) == one
    (first / "chunk-000001.json").write_text("{}")
    two = e1_b1.rollouts_fingerprint(first)
    (first / "chunk-000000.jsonl").write_text('{"x": 3}\n')
    assert len({one, two, e1_b1.rollouts_fingerprint(first)}) == 3
    with pytest.raises(SystemExit, match="no finished chunk"):
        e1_b1.rollouts_fingerprint(tmp_path / "empty")
