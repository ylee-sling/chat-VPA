# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2's trainer (chat_vpa/e2_train.py): its batches, anchors, weights, loss and gradients against explicit loops
and direct float64 computations, on the tiny Gemma 4. CPU, fixed seeds."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4ForConditionalGeneration"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4", allow_module_level=True)

from test_e2_drafter import randomized, write_tiny  # noqa: E402

from chat_vpa import e2_train as tr  # noqa: E402
from chat_vpa.e1_common import load_target  # noqa: E402
from chat_vpa.e2_drafter import block_logits, tap_features  # noqa: E402


def _cfg(**values) -> tr.TrainConfig:
    return tr.TrainConfig(**{"block_size": 6, "num_layers": 2, "num_heads": 4, "taps": 3, "max_tokens": 120,
                             "max_sequences": 4, "max_anchors": 5, "pool": 8, "loss_chunk": 7, **values})


def _examples(count: int = 9, seed: int = 0) -> list[dict]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for i in range(count):
        start = int(torch.randint(3, 12, (1,), generator=generator))
        n = int(torch.randint(2, 30, (1,), generator=generator))
        out.append({"id": f"x{i}", "ids": torch.randint(6, 300, (start + n,), generator=generator).tolist(), "start": start})
    return out


def test_schedule_weights_and_the_plan():
    cfg = _cfg(lr=1.0, warmup_steps=10, steps=110, min_lr_fraction=0.1)
    assert tr.learning_rate(0, cfg) == pytest.approx(0.1) and tr.learning_rate(9, cfg) == pytest.approx(1.0)
    assert tr.learning_rate(10, cfg) == pytest.approx(1.0)
    assert tr.learning_rate(60, cfg) == pytest.approx(0.1 + 0.9 * 0.5) and tr.learning_rate(500, cfg) == pytest.approx(0.1)
    torch.testing.assert_close(tr.slot_weights(4, 7.0), torch.tensor([1.0, math.exp(-1 / 7), math.exp(-2 / 7)]))
    # 1,000 s left, 2 s a step, 30 s an evaluation every 100 steps and one at the end: (970 - 30) / 2.3 more steps.
    assert tr.plan_steps(1000.0, 30, 2.0, 30.0, _cfg(eval_every=100)) == 30 + int(940 / 2.3)
    assert tr.plan_steps(1.0, 30, 2.0, 30.0, _cfg(eval_every=100)) == 31       # never fewer than one more step
    with pytest.raises(SystemExit):
        tr.TrainConfig.with_overrides(["nothing=1"])
    assert tr.TrainConfig.with_overrides(["max_anchors=12", "lr=1e-3"]).max_anchors == 12
    assert tr.TrainConfig().checkpoint_layers is True and tr.TrainConfig().loss_chunk == 512
    for text, value in (("0", False), ("false", False), ("1", True), ("True", True)):
        assert tr.TrainConfig.with_overrides([f"checkpoint_layers={text}"]).checkpoint_layers is value
    with pytest.raises(SystemExit):
        tr.TrainConfig.with_overrides(["checkpoint_layers=maybe"])


def test_prepare_keeps_the_stop_token_and_drops_what_cannot_be_drafted():
    records = [{"id": "a", "prompt_ids": [2, 9], "response_ids": [5, 6], "stop_id": 1},
               {"id": "b", "prompt_ids": [2], "response_ids": [5], "stop_id": None},
               {"id": "c", "prompt_ids": [2], "response_ids": [5], "stop_id": 1}]
    assert tr.prepare(records) == [{"id": "a", "ids": [2, 9, 5, 6, 1], "start": 2}, {"id": "c", "ids": [2, 5, 1], "start": 1}]


def test_an_epoch_visits_every_sequence_once_within_the_token_budget():
    lengths = [int(n) for n in torch.randint(5, 70, (50,), generator=torch.Generator().manual_seed(1))] + [400]
    cfg = _cfg(max_tokens=120, max_sequences=4, pool=16)
    batches = tr.epoch_batches(lengths, cfg, 0)
    assert sorted(i for batch in batches for i in batch) == list(range(51))
    for batch in batches:
        assert len(batch) <= 4 and (len(batch) == 1 or len(batch) * max(lengths[i] for i in batch) <= 120)
    assert [50] in batches                                      # longer than the budget: a batch alone
    assert batches == tr.epoch_batches(lengths, cfg, 0) and batches != tr.epoch_batches(lengths, cfg, 1)
    plan = tr.BatchPlan(lengths, cfg)
    again = tr.epoch_batches(lengths, cfg, 1)
    assert plan.get(len(batches) + 2) == again[2] and plan.get(1) == batches[1] and plan.get(len(batches)) == again[0]


def test_a_batch_has_distinct_anchors_in_the_response_and_the_rollouts_tokens_as_targets():
    cfg = _cfg()
    examples = _examples()
    batch = tr.make_batch(examples, cfg, pad_id=0, seed=11)
    again = tr.make_batch(examples, cfg, pad_id=0, seed=11)
    assert all(torch.equal(getattr(batch, f), getattr(again, f)) for f in ("ids", "valid", "anchors", "targets", "weights"))
    assert not torch.equal(batch.anchors, tr.make_batch(examples, cfg, pad_id=0, seed=12).anchors)
    decay = [math.exp(-k / cfg.gamma) for k in range(cfg.block_size - 1)]
    for row, example in enumerate(examples):
        ids, start = example["ids"], example["start"]
        n = len(ids)
        assert batch.ids[row, :n].tolist() == ids and batch.valid[row].tolist() == [True] * n + [False] * (batch.ids.shape[1] - n)
        count = min(cfg.max_anchors, n - start - 1)
        drawn = batch.anchors[row, :count].tolist()
        assert len(set(drawn)) == count and all(start <= p <= n - 2 for p in drawn)
        assert (batch.weights[row, count:] == 0).all()           # the padding anchors score nothing
        for a, p in enumerate(drawn):
            for k in range(1, cfg.block_size):
                if p + k < n:
                    assert int(batch.targets[row, a, k - 1]) == ids[p + k]
                    assert float(batch.weights[row, a, k - 1]) == pytest.approx(decay[k - 1])
                else:
                    assert float(batch.weights[row, a, k - 1]) == 0.0
    # With room for every anchor, a short response has all of its anchors.
    wide = tr.make_batch(examples, _cfg(max_anchors=64), pad_id=0, seed=0)
    for row, example in enumerate(examples):
        count = len(example["ids"]) - example["start"] - 1
        assert sorted(wide.anchors[row, :count].tolist()) == list(range(example["start"], len(example["ids"]) - 1))


def _direct(rows: torch.Tensor, head: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, cap: float | None):
    """The weighted capped cross-entropy written out in float64, through autograd's own functions."""
    logits = rows @ head.double().T
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return (-torch.log_softmax(logits, -1)[torch.arange(rows.shape[0]), targets] * weights.double()).sum()


@pytest.mark.parametrize("cap", [None, 3.0])
def test_the_chunked_cross_entropy_and_its_gradient_are_the_direct_ones(cap):
    torch.manual_seed(0)
    rows = (torch.randn(23, 16) * 2).requires_grad_()
    head = torch.randn(40, 16)
    targets, weights = torch.randint(0, 40, (23,)), torch.rand(23)
    reference_rows = rows.detach().double().requires_grad_()
    direct = _direct(reference_rows, head, targets, weights, cap)
    (reference,) = torch.autograd.grad(direct, reference_rows)
    for chunk in (1, 5, 23, 1000):
        total = tr.weighted_cross_entropy(rows, head, targets, weights, cap, chunk)
        assert total.dtype == torch.float32 and float(total.detach()) == pytest.approx(float(direct.detach()), rel=1e-5)
        (gradient,) = torch.autograd.grad(total * 0.7, rows)                 # an upstream gradient other than 1
        torch.testing.assert_close(gradient.double(), 0.7 * reference, rtol=1e-4, atol=1e-6)
        without = tr.weighted_cross_entropy(rows.detach(), head, targets, weights, cap, chunk)
        assert float(without) == pytest.approx(float(direct.detach()), rel=1e-5)


def test_the_cross_entropy_passes_gradcheck_and_keeps_no_logits_for_the_backward_pass():
    torch.manual_seed(1)
    rows = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    head = torch.randn(11, 5, dtype=torch.float64)
    targets, weights = torch.randint(0, 11, (7,)), torch.rand(7, dtype=torch.float64)
    for cap in (None, 2.0):
        assert torch.autograd.gradcheck(lambda r, cap=cap: tr.weighted_cross_entropy(r, head, targets, weights, cap, 3),
                                        (rows,))
    # What autograd keeps: the inputs and one logsumexp per slot, never a slot-by-vocabulary tensor.
    big_rows, big_head = torch.randn(64, 8, requires_grad=True), torch.randn(500, 8)
    saved: list[torch.Size] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        total = tr.weighted_cross_entropy(big_rows, big_head, torch.randint(0, 500, (64,)), torch.rand(64), 30.0, 16)
    assert saved and max(torch.Size(shape).numel() for shape in saved) == 500 * 8      # the output layer itself
    assert all(64 * 500 > torch.Size(shape).numel() for shape in saved)
    total.backward()
    assert big_rows.grad is not None and bool(torch.isfinite(big_rows.grad).all())
    with pytest.raises(ValueError, match="frozen"):
        tr.weighted_cross_entropy(big_rows, big_head.requires_grad_(), torch.zeros(64, dtype=torch.long), torch.rand(64),
                                  None, 16)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = write_tiny(tmp_path_factory.mktemp("e2train"))
    return load_target(root / "model", "fp32", torch.device("cpu"))


def test_the_batch_loss_is_the_weighted_mean_over_blocks_written_out(tiny):
    target, tokenizer = tiny
    drafter = randomized(target, tokenizer)
    cfg = _cfg()
    batch = tr.make_batch(_examples(4, seed=5), cfg, pad_id=0, seed=3)
    total = float(tr.batch_loss_sum(drafter, target, batch, cfg.loss_chunk, False).detach())
    features = tap_features(target, batch.ids, batch.valid.long(), drafter.spec.taps)
    head = target.get_output_embeddings().weight
    expected = 0.0
    with torch.no_grad():
        for s in range(batch.ids.shape[0]):
            for a in range(batch.anchors.shape[1]):
                if float(batch.weights[s, a].sum()) == 0:
                    continue
                p = int(batch.anchors[s, a])
                embedding = target.get_input_embeddings()(batch.ids[s, p])
                width = int(batch.valid[s].sum())
                hidden = drafter.hidden(features[s:s + 1, :width], embedding[None, None], torch.tensor([[p]]))[0, 0, 1:]
                log_p = torch.log_softmax(block_logits(hidden, head, drafter.spec.softcap).double(), dim=-1)
                for k in range(cfg.block_size - 1):
                    expected -= float(batch.weights[s, a, k]) * float(log_p[k, batch.targets[s, a, k]])
    assert total == pytest.approx(expected, rel=1e-4)
    assert float(batch.weights.sum()) > 0


def test_micro_batches_give_the_whole_batchs_gradient(tiny, monkeypatch):
    target, tokenizer = tiny
    drafter = randomized(target, tokenizer).train()
    cfg = _cfg()
    batch = tr.make_batch(_examples(4, seed=7), cfg, pad_id=0, seed=1)
    loss, micro = tr.loss_and_backward(drafter, target, batch, cfg.loss_chunk, False)
    assert micro == 1
    whole = {name: q.grad.clone() for name, q in drafter.named_parameters()}
    assert all(q.grad is None for q in target.parameters())     # nothing reaches the frozen target
    drafter.zero_grad()
    real, calls = tr.batch_loss_sum, []

    def stingy(drafter_, target_, part, chunk, amp, checkpoint=True):   # one sequence of two anchors at most
        calls.append((part.ids.shape[0], part.anchors.shape[1]))
        if part.ids.shape[0] > 1 or part.anchors.shape[1] > 2:
            raise RuntimeError("CUDA out of memory (simulated)")
        return real(drafter_, target_, part, chunk, amp, checkpoint)

    monkeypatch.setattr(tr, "batch_loss_sum", stingy)
    split_loss, micro = tr.loss_and_backward(drafter, target, batch, cfg.loss_chunk, False)
    assert micro > 4 and calls[0] == (4, batch.anchors.shape[1])
    assert split_loss == pytest.approx(loss, rel=1e-5)
    for name, q in drafter.named_parameters():
        torch.testing.assert_close(q.grad, whole[name], rtol=1e-4, atol=1e-6, msg=name)

    def never(*args, **kwargs):
        raise ValueError("another error is not retried")

    monkeypatch.setattr(tr, "batch_loss_sum", never)
    with pytest.raises(ValueError):
        tr.loss_and_backward(drafter, target, batch, cfg.loss_chunk, False)


def test_a_bfloat16_target_under_autocast_gives_the_float32_loss_up_to_rounding(tiny, tmp_path):
    """The server's precision, on the CPU: the frozen target in bfloat16, the drafter's float32 weights under
    autocast, the chunked loss rebuilt in the backward pass. bfloat16 keeps 8 bits: the loss agrees to 1%."""
    from test_e2_drafter import write_tiny as write

    from chat_vpa.e2_count import all_anchor_drafts

    target, tokenizer = tiny
    half, _ = load_target(write(tmp_path) / "model", "bf16", torch.device("cpu"))
    drafter = randomized(target, tokenizer).train()
    cfg = _cfg()
    examples = _examples(3, seed=9)
    batch = tr.make_batch(examples, cfg, pad_id=0, seed=2)
    weight = float(batch.weights.sum())
    plain = float(tr.batch_loss_sum(drafter, target, batch, cfg.loss_chunk, False).detach()) / weight
    loss, micro = tr.loss_and_backward(drafter, half, batch, cfg.loss_chunk, True)
    assert micro == 1 and loss == pytest.approx(plain, rel=1e-2)
    assert all(q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in drafter.parameters())
    assert all(q.dtype == torch.float32 for q in drafter.parameters()) and all(q.grad is None for q in half.parameters())
    # The drafter itself in bfloat16 (a bfloat16 decode table): it runs, and drafts what float32 drafts almost everywhere.
    example = max(examples, key=lambda e: len(e["ids"]))
    prompt, response = example["ids"][:example["start"]], example["ids"][example["start"]:]
    full = all_anchor_drafts(drafter.eval(), target, prompt, response)
    low = all_anchor_drafts(randomized(target, tokenizer).to(torch.bfloat16), half, prompt, response)
    assert low.shape == full.shape and float((low == full).float().mean()) > 0.8


def test_a_checkpointed_training_step_is_the_plain_step(tiny):
    """train_step with the drafter's layers recomputed in the backward pass gives the plain step's loss, gradients
    and new weights (the trainer's default; checkpointing changes memory, not mathematics)."""
    target, tokenizer = tiny
    batch = tr.make_batch(_examples(4, seed=11), _cfg(), pad_id=0, seed=6)
    after = {}
    for flag in (False, True):
        cfg = _cfg(checkpoint_layers=flag, lr=1e-3)
        drafter = randomized(target, tokenizer).train()
        optimizer = tr.make_optimizer(drafter, cfg)
        loss, micro = tr.train_step(drafter, target, batch, optimizer, cfg, False)
        after[flag] = (loss, micro, {n: q.detach().clone() for n, q in drafter.named_parameters()},
                       {n: q.grad.clone() for n, q in drafter.named_parameters()})
    assert after[True][0] == pytest.approx(after[False][0], rel=1e-6) and after[True][1] == after[False][1] == 1
    for name, value in after[False][3].items():
        torch.testing.assert_close(after[True][3][name], value, rtol=1e-5, atol=1e-7, msg=name)
    for name, value in after[False][2].items():
        torch.testing.assert_close(after[True][2][name], value, rtol=1e-5, atol=1e-7, msg=name)
    assert any((after[False][2][n] - randomized(target, tokenizer).state_dict()[n]).abs().max() > 0 for n in after[False][2])

