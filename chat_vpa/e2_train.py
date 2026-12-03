# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_train.py -- E2's pilot training of the KV-injected block drafter (docs/e2.md, Section 6) on the frozen
target's own rollouts.

    python -m chat_vpa.e2_train --model MODEL --rollouts runs/e2/rollouts/train --held-out runs/e2/rollouts/heldout \\
        --dev-table runs/e1-protocol/t1-l4-fp32 --dev-prompts runs/e1-protocol/prompts/ifeval.jsonl \\
        --hours 5.5 --run runs/e2/train

One step (DFlash's recipe, arXiv:2602.06036, Section 3.3 and Appendix A.1, on this target):

    1. A batch of rollouts, padded on the right, runs through the frozen target once without gradients and
       without its output layer; the taps' states of every position are the context (``e2_drafter.tap_features``).
    2. In every sequence up to ``max_anchors`` anchors are drawn among the response's tokens, uniformly and
       without replacement, anew at every step. An anchor at position p makes a block: the clean token at p, then
       B - 1 mask slots for p + 1, ..., p + B - 1, which see the context of the positions before p only.
    3. All blocks of the batch run through the drafter in one pass. Slot k is scored against the rollout's token
       at p + k, which is the target's own greedy choice there, with weight exp(-(k - 1) / gamma) (gamma = 7 at
       B = 16); slots past the response's end have no weight. The loss is the weighted mean cross-entropy under
       the target's frozen output layer and soft cap (``weighted_cross_entropy``).
    4. AdamW, a linear warm-up, a cosine decay, gradient clipping at 1 (``train_step``, which Stage 0's probe runs
       too).

Only the drafter is trained (its context projection, its layers, its final norm, its mask vector). The target is
frozen and nothing is written into it; in bfloat16 its pass and the drafter's run under autocast, and the drafter's
weights stay float32.

Memory (Stage 0's K0-2; docs/e2.md, Section 6.1), without changing what is computed:

    * the drafter's layers are checkpointed (``checkpoint_layers``): each keeps only its input for the backward
      pass and is computed again there (``KVBlockDrafter.hidden``);
    * the loss runs over chunks of ``loss_chunk`` slots and keeps nothing of a chunk's logits over the 262,144-token
      vocabulary: its backward pass computes them again, chunk by chunk, in place (``CappedCrossEntropy``). A
      chunk then needs 8.2 bytes per logit at its peak (1.0 GiB at 512 slots), where autograd's checkpoint of the
      same chunk needed 16.0 (*measured* on the CPU, 4 December 2026; docs/e2.md, Section 6.1).

Bounded by time (``--hours``): the run evaluates at step 0, times its first steps, and then fixes its number of
steps so that training, evaluations and checkpoints end inside the budget; the schedule's warm-up is a fixed number
of steps, so the timed steps are ordinary steps. A hard guard ends the run with a checkpoint if the budget is
passed anyway. The run resumes from ``RUN/last.pt`` with its plan (``--stop-at`` ends it early for that). A batch that runs out of GPU memory is run again
as halves whose losses are divided by the whole batch's weight, so their gradients add up to the batch's (tested).

Held out, every ``eval_every`` steps and at the end (``e2_count``): the tokens per cycle counted along held-out
rollouts of the training mix and along the first development continuations, the slots' agreement, and the weighted
loss on fixed held-out batches. The final checkpoint is the one counted and measured (agreement 3): nothing is
selected on these curves.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chat_vpa.e2_drafter import KVBlockDrafter, build_drafter, save_drafter, spec_for, tap_features

__all__ = ["Batch", "CappedCrossEntropy", "TrainConfig", "epoch_batches", "learning_rate", "loss_and_backward",
           "make_batch", "make_optimizer", "plan_steps", "prepare", "slot_weights", "train_step",
           "weighted_cross_entropy"]


@dataclass
class TrainConfig:
    block_size: int = 16
    num_layers: int = 5
    num_heads: int = 8
    taps: int = 5
    intermediate_size: int = 0        # 0: four times the width
    gamma: float = 7.0                # the slots' weight decays as exp(-(k - 1) / gamma)
    lr: float = 6e-4
    min_lr_fraction: float = 0.05
    warmup_steps: int = 250
    weight_decay: float = 0.01        # on matrices; none on norms and the mask vector
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    max_tokens: int = 4096            # padded tokens of a batch: the target's pass
    max_sequences: int = 8
    max_anchors: int = 96             # per sequence
    pool: int = 64                    # sequences sorted by length together
    loss_chunk: int = 512             # slots per chunk of the loss (its logits exist one chunk at a time)
    checkpoint_layers: bool = True    # each drafter layer is computed again in the backward pass (memory only)
    eval_every: int = 500
    eval_examples: int = 64
    eval_batches: int = 8
    save_every: int = 500
    log_every: int = 20
    probe_steps: int = 30
    seed: int = 0
    steps: int = 0                    # fixed by --steps, or by the timing plan under --hours
    hours: float = 0.0

    @classmethod
    def with_overrides(cls, pairs: Sequence[str]) -> TrainConfig:
        cfg = cls()
        kinds = {f.name: type(getattr(cfg, f.name)) for f in fields(cls)}
        for pair in pairs:
            key, _, value = pair.partition("=")
            if key not in kinds or not value:
                raise SystemExit(f"--set takes KEY=VALUE for a field of TrainConfig, not {pair!r}")
            if kinds[key] is bool:
                if value.lower() not in ("0", "1", "false", "true"):
                    raise SystemExit(f"{key} takes 0, 1, false or true, not {value!r}")
                setattr(cfg, key, value.lower() in ("1", "true"))
            else:
                setattr(cfg, key, kinds[key](float(value)) if kinds[key] is int else kinds[key](value))
        return cfg


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up over ``warmup_steps``, then a cosine to ``min_lr_fraction * lr`` at ``steps``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps))
    return cfg.lr * (cfg.min_lr_fraction + (1 - cfg.min_lr_fraction) * 0.5 * (1 + math.cos(math.pi * progress)))


def slot_weights(block_size: int, gamma: float) -> Tensor:
    """exp(-(k - 1) / gamma) for the drafted slots k = 1, ..., B - 1."""
    return torch.exp(-torch.arange(block_size - 1, dtype=torch.float32) / gamma)


def prepare(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rollouts as training sequences: prompt, response and the stop token that ended it; ``start`` is the first
    response position. A response of fewer than two tokens has no drafted slot and is left out."""
    out = []
    for record in records:
        response = list(record["response_ids"]) + ([] if record.get("stop_id") is None else [int(record["stop_id"])])
        if len(response) >= 2:
            out.append({"id": record["id"], "ids": list(record["prompt_ids"]) + response,
                        "start": len(record["prompt_ids"])})
    return out


def epoch_batches(lengths: Sequence[int], cfg: TrainConfig, epoch: int) -> list[list[int]]:
    """One epoch's batches: a seeded permutation cut into pools of ``pool`` sequences; inside a pool the sequences
    are sorted by length and packed while the padded batch stays within ``max_tokens`` and ``max_sequences`` (a
    longer sequence is a batch alone); the pool's batches are then shuffled."""
    generator = torch.Generator().manual_seed(cfg.seed * 1_000_003 + epoch)
    order = torch.randperm(len(lengths), generator=generator).tolist()
    batches: list[list[int]] = []
    for s in range(0, len(order), cfg.pool):
        pool = sorted(order[s:s + cfg.pool], key=lambda i: (-lengths[i], i))
        packed: list[list[int]] = []
        current: list[int] = []
        for index in pool:
            longest = lengths[current[0]] if current else lengths[index]
            if current and (len(current) >= cfg.max_sequences or (len(current) + 1) * longest > cfg.max_tokens):
                packed.append(current)
                current = []
            current.append(index)
        if current:
            packed.append(current)
        batches.extend(packed[i] for i in torch.randperm(len(packed), generator=generator).tolist())
    return batches


class BatchPlan:
    """The batch of every global step: epoch after epoch of ``epoch_batches``."""

    def __init__(self, lengths: Sequence[int], cfg: TrainConfig) -> None:
        self.lengths, self.cfg, self.epoch, self.first = list(lengths), cfg, 0, 0
        self.batches = epoch_batches(self.lengths, cfg, 0)

    def get(self, step: int) -> list[int]:
        if step < self.first:
            self.epoch, self.first, self.batches = 0, 0, epoch_batches(self.lengths, self.cfg, 0)
        while step >= self.first + len(self.batches):
            self.first += len(self.batches)
            self.epoch += 1
            self.batches = epoch_batches(self.lengths, self.cfg, self.epoch)
        return self.batches[step - self.first]


@dataclass
class Batch:
    ids: Tensor           # [S, T] right-padded
    valid: Tensor         # [S, T] bool
    anchors: Tensor       # [S, A] absolute positions
    targets: Tensor       # [S, A, B - 1]
    weights: Tensor       # [S, A, B - 1] float32, 0 where there is nothing to score

    def rows(self, index: Sequence[int]) -> Batch:
        """The sequences ``index``, cut to their own longest."""
        pick = torch.as_tensor(list(index), device=self.ids.device)
        valid = self.valid[pick]
        width = int(valid.sum(1).max())
        return Batch(self.ids[pick, :width], valid[:, :width], self.anchors[pick], self.targets[pick], self.weights[pick])

    def anchor_halves(self) -> tuple[Batch, Batch]:
        half = self.anchors.shape[1] // 2
        return (Batch(self.ids, self.valid, self.anchors[:, :half], self.targets[:, :half], self.weights[:, :half]),
                Batch(self.ids, self.valid, self.anchors[:, half:], self.targets[:, half:], self.weights[:, half:]))


def make_batch(examples: Sequence[dict[str, Any]], cfg: TrainConfig, pad_id: int, seed: int,
               device: torch.device | str = "cpu") -> Batch:
    """The batch of ``examples`` with its anchors drawn from ``seed`` (step 2 of the module docstring)."""
    generator = torch.Generator().manual_seed(seed)
    s, width, b = len(examples), max(len(e["ids"]) for e in examples), cfg.block_size
    counts = [min(cfg.max_anchors, len(e["ids"]) - e["start"] - 1) for e in examples]
    a = max(counts)
    ids = torch.full((s, width), pad_id, dtype=torch.long)
    valid = torch.zeros((s, width), dtype=torch.bool)
    anchors = torch.zeros((s, a), dtype=torch.long)
    targets = torch.zeros((s, a, b - 1), dtype=torch.long)
    weights = torch.zeros((s, a, b - 1), dtype=torch.float32)
    decay = slot_weights(b, cfg.gamma)
    offsets = torch.arange(1, b)
    for row, (example, count) in enumerate(zip(examples, counts, strict=True)):
        tokens = torch.tensor(example["ids"], dtype=torch.long)
        n = tokens.numel()
        ids[row, :n], valid[row, :n] = tokens, True
        drawn = example["start"] + torch.randperm(n - example["start"] - 1, generator=generator)[:count]
        anchors[row, :count] = drawn
        anchors[row, count:] = example["start"]
        places = drawn[:, None] + offsets                                          # [count, B - 1]
        inside = places < n
        targets[row, :count] = tokens[places.clamp(max=n - 1)]
        weights[row, :count] = decay * inside
    return Batch(ids.to(device), valid.to(device), anchors.to(device), targets.to(device), weights.to(device))


def _wide(head_weight: Tensor) -> torch.dtype:
    """The loss's precision: float32, or the output layer's if it is wider (float64 in the tests)."""
    return torch.promote_types(head_weight.dtype, torch.float32)


def _logits(rows: Tensor, head_weight: Tensor) -> Tensor:
    """``rows @ head_weight.T`` ``[n, V]`` in the loss's precision: the product in the output layer's own precision
    with autocast off, so that the forward and the backward pass compute the same numbers."""
    with torch.autocast(device_type=rows.device.type, enabled=False):
        return (rows.to(head_weight.dtype) @ head_weight.T).to(_wide(head_weight))


class CappedCrossEntropy(torch.autograd.Function):
    """sum_i w_i (logsumexp_v s_iv - s_i,y_i) with s = c tanh(z / c) and z = rows W^T: the weighted cross-entropy
    under the target's output layer W and soft cap c (none: s = z), chunk by chunk, in float32 (float64 if W is).
    It keeps for the backward pass only its inputs and each slot's logsumexp; the backward pass computes each
    chunk's logits again, in place:

        ds / dz = 1 - tanh(z / c)^2,  d loss / d s = w (softmax(s) - onehot(y)),  d loss / d rows = (d loss / d z) W

    W and the weights are constants (the target is frozen)."""

    @staticmethod
    def forward(ctx: Any, rows: Tensor, head_weight: Tensor, targets: Tensor, weights: Tensor,
                softcap: float | None, chunk: int) -> Tensor:
        wide = _wide(head_weight)
        total = torch.zeros((), dtype=wide, device=rows.device)
        lse = torch.empty(rows.shape[0], dtype=wide, device=rows.device)
        for s in range(0, rows.shape[0], chunk):
            part = slice(s, s + chunk)
            logits = _logits(rows[part], head_weight)
            if softcap is not None:
                logits.div_(softcap).tanh_().mul_(softcap)
            picked = logits.gather(1, targets[part, None])[:, 0]
            peak = logits.amax(dim=1)
            lse[part] = logits.sub_(peak[:, None]).exp_().sum(dim=1).log_().add_(peak)
            total += ((lse[part] - picked) * weights[part].to(wide)).sum()
            del logits
        ctx.save_for_backward(rows, head_weight, targets, weights, lse)
        ctx.softcap, ctx.chunk = softcap, chunk
        return total

    @staticmethod
    def backward(ctx: Any, grad_total: Tensor) -> tuple[Tensor | None, ...]:
        rows, head_weight, targets, weights, lse = ctx.saved_tensors
        softcap, chunk = ctx.softcap, ctx.chunk
        grad_rows = torch.empty_like(rows)
        for s in range(0, rows.shape[0], chunk):
            part = slice(s, s + chunk)
            logits = _logits(rows[part], head_weight)
            slope = None
            if softcap is not None:
                slope = logits.div_(softcap).tanh_()               # tanh(z / c), in the logits' buffer
                logits = slope.mul(softcap)                        # s = c tanh(z / c)
                slope.mul_(slope).neg_().add_(1.0)                 # ds / dz = 1 - tanh(z / c)^2
            probs = logits.sub_(lse[part, None]).exp_()            # softmax(s)
            probs.scatter_add_(1, targets[part, None], probs.new_full((probs.shape[0], 1), -1.0))
            probs.mul_((weights[part].to(probs.dtype) * grad_total)[:, None])
            if slope is not None:
                probs.mul_(slope)
                del slope
            with torch.autocast(device_type=rows.device.type, enabled=False):
                grad_rows[part] = (probs.to(head_weight.dtype) @ head_weight).to(rows.dtype)
            del probs, logits
        return grad_rows, None, None, None, None, None


def weighted_cross_entropy(rows: Tensor, head_weight: Tensor, targets: Tensor, weights: Tensor, softcap: float | None,
                           chunk: int) -> Tensor:
    """Sum over slots of weight times the cross-entropy of the slot's target under the target's output layer on
    ``rows`` ``[n, d]`` (``CappedCrossEntropy``): ``chunk`` slots' logits exist at a time, and none is kept for the
    backward pass."""
    if head_weight.requires_grad or weights.requires_grad:
        raise ValueError("the output layer and the slots' weights are constants here: the target is frozen")
    return CappedCrossEntropy.apply(rows, head_weight, targets, weights, softcap, int(chunk))


def batch_loss_sum(drafter: KVBlockDrafter, target: Any, batch: Batch, chunk: int, amp: bool, checkpoint: bool = True
                   ) -> Tensor:
    """The batch's weighted cross-entropy, summed (not yet divided by the weights' sum). ``checkpoint``: the
    drafter's layers are computed again in the backward pass (``KVBlockDrafter.hidden``)."""
    features = tap_features(target, batch.ids, batch.valid.long(), drafter.spec.taps)
    with torch.no_grad():
        embeddings = target.get_input_embeddings()(batch.ids.gather(1, batch.anchors))
    head = target.get_output_embeddings().weight.detach()       # frozen: no gradient reaches the target
    with torch.autocast(device_type=features.device.type, dtype=torch.bfloat16, enabled=amp):
        hidden = drafter.hidden(features, embeddings, batch.anchors, batch.valid, checkpoint=checkpoint)[:, :, 1:]
        scored = batch.weights > 0
        return weighted_cross_entropy(hidden[scored], head, batch.targets[scored], batch.weights[scored],
                                      drafter.spec.softcap, chunk)


def _is_out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def loss_and_backward(drafter: KVBlockDrafter, target: Any, batch: Batch, chunk: int, amp: bool,
                      total_weight: float | None = None, depth: int = 0, *, checkpoint: bool = True
                      ) -> tuple[float, int]:
    """Backward of the batch's loss (the weighted mean cross-entropy); returns the loss and how many micro-batches
    it took. Out of memory, the batch is run as two halves (of its sequences, or of a single sequence's anchors)
    with the whole batch's weight as the divisor, so the gradients add up to the batch's."""
    total = float(batch.weights.sum()) if total_weight is None else total_weight
    try:
        loss = batch_loss_sum(drafter, target, batch, chunk, amp, checkpoint) / total
        loss.backward()
        return float(loss.detach()), 1
    except Exception as error:  # noqa: BLE001 - only out-of-memory is retried
        if not _is_out_of_memory(error) or depth >= 6:
            raise
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    s = batch.ids.shape[0]
    if s > 1:
        halves: tuple[Batch, Batch] = (batch.rows(range(s // 2)), batch.rows(range(s // 2, s)))
    elif batch.anchors.shape[1] > 1:
        halves = batch.anchor_halves()
    else:
        raise RuntimeError("one block of one sequence does not fit in memory")
    loss, micro = 0.0, 0
    for half in halves:
        if float(half.weights.sum()) > 0:
            part, count = loss_and_backward(drafter, target, half, chunk, amp, total, depth + 1, checkpoint=checkpoint)
            loss, micro = loss + part, micro + count
    return loss, micro


def make_optimizer(drafter: KVBlockDrafter, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with weight decay on the matrices and none on the norms and the mask vector."""
    decay = [q for q in drafter.parameters() if q.ndim >= 2]
    plain = [q for q in drafter.parameters() if q.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": plain, "weight_decay": 0.0}], lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


def train_step(drafter: KVBlockDrafter, target: Any, batch: Batch, optimizer: torch.optim.Optimizer, cfg: TrainConfig,
               amp: bool) -> tuple[float, int]:
    """One optimiser step on ``batch``: the loss and its gradients (micro-batches only out of memory), clipping,
    AdamW. The trainer's step, and the one Stage 0's probe measures."""
    optimizer.zero_grad(set_to_none=True)
    loss, micro = loss_and_backward(drafter, target, batch, cfg.loss_chunk, amp, checkpoint=cfg.checkpoint_layers)
    torch.nn.utils.clip_grad_norm_(drafter.parameters(), cfg.grad_clip)
    optimizer.step()
    return loss, micro


def plan_steps(budget_seconds: float, done_steps: int, step_seconds: float, eval_seconds: float, cfg: TrainConfig
               ) -> int:
    """The number of steps that ends inside ``budget_seconds`` (what is left after the steps done), given the
    measured time of a step and of an evaluation: the evaluations every ``eval_every`` steps and the final one are
    paid for, and 3% is held back."""
    per_step = step_seconds + eval_seconds / cfg.eval_every
    more = int((0.97 * budget_seconds - eval_seconds) / per_step)
    return max(done_steps + 1, done_steps + more)


@torch.no_grad()
def evaluate(drafter: KVBlockDrafter, target: Any, sets: dict[str, tuple[list[dict[str, Any]], int | None]],
             loss_batches: Sequence[Batch], cfg: TrainConfig, amp: bool) -> dict[str, Any]:
    """The held-out readings of the module docstring."""
    from chat_vpa.e2_count import count, summarize

    out: dict[str, Any] = {}
    gs = sorted({min(7, cfg.block_size - 1), cfg.block_size - 1})
    with torch.autocast(device_type=next(drafter.parameters()).device.type, dtype=torch.bfloat16, enabled=amp):
        for name, (records, budget) in sets.items():
            if not records:
                continue
            s = summarize(count(drafter, target, records), gs, budget, resamples=200)
            out[name] = {"prompts": s["prompts"], "slot_agreement": [round(a, 4) for a in s["slot_agreement"][:4] if a is not None],
                         **{f"tokens_per_cycle_g{g}": round(s["g"][str(g)]["tokens_per_cycle"], 4) for g in gs}}
    if loss_batches:
        total = sum(float(batch_loss_sum(drafter, target, b, cfg.loss_chunk, amp)) for b in loss_batches)
        out["heldout_loss"] = round(total / sum(float(b.weights.sum()) for b in loss_batches), 4)
    return out


def _fingerprint(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.glob("chunk-*.jsonl")):
        digest.update(f"{path.name}:{path.stat().st_size}\n".encode())
    return digest.hexdigest()


def render(summary: dict[str, Any]) -> str:
    c = summary["config"]
    gs = " and ".join(str(g) for g in sorted({min(7, c["block_size"] - 1), c["block_size"] - 1}))
    lines = ["# E2 pilot training (docs/e2.md, Section 6)", "",
             f"`{summary['run']}`: step {summary['step']} of {summary['steps']}"
             + (" (**stopped early by the time guard**)" if summary.get("stopped_early") else "") + "; "
             f"{summary['trainable_parameters'] / 1e6:.1f}M trainable parameters ({c['num_layers']} layers, B = "
             f"{c['block_size']}, taps {summary['taps']}); {summary['examples']} training sequences, "
             f"{summary['response_tokens']} response tokens; {summary['dtype']} on {summary['device']}.", "",
             f"- Time: {summary['train_seconds'] / 3600:.2f} h, {summary.get('step_seconds') or 0:.2f} s per step "
             f"(*measured* over the timed steps), {summary.get('sequence_visits', 0)} sequence visits "
             f"({summary.get('epochs', 0):.2f} epochs), peak {summary.get('peak_memory_gib')} GiB; "
             f"{summary.get('micro_batch_steps', 0)} step(s) ran as micro-batches.",
             f"- Loss: {summary.get('first_loss')} at the first steps, {summary.get('last_loss')} at the last.", "",
             f"| step | held-out loss | held-out: tokens per cycle at G = {gs} | held-out: slots 1 to 4 | dev: tokens per "
             f"cycle at G = {gs} | dev: slots 1 to 4 |", "|---|---|---|---|---|---|"]

    def cell(reading: dict[str, Any] | None) -> tuple[str, str]:
        if not reading:
            return "--", "--"
        found = {int(k.rsplit("g", 1)[1]): v for k, v in reading.items() if k.startswith("tokens_per_cycle_g")}
        cycles = ", ".join(f"{found[g]:.3f}" for g in sorted(found))
        return cycles, ", ".join(f"{a:.3f}" for a in reading.get("slot_agreement", []))

    for row in summary["evaluations"]:
        held, dev = cell(row.get("heldout")), cell(row.get("dev"))
        lines.append(f"| {row['step']} | {row.get('heldout_loss', '--')} | {held[0]} | {held[1]} | {dev[0]} | {dev[1]} |")
    lines += ["", "The tokens per cycle are *counted* along continuations (`e2_count`); the final checkpoint is the "
              "one counted and measured."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2: pilot training of the KV-injected block drafter", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--rollouts", type=Path, required=True, help="the training rollouts (chunks)")
    p.add_argument("--held-out", type=Path, default=None, help="held-out rollouts of the training mix")
    p.add_argument("--dev-table", type=Path, default=None, help="an E1 decode table whose ar continuations are the dev probe")
    p.add_argument("--dev-prompts", type=Path, default=None)
    p.add_argument("--dev-rollouts", type=Path, default=None)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--hours", type=float, default=None, help="the run's wall-clock budget (the steps follow from it)")
    p.add_argument("--steps", type=int, default=None, help="a fixed number of steps instead")
    p.add_argument("--stop-at", type=int, default=None, help="end after this step with a checkpoint (a later start resumes)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="TrainConfig fields of a new run")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="the frozen target's precision")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    if (args.hours is None) == (args.steps is None):
        raise SystemExit("give --hours or --steps")

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target, write_json
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e2_count import read_continuations
    from chat_vpa.e2_data import refuse_sealed

    began = time.perf_counter()
    device = resolve_device(args.device)
    amp = device.type == "cuda"
    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    last = run / "last.pt"
    payload = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if payload is not None:
        cfg = TrainConfig(**payload["config"])
        if payload.get("data") != _fingerprint(args.rollouts):
            raise SystemExit(f"{last} was trained on other rollouts than {args.rollouts}")
    else:
        cfg = TrainConfig.with_overrides(args.set)
        cfg.steps, cfg.hours = int(args.steps or 0), float(args.hours or 0.0)
    records = list(read_rollouts(args.rollouts))
    refuse_sealed(r["id"] for r in records)
    examples = prepare(records)
    if not examples:
        raise SystemExit(f"{args.rollouts} holds no response of two tokens or more")
    lengths = [len(e["ids"]) for e in examples]
    target, tokenizer = load_target(args.model, args.dtype, device)
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    spec = spec_for(target, tokenizer, taps=cfg.taps, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                    block_size=cfg.block_size, intermediate_size=cfg.intermediate_size)
    drafter = build_drafter(target, spec, cfg.seed).to(device)
    optimizer = make_optimizer(drafter, cfg)
    step, history, evaluations, timing = 0, [], [], {}
    if payload is not None:
        drafter.load_state_dict(payload["state"])
        optimizer.load_state_dict(payload["optimizer"])
        step, history, evaluations = int(payload["step"]), list(payload["history"]), list(payload["evaluations"])
        timing = dict(payload.get("timing") or {})
        print(f"resuming {run} at step {step} of {cfg.steps}", flush=True)

    sets: dict[str, tuple[list[dict[str, Any]], int | None]] = {}
    loss_batches: list[Batch] = []
    if args.held_out is not None:
        held = list(read_rollouts(args.held_out))
        writer = json.loads((args.held_out / "writer.json").read_text(encoding="utf-8"))
        with_stop = [{"id": r["id"], "prompt_ids": r["prompt_ids"],
                      "response_ids": list(r["response_ids"]) + ([] if r["stop_id"] is None else [r["stop_id"]])}
                     for r in held]
        sets["heldout"] = ([r for r in with_stop if len(r["response_ids"]) >= 2][:cfg.eval_examples],
                           writer.get("max_new_tokens"))
        held_examples = prepare(held)
        fixed = TrainConfig(**{**asdict(cfg), "seed": 12_345})
        for index, group in enumerate(epoch_batches([len(e["ids"]) for e in held_examples], fixed, 0)[:cfg.eval_batches]):
            loss_batches.append(make_batch([held_examples[i] for i in group], cfg, pad_id, 777 + index, device))
    if args.dev_table is not None or args.dev_rollouts is not None:
        dev, budget, _ = read_continuations(tokenizer, args.dev_table, args.dev_prompts, args.dev_rollouts)
        sets["dev"] = ([r for r in dev if len(r["response_ids"]) >= 2][:cfg.eval_examples], budget)

    plan = BatchPlan(lengths, cfg)
    parameters = sum(q.numel() for q in drafter.parameters())
    print(f"{parameters / 1e6:.1f}M trainable parameters; {len(examples)} sequences, {sum(lengths)} tokens; "
          f"taps {list(spec.taps)}; {environment(device, args.dtype)}", flush=True)

    def run_evaluation(at: int) -> float:
        start = time.perf_counter()
        drafter.eval()
        reading = {"step": at, **evaluate(drafter, target, sets, loss_batches, cfg, amp)}
        drafter.train()
        evaluations.append(reading)
        print(f"eval {json.dumps(reading)}", flush=True)
        return time.perf_counter() - start

    def save(stopped: bool = False) -> None:
        save_drafter(last, drafter, step=step, steps=cfg.steps, config=asdict(cfg), optimizer=optimizer.state_dict(),
                     data=_fingerprint(args.rollouts), history=history, evaluations=evaluations, timing=timing,
                     stopped_early=stopped)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    drafter.train()
    if step == 0 and not evaluations:
        timing["eval_seconds"] = run_evaluation(0)
    planned = cfg.steps > 0
    probe_start, micro_steps, stopped = None, int(timing.get("micro_batch_steps", 0)), False
    visits = int(timing.get("sequence_visits", 0))
    budget = cfg.hours * 3600 if cfg.hours else None
    spent_before = float(timing.get("train_seconds", 0.0))
    while not planned or step < cfg.steps:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg) if planned or step < cfg.warmup_steps else cfg.lr
        batch = make_batch([examples[i] for i in plan.get(step)], cfg, pad_id, cfg.seed * 7_919 + step, device)
        loss, micro = train_step(drafter, target, batch, optimizer, cfg, amp)
        micro_steps += micro > 1
        visits += int(batch.ids.shape[0])
        step += 1
        if step % cfg.log_every == 0 or step == 1:
            history.append({"step": step, "loss": round(loss, 4), "lr": optimizer.param_groups[0]["lr"],
                            "sequences": int(batch.ids.shape[0]), "seconds": round(time.perf_counter() - began, 1)})
            print(f"step {step}{'/' + str(cfg.steps) if planned else ''} loss {loss:.4f} "
                  f"lr {optimizer.param_groups[0]['lr']:.2e} ({time.perf_counter() - began:.0f} s)", flush=True)
        if not planned:
            if step == min(5, cfg.probe_steps - 1):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                probe_start = (step, time.perf_counter())
            if step >= cfg.probe_steps and probe_start is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timing["step_seconds"] = (time.perf_counter() - probe_start[1]) / (step - probe_start[0])
                left = budget - (time.perf_counter() - began) - spent_before
                cfg.steps = plan_steps(left, step, timing["step_seconds"], timing.get("eval_seconds", 0.0), cfg)
                cfg.warmup_steps = min(cfg.warmup_steps, max(1, cfg.steps // 4))
                planned = True
                print(f"plan: {timing['step_seconds']:.3f} s per step, {timing.get('eval_seconds', 0.0):.1f} s per "
                      f"evaluation, {left / 3600:.2f} h left: {cfg.steps} steps", flush=True)
        timing.update(train_seconds=spent_before + time.perf_counter() - began, micro_batch_steps=micro_steps,
                      sequence_visits=visits)
        if planned and args.stop_at is not None and args.stop_at <= step < cfg.steps:
            save()
            print(f"stopped at step {step} of {cfg.steps} (--stop-at): start again to resume", flush=True)
            return 0
        if planned and step < cfg.steps:
            if step % cfg.eval_every == 0:
                run_evaluation(step)
            if step % cfg.save_every == 0:
                save()
            if budget is not None and timing["train_seconds"] > 1.08 * budget:
                stopped = True
                print(f"the time guard ends the run at step {step} of {cfg.steps}", flush=True)
                break
    run_evaluation(step)
    timing.update(train_seconds=spent_before + time.perf_counter() - began, micro_batch_steps=micro_steps)
    if stopped:
        cfg.steps = step                                 # the checkpoint that exists is the run's last
    save(stopped)
    summary = {"what": "E2's pilot training (docs/e2.md, Section 6), measured", "run": str(run), "step": step,
               "steps": cfg.steps, "stopped_early": stopped, "config": asdict(cfg), "taps": list(spec.taps),
               "trainable_parameters": parameters, "examples": len(examples),
               "response_tokens": sum(len(e["ids"]) - e["start"] for e in examples), "dtype": args.dtype,
               "device": str(device), "environment": environment(device, args.dtype),
               "train_seconds": timing["train_seconds"], "step_seconds": timing.get("step_seconds"),
               "sequence_visits": visits, "epochs": visits / len(examples), "micro_batch_steps": micro_steps,
               "peak_memory_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None,
               "first_loss": history[0]["loss"] if history else None, "last_loss": history[-1]["loss"] if history else None,
               "evaluations": evaluations}
    write_json(run / "summary.json", summary)
    text = render(summary)
    (run / "train.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
