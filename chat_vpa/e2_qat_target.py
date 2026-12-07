# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_target.py -- Stage 2's custom target (``docs/e2_qat.md``, Section 6.2): Gemma 4 E2B fine-tuned with LoRA on
Korean office tasks and replayed rollouts, merged into a copy of its checkpoint, and quantised as Google's Q4_0
file is quantised, tensor type for tensor type.

    python -m chat_vpa.e2_qat_target data --base DIR --stage1 RUN1 --out RUN/target/sft-data
    python -m chat_vpa.e2_qat_target train --base DIR --data RUN/target/sft-data --run RUN/target/sft/timing --timing 20
    python -m chat_vpa.e2_qat_target train --base DIR --data RUN/target/sft-data --run RUN/target/sft --hours 1 \\
        --timing-from RUN/target/sft/timing
    python -m chat_vpa.e2_qat_target merge --base DIR --run RUN/target/sft --out RUN/target/merged
    python -m chat_vpa.e2_qat_target quantize --merged RUN/target/merged --like STOCK_Q4_0.gguf --llama LLAMA \\
        --out RUN/target/custom-Q4_0.gguf

**The base** is Google's QAT float checkpoint (``google/gemma-4-E2B-it-qat-q4_0-unquantized``, Stage 0's download),
the checkpoint whose Q4_0 is the stock file (Stage 0's 4.8: 1.0000 of its blocks), so that the stock and the custom
files differ by the fine-tune only (D16).

**The data** (``data``): office tasks (``e2_qat_office``, seed ``sft``, the training phrasings) and replayed rollouts
(Stage 1's: the stock Q4_0 target's own greedy responses to Stage 1's English and Korean prompts, in the mix's order),
as E1's rollout records: the prompt in the chat template (one user turn, thinking off), the response, and the stop
token (an office response ends with the token that ended most replayed responses: the model's end of turn). A
held-out set of each (office seed ``sft-heldout``; Stage 1's held-out rollouts) gives the curves.

**LoRA** (``train``): rank 16, alpha 32 on q, k, v, o, gate, up and down of every decoder layer of the text model
(a layer that reuses another's keys and values has no k and v), A seeded Gaussian, B zero, so step 0 is the base;
the base frozen in bfloat16, the factors in float32. The loss is the cross-entropy of the response and the stop
token (the prompt is not scored), the logits soft-capped as Gemma 4's head caps them, computed in chunks so that no
batch's logits are kept. AdamW (0.9, 0.999) at 2e-4 without weight decay, warm-up over 3% of the steps, cosine decay
to zero, gradients clipped at norm 1, batches of 16 examples run as micro-batches of at most ``--micro-tokens``
padded tokens (the loss divided by the batch's scored tokens, so the gradient is the batch's), the text model's
layers recomputed in the backward pass. The horizon comes from a timing run, as Stage 1's arms' did (D17).

**Merge** (``merge``): each adapted matrix becomes W + (alpha / rank) B A, computed in float32 and stored in the
checkpoint's own dtype in a copy of the base's files; every other tensor and file is copied unchanged. **Quantise**
(``quantize``): the pinned converter writes the merged checkpoint at its own precision (bfloat16 for Google's
checkpoint: lossless), then ``llama-quantize`` writes Q4_0 with every tensor that the stock file does not hold as
Q4_0 given the stock file's type (``--tensor-type-file``, and the token table's and output's own options); the
intermediate file is deleted. ``llama-quantize`` never converts some tensors (``per_layer_model_proj``), which keep the
converter's type: where that is BF16 and the stock file holds F16 (or the other way round), the tensor is cast in
place, rounding to nearest even as ggml casts (``retype_halves``; ``docs/e2_qat.md``, 6.11). **Checks (B0, Section
6.6):** every tensor of the stock file is in the custom file with the same type and shape, and the custom file's Q4_0
blocks are Q4_0 of the merged checkpoint (``e2_qat_gguf.compare_checkpoint``). **Survival** (``survival``; 6.13,
described, not a gate): how much of the LoRA update the bfloat16 merge and the Q4_0 file carry, each change's
projection on the update and its cosine with it, the Q4_0 blocks and codes that differ from the stock file's, and the
two files' metadata key by key.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

__all__ = ["LORA_TARGETS", "LoRALinear", "SFTConfig", "add_lora", "batch_loss", "bf16_to_f16", "capped_cross_entropy",
           "block_changes", "compare_metadata", "deltas", "f16_to_bf16", "lora_state", "load_lora_state",
           "merge_checkpoint", "micro_batches", "quantize_like", "retype_halves", "survival", "survival_summary",
           "survival_terms", "type_overrides", "write_safetensors"]

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
TIMED_AFTER = 5
STEP_SHARE = 0.9
EVALUATIONS = 3
GUARD = 1.15


# ---------------------------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus (alpha / rank) x B A x, the factors in float32 (B starts at zero)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator) -> None:
        super().__init__()
        self.base = base
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        device = base.weight.device
        a = torch.randn(rank, base.in_features, generator=generator, dtype=torch.float32) / math.sqrt(base.in_features)
        self.lora_a = nn.Parameter(a.to(device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        update = (x.to(self.lora_a.dtype) @ self.lora_a.t()) @ self.lora_b.t()
        return out + (self.scale * update).to(out.dtype)

    def delta(self) -> Tensor:
        """The update of the base weight that merging adds, in float32."""
        return self.scale * (self.lora_b.detach() @ self.lora_a.detach())


def add_lora(module: nn.Module, targets: Sequence[str] = LORA_TARGETS, rank: int = 16, alpha: float = 32.0,
             seed: int = 0) -> list[str]:
    """Wraps every ``nn.Linear`` under ``module`` whose last name is in ``targets`` (module docstring); returns their
    names, in ``named_modules`` order. Everything else is frozen."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    names = [n for n, m in module.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in targets]
    if not names:
        raise ValueError("no module to adapt")
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha, generator))
    return names


def _adapted(module: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, m in module.named_modules():
        if isinstance(m, LoRALinear):
            yield name, m


def lora_state(module: nn.Module) -> dict[str, Any]:
    """The factors of every adapted matrix, by name, with the rank and alpha."""
    layers = {name: {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu()} for name, m in _adapted(module)}
    first = next(iter(_adapted(module)))[1]
    return {"rank": first.rank, "alpha": first.alpha, "layers": layers}


def load_lora_state(module: nn.Module, state: Mapping[str, Any]) -> None:
    adapted = dict(_adapted(module))
    if set(adapted) != set(state["layers"]):
        raise ValueError("the adapter's layers are not this model's")
    with torch.no_grad():
        for name, m in adapted.items():
            m.lora_a.copy_(state["layers"][name]["a"])
            m.lora_b.copy_(state["layers"][name]["b"])


def deltas(state: Mapping[str, Any]) -> dict[str, Tensor]:
    """W' - W of every adapted matrix (float32), from a saved adapter."""
    scale = float(state["alpha"]) / int(state["rank"])
    return {name: scale * (f["b"].float() @ f["a"].float()) for name, f in state["layers"].items()}


# ---------------------------------------------------------------------------------------------
# The loss
# ---------------------------------------------------------------------------------------------

def _capped_nll(hidden: Tensor, weight: Tensor, targets: Tensor, cap: float | None) -> Tensor:
    logits = hidden @ weight.t()
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))     # bfloat16 in, float32 out
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return torch.nn.functional.cross_entropy(logits, targets, reduction="sum")


def capped_cross_entropy(hidden: Tensor, weight: Tensor, targets: Tensor, cap: float | None,
                         chunk: int = 512) -> Tensor:
    """The summed cross-entropy of ``targets`` under the soft-capped logits of ``hidden`` ``[N, D]`` against the
    output layer ``weight`` ``[V, D]``, in chunks of rows recomputed in the backward pass (no logits kept)."""
    from torch.utils.checkpoint import checkpoint

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk):
        part = slice(start, start + chunk)
        total = total + checkpoint(_capped_nll, hidden[part], weight, targets[part], cap, use_reentrant=False)
    return total


def batch_loss(model: Any, ids: Tensor, valid: Tensor, scored: Tensor, chunk: int = 512) -> tuple[Tensor, int]:
    """The summed cross-entropy of the scored positions of a padded batch (``scored[b, t]``: token t is scored, so
    position t - 1 predicts it) and their number."""
    text = model.model.language_model
    out = text(input_ids=ids, attention_mask=valid.long(), use_cache=False)
    hidden = out.last_hidden_state[:, :-1]
    mask = scored[:, 1:]
    targets = ids[:, 1:][mask]
    if targets.numel() == 0:
        return hidden.new_zeros((), dtype=torch.float32), 0
    cap = model.config.get_text_config().final_logit_softcapping
    return capped_cross_entropy(hidden[mask], model.lm_head.weight, targets, cap, chunk), int(targets.numel())


def micro_batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Consecutive groups of examples whose padded size (count x longest) stays within ``max_tokens`` (an example
    longer than that is a group of its own)."""
    groups: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i, n in enumerate(lengths):
        if current and max(longest, n) * (len(current) + 1) > max_tokens:
            groups.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, n)
    if current:
        groups.append(current)
    return groups


def _pad(examples: Sequence[Mapping[str, Any]], pad_id: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    width = max(len(e["ids"]) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    valid = torch.zeros((len(examples), width), dtype=torch.bool)
    scored = torch.zeros((len(examples), width), dtype=torch.bool)
    for row, e in enumerate(examples):
        n = len(e["ids"])
        ids[row, :n] = torch.tensor(e["ids"])
        valid[row, :n] = True
        scored[row, e["start"]:n] = True
    return ids.to(device), valid.to(device), scored.to(device)


# ---------------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------------

def sft_record(prompt_ids: Sequence[int], response_ids: Sequence[int], stop_id: int | None, **extra: Any
               ) -> dict[str, Any]:
    """An example: the prompt, the response and its stop token as one sequence, scored from the response on."""
    ids = [int(t) for t in prompt_ids] + [int(t) for t in response_ids] + ([int(stop_id)] if stop_id is not None
                                                                          else [])
    return {"ids": ids, "start": len(prompt_ids), **extra}


def build_data(base: Path, stage1: Path, out: Path, office: int, replay: int, held_office: int, held_replay: int
               ) -> dict[str, Any]:
    """The SFT data of the module docstring: ``train.jsonl``, ``heldout.jsonl`` and ``data.json``."""
    import transformers

    from chat_vpa.e1_common import chat_ids, write_json
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e2_qat_office import examples

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(base))
    stops = Counter()
    replayed, held = [], []
    for split, limit, sink in (("train", replay, replayed), ("heldout", held_replay, held)):
        rows = sorted(read_rollouts(stage1 / "rollouts" / split), key=lambda r: r["number"])[:limit]
        for r in rows:
            if r.get("stop_id") is not None:
                stops[int(r["stop_id"])] += 1
            sink.append(sft_record(r["prompt_ids"], r["response_ids"], r.get("stop_id"), id=f"replay/{r['id']}",
                                   source="replay", lang=r.get("lang")))
    if not stops:
        raise SystemExit(f"no replayed rollout under {stage1 / 'rollouts'} ended with a stop token")
    stop_id = stops.most_common(1)[0][0]

    def office_rows(count: int, seed: str) -> list[dict[str, Any]]:
        rows = []
        for task in examples(count, seed, "train"):
            response = tokenizer(task["gold"], add_special_tokens=False)["input_ids"]
            rows.append(sft_record(chat_ids(tokenizer, task["prompt"]), response, stop_id, id=task["id"],
                                   source="office", kind=task["kind"], lang="ko"))
        return rows

    train = _interleave(office_rows(office, "sft"), replayed)
    heldout = office_rows(held_office, "sft-heldout") + held
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        with open(out / name, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    info = {"what": "Stage 2's SFT data (docs/e2_qat.md, Section 6.2)", "base_tokenizer": str(base),
            "stage1": str(stage1), "stop_id": stop_id, "stop_ids_seen": dict(stops.most_common(5)),
            "train": {"office": sum(r["source"] == "office" for r in train),
                      "replay": sum(r["source"] == "replay" for r in train),
                      "tokens": sum(len(r["ids"]) for r in train),
                      "scored_tokens": sum(len(r["ids"]) - r["start"] for r in train)},
            "heldout": {"office": sum(r["source"] == "office" for r in heldout),
                        "replay": sum(r["source"] == "replay" for r in heldout)}}
    write_json(out / "data.json", info)
    print(f"{out}: {info['train']} training examples, {info['heldout']} held out; stop token {stop_id}", flush=True)
    return info


def _interleave(a: Sequence[Any], b: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for i in range(max(len(a), len(b))):
        if i < len(a):
            out.append(a[i])
        if i < len(b):
            out.append(b[i])
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------

class SFTConfig:
    """The registered settings (module docstring); ``steps`` is the horizon."""

    FIELDS = ("steps", "batch", "lr", "warmup_fraction", "grad_clip", "rank", "alpha", "micro_tokens", "seed",
              "chunk", "eval_every", "save_every", "log_every")

    def __init__(self, steps: int, batch: int = 16, lr: float = 2e-4, warmup_fraction: float = 0.03,
                 grad_clip: float = 1.0, rank: int = 16, alpha: float = 32.0, micro_tokens: int = 8_192,
                 seed: int = 0, chunk: int = 512, eval_every: int = 0, save_every: int = 100,
                 log_every: int = 10) -> None:
        self.steps, self.batch, self.lr, self.warmup_fraction = int(steps), int(batch), float(lr), warmup_fraction
        self.grad_clip, self.rank, self.alpha, self.micro_tokens = grad_clip, int(rank), float(alpha), micro_tokens
        self.seed, self.chunk = int(seed), int(chunk)
        self.eval_every = int(eval_every) or max(1, math.ceil(self.steps / 2))
        self.save_every, self.log_every = int(save_every), int(log_every)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.FIELDS}

    def learning_rate(self, step: int) -> float:
        warmup = max(1, round(self.warmup_fraction * self.steps))
        if step < warmup:
            return self.lr * (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, self.steps - warmup))
        return self.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _is_oom(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


class SFTTrainer:
    def __init__(self, cfg: SFTConfig, model: Any, train: Sequence[dict[str, Any]], heldout: Sequence[dict[str, Any]],
                 pad_id: int, run: Path, device: torch.device, deadline: float | None = None) -> None:
        from chat_vpa.runtime import MetricLogger
        from chat_vpa.train_e0 import EpochStream

        self.cfg, self.model, self.heldout, self.pad_id, self.run, self.device = cfg, model, heldout, pad_id, run, device
        self.text = model.model.language_model
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.stream = EpochStream(list(train), cfg.seed)
        self.step = 0
        self.step_seconds: list[float] = []
        self.evaluation_seconds: list[float] = []
        self.micro_tokens = cfg.micro_tokens
        self.deadline, self.guarded = deadline, False
        self.logger = MetricLogger(run, enabled=True)

    def _forward(self, rows: Sequence[dict[str, Any]], total: int) -> float:
        loss_sum = 0.0
        for group in micro_batches([len(r["ids"]) for r in rows], self.micro_tokens):
            ids, valid, scored = _pad([rows[i] for i in group], self.pad_id, self.device)
            loss, _ = batch_loss(self.model, ids, valid, scored, self.cfg.chunk)
            (loss / total).backward()
            loss_sum += float(loss.detach())
        return loss_sum

    def train_step(self) -> dict[str, float]:
        rows = self.stream.take(self.cfg.batch)
        total = sum(len(r["ids"]) - r["start"] for r in rows)
        for group in self.param_groups():
            group["lr"] = self.cfg.learning_rate(self.step)
        self.text.train()
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                loss_sum = self._forward(rows, max(total, 1))
                break
            except RuntimeError as error:
                if not _is_oom(error) or self.micro_tokens <= 512:
                    raise
                self.micro_tokens //= 2
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"out of memory: micro-batches of at most {self.micro_tokens} tokens from now on", flush=True)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.cfg.grad_clip)
        self.optimizer.step()
        self.step += 1
        return {"loss": loss_sum / max(total, 1), "grad_norm": float(norm), "lr": self.cfg.learning_rate(self.step - 1),
                "tokens": float(total)}

    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """The held-out mean NLL per scored token, by source (office, replay)."""
        begin = time.perf_counter()
        self.text.eval()
        sums: dict[str, list[float]] = {}
        for row in self.heldout:
            ids, valid, scored = _pad([row], self.pad_id, self.device)
            loss, n = batch_loss(self.model, ids, valid, scored, self.cfg.chunk)
            entry = sums.setdefault(row["source"], [0.0, 0.0])
            entry[0] += float(loss)
            entry[1] += n
        seconds = time.perf_counter() - begin
        self.evaluation_seconds.append(seconds)
        return {**{f"nll_{k}": v[0] / v[1] for k, v in sums.items() if v[1]}, "seconds": seconds}

    def save(self) -> None:
        payload = {"lora": lora_state(self.model), "optimizer": self.optimizer.state_dict(), "step": self.step,
                   "stream": self.stream.state(), "config": self.cfg.to_dict(), "micro_tokens": self.micro_tokens}
        tmp = self.run / "last.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(self.run / "last.pt")

    def restore(self, payload: Mapping[str, Any]) -> None:
        from chat_vpa.train_e0 import EpochStream

        load_lora_state(self.model, payload["lora"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.step = int(payload["step"])
        self.stream = EpochStream(self.stream.examples, self.cfg.seed, payload["stream"])
        self.micro_tokens = int(payload.get("micro_tokens", self.micro_tokens))

    def log(self, metrics: Mapping[str, float], prefix: str) -> None:
        self.logger.log(self.step, {f"{prefix}{k}": v for k, v in metrics.items()})

    def fit(self, stop_at: int | None = None) -> None:
        cfg = self.cfg
        end = cfg.steps if stop_at is None else min(stop_at, cfg.steps)
        if self.step == 0 and self.heldout:
            self.log(self.evaluate(), "eval/")
        window: list[dict[str, float]] = []
        while self.step < end:
            begin = time.perf_counter()
            window.append(self.train_step())
            self.step_seconds.append(time.perf_counter() - begin)
            if self.step % cfg.log_every == 0 or self.step == end:
                mean = {k: sum(m[k] for m in window) / len(window) for k in window[0]}
                rate = len(window) / max(sum(self.step_seconds[-len(window):]), 1e-9)
                extra = {"steps_per_s": rate, "eta_h": (cfg.steps - self.step) / max(rate, 1e-9) / 3600}
                if self.device.type == "cuda":
                    extra["peak_memory_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
                self.log({**mean, **extra}, "train/")
                window = []
            if self.step % cfg.save_every == 0 or self.step == end:
                self.save()
            if self.heldout and (self.step % cfg.eval_every == 0 or self.step == cfg.steps):
                self.log(self.evaluate(), "eval/")
            if self.deadline is not None and time.monotonic() > self.deadline and self.step < end:
                self.guarded = True
                self.save()
                if self.heldout:
                    self.log(self.evaluate(), "eval/")
                print(f"the guard ended the run at step {self.step} of {cfg.steps}", flush=True)
                return


def load_base(base: Path, dtype: str, device: torch.device) -> tuple[Any, Any]:
    """The base checkpoint, text only (E1's ``load_target``), its text model's layers recomputed in the backward
    pass."""
    from chat_vpa.e1_common import load_target

    model, tokenizer = load_target(base, dtype, torch.device("cpu"))
    model.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device), tokenizer


def train(args: argparse.Namespace) -> int:
    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment
    from chat_vpa.e2_qat_train import horizon

    device = resolve_device(args.device)
    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(args.data / "train.jsonl")
    heldout = _read_jsonl(args.data / "heldout.jsonl")[:args.held_out_limit]
    if args.limit:
        rows = rows[:args.limit]
    if args.timing is not None:
        plan: dict[str, Any] = {"steps": max(args.timing, 1000), "timing_run": True}
    elif args.steps is not None:
        plan = {"steps": args.steps, "given": True}
    else:
        if args.timing_from is None or not (args.timing_from / "timing.json").exists():
            raise SystemExit("the run needs a timing run's timing.json (--timing-from) or --steps")
        plan = horizon(json.loads((args.timing_from / "timing.json").read_text()), args.hours, len(rows), 16,
                       args.max_epochs, evaluations=EVALUATIONS)
    cfg = SFTConfig(int(plan["steps"]), micro_tokens=args.micro_tokens)
    payload = torch.load(run / "last.pt", map_location="cpu", weights_only=False) if (run / "last.pt").exists() \
        else None
    if payload is not None and payload["config"] != cfg.to_dict():
        raise SystemExit(f"{run} holds a run with another configuration: {payload['config']} against {cfg.to_dict()}")
    model, tokenizer = load_base(args.base, args.dtype, device)
    names = add_lora(model.model.language_model, LORA_TARGETS, cfg.rank, cfg.alpha, cfg.seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    started = time.monotonic()
    deadline = None if args.timing is not None else started + args.hours * GUARD * 3600.0
    trainer = SFTTrainer(cfg, model, rows, heldout, pad_id, run, device, deadline)
    note = f"LoRA SFT of {args.base} in {args.dtype}"
    if payload is not None:
        trainer.restore(payload)
        print(f"resumed {run} at step {trainer.step}", flush=True)
    else:
        trained = sum(p.numel() for p in trainer.parameters)
        (run / "config.json").write_text(json.dumps(
            {"config": cfg.to_dict(), "plan": plan, "base": str(args.base), "data": str(args.data),
             "examples": len(rows), "held_out": len(heldout), "adapted": len(names), "trained_parameters": trained,
             "environment": environment(device, note)}, indent=2))
        print(f"LoRA on {len(names)} matrices, {trained / 1e6:.1f}M trained parameters, {len(rows)} examples, "
              f"{cfg.steps} steps of {cfg.batch}", flush=True)
    trainer.fit(args.timing)
    if args.timing is not None:
        timed = trainer.step_seconds[TIMED_AFTER:]
        summary = {"seconds_per_step": sum(timed) / len(timed) if timed else None, "timed_steps": len(timed),
                   "evaluation_seconds": trainer.evaluation_seconds[0] if trainer.evaluation_seconds else None,
                   "micro_tokens": trainer.micro_tokens, "environment": environment(device, note),
                   "what": "seconds per step after the first 5 and one held-out evaluation, measured"}
        (run / "timing.json").write_text(json.dumps(summary, indent=2))
        print(f"timing: {summary['seconds_per_step'] or 0:.3f} s per step (measured)", flush=True)
        return 0
    if trainer.step < cfg.steps and not trainer.guarded:
        return 0
    torch.save(lora_state(model), run / "adapter.pt")
    (run / "training.json").write_text(json.dumps(
        {"step": trainer.step, "steps": cfg.steps, "guarded": trainer.guarded, "plan": plan,
         "hours": (time.monotonic() - started) / 3600.0, "adapted": names, "config": cfg.to_dict()}, indent=2))
    print(f"saved {run / 'adapter.pt'} at step {trainer.step} of {cfg.steps}"
          + (" (ended by the guard)" if trainer.guarded else ""), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Merge and quantise
# ---------------------------------------------------------------------------------------------

def _shards(directory: Path) -> list[Path]:
    files = sorted(Path(directory).glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors file under {directory}")
    return files


def _checkpoint_key(name: str, keys: set[str]) -> str:
    """The checkpoint's key of the text model's module ``name`` (its weight)."""
    for candidate in (f"model.language_model.{name}.weight", f"language_model.model.{name}.weight",
                      f"model.{name}.weight", f"{name}.weight"):
        if candidate in keys:
            return candidate
    raise KeyError(name)


def write_safetensors(path: Path, keys: Sequence[str], header: Mapping[str, Any], tensor: Any,
                      metadata: Mapping[str, str] | None = None) -> None:
    """A safetensors file written one tensor at a time (``tensor(key)`` gives each, in ``keys``' order), so that a
    10 GB checkpoint never sits in memory twice: ``header[key]`` holds its ``dtype`` (safetensors' name) and
    ``shape``. The format: the header's length (8 bytes, little-endian), the JSON header padded with spaces to a
    multiple of 8, then the tensors' bytes in order."""
    import struct

    sizes = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    entries: dict[str, Any] = {"__metadata__": dict(metadata)} if metadata else {}
    offset = 0
    for key in keys:
        count = math.prod(int(n) for n in header[key]["shape"]) * sizes[header[key]["dtype"]]
        entries[key] = {"dtype": header[key]["dtype"], "shape": list(header[key]["shape"]),
                        "data_offsets": [offset, offset + count]}
        offset += count
    text = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for key in keys:
            value = tensor(key).contiguous()
            raw = value.reshape(-1).view(torch.uint8).numpy()
            if raw.size != entries[key]["data_offsets"][1] - entries[key]["data_offsets"][0]:
                raise ValueError(f"{key}: {raw.size} bytes, the header says otherwise")
            raw.tofile(handle)


def merge_checkpoint(base: Path, adapter: Mapping[str, Any], out: Path) -> dict[str, Any]:
    """A copy of ``base`` with every adapted matrix replaced by W + delta (module docstring), written tensor by tensor
    (``write_safetensors``)."""
    from safetensors import safe_open

    shards = _shards(base)
    where: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), "pt") as handle:
            for key in handle.keys():                       # noqa: SIM118 - safe_open has no __iter__
                where[key] = shard
    updates = deltas(adapter)
    keyed = {}
    for name, delta in updates.items():
        try:
            keyed[_checkpoint_key(name, set(where))] = delta
        except KeyError:
            raise SystemExit(f"the checkpoint has no weight for the adapted module {name}") from None
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(base, tmp, ignore=shutil.ignore_patterns("*.safetensors", ".complete*"))
    stats = []
    for shard in shards:
        with safe_open(str(shard), "pt") as handle:
            metadata = handle.metadata() or {"format": "pt"}
            keys = list(handle.keys())                      # noqa: SIM118
            header = {k: {"dtype": handle.get_slice(k).get_dtype(), "shape": handle.get_slice(k).get_shape()}
                      for k in keys}

            def tensor(key: str, handle: Any = handle) -> Tensor:
                weight = handle.get_tensor(key)
                if key not in keyed:
                    return weight
                delta = keyed[key]
                if tuple(weight.shape) != tuple(delta.shape):
                    raise SystemExit(f"{key}: the adapter's shape {tuple(delta.shape)} is not the weight's "
                                     f"{tuple(weight.shape)}")
                merged = (weight.float() + delta).to(weight.dtype)
                stats.append({"key": key, "dtype": str(weight.dtype),
                              "relative_change": float((merged.float() - weight.float()).norm() /
                                                       weight.float().norm().clamp_min(1e-30))})
                return merged

            write_safetensors(tmp / shard.name, keys, header, tensor, metadata)
    if len(stats) != len(keyed):
        raise SystemExit(f"{len(keyed)} adapted matrices, {len(stats)} merged")
    if out.exists():
        shutil.rmtree(out)
    tmp.replace(out)
    dtypes = sorted({s["dtype"] for s in stats})
    info = {"base": str(base), "out": str(out), "merged": len(stats), "dtypes": dtypes,
            "relative_change_max": max(s["relative_change"] for s in stats),
            "relative_change_mean": sum(s["relative_change"] for s in stats) / len(stats), "tensors": stats}
    (out / "merge.json").write_text(json.dumps(info, indent=2))
    return info


def type_overrides(reference: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    """``llama-quantize``'s arguments that give every tensor of a Q4_0 file the type the ``reference`` inventory
    has for it, and the ``--tensor-type-file`` entries (anchored patterns) for the tensors not in Q4_0."""
    entries: dict[str, str] = {}
    extra: list[str] = []
    for t in reference["tensors"]:
        if t["type"] == "Q4_0" or len(t["shape"]) < 2:
            continue
        entries[f"^{re.escape(t['name'])}$"] = t["type"].lower()
        if t["name"] == "token_embd.weight":
            extra += ["--token-embedding-type", t["type"].lower()]
        if t["name"] == "output.weight":
            extra += ["--output-tensor-type", t["type"].lower()]
    return extra, entries


def compare_types(reference: Mapping[str, Any], made: Mapping[str, Any]) -> dict[str, Any]:
    """Every tensor of ``reference`` against ``made`` (inventories): missing, of another type or shape, and extra."""
    theirs = {t["name"]: t for t in reference["tensors"]}
    mine = {t["name"]: t for t in made["tensors"]}
    missing = sorted(set(theirs) - set(mine))
    differ = [{"name": n, "reference": [theirs[n]["type"], theirs[n]["shape"]], "made": [mine[n]["type"],
                                                                                        mine[n]["shape"]]}
              for n in sorted(set(theirs) & set(mine))
              if theirs[n]["type"] != mine[n]["type"] or theirs[n]["shape"] != mine[n]["shape"]]
    extra = sorted(set(mine) - set(theirs))
    return {"reference_tensors": len(theirs), "made_tensors": len(mine), "missing": missing, "differ": differ,
            "extra": extra, "extra_types": sorted({mine[n]["type"] for n in extra}),
            "same": not missing and not differ and all(len(mine[n]["shape"]) < 2 for n in extra)}


HALF_TYPES = ("BF16", "F16")


def bf16_to_f16(bits: Any) -> Any:
    """bfloat16 bit patterns (``uint16``) as float16 values, through float32 (exact) and ggml's and numpy's rounding to
    nearest even."""
    import numpy as np

    with np.errstate(over="ignore"):                         # an overflow is found and refused by the caller
        return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float16)


def f16_to_bf16(values: Any) -> Any:
    """float16 values as bfloat16 bit patterns (``uint16``), by ggml's ``ggml_compute_fp32_to_bf16``: round to nearest
    even, a NaN kept quiet."""
    import numpy as np

    f32 = np.asarray(values, dtype=np.float16).astype(np.float32)
    bits = f32.view(np.uint32)
    rounded = (bits + (0x7FFF + ((bits >> 16) & 1))) >> 16
    return np.where(np.isnan(f32), (bits >> 16) | 64, rounded).astype(np.uint16)


def _half_bits(tensor: Any) -> Any:
    """A 2-byte float tensor's data as its ``uint16`` bit patterns (a view into the reader's memory map)."""
    import numpy as np

    return np.asarray(tensor.data).reshape(-1).view(np.uint8).view(np.uint16)


def retype_halves(path: Path, reference: Mapping[str, Any], stock: Path | None = None) -> list[dict[str, Any]]:
    """Every tensor of the GGUF file ``path`` that is BF16 where the ``reference`` inventory has it in F16, or the other
    way round, cast in place to the reference's type (both take 2 bytes an element, so no offset moves): what
    ``llama-quantize`` would have written had it converted the tensor, which it never does for some tensors
    (``per_layer_model_proj``: b13002's ``tensor_allows_quantization``). The original bytes are kept beside the file
    until the cast is done, so an interrupted cast is undone at the next call. A cast that would leave a value not
    finite is undone and refused. With ``stock`` (the file the reference inventory is of), each cast tensor is
    compared with the stock file's bytes."""
    import numpy as np

    from chat_vpa.e2_qat_gguf import _gguf

    gguf = _gguf()
    if np.little_endian is False:                            # pragma: no cover - every host this runs on
        raise SystemExit("the in-place cast assumes a little-endian host")
    backup = path.with_name(path.stem + "-retype-backup")
    if backup.exists():
        _restore_halves(path, backup)
    wanted = {t["name"]: t["type"] for t in reference["tensors"]}
    reader = gguf.GGUFReader(str(path), "r+")
    plan = [t for t in reader.tensors
            if t.tensor_type.name in HALF_TYPES and wanted.get(t.name) in HALF_TYPES
            and wanted[t.name] != t.tensor_type.name]
    if not plan:
        return []
    backup.mkdir(parents=True)
    meta = []
    for i, t in enumerate(plan):
        np.save(backup / f"{i}.npy", _half_bits(t).copy())
        meta.append({"name": t.name, "type": int(t.tensor_type), "file": f"{i}.npy"})
    (backup / "tensors.json").write_text(json.dumps(meta))
    records = []
    for t in plan:
        source = t.tensor_type.name
        bits = _half_bits(t)
        before = (bits.astype(np.uint32) << 16).view(np.float32) if source == "BF16" else bits.view(np.float16).astype(
            np.float32)
        if source == "BF16":
            cast = bf16_to_f16(bits)
            after_bits, after = cast.view(np.uint16), cast.astype(np.float32)
        else:
            after_bits = f16_to_bf16(bits.view(np.float16))
            after = (after_bits.astype(np.uint32) << 16).view(np.float32)
        lost = int(np.count_nonzero(np.isfinite(before) & ~np.isfinite(after)))
        if lost:
            del reader
            _restore_halves(path, backup)
            raise SystemExit(f"{t.name}: casting {source} to {wanted[t.name]} would leave {lost} values not finite")
        bits[:] = after_bits
        t.field.parts[4][0] = int(gguf.GGMLQuantizationType[wanted[t.name]])
        changed = before != after
        records.append({"name": t.name, "from": source, "to": wanted[t.name], "elements": int(before.size),
                        "values_changed": int(np.count_nonzero(changed)),
                        "max_abs_change": float(np.max(np.abs(before - after))) if before.size else 0.0})
    reader.data.flush()
    del reader
    shutil.rmtree(backup)
    if stock is not None:
        theirs = {t.name: t for t in gguf.GGUFReader(str(stock), "r").tensors}
        mine = {t.name: t for t in gguf.GGUFReader(str(path), "r").tensors}
        for r in records:
            other = theirs.get(r["name"])
            r["identical_to_stock"] = bool(other is not None and other.tensor_type.name == r["to"]
                                           and np.array_equal(_half_bits(other), _half_bits(mine[r["name"]])))
    return records


def _restore_halves(path: Path, backup: Path) -> None:
    """Undoes an interrupted ``retype_halves``: each tensor's original bytes and type, from ``backup``."""
    import numpy as np

    from chat_vpa.e2_qat_gguf import _gguf

    meta = json.loads((backup / "tensors.json").read_text()) if (backup / "tensors.json").exists() else []
    if meta:
        reader = _gguf().GGUFReader(str(path), "r+")
        tensors = {t.name: t for t in reader.tensors}
        for entry in meta:
            t = tensors[entry["name"]]
            _half_bits(t)[:] = np.load(backup / entry["file"])
            t.field.parts[4][0] = entry["type"]
        reader.data.flush()
        del reader
    shutil.rmtree(backup)


def quantize_like(merged: Path, like: Path, llama: Path, out: Path, threads: int = 8,
                  keep_intermediate: bool = False) -> dict[str, Any]:
    """The merged checkpoint as a Q4_0 file typed as ``like``, and the checks of B0 (module docstring)."""
    from safetensors import safe_open

    from chat_vpa.e2_qat_gguf import compare_checkpoint, inventory
    from chat_vpa.e2_qat_stage0 import _convert, _quantize

    converter = llama / "src" / "convert_hf_to_gguf.py"
    quantize_dir = Path(json.loads((llama / "backend.json").read_text())["cpu"]["dir"])
    shards = _shards(merged)
    with safe_open(str(shards[0]), "pt") as handle:
        first = next(iter(handle.keys()))                   # noqa: SIM118
        dtype = str(handle.get_slice(first).get_dtype()).lower()
    outtype = {"bf16": "bf16", "f16": "f16", "f32": "f32"}.get(dtype, "f32")
    intermediate = out.with_name(out.stem + f"-{outtype.upper()}.gguf")
    log = out.with_name(out.stem + "-conversions.log")
    reference = inventory(like)
    extra, entries = type_overrides(reference)
    type_file = out.with_name(out.stem + "-tensor-types.txt")
    type_file.write_text("".join(f"{k}={v}\n" for k, v in entries.items()))
    if not out.exists():
        _convert(converter, merged, outtype, intermediate, log)
        _quantize(quantize_dir, intermediate, out, "Q4_0", log,
                  extra=[*extra, *(["--tensor-type-file", str(type_file)] if entries else [])], threads=threads)
    if intermediate.exists() and not keep_intermediate:
        intermediate.unlink()
    retyped = retype_halves(out, reference, like)
    for r in retyped:
        print(f"{r['name']}: {r['from']} cast to {r['to']} in place ({r['values_changed']} of {r['elements']} values "
              f"changed, at most {r['max_abs_change']:.3g}; identical to the stock file's: "
              f"{r.get('identical_to_stock')})", flush=True)
    made = inventory(out)
    types = compare_types(reference, made)
    blocks = compare_checkpoint(out, shards)
    info = {"merged": str(merged), "like": str(like), "out": str(out), "outtype": outtype, "bytes": made["bytes"],
            "overrides": entries, "retyped": retyped, "types": types,
            "blocks": {k: v for k, v in blocks.items() if k != "tensors"},
            "worst_tensors": sorted(blocks["tensors"], key=lambda r: r["equal_blocks"] / max(r["blocks"], 1))[:5]}
    (out.with_name(out.stem + "-quantize.json")).write_text(json.dumps(info, indent=2))
    print(f"{out.name}: {made['bytes'] / 2**30:.2f} GiB; types as the stock file's: {types['same']}; Q4_0 blocks "
          f"identical to Q4_0 of the merged checkpoint: {blocks['equal_share']}", flush=True)
    return info


# ---------------------------------------------------------------------------------------------
# How much of the fine-tune reaches the custom file (docs/e2_qat.md, 6.13; described, not a gate)
# ---------------------------------------------------------------------------------------------

Q4_0_BLOCK_BYTES = 18                       # a float16 scale, then 32 codes of 4 bits


def survival_terms(weight: Tensor, delta: Tensor, stock: Tensor, custom: Tensor) -> dict[str, float]:
    """The float64 sums of some rows of one adapted matrix: ``weight`` the base's rows (its own dtype), ``delta``
    the LoRA update's (float32), ``stock`` and ``custom`` the two files' dequantised rows (float32). The merge's
    change is what ``merge_checkpoint`` writes, (W + delta) rounded to the base's dtype, less W; the files' change
    is the custom file's rows less the stock file's."""
    w, d = weight.double(), delta.double()
    m = (weight.float() + delta.float()).to(weight.dtype).double() - w
    q = custom.double() - stock.double()
    return {"weights": w.numel(), "ww": float((w * w).sum()), "dd": float((d * d).sum()), "md": float((m * d).sum()),
            "mm": float((m * m).sum()), "qd": float((q * d).sum()), "qq": float((q * q).sum()),
            "changed": int((m != 0).sum())}


def block_changes(stock: Any, custom: Any) -> dict[str, int]:
    """Two files' Q4_0 blocks of one tensor (raw bytes) compared: the blocks that differ, the scales that differ, and
    the codes that differ in the blocks whose scale is the same."""
    import numpy as np

    a = np.asarray(stock, dtype=np.uint8).reshape(-1, Q4_0_BLOCK_BYTES)
    b = np.asarray(custom, dtype=np.uint8).reshape(-1, Q4_0_BLOCK_BYTES)
    if a.shape != b.shape:
        raise ValueError(f"{a.shape[0]} blocks against {b.shape[0]}")
    scale = (a[:, :2] != b[:, :2]).any(axis=1)

    def codes(x: Any) -> Any:
        packed = x[~scale, 2:]
        return np.concatenate([packed & 0x0F, packed >> 4], axis=1)

    ca, cb = codes(a), codes(b)
    return {"blocks": int(a.shape[0]), "blocks_changed": int((a != b).any(axis=1).sum()),
            "scales_changed": int(scale.sum()), "codes": int(ca.size), "codes_changed": int((ca != cb).sum())}


def _add(total: dict[str, float], part: Mapping[str, float]) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0) + value


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def survival_summary(t: Mapping[str, float]) -> dict[str, Any]:
    """Sums of ``survival_terms`` and ``block_changes`` as the report gives them (``survival``)."""
    dd, ww = t.get("dd", 0.0), t.get("ww", 0.0)
    return {"weights": int(t.get("weights", 0)), "delta_rms_over_weight_rms": math.sqrt(dd / ww) if ww else None,
            "merge": {"projection": _ratio(t.get("md", 0.0), dd),
                      "cosine": _ratio(t.get("md", 0.0), math.sqrt(t.get("mm", 0.0) * dd)),
                      "changed": _ratio(t.get("changed", 0), t.get("weights", 0))},
            "q4_0": {"projection": _ratio(t.get("qd", 0.0), dd),
                     "cosine": _ratio(t.get("qd", 0.0), math.sqrt(t.get("qq", 0.0) * dd)),
                     "blocks_changed": _ratio(t.get("blocks_changed", 0), t.get("blocks", 0)),
                     "scales_changed": _ratio(t.get("scales_changed", 0), t.get("blocks", 0)),
                     "codes_changed": _ratio(t.get("codes_changed", 0), t.get("codes", 0))}}


def _short(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return f"{len(value)} values" if len(value) > 4 else [_short(v) for v in value]
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def compare_metadata(stock: Any, custom: Any) -> dict[str, Any]:
    """Two GGUF files' metadata (gguf-py's readers), key by key, the layout's own ``GGUF.`` keys left out: the keys
    whose values differ (a short form of each) and the keys that one file only has; ``same`` if nothing differs
    outside ``general.`` (names and provenance)."""
    from chat_vpa.e2_qat_gguf import _field, _jsonable

    a = {k for k in stock.fields if not k.startswith("GGUF.")}
    b = {k for k in custom.fields if not k.startswith("GGUF.")}
    differ = {}
    for key in sorted(a & b):
        mine, theirs = _jsonable(_field(custom, key)), _jsonable(_field(stock, key))
        if mine != theirs:
            differ[key] = {"stock": _short(theirs), "custom": _short(mine)}
    behaviour = [k for k in [*differ, *(a ^ b)] if not k.startswith("general.")]
    return {"same": not behaviour, "differ": differ, "only_stock": sorted(a - b), "only_custom": sorted(b - a)}


def survival(base: Path, adapter: Mapping[str, Any], custom: Path, stock: Path, rows: int = 1_024) -> dict[str, Any]:
    """How much of the fine-tune's update reaches the custom file (``docs/e2_qat.md``, 6.13; described, not a gate).
    For every adapted matrix that both files hold: the update delta = (alpha / rank) B A (float32); the bfloat16
    merge's change, (W + delta) in the base's dtype less W; and the files' change, the custom file's dequantised
    tensor less the stock file's (the stock file is Q4_0 of the same base: 4.8). Each change is reported as its
    projection on the update, <change, delta> / <delta, delta> (1 if it carries the update, 0 if it carries none of
    it), and its cosine with the update (how much of the change is the update rather than rounding), with the share
    of weights the merge changed and the shares of the Q4_0 blocks, scales and codes (in blocks whose scale is the
    same) that differ between the files; overall and by projection. An adapted matrix that a file does not hold is
    listed with its update's norm. The files' metadata are compared key by key (``compare_metadata``)."""
    from safetensors import safe_open

    from chat_vpa.e2_qat_gguf import _gguf, architecture, gguf_name, reader, row_chunks

    gguf = _gguf()
    where: dict[str, Path] = {}
    for shard in _shards(base):
        with safe_open(str(shard), "pt") as handle:
            for key in handle.keys():                       # noqa: SIM118 - safe_open has no __iter__
                where[key] = shard
    mine, theirs = reader(custom), reader(stock)
    arch, blocks = architecture(mine)
    tensor_map = gguf.get_tensor_name_map(arch, blocks)
    custom_tensors, stock_tensors = {t.name: t for t in mine.tensors}, {t.name: t for t in theirs.tensors}
    scale = float(adapter["alpha"]) / int(adapter["rank"])
    overall: dict[str, float] = {}
    groups: dict[str, dict[str, float]] = {}
    tensors, skipped = [], []
    keys = set(where)
    for name, factors in adapter["layers"].items():
        delta = scale * (factors["b"].float() @ factors["a"].float())
        key = _checkpoint_key(name, keys)
        target = gguf_name(key, tensor_map)
        if target is None or target not in custom_tensors or target not in stock_tensors:
            skipped.append({"name": name, "delta_norm": float(delta.norm())})
            continue
        ct, st = custom_tensors[target], stock_tensors[target]
        with safe_open(str(where[key]), "pt") as handle:
            weight = handle.get_tensor(key)
        width = int(ct.shape[0])
        weight, delta = weight.reshape(-1, width), delta.reshape(-1, width)
        sums: dict[str, float] = {}
        for (start, made), (_, stocked) in zip(row_chunks(ct, rows), row_chunks(st, rows), strict=True):
            end = start + made.shape[0]
            _add(sums, survival_terms(weight[start:end], delta[start:end], stocked, made))
        if ct.tensor_type.name == "Q4_0" and st.tensor_type.name == "Q4_0":
            _add(sums, block_changes(st.data, ct.data))
        _add(overall, sums)
        _add(groups.setdefault(name.rsplit(".", 1)[-1], {}), sums)
        tensors.append({"name": name, "gguf": target, "type": ct.tensor_type.name, **survival_summary(sums)})
    return {"base": str(base), "custom": str(custom), "stock": str(stock), "matrices": len(tensors),
            "overall": survival_summary(overall),
            "by_projection": {k: survival_summary(v) for k, v in sorted(groups.items())}, "tensors": tensors,
            "skipped": skipped, "metadata": compare_metadata(theirs, mine)}


def _g(x: float | None, digits: int = 3) -> str:
    return "--" if x is None else f"{x:.{digits}f}"


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 2: the custom target", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("data")
    s.add_argument("--base", type=Path, required=True, help="the base checkpoint (its tokenizer)")
    s.add_argument("--stage1", type=Path, required=True, help="Stage 1's run (its rollouts are replayed)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--office", type=int, default=6_000)
    s.add_argument("--replay", type=int, default=6_000)
    s.add_argument("--held-office", type=int, default=64)
    s.add_argument("--held-replay", type=int, default=64)
    s = sub.add_parser("train")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--hours", type=float, default=1.0)
    s.add_argument("--max-epochs", type=float, default=1.0)
    s.add_argument("--timing", type=int, default=None)
    s.add_argument("--timing-from", type=Path, default=None)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--held-out-limit", type=int, default=None)
    s.add_argument("--micro-tokens", type=int, default=8_192)
    s.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    s.add_argument("--device", default="auto")
    s = sub.add_parser("merge")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True, help="the SFT run (its adapter.pt)")
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("quantize")
    s.add_argument("--merged", type=Path, required=True)
    s.add_argument("--like", type=Path, required=True, help="the stock Q4_0 file whose tensor types are copied")
    s.add_argument("--llama", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--keep-intermediate", action="store_true")
    s = sub.add_parser("survival", help="how much of the fine-tune's update reaches the custom file (described)")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True, help="the SFT run (its adapter.pt)")
    s.add_argument("--custom", type=Path, required=True)
    s.add_argument("--stock", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "data":
        build_data(args.base, args.stage1, args.out, args.office, args.replay, args.held_office, args.held_replay)
    elif args.cmd == "train":
        return train(args)
    elif args.cmd == "merge":
        adapter = torch.load(args.run / "adapter.pt", map_location="cpu", weights_only=False)
        info = merge_checkpoint(args.base, adapter, args.out)
        print(f"{args.out}: {info['merged']} matrices merged ({info['dtypes']}), relative change at most "
              f"{info['relative_change_max']:.4f}", flush=True)
    elif args.cmd == "quantize":
        quantize_like(args.merged, args.like, args.llama, args.out, args.threads, args.keep_intermediate)
    elif args.cmd == "survival":
        adapter = torch.load(args.run / "adapter.pt", map_location="cpu", weights_only=False)
        report = survival(args.base, adapter, args.custom, args.stock)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        o = report["overall"]
        print(f"{args.out}: {report['matrices']} matrices ({len(report['skipped'])} not in the files); the update is "
              f"{_g(o['delta_rms_over_weight_rms'], 5)} of the weights (root mean squares); the bfloat16 merge carries "
              f"{_g(o['merge']['projection'])} of it (cosine {_g(o['merge']['cosine'])}), the Q4_0 file against the "
              f"stock file {_g(o['q4_0']['projection'])} (cosine {_g(o['q4_0']['cosine'])}; "
              f"{_g(o['q4_0']['blocks_changed'], 4)} of the blocks differ); metadata the same: "
              f"{report['metadata']['same']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
