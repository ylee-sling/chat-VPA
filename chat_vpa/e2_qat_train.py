# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_train.py -- Stage 1's two arms (``docs/e2_qat.md``, Section 5.3; T4, T5): Google's float assistant trained
on the deployed target's own rollouts against the mirror of Google's Q4_0 file, quantisation-aware at T5's
precision, either sequential (``seq``: E1's A2, unrolled over 4 depths) or one-pass over 4 slots (``onepass``: E1's
A3-0 with the slot vectors added to the last token's embedding).

    python -m chat_vpa.e2_qat_train --arm seq --stage0 RUN0 --rollouts RUN/rollouts --run RUN/train/seq/timing \\
        --timing 30
    python -m chat_vpa.e2_qat_train --arm seq --stage0 RUN0 --rollouts RUN/rollouts --run RUN/train/seq \\
        --hours 3 --timing-from RUN/train/seq/timing

**The target** is the mirror of Google's Q4_0 file (``e2_qat_gguf.mirror_weights``; K0-4 held on it), frozen, in
bfloat16 as E1's trainer runs it (S5, S8), without llama.cpp's activation rules (Stage 0's K0-4 read the mirror with
and without them; D8). **The drafter** starts from Google's float assistant, the one whose loss on the deployed file
Q3 measured (T4: warm-started only from Google's assistants), and trains in float32. Its forward pass is T5's
arithmetic (``quantisation_aware``), every rounding passed straight through in the backward pass:

- every matrix that T5's file stores in F16 has its weight rounded to float16 (a parametrization) and its input
  rounded to float16 (``e2_qat_quant.engine_inputs``: what the CPU backend hands an F16 matrix);
- the token table, which is the output layer (tied), is Q4_0 of its float16 values, as ``convert_hf_to_gguf.py
  --outtype f16`` and ``llama-quantize --token-embedding-type q4_0 ... F16`` make it (the parametrization sits on
  the output layer, so the tie stays one parameter), and the output layer's input is Q8_0 (the CPU's rule for a
  Q4_0 matrix; CUDA's Q8_1 rounds halves away from zero, a difference of the order of one code in a block);
- every one-dimensional weight stays float32, as the file keeps it.

Which matrix is which comes from Google's own T5 file of the float assistant (Stage 0's ``float-t5``), and the
start is checked: before the first step, every weight the forward pass uses must equal that file's dequantised
tensor bit for bit (``start_check``), so that step 0 is the post-training-quantised float assistant that Q3
measured, and the trained drafter's export (``e2_qat_stage1 export``) is what was trained.

**The loss and the curves** are E1's (``e1_train``), with what llama.cpp drafts: the drafter's choice is its best
token over the whole vocabulary (``common/speculative.cpp``; the converter drops the centroid layer), so the cluster
term is off (``cluster_weight=0``) and the held-out curves to read are ``hit_overall_k`` and
``overall_tokens_per_cycle_G``; its sliding layers see llama.cpp's W - 1 keys (``e2_qat_stage0.llama_visibility``).
``seq`` is A2 at 4 depths (G <= 4 in the engine), ``onepass`` A3-0 with 4 slots and ``slot_input=add`` (the code
and the depth vectors start at zero, so every slot starts as the float assistant's depth 1). Everything else is
E1's (S8): AdamW at 1e-4, warm-up over 3%, cosine decay, batches of 16, one seeded order per epoch, the same for
both arms.

**The horizon (T7: 3 hours per arm).** A timing run (``--timing N``) runs N steps in a directory of its own and
writes ``timing.json`` (seconds per step after the first 10, and the held-out evaluation's seconds, *measured*);
the run reads it (``--timing-from``) and takes steps = (``--hours`` x 3600 x 0.9 - 4 evaluations) / seconds per
step, at most ``--max-epochs`` passes over the rollouts (``horizon.json``). A guard ends the run at ``--hours`` x
1.15 hours (the learning rate not yet at zero), evaluates and saves; ``training.json`` says so. The final
checkpoint is the one exported and measured (agreement 3).

**Stage 2** (Section 6.3) continues Stage 1's sequential arm on its custom target: ``--target-gguf`` names the
target's Q4_0 file (its mirror replaces Google's), ``--init`` the drafter to start from (Stage 1's ``train/seq/final``)
and ``--init-mirror`` the mirror of that drafter's exported T5 file, which step 0 must equal bit for bit, as it must
equal Google's T5 file of the float assistant in Stage 1. Everything else is Stage 1's.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from chat_vpa.e1_train import DrafterTrainer, TrainConfig

__all__ = ["ARMS", "GuardedTrainer", "RoundF16", "T5Table", "arm_config", "horizon", "output_rule",
           "quantisation_aware", "start_check", "unquantise"]

ARMS = {"seq": "a2", "onepass": "a3-0"}
TIMED_AFTER = 10
STEP_SHARE = 0.9                       # of the budget, for training steps; the rest for evaluations and saves
EVALUATIONS = 4                        # the held-out curves at the start, a third, two thirds and the end
GUARD = 1.15                           # the run ends at this many times its budget


class RoundF16(nn.Module):
    """A weight as float16 holds it (round to nearest even), the gradient passed straight through."""

    def forward(self, weight: Tensor) -> Tensor:
        return weight + (weight.detach().to(torch.float16).to(weight.dtype) - weight).detach()


class T5Table(nn.Module):
    """T5's token table: Q4_0 of the table's float16 values (``e2_qat_quant.fake_q4_0``), straight through."""

    def forward(self, weight: Tensor) -> Tensor:
        from chat_vpa.e2_qat_quant import fake_q4_0

        return fake_q4_0(RoundF16()(weight))


WEIGHT_RULES = {"F16": RoundF16, "Q4_0": T5Table}


def quantisation_aware(drafter: nn.Module, types: Mapping[str, str]) -> list[str]:
    """Registers T5's weight rounding on every ``nn.Linear`` of ``drafter`` that ``types`` (module name -> the GGML
    type of its weight in T5's file, ``e2_qat_gguf.engine_types``) names as F16 or Q4_0; F32 stays as it is. Returns
    the modules parametrized. The output layer is parametrized, not the token table: they share one parameter."""
    modules = dict(drafter.named_modules())
    done = []
    for name, kind in sorted(types.items()):
        module = modules.get(name)
        if module is None:
            raise ValueError(f"the drafter has no module {name!r}")
        if not isinstance(module, nn.Linear) or kind == "F32":
            continue
        if kind not in WEIGHT_RULES:
            raise ValueError(f"{name} is stored as {kind}; T5 has F16 and the table's Q4_0 only")
        if parametrize.is_parametrized(module, "weight"):
            raise ValueError(f"{name} is parametrized already")
        parametrize.register_parametrization(module, "weight", WEIGHT_RULES[kind]())
        done.append(name)
    return done


def unquantise(drafter: nn.Module) -> None:
    """Removes the parametrizations, keeping the trained float weights (what the export quantises), and checks that
    the output layer is still the token table."""
    for module in drafter.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)
    head, table = getattr(drafter, "lm_head", None), drafter.get_input_embeddings()
    if head is not None and drafter.config.get_text_config().tie_word_embeddings \
            and head.weight is not table.weight:
        raise RuntimeError("the output layer is no longer the token table after the parametrizations came off")


def output_rule(types: Mapping[str, str]) -> str | None:
    """The input rule of the output layer's product (the CPU backend's, by the table's type)."""
    from chat_vpa.e2_qat_quant import activation_rule

    return activation_rule(types["lm_head"]) if "lm_head" in types else None


@contextlib.contextmanager
def t5_arithmetic(drafter: nn.Module, types: Mapping[str, str]) -> Iterator[dict[str, int]]:
    """Inside: the drafter's matrices take their inputs as T5's file hands them (``engine_inputs``), and E1's output
    products (the loss's ``vocab_cross_entropy``, the curves' ``drafter_choices``) take theirs by the table's rule;
    llama.cpp's sliding window throughout."""
    from chat_vpa import e1_train
    from chat_vpa.e2_qat_quant import engine_inputs, quantize_input
    from chat_vpa.e2_qat_stage0 import llama_visibility, output_inputs

    rule = output_rule(types)
    original = e1_train.vocab_cross_entropy

    def cross_entropy(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int) -> Tensor:
        return original(quantize_input(hidden, rule), weight, targets, chunk)

    e1_train.vocab_cross_entropy = cross_entropy
    try:
        with llama_visibility(), output_inputs(rule), engine_inputs(drafter, types) as counts:
            yield counts
    finally:
        e1_train.vocab_cross_entropy = original


@torch.no_grad()
def start_check(drafter: nn.Module, mirrored: nn.Module) -> dict[str, Any]:
    """Every parameter of ``drafter`` as its forward pass uses it (parametrized) against the same parameter of
    ``mirrored`` (the T5 file's dequantised tensors, ``e2_qat_gguf.mirror_drafter``): the names that differ and by
    how much. The token table is compared as the output layer (the only place the drafter uses it: its inputs are
    the target's embeddings); the centroid layer, which the file does not hold, is left out."""
    theirs = dict(mirrored.named_parameters())
    modules = dict(drafter.named_modules())
    head = getattr(drafter, "lm_head", None)
    table = None
    if head is not None:
        table = head.parametrizations.weight.original if parametrize.is_parametrized(head, "weight") else head.weight
    compared, differ = 0, []

    def compare(name: str, used: Tensor, reference: Tensor) -> None:
        nonlocal compared
        compared += 1
        diff = float((used.float() - reference.to(used.device).float()).abs().max())
        if diff != 0.0:
            differ.append({"name": name, "max_abs_diff": diff})

    for name, parameter in drafter.named_parameters():
        clean = name.replace(".parametrizations.weight.original", ".weight")
        if parameter is table or "masked_embedding" in clean or clean not in theirs:
            continue
        owner, _, attribute = clean.rpartition(".")
        compare(clean, getattr(modules[owner] if owner else drafter, attribute), theirs[clean])
    if head is not None:
        compare("lm_head.weight", head.weight, theirs.get("lm_head.weight", theirs["model.embed_tokens.weight"]))
    return {"compared": compared, "differ": differ, "exact": not differ}


def arm_config(arm: str, steps: int, overrides: Mapping[str, Any] | None = None) -> TrainConfig:
    """E1's configuration of an arm, as Stage 1 runs it (module docstring)."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {sorted(ARMS)}")
    base: dict[str, Any] = {"arm": ARMS[arm], "steps": steps, "cluster_weight": 0.0, "depths": 4, "slots": 4,
                            "slot_input": "add", "eval_depths": 4, "eval_every": max(1, math.ceil(steps / 3)),
                            "save_every": 250, "log_every": 20}
    if arm == "seq":
        base["micro_batch"] = 16
    base.update(overrides or {})
    return TrainConfig.from_dict(base)


def horizon(timing: Mapping[str, Any], hours: float, examples: int, batch: int, max_epochs: float,
            evaluations: int = EVALUATIONS) -> dict[str, Any]:
    """The run's steps from a timing run (module docstring): ``evaluations`` held-out evaluations are set aside."""
    if not timing.get("seconds_per_step"):
        raise SystemExit("the timing run measured no step")
    per_step = float(timing["seconds_per_step"])
    evaluation = float(timing.get("evaluation_seconds") or 0.0)
    budget = hours * 3600.0 * STEP_SHARE - evaluations * evaluation
    by_time = max(1, math.floor(budget / per_step))
    by_epochs = max(1, math.ceil(max_epochs * examples / batch))
    steps = min(by_time, by_epochs)
    return {"seconds_per_step": per_step, "evaluation_seconds": evaluation, "hours": hours, "steps_by_time": by_time,
            "steps_by_epochs": by_epochs, "steps": steps, "epochs": steps * batch / max(1, examples),
            "predicted_hours": (steps * per_step + evaluations * evaluation) / 3600.0}


class GuardedTrainer(DrafterTrainer):
    """E1's loop with a guard: it ends once ``deadline`` (``time.monotonic()``) has passed, saving where it is."""

    def __init__(self, *args: Any, deadline: float | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.deadline = deadline
        self.guarded = False
        self.evaluation_seconds: list[float] = []

    def evaluate(self) -> dict[str, float]:
        with parametrize.cached():
            metrics = super().evaluate()
        self.evaluation_seconds.append(metrics["seconds"])
        return metrics

    def fit(self, stop_at: int | None = None) -> None:
        cfg = self.cfg
        end = cfg.steps if stop_at is None else min(stop_at, cfg.steps)
        if self.step == 0 and self.held_out:
            self.log(self.evaluate(), "eval/")
        window: list[dict[str, float]] = []
        while self.step < end:
            begin = time.perf_counter()
            window.append(self.train_step())
            self.step_seconds.append(time.perf_counter() - begin)
            if self.step % cfg.log_every == 0 or self.step == end:
                mean = {k: sum(m.get(k, 0.0) for m in window) / len(window) for k in window[0]}
                rate = len(window) / max(sum(self.step_seconds[-len(window):]), 1e-9)
                extra = {"steps_per_s": rate, "eta_h": (cfg.steps - self.step) / max(rate, 1e-9) / 3600}
                if self.device.type == "cuda":
                    extra["peak_memory_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
                self.log({**mean, **extra}, "train/")
                window = []
            if self.step % cfg.save_every == 0 or self.step == end:
                self.save()
            if self.held_out and (self.step % cfg.eval_every == 0 or self.step == cfg.steps):
                self.log(self.evaluate(), "eval/")
            if self.deadline is not None and time.monotonic() > self.deadline and self.step < end:
                self.guarded = True
                self.save()
                if self.held_out:
                    self.log(self.evaluate(), "eval/")
                print(f"the guard ended the run at step {self.step} of {cfg.steps}", flush=True)
                return


def _types(stage0: Path, start: Path, init: Path | None = None, init_mirror: Path | None = None
           ) -> tuple[dict[str, str], Path, Path]:
    """T5's types of the drafter's matrices, the directory it starts from and the T5 mirror its step 0 must equal:
    by default Google's float assistant and the mirror of Google's T5 file of it (Stage 0's, written to ``start``
    once); with ``init``, that drafter (Stage 2 starts from Stage 1's sequential arm) and ``init_mirror``, the mirror
    of its own T5 export."""
    from chat_vpa.e2_qat_gguf import mirror_drafter

    if init is not None:
        if init_mirror is None or not (init_mirror / "mirror.json").exists():
            raise SystemExit("--init needs --init-mirror: the mirror of the starting drafter's T5 file")
        return json.loads((init_mirror / "mirror.json").read_text())["engine_types"], Path(init), init_mirror
    models = json.loads((stage0 / "models.json").read_text())
    entry = models["drafters"]["float-t5"]
    if not (start / "mirror.json").exists():
        mirror_drafter(entry["hf"], entry["gguf"], start)
    return json.loads((start / "mirror.json").read_text())["engine_types"], Path(entry["hf"]), start


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 1: the QAT arms", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--stage0", type=Path, required=True, help="Stage 0's run (models.json)")
    p.add_argument("--rollouts", type=Path, required=True, help="e2_qat_rollouts' directory (train/, heldout/)")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--start", type=Path, default=None, help="where the float assistant's T5 mirror is written "
                                                            "(default RUN/start)")
    p.add_argument("--init", type=Path, default=None, help="the drafter to start from (default: Google's float "
                                                           "assistant)")
    p.add_argument("--init-mirror", type=Path, default=None, help="the mirror of --init's T5 file (its step 0)")
    p.add_argument("--target-gguf", type=Path, default=None, help="the deployed target (default: Stage 0's QAT "
                                                                 "Q4_0 file)")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--max-epochs", type=float, default=4.0)
    p.add_argument("--timing", type=int, default=None, help="the timing run: this many steps, then timing.json")
    p.add_argument("--timing-from", type=Path, default=None, help="a timing run's directory (its timing.json)")
    p.add_argument("--steps", type=int, default=None, help="the horizon, instead of a timing run's (dry runs)")
    p.add_argument("--limit", type=int, default=None, help="the first N training rollouts only")
    p.add_argument("--held-out-limit", type=int, default=None)
    p.add_argument("--target-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--device", default="auto")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override a TrainConfig field")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e1_train import _overrides, build_module, fingerprint, prepare, save_final, timing
    from chat_vpa.e2_qat_gguf import mirror_weights
    from chat_vpa.runtime import MetricLogger, load_checkpoint
    from chat_vpa.train_e0 import EpochStream

    args = parse_args(argv)
    device = resolve_device(args.device)
    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    records, dropped = prepare(read_rollouts(args.rollouts / "train", args.limit))
    if not records:
        raise SystemExit(f"no usable rollout under {args.rollouts / 'train'}")
    held_out, _ = prepare(read_rollouts(args.rollouts / "heldout", args.held_out_limit))
    chunks = sorted(p for p in (args.rollouts / "train").glob("chunk-*.jsonl") if p.with_suffix(".json").exists())
    batch = int(TrainConfig().batch)
    if args.timing is not None:
        plan = {"steps": max(args.timing, 1000), "timing_run": True}
    elif args.steps is not None:
        plan = {"steps": args.steps, "given": True}
    else:
        if args.timing_from is None or not (args.timing_from / "timing.json").exists():
            raise SystemExit("the run needs a timing run's timing.json (--timing-from) or --steps")
        plan = horizon(json.loads((args.timing_from / "timing.json").read_text()), args.hours, len(records), batch,
                       args.max_epochs)
    cfg = _overrides(arm_config(args.arm, int(plan["steps"])), args.set).finish(len(records))
    payload = load_checkpoint(run / "last.pt", map_location="cpu") if (run / "last.pt").exists() else None
    if payload is not None and TrainConfig.from_dict(payload["config"]) != cfg:
        raise SystemExit(f"{run} holds a run with another configuration: {payload['config']} against {cfg}")
    types, source, mirrored_dir = _types(args.stage0, args.start or run / "start", args.init, args.init_mirror)
    models = json.loads((args.stage0 / "models.json").read_text())
    target_file = str(args.target_gguf or models["targets"]["qat"])
    target, tokenizer = load_target(models["hf_target"], args.target_dtype, torch.device("cpu"))
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    mirror = mirror_weights(target, target_file)
    target = target.to(device)
    drafter = Gemma4AssistantForCausalLM.from_pretrained(str(source), dtype=torch.float32).to(device)
    parametrized = quantisation_aware(drafter, types)
    reference = Gemma4AssistantForCausalLM.from_pretrained(str(mirrored_dir), dtype=torch.float32).to(device)
    check = start_check(drafter, reference)
    del reference
    if payload is None and not check["exact"]:
        raise SystemExit(f"step 0 is not the T5 file of the drafter it starts from: {check['differ'][:5]}")
    module = build_module(cfg, target, tokenizer, drafter, source, device)
    stream = EpochStream(records, cfg.seed, payload["stream"] if payload else None)
    logger = MetricLogger(run, enabled=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    started = time.monotonic()
    deadline = None if args.timing is not None else started + args.hours * GUARD * 3600.0
    trainer = GuardedTrainer(cfg, target, module, drafter, stream, pad_id, run, device, held_out, logger,
                             deadline=deadline)
    environment_note = (f"{args.target_dtype} mirror of {Path(target_file).name}, fp32 drafter at T5 (fake "
                        "quantisation)")
    if payload is not None:
        trainer.restore(payload)
        print(f"resumed {run} at step {trainer.step}", flush=True)
    else:
        trained = sum(p.numel() for p in trainer.parameters)
        with open(run / "config.json", "w", encoding="utf-8") as handle:
            json.dump({"config": cfg.to_dict(), "arm": args.arm, "plan": plan, "stage0": str(args.stage0),
                       "target": target_file, "assistant": str(source), "start_mirror": str(mirrored_dir),
                       "types": types,
                       "parametrized": parametrized, "start_check": check,
                       "mirror": {k: v for k, v in mirror.items() if k != "mapped"},
                       "rollouts": str(args.rollouts), "rollouts_used": len(records), "rollouts_dropped": dropped,
                       "rollouts_fingerprint": fingerprint(chunks), "held_out_used": len(held_out),
                       "trained_parameters": trained, "environment": environment(device, environment_note)},
                      handle, indent=2)
        print(f"{args.arm} ({cfg.arm}): {trained / 1e6:.1f}M trained parameters, {len(records)} rollouts "
              f"({dropped} dropped), {cfg.steps} steps of {cfg.batch}; {len(parametrized)} matrices at T5, step 0 "
              f"{'is' if check['exact'] else 'is NOT'} T5's file ({check['compared']} weights compared)", flush=True)
    with t5_arithmetic(drafter, types):
        trainer.fit(args.timing)
        if args.timing is not None:
            summary = timing(trainer, TIMED_AFTER)
            summary["evaluation_seconds"] = trainer.evaluation_seconds[0] if trainer.evaluation_seconds else None
            summary.update({"environment": environment(device, environment_note), "arm": args.arm,
                            "what": "seconds per step after the first 10 and one held-out evaluation, measured"})
            with open(run / "timing.json", "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)
            print(f"timing: {summary['seconds_per_step'] or 0:.3f} s per step, an evaluation "
                  f"{summary['evaluation_seconds'] or 0:.0f} s (measured)", flush=True)
            logger.close()
            return 0
    if trainer.step < cfg.steps and not trainer.guarded:
        logger.close()
        return 0
    unquantise(drafter)
    out = save_final(trainer, source, run / "final")
    note = json.loads((out / "training.json").read_text())
    note.update({"stage1_arm": args.arm, "guarded": trainer.guarded, "horizon": plan,
                 "hours": (time.monotonic() - started) / 3600.0, "t5_types": types})
    (out / "training.json").write_text(json.dumps(note, indent=2))
    print(f"saved {out} at step {trainer.step} of {cfg.steps}" + (" (ended by the guard)" if trainer.guarded else ""),
          flush=True)
    logger.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
