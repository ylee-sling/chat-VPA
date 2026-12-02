# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e1_gap.py -- why the calibrated copies draft so little in LiteRT-LM (docs/e1.md, Section 11.18). The static
simulation of Section 11.17 keeps about two thirds of A1's and A2's accepted drafts (V2), yet in the engine their
calibrated copies accept about a tenth of what Google's drafter accepts there (V3), while Google's own drafter accepts
more in the engine than the simulation gives it.

    python -m chat_vpa.e1_gap fold --drafter DIR --out DIR
    python -m chat_vpa.e1_gap calibrate --model IT --ranges RANGES --rollouts DIR --drafter LABEL=DIR --out DIR
    python -m chat_vpa.e1_gap count --model IT --table TABLE --prompts P --ranges RANGES --litert DIR --a1 DIR \\
        --a2 DIR --a1-own FILE --a2-own FILE --a1-fold DIR --a2-fold DIR --a1-fold-own FILE --a2-fold-own FILE \\
        --out DIR
    LITERT_PY -m chat_vpa.e1_gap engine --model FILE --prompts P --limit 50 --reference SAMPLES --out DIR
    python -m chat_vpa.e1_gap read --count DIR --speed ENGINE_JSON --engine TAG=DIR ... --out DIR

**Q5, the query's position** (*reported* by the sources). Transformers 5.21's candidate generator for Gemma 4's
drafter (``SinglePositionMultiTokenCandidateGenerator``) calls the drafter with ``position_ids`` the position q of the
token whose embedding it hands it (``input_ids.shape[1] - 1``). LiteRT-LM 0.20.0 calls it one position earlier:
``LlmLiteRtMtpDrafter::Draft`` prepares the drafter's ``input_pos``, its masks and its cache parameter with
``PrepareDrafterInputBuffers(position - 1, ...)``, and ``position`` is where the verifier then takes that token
(``Verify(position, token_id, ...)``; v0.20.0, ``runtime/executor/llm_litert_mtp_drafter.cc``). Both hand it the
target's keys of every position before q in the full-attention layers. In the sliding ones the trainer's mask
(``e1_train.visibility``, Transformers' first cycle) holds the W + 1 keys before q, and LiteRT-LM's ring-buffer
decode mask at q - 1 the W keys before q. So a drafter trained in Transformers' loop drafts in the engine with every
relative distance of its rotary attention one shorter than it was trained with.

**Conventions** (``convention``): how a runtime's loop hands the drafter its query's position, its sliding window and
its keys and values, simulated by a pre-hook on the drafter's text model (``Convention.install``), so that every
caller of ``e1_train.drafter_hidden`` (the counts, the calibration) computes as that runtime does:

    transformers   as e1_train computes: the query at q, the W + 1 sliding keys before q, float keys and values
    lt             LiteRT-LM's loop: the query's position q - 1, the W sliding keys before q
    lt+kv          and the keys and values of the target's two KV-storing layers in 8 bits with the scales that
                   the file's drafter graph fixes for its cache inputs (symmetric, zero point 0): the engine's cache

**The fold** (``fold_queries``): each layer's query projection W_q replaced, head by head, by D^-1 R D W_q, where R
turns a query by one position (the layer's own rotary embedding in Transformers, at 1 over at 0) and D is the query
norm's weight. At the position q - 1 the folded drafter's query is then its query at q times one positive factor
per query, rms(z) / rms(D^-1 R D z) with z the query's projection; exactly its query where the norm's weight is equal
on the two halves that the rotation mixes. The keys and values are the target's and are not touched.

**The engine's counters** (``engine``; LiteRT-LM's environment, no torch). The drafter counts the tokens it drafted
and those the verifier accepted, and logs their ratio at INFO when it is destroyed ("MTP Drafter - Success rate";
v0.20.0's ``~LlmLiteRtMtpDrafter``). With the runtime's log at INFO and the process's standard error written to a
file, each prompt runs in an engine of its own (speculative decoding on, lenience 0, the sampler at top-k 1, as
``e1_litert``), so that each prompt has its own rate r. A round drafts 3 tokens (the file's ``verify`` signature
takes 4 positions, 11.7) and emits its accepted drafts and one token more; the first decode after a prefill emits
one token before its round; so the responses of an engine with n prompts and T decoded tokens in all took
R = (T - n) / (1 + 3 r) rounds and accepted A = 3 r R drafts (integers, up to the log's six digits; the runtime
counts every token of a round, a stop token's included). Nothing is timed: INFO logging slows the runtime.

**The rollback** (``recount``; Section 11.20). That accounting misses one thing the runtime does (v0.20.0's
``tasks.cc``): a round that emits tokens after its stop token, or beyond the turn's budget, has them rolled back
(``SetCurrentStep``), so T, the runtime's decode count, no longer holds them, while the drafter's counters still
count that round in full. So T = n + R + A - D, where D is what the conversations' last rounds rolled back: per
conversation at most that round's accepted drafts (3 at most), or the whole round (4 at most) when the response is
its first token alone. ``rolled_back`` tries every D and the rounds about (T - n + D) / (1 + 3 r), and keeps the
(R, A, D) whose rate A / (3 R), printed as the runtime prints it (six significant digits), is the logged one. If
none is, the engine is not identified (its residual is set to 1, and nothing of the run is read). More than one can
be only where the rate is 1/6, 1/3 or 2/3 exactly (A / R = 1/2, 1 or 2, so that (R, A) and (R + dR, A + dA) with
dR + dA = dD share it): they share the accepted drafts per round, and the one with the fewest tokens rolled back is
taken, the other beside it.

**The rules** W1 to W4 (Section 11.18) are read by ``read``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chat_vpa.e1_common import file_sha256, read_prompts, write_json

__all__ = ["CONVENTIONS", "Convention", "PAIRS", "PLAN", "convention", "engine_summary", "fold_queries",
           "kv_scales", "parse_engine_log", "read", "recount", "render_read", "rolled_back", "rotation",
           "rounds_and_accepted", "write_folded"]

CONVENTIONS = ("transformers", "lt", "lt+kv")
DRAFTS_PER_ROUND = 3            # the file's verify signature takes 4 positions (Section 11.7): 3 drafts a round
G = DRAFTS_PER_ROUND            # the counts' G that the engine's rounds are read beside
KV_INPUT = re.compile(r"kv_cache_([kv])_(\d+)")

# The rules' bounds (Section 11.18).
W1_TOLERANCE = 0.1              # accepted drafts per round: the counters against 11.17's speed reading
W1_CONTROL = 0.02               # the control's accepted drafts per round, at most
W2_COSTS = 0.5                  # share kept at the engine's position, interval at or below: it costs at least half
W2_NOTHING = 0.9                # interval at or above: it costs nothing that matters
W2C_FACTOR = 1.5                # the engine's accepted drafts within this factor of the simulation's: reproduced
KV_CONTROL = 0.5                # the LiteRT drafter must keep this much under the simulated cache (interval low)
W3_RESTORES = 0.9               # the folded drafter at q - 1 over the drafter at q, interval at or above: restored
W4_MOST = 2.0                   # a folded copy's accepted drafts over the calibrated copy's, interval at or above
RESIDUAL_LIMIT = 0.05           # an engine's rounds and accepted drafts must come out this close to integers


# ---------------------------------------------------------------------------------------------
# Conventions: what a runtime's loop hands the drafter
# ---------------------------------------------------------------------------------------------

def _int8(x: Any, scale: float) -> tuple[Any, Any]:
    """``x`` as a symmetric 8-bit tensor of this scale holds it (``e1_static.fake_quantise`` at zero point 0), and
    which values were clipped."""
    import torch

    from chat_vpa.e1_static import fake_quantise

    steps = torch.round(x.detach().to(torch.float32) / float(scale))
    return fake_quantise(x, float(scale), 0), (steps > 127) | (steps < -128)


def _litert_window(mask: Any, positions: Any, window: int) -> Any:
    """A sliding-attention mask ``[B, 1, Q, K]`` (booleans, or additive floats) with every key more than ``window``
    before its query's q dropped: LiteRT-LM's decode mask at q - 1 holds the W keys q - W .. q - 1."""
    import torch

    keys = torch.arange(mask.shape[-1], device=mask.device)
    keep = keys[None, None, None, :] >= (positions[:, None, :, None] - int(window))
    if mask.dtype == torch.bool:
        return mask & keep
    return mask.masked_fill(~keep, torch.finfo(mask.dtype).min)


def _visible(mask: Any) -> Any:
    """``[B, K]``: the keys that some query of the row may attend to (a full-attention mask ``[B, 1, Q, K]``)."""
    import torch

    allowed = mask if mask.dtype == torch.bool else mask == 0
    return allowed.any(dim=2)[:, 0]


@dataclass
class Convention:
    """How a runtime's loop hands the drafter its inputs (module docstring). ``kv`` maps a layer type to the
    scales of its keys (``k``) and values (``v``); ``stats`` collects, per layer type and side, what the 8-bit cache
    does to the keys and values that some query attends to."""

    name: str
    query_offset: int = 0
    litert_window: bool = False
    kv: dict[str, dict[str, float]] | None = None
    stats: dict[str, dict[str, float]] = field(default_factory=dict)

    def install(self, drafter: Any) -> Any:
        """A forward pre-hook on the drafter's text model that hands it what this runtime hands it; ``remove()`` on
        the returned handle takes it off. The caller's tensors and dictionaries are not changed in place, and what
        one batch's call computes is kept for the next depth's call with the same inputs."""
        text = drafter.config.get_text_config()
        window = getattr(text, "sliding_window", None)
        cache: dict[str, tuple[Any, ...]] = {}

        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
            kwargs = dict(kwargs)
            positions = kwargs.get("position_ids")
            masks = kwargs.get("attention_mask")
            if positions is None:
                raise ValueError("the drafter was called without position_ids")
            if self.litert_window and window and isinstance(masks, dict) and masks.get("sliding_attention") is not None:
                hit = cache.get("mask")
                if hit is None or hit[0] is not masks or hit[1] is not positions:
                    narrowed = dict(masks)
                    narrowed["sliding_attention"] = _litert_window(masks["sliding_attention"], positions, int(window))
                    hit = cache["mask"] = (masks, positions, narrowed)
                kwargs["attention_mask"] = hit[2]
            if self.query_offset:
                kwargs["position_ids"] = positions + int(self.query_offset)
            if self.kv is not None:
                states = kwargs.get("shared_kv_states")
                hit = cache.get("kv")
                if hit is None or hit[0] is not states:
                    full = masks.get("full_attention") if isinstance(masks, dict) else None
                    hit = cache["kv"] = (states, self._quantise(states, None if full is None else _visible(full)))
                kwargs["shared_kv_states"] = hit[1]
            return args, kwargs

        return drafter.model.register_forward_pre_hook(hook, with_kwargs=True)

    def _quantise(self, states: dict[str, tuple[Any, Any]], visible: Any) -> dict[str, tuple[Any, Any]]:
        import torch

        out = {}
        for layer_type, pair in states.items():
            scales = (self.kv or {}).get(layer_type)
            if scales is None:
                raise ValueError(f"no 8-bit scales for the {layer_type} keys and values")
            held = []
            for side, x in zip(("k", "v"), pair, strict=True):
                quantised, clipped = _int8(x, scales[side])
                if visible is not None and visible.shape[-1] == x.shape[2]:
                    weight = visible[:, None, :, None].to(torch.float32).expand(x.shape)
                else:
                    weight = torch.ones(x.shape, dtype=torch.float32, device=x.device)
                values = x.detach().to(torch.float32)
                error = quantised.to(torch.float32) - values
                s = self.stats.setdefault(f"{layer_type} {side}", {"scale": float(scales[side]), "values": 0.0,
                                                                   "clipped": 0.0, "sse": 0.0, "ssv": 0.0,
                                                                   "max_abs": 0.0})
                s["values"] += float(weight.sum())
                s["clipped"] += float((clipped.to(torch.float32) * weight).sum())
                s["sse"] += float((error.square() * weight).sum())
                s["ssv"] += float((values.square() * weight).sum())
                s["max_abs"] = max(s["max_abs"], float((values.abs() * weight).max()))
                held.append(quantised)
            out[layer_type] = (held[0], held[1])
        return out

    def report(self) -> dict[str, Any]:
        """What the convention is, and per layer type and side of the cache: the values some query attends to, the
        share clipped, the relative error, the largest magnitude and what the scale holds (127 steps)."""
        sides = {key: {"scale": s["scale"], "range": 127 * s["scale"], "values": int(s["values"]),
                       "clipped": s["clipped"] / s["values"] if s["values"] else None,
                       "relative_error": math.sqrt(s["sse"] / s["ssv"]) if s["ssv"] else None,
                       "max_abs": s["max_abs"]} for key, s in sorted(self.stats.items())}
        return {"name": self.name, "query_offset": self.query_offset, "litert_window": self.litert_window,
                "kv": sides or None}


def convention(name: str, kv: dict[str, dict[str, float]] | None = None) -> Convention:
    """The convention of a name of ``CONVENTIONS``; ``lt+kv`` needs ``kv`` (``kv_scales``)."""
    if name == "transformers":
        return Convention(name)
    if name == "lt":
        return Convention(name, query_offset=-1, litert_window=True)
    if name == "lt+kv":
        if not kv:
            raise ValueError("the convention lt+kv needs the scales of the file's cache inputs (kv_scales)")
        return Convention(name, query_offset=-1, litert_window=True, kv=kv)
    raise ValueError(f"unknown convention {name!r} (one of {', '.join(CONVENTIONS)})")


def kv_scales(ranges: dict[str, Any], layer_types: Sequence[str]) -> dict[str, dict[str, float]]:
    """The scales of the drafter graph's cache inputs (a ranges file's ``inputs``, ``e1_p3_route ranges``), by the
    target's layer type: ``kv_cache_k_13`` is the keys of the target's layer 13. Each must be 8-bit with one scale
    and zero point 0, the same wherever the graph names it, and both sides of both layer types must be there."""
    found: dict[str, dict[str, float]] = {}
    for x in ranges.get("inputs", []):
        match = KV_INPUT.search(str(x.get("name", "")))
        if not match:
            continue
        side, layer = match.group(1), int(match.group(2))
        if layer >= len(layer_types):
            raise ValueError(f"{x['name']}: the target has {len(layer_types)} layers")
        scale, zero = x.get("scale") or [], x.get("zero_point") or []
        if str(x.get("type")).upper() != "INT8" or len(scale) != 1 or any(int(z) != 0 for z in zero):
            raise ValueError(f"{x['name']}: not an 8-bit tensor with one scale and zero point 0 ({x})")
        slot = found.setdefault(layer_types[layer], {})
        if side in slot and not math.isclose(slot[side], float(scale[0]), rel_tol=0, abs_tol=0):
            raise ValueError(f"{x['name']}: the graph gives this cache input two scales")
        slot[side] = float(scale[0])
    missing = [f"{t} {s}" for t in ("full_attention", "sliding_attention") for s in ("k", "v")
               if s not in found.get(t, {})]
    if missing:
        raise ValueError("the ranges file gives no scale for the cache inputs " + ", ".join(missing))
    return found


# ---------------------------------------------------------------------------------------------
# The fold
# ---------------------------------------------------------------------------------------------

def rotation(drafter: Any, layer_type: str, head_dim: int, offset: int) -> Any:
    """``[head_dim, head_dim]`` (float64, on column vectors): what the drafter's rotary embedding of ``layer_type``
    does to a query between the positions 0 and ``offset`` (its matrix at ``offset`` over its matrix at 0, both
    from Transformers' own ``apply_rotary_pos_emb``)."""
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    rotary = drafter.model.rotary_emb
    probe = torch.zeros(1, 1, head_dim, dtype=torch.float32)
    eye = torch.eye(head_dim, dtype=torch.float32)[None, :, None, :]

    def matrix(position: int) -> Any:
        cos, sin = rotary(probe, torch.tensor([[int(position)]]), layer_type)
        if cos.shape[-1] != head_dim:
            raise ValueError(f"the {layer_type} rotary embedding gives {cos.shape[-1]} dimensions, not {head_dim}")
        rows = apply_rotary_pos_emb(eye, cos.to(torch.float32), sin.to(torch.float32), unsqueeze_dim=2)[0, :, 0, :]
        return rows.T.to(torch.float64)

    return torch.linalg.solve(matrix(0), matrix(offset))


def fold_queries(drafter: Any, offset: int = 1) -> list[dict[str, Any]]:
    """Fold ``offset`` positions into every layer's query projection in place (module docstring), and per layer
    what the fold is: its type, the largest angle it turns a pair by, the most unequal pair of the query norm's
    weight among the pairs it turns, whether it is exact (equal weights on every turned pair), and the mean of
    ||D^-1 R D z||^2 / ||z||^2 over z of every direction (1 where it is exact)."""
    import torch

    report = []
    with torch.no_grad():
        for index, layer in enumerate(drafter.model.layers):
            attention = layer.self_attn
            head_dim = int(attention.head_dim)
            weight = attention.q_proj.weight
            gamma = attention.q_norm.weight.detach().to(torch.float64)
            if bool((gamma.abs() < 1e-12).any()):
                raise ValueError(f"layer {index}: its query norm has a zero weight, which the fold divides by")
            turn = rotation(drafter, attention.layer_type, head_dim, offset)
            mix = turn * gamma[None, :] / gamma[:, None]                      # D^-1 R D
            values = weight.detach().to(torch.float64)
            heads = values.shape[0] // head_dim
            folded = torch.einsum("ij,hjk->hik", mix, values.reshape(heads, head_dim, -1)).reshape(values.shape)
            weight.copy_(folded.to(weight.dtype))
            angles = torch.arccos(torch.clamp(torch.diagonal(turn), -1.0, 1.0))
            half = head_dim // 2
            turned = angles[:half] > 1e-9
            ratio = (gamma[:half] / gamma[half:]).abs().log().abs()
            worst = float(ratio[turned].max()) if bool(turned.any()) else 0.0
            report.append({"layer": index, "layer_type": attention.layer_type, "head_dim": head_dim, "heads": heads,
                           "largest_angle": float(angles.max()), "turned_pairs": int(turned.sum()),
                           "most_unequal_pair": math.exp(worst), "exact": worst < 1e-9,
                           "mean_norm_ratio": float(torch.trace(mix.T @ mix)) / head_dim})
    return report


def write_folded(source: Path, out: Path, offset: int = 1) -> dict[str, Any]:
    """``source``'s drafter folded (``fold_queries``) as a directory: ``source``'s files, and its one safetensors
    file with every query projection replaced (float32) and every other tensor as it was, byte for byte."""
    import torch
    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.e1_p3_route import read_safetensors_raw, replace_tensors, write_safetensors

    files = sorted(Path(source).glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"{source} holds {len(files)} safetensors files; the fold writes into one")
    drafter = Gemma4AssistantForCausalLM.from_pretrained(str(source), dtype=torch.float32).eval()
    layers = fold_queries(drafter, offset)
    state = {f"model.layers.{i}.self_attn.q_proj.weight": layer.self_attn.q_proj.weight.detach().numpy()
             for i, layer in enumerate(drafter.model.layers)}
    metadata, tensors = read_safetensors_raw(files[0])
    tensors, replaced, kept = replace_tensors(tensors, state)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(source).iterdir()):
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copyfile(path, out / path.name)
    write_safetensors(out / files[0].name, tensors, metadata)
    result = {"what": "a drafter with its query projections turned by one position (docs/e1.md, Section 11.18)",
              "source": str(source), "offset": offset, "layers": layers, "replaced": replaced,
              "kept": [k["name"] for k in kept]}
    write_json(out / "fold.json", result)
    return result


def render_fold(result: dict[str, Any]) -> str:
    lines = [f"# The fold of `{result['source']}` by {result['offset']} position(s) (docs/e1.md, Section 11.18)", "",
             "| layer | type | head size | pairs turned | largest angle | most unequal pair of the norm | exact | "
             "mean norm ratio |", "|---|---|---|---|---|---|---|---|"]
    for x in result["layers"]:
        lines.append(f"| {x['layer']} | {x['layer_type']} | {x['head_dim']} | {x['turned_pairs']} | "
                     f"{x['largest_angle']:.4f} | {x['most_unequal_pair']:.4f} | {'yes' if x['exact'] else 'no'} | "
                     f"{x['mean_norm_ratio']:.4f} |")
    lines += ["", f"Replaced: {len(result['replaced'])} query projections; every other tensor as the source holds it."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The counts of W2 and W3
# ---------------------------------------------------------------------------------------------

# (label, drafter, ranges, convention): the drafters are the count command's --litert, --a1, --a2, --a1-fold and
# --a2-fold; the ranges "file" (the file's own, --ranges) and the drafters' own (--a1-own, ...).
PLAN = (
    ("litert", "litert", None, "transformers"),
    ("litert@lt", "litert", None, "lt"),
    ("a1-held", "a1", None, "transformers"),
    ("a1-held@lt", "a1", None, "lt"),
    ("a2-held", "a2", None, "transformers"),
    ("a2-held@lt", "a2", None, "lt"),
    ("litert+file", "litert", "file", "transformers"),
    ("litert+file@lt", "litert", "file", "lt"),
    ("litert+file@lt+kv", "litert", "file", "lt+kv"),
    ("a1-held+own", "a1", "a1-own", "transformers"),
    ("a1-held+own@lt", "a1", "a1-own", "lt"),
    ("a1-held+own@lt+kv", "a1", "a1-own", "lt+kv"),
    ("a2-held+own", "a2", "a2-own", "transformers"),
    ("a2-held+own@lt", "a2", "a2-own", "lt"),
    ("a2-held+own@lt+kv", "a2", "a2-own", "lt+kv"),
    ("a1-fold@lt", "a1-fold", None, "lt"),
    ("a2-fold@lt", "a2-fold", None, "lt"),
    ("a1-fold+own@lt+kv", "a1-fold", "a1-fold-own", "lt+kv"),
    ("a2-fold+own@lt+kv", "a2-fold", "a2-fold-own", "lt+kv"),
)

# (later, earlier): the comparisons the report gives, each with the share of the earlier one's accepted drafts per
# cycle that the later one keeps.
PAIRS = (
    ("litert@lt", "litert"), ("a1-held@lt", "a1-held"), ("a2-held@lt", "a2-held"),                  # W2, float
    ("litert+file@lt", "litert+file"), ("a1-held+own@lt", "a1-held+own"),                          # W2, static
    ("a2-held+own@lt", "a2-held+own"),
    ("litert+file@lt+kv", "litert+file@lt"), ("a1-held+own@lt+kv", "a1-held+own@lt"),              # the cache
    ("a2-held+own@lt+kv", "a2-held+own@lt"),
    ("litert+file@lt+kv", "litert+file"), ("a1-held+own@lt+kv", "a1-held+own"),                    # both
    ("a2-held+own@lt+kv", "a2-held+own"),
    ("litert+file", "litert"), ("a1-held+own", "a1-held"), ("a2-held+own", "a2-held"),             # 11.17 at G = 3
    ("a1-fold@lt", "a1-held"), ("a2-fold@lt", "a2-held"),                                          # W3
    ("a1-fold+own@lt+kv", "a1-held+own"), ("a2-fold+own@lt+kv", "a2-held+own"),
    ("a1-held+own", "litert+file"), ("a2-held+own", "litert+file"),                                # shares of
    ("a1-held+own@lt+kv", "litert+file@lt+kv"), ("a2-held+own@lt+kv", "litert+file@lt+kv"),        # Google's
    ("a1-fold+own@lt+kv", "litert+file@lt+kv"), ("a2-fold+own@lt+kv", "litert+file@lt+kv"),
)

# What each simulation is read beside in the engine (W2c): the count's label and the engine run's tag.
ENGINE_OF = (("litert+file@lt+kv", "google"), ("a1-held+own@lt+kv", "a1-cal"), ("a2-held+own@lt+kv", "a2-cal"),
             ("a1-fold+own@lt+kv", "a1-fold"), ("a2-fold+own@lt+kv", "a2-fold"))
# Where the simulated cache fails its control (the LiteRT drafter loses more than half under it): without the cache.
ENGINE_OF_WITHOUT_CACHE = (("litert+file@lt", "google"), ("a1-held+own@lt", "a1-cal"), ("a2-held+own@lt", "a2-cal"))
BEFORE_OF = (("litert+file", "google"), ("a1-held+own", "a1-cal"), ("a2-held+own", "a2-cal"))


def count(args: argparse.Namespace) -> dict[str, Any]:
    """The registered counts (``PLAN``) along the table's continuations, whole vocabulary, with the comparisons
    of ``PAIRS``; an entry whose drafter or ranges are not given is not counted."""
    import json as _json

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target
    from chat_vpa.e1_count import compare, continuations, count_drafter
    from chat_vpa.e1_static import read_ranges
    from chat_vpa.e1_train import prepare

    drafters = {"litert": args.litert, "a1": args.a1, "a2": args.a2, "a1-fold": args.a1_fold,
                "a2-fold": args.a2_fold}
    file_ranges = read_ranges(args.ranges)
    ranges = {"file": file_ranges, **{key: read_ranges(path) for key, path in
                                      (("a1-own", args.a1_own), ("a2-own", args.a2_own),
                                       ("a1-fold-own", args.a1_fold_own), ("a2-fold-own", args.a2_fold_own))
                                      if path is not None}}
    paths = {"file": str(args.ranges), "a1-own": args.a1_own, "a2-own": args.a2_own,
             "a1-fold-own": args.a1_fold_own, "a2-fold-own": args.a2_fold_own}
    device = resolve_device(args.device)
    summary = _json.loads((args.table / "summary.json").read_text(encoding="utf-8"))
    dtype = args.dtype or summary["environment"]["dtype"]
    target, tokenizer = load_target(args.model, dtype, device)
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    scales = kv_scales(file_ranges, target.config.get_text_config().layer_types)
    records, summary = continuations(args.table, args.prompts, tokenizer)
    examples, dropped = prepare(records)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    lengths = sorted(set(args.lengths))
    counts: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for label, drafter, ranges_key, name in PLAN:
        path = drafters[drafter]
        if path is None or (ranges_key is not None and ranges_key not in ranges):
            skipped[label] = "its drafter or ranges were not given"
            continue
        static = None if ranges_key is None else {"name": label, "path": str(paths[ranges_key]),
                                                  "modules": ranges[ranges_key]["modules"]}
        counts[label] = count_drafter(target, path, dtype, device, examples, lengths, args.batch_size, pad_id,
                                      static=static, convention=convention(name, scales if name == "lt+kv" else None))
        counts[label]["plan"] = {"drafter": drafter, "ranges": ranges_key, "convention": name}
        point = counts[label]["whole_vocabulary"]["tokens_per_cycle"]
        print(f"  {label}: " + ", ".join(f"G={g} {v:.3f}" for g, v in point.items()), file=sys.stderr, flush=True)
    return {"what": "the counts of W2 and W3 along the development prompts' continuations (docs/e1.md, Section "
                    "11.18): whole vocabulary, counted, not timed",
            "table": str(args.table), "table_environment": summary["environment"], "prompts_file": str(args.prompts),
            "prompts_sha256": file_sha256(args.prompts), "model": str(args.model),
            "environment": environment(device, dtype), "prompts": len(examples), "dropped": dropped,
            "tokens": sum(len(e["ids"]) - e["start"] - 1 for e in examples), "kv_scales": scales,
            "drafters": counts, "skipped": skipped,
            "comparisons_whole_vocabulary": compare(counts, whole_vocabulary=True, pairs=list(PAIRS))}


def render_count(result: dict[str, Any]) -> str:
    counts = result["drafters"]
    lengths = sorted({int(g) for c in counts.values() for g in c["whole_vocabulary"]["tokens_per_cycle"]})
    env = result["environment"]
    lines = ["# The engine's position, cache and the fold, counted (docs/e1.md, Section 11.18)", "",
             f"Continuations: the `ar` responses of `{result['table']}` ({result['prompts']} prompts, "
             f"{result['tokens']} tokens counted after the first of each). The target's pass in {env['dtype']} on "
             f"{env.get('gpu') or env['device']}; each draft the drafter's best token over the whole vocabulary. "
             "`@lt`: LiteRT-LM's loop (the query at q - 1, W sliding keys); `+kv`: the target's cache in 8 bits with "
             "the file's scales; `+file`, `+own`: the static 8-bit activations of the file's ranges or the "
             "drafter's own (11.17). Counted, not timed.", "",
             "| drafter | " + " | ".join(f"G = {g}" for g in lengths) + " | hit rate by depth |",
             "|---|" + "---|" * len(lengths) + "---|"]
    for label, c in counts.items():
        w = c["whole_vocabulary"]
        cells = " | ".join(f"{w['tokens_per_cycle'][str(g)]:.3f}" if str(g) in w["tokens_per_cycle"] else "--"
                           for g in lengths)
        hits = ", ".join("--" if h is None else f"{h:.3f}" for h in w["hit"])
        lines.append(f"| {label} | {cells} | {hits} |")
    for label, why in result.get("skipped", {}).items():
        lines.append(f"| {label} | " + " | ".join("--" for _ in lengths) + f" | not counted: {why} |")
    lines += ["", "| later - earlier | G | tokens per cycle | which way | accepted drafts kept |",
              "|---|---|---|---|---|"]
    for x in result["comparisons_whole_vocabulary"]:
        d, k = x["difference"], x.get("kept")
        kept = "--" if k is None else f"{k['point']:.3f} [{k['low']:.3f}, {k['high']:.3f}]"
        lines.append(f"| {x['later']} - {x['earlier']} | {x['g']} | {d['point']:+.3f} [{d['low']:+.3f}, "
                     f"{d['high']:+.3f}] | {x['reading']} | {kept} |")
    caches = {label: c["convention"]["kv"] for label, c in counts.items() if (c.get("convention") or {}).get("kv")}
    if caches:
        lines += ["", "The target's cache in 8 bits (`+kv`), over the keys and values some query attends to: the "
                  "share clipped, the relative error, the largest magnitude against what the scale holds (127 "
                  "steps; *counted*):", "", "| drafter | side | scale | holds | largest | clipped | relative error |",
                  "|---|---|---|---|---|---|---|"]
        for label, sides in caches.items():
            for key, s in sides.items():
                clipped = "--" if s["clipped"] is None else f"{100 * s['clipped']:.3f}%"
                error = "--" if s["relative_error"] is None else f"{s['relative_error']:.4f}"
                lines.append(f"| {label} | {key} | {s['scale']:.6g} | {s['range']:.4g} | {s['max_abs']:.4g} | "
                             f"{clipped} | {error} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The engine's counters (LiteRT-LM's environment)
# ---------------------------------------------------------------------------------------------

MARK = re.compile(r"^@@ e1-gap engine (\d+) (begin|end)\s*$")
RATE = re.compile(r"MTP Drafter - Success rate: ([-+0-9.eE]+|nan|inf)")


def parse_engine_log(text: str, raw: bool = False) -> tuple[dict[int, Any], int]:
    """Each engine's success rate from the runtime's log (its last "Success rate" line between the engine's markers;
    None where it logged none), and how many such lines lay outside every engine's markers. With ``raw``, each rate
    as the log prints it (a string)."""
    rates: dict[int, Any] = {}
    current: int | None = None
    stray = 0
    for line in text.splitlines():
        mark = MARK.match(line.strip())
        if mark:
            index = int(mark.group(1))
            if mark.group(2) == "begin":
                current = index
                rates.setdefault(index, None)
            else:
                current = None
            continue
        found = RATE.search(line)
        if found:
            if current is None:
                stray += 1
            else:
                rates[current] = found.group(1) if raw else float(found.group(1))
    return rates, stray


def rounds_and_accepted(rate: float | None, decoded: Sequence[int], drafts: int = DRAFTS_PER_ROUND
                        ) -> dict[str, Any]:
    """An engine's rounds and accepted drafts from its success rate and its responses' decoded tokens (module
    docstring), with how far each lies from the integer it is rounded to."""
    beyond = sum(int(t) for t in decoded) - len(decoded)        # every response's first token is not a round's
    if rate is None:
        if beyond == 0:
            return {"rounds": 0, "accepted": 0, "residual": 0.0, "unrounded": [0.0, 0.0]}
        raise ValueError(f"no success rate logged for responses of {beyond + len(decoded)} tokens")
    if not math.isfinite(rate) or rate < 0 or rate > 1:
        raise ValueError(f"a success rate of {rate} is not a share")
    rounds = beyond / (1.0 + drafts * rate)
    accepted = drafts * rate * rounds
    whole_rounds, whole_accepted = round(rounds), round(accepted)
    return {"rounds": whole_rounds, "accepted": whole_accepted,
            "residual": max(abs(rounds - whole_rounds), abs(accepted - whole_accepted)),
            "unrounded": [rounds, accepted]}


def _printed(value: float) -> str:
    """A double as the runtime's log prints it (C++'s default stream: six significant digits, %g)."""
    return f"{value:.6g}"


def rolled_back(rate: str | None, decoded: Sequence[int], drafts: int = DRAFTS_PER_ROUND) -> dict[str, Any]:
    """An engine's rounds R, accepted drafts A and rolled-back tokens D from its logged rate (as printed) and its
    responses' decoded tokens, by T = n + R + A - D (module docstring, *The rollback*): every (R, A, D) whose rate,
    printed as the runtime prints it, is ``rate``. Identified if exactly one is."""
    decoded = [int(t) for t in decoded]
    n, ones = len(decoded), sum(1 for t in decoded if t == 1)
    beyond = sum(decoded) - n
    if rate is None:
        return {"rounds": 0, "accepted": 0, "rolled_back": 0, "residual": 0.0 if beyond == 0 else 1.0,
                "identified": beyond == 0, "solutions": int(beyond == 0)}
    logged = float(rate)
    if not math.isfinite(logged) or logged < 0 or logged > 1:
        raise ValueError(f"a success rate of {rate} is not a share")
    canonical = _printed(logged) == rate               # else the log printed more digits: compare the doubles
    found: list[tuple[int, int, int, float]] = []
    for d in range(0, drafts * n + ones + 1):
        total = beyond + d                            # R + A
        centre = total / (1.0 + drafts * logged)
        for rounds in range(max(n, math.floor(centre) - 1), math.ceil(centre) + 2):
            accepted = total - rounds
            if accepted < 0 or accepted > drafts * rounds or d > accepted + ones:
                continue
            value = accepted / (drafts * rounds)
            if (_printed(value) == rate) if canonical else (value == logged):
                found.append((rounds, accepted, d, abs(centre - rounds)))
    if found:
        found.sort(key=lambda x: x[2])
        rounds, accepted, d, residual = found[0]
        out = {"rounds": rounds, "accepted": accepted, "rolled_back": d, "residual": residual, "identified": True,
               "solutions": len(found)}
        if len(found) > 1:                        # the rate is 1/6, 1/3 or 2/3: the same drafts per round
            out["alternative"] = {"rounds": found[-1][0], "accepted": found[-1][1], "rolled_back": found[-1][2]}
        return out
    plain = rounds_and_accepted(logged, decoded, drafts)
    return {"rounds": plain["rounds"], "accepted": plain["accepted"], "rolled_back": None, "residual": 1.0,
            "identified": False, "solutions": 0}


def recount(run: Path) -> dict[str, Any]:
    """An engine run (``engine``'s directory: summary.json, samples.jsonl, native.log) counted again by
    ``rolled_back``: the same summary with each engine's rounds, accepted drafts and rolled-back tokens, and the
    registered accounting's numbers beside them."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (run / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line]
    printed, _ = parse_engine_log((run / "native.log").read_text(encoding="utf-8", errors="replace"), raw=True)
    engines = []
    for e in summary["engines"]:
        rate = printed.get(e["engine"])
        if (rate is None) != (e.get("rate") is None) or (rate is not None and float(rate) != e["rate"]):
            raise ValueError(f"{run}: engine {e['engine']}'s rate in the log is not the summary's")
        engines.append({**e, **rolled_back(rate, e["decode_tokens"]), "registered": {
            k: e[k] for k in ("rounds", "accepted", "residual") if k in e}})
    out = {k: v for k, v in summary.items() if k not in ("engines", "rounds", "drafted", "accepted", "rate",
                                                         "accepted_per_round", "tokens_per_round",
                                                         "largest_residual")}
    out.update(engine_summary(engines, records))
    other = [{**e, **e.get("alternative", {})} for e in engines]
    alternative = engine_summary(other, records)
    out["accounting"] = {"rule": "T = n + R + A - D, the runtime's rollback (docs/e1.md, Section 11.20)",
                         "identified": sum(e["identified"] for e in engines), "engines": len(engines),
                         "two_solutions": sum(1 for e in engines if e["solutions"] > 1),
                         "rolled_back": sum(e["rolled_back"] or 0 for e in engines),
                         "conversations_rolled_back": sum(1 for e in engines if e["rolled_back"]),
                         "alternative_accepted_per_round": alternative["accepted_per_round"],
                         "registered": {k: summary.get(k) for k in ("rounds", "accepted", "largest_residual")}}
    return out


def render_recount(summary: dict[str, Any]) -> str:
    a = summary["accounting"]
    registered = a["registered"]
    return "\n".join([render_engine(summary), "",
                      f"Counted again by the runtime's rollback (docs/e1.md, Section 11.20): {a['identified']} of "
                      f"{a['engines']} engines identified (an (R, A, D) reproduces the logged rate's six digits), "
                      f"{a['two_solutions']} of them by more than one (the fewest tokens rolled back taken; with the "
                      f"most, {_three(a['alternative_accepted_per_round'])} accepted drafts per round); "
                      f"{a['rolled_back']} tokens rolled back in {a['conversations_rolled_back']} conversations. "
                      f"The registered accounting: {registered['rounds']} rounds, {registered['accepted']} accepted, "
                      f"largest residual {registered['largest_residual']:.3f}."])


def _three(x: float | None) -> str:
    return "--" if x is None else f"{x:.3f}"


def run_engine(args: argparse.Namespace) -> dict[str, Any]:
    """One file in LiteRT-LM with speculative decoding on: ``--per-engine`` prompts per engine, every engine's
    success rate from the runtime's own log (module docstring)."""
    try:
        import litert_lm
    except ImportError:
        raise SystemExit("litert_lm is not importable: run this with the interpreter of LiteRT-LM's environment "
                         "(runs/assets/venvs/litert/bin/python)") from None
    from chat_vpa.e1_litert import _runtime_version, respond

    rows = read_prompts(args.prompts, args.limit)
    reference = {}
    if args.reference is not None:
        with open(args.reference, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    if record.get("mode", "off") == "off":
                        reference[record["id"]] = record["text"]
        missing = [r["id"] for r in rows if r["id"] not in reference]
        if missing:
            raise SystemExit(f"the reference {args.reference} has no off text for {len(missing)} prompts "
                             f"({', '.join(missing[:3])})")
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    info = litert_lm.ModelInfo(str(args.model))
    try:
        capability = info.llm
        speculative, thinking = bool(capability.has_speculative_decoding_support()), bool(capability.supports_thinking())
    finally:
        info.close()
    if not speculative:
        raise SystemExit(f"{args.model} has no drafter (the runtime reports no speculative decoding support)")
    conversation_args: dict[str, Any] = {"sampler_config": litert_lm.SamplerConfig(top_k=1, temperature=1.0, seed=0)}
    if thinking:
        conversation_args["thinking_config"] = litert_lm.ThinkingConfig(enable_thinking=False)
    device = (litert_lm.Backend.GPU() if args.backend == "gpu"
              else litert_lm.Backend.CPU(thread_count=args.threads))
    config = litert_lm.SpeculativeDecodingConfig(mode=litert_lm.SpeculativeDecodingMode.ON, lenience=0.0)
    log_path = args.out / "native.log"
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.INFO)
    records: list[dict[str, Any]] = []
    engines: list[dict[str, Any]] = []
    sys.stderr.flush()
    saved = os.dup(2)
    sink = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(sink, 2)
    try:
        for start in range(0, len(rows), args.per_engine):
            chunk = rows[start:start + args.per_engine]
            os.write(2, f"\n@@ e1-gap engine {start} begin\n".encode())
            began = time.perf_counter()
            engine = litert_lm.Engine(str(args.model), backend=device, cache_dir=str(args.cache_dir),
                                      enable_benchmark=True, speculative_decoding_config=config)
            made = time.perf_counter() - began
            try:
                for row in chunk:
                    records.append({"id": row["id"], "engine": start,
                                    **respond(engine, row["prompt"], args.max_new_tokens, conversation_args)})
            finally:
                engine.close()
            os.write(2, f"\n@@ e1-gap engine {start} end\n".encode())
            engines.append({"engine": start, "ids": [r["id"] for r in chunk], "seconds_to_create": made})
            print(f"{min(start + args.per_engine, len(rows))} of {len(rows)} prompts", flush=True)
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(sink)
    rates, stray = parse_engine_log(log_path.read_text(encoding="utf-8", errors="replace"))
    for record in records:
        if reference:
            record["same_text_as_reference"] = record["text"] == reference[record["id"]]
    for e in engines:
        e["rate"] = rates.get(e["engine"])
        e["decode_tokens"] = [r["decode_tokens"] for r in records if r["engine"] == e["engine"]]
        e.update(rounds_and_accepted(e["rate"], e["decode_tokens"]))
    with open(args.out / "samples.jsonl", "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = engine_summary(engines, records)
    summary.update({
        "what": "a file in LiteRT-LM with speculative decoding on, the drafter's own counters read from the "
                "runtime's log (docs/e1.md, Section 11.18); measured, not timed",
        "environment": {"runtime": f"LiteRT-LM {_runtime_version()}", "backend": args.backend,
                        "cpu_threads": args.threads, "cpus": os.cpu_count(),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")},
        "model": {"file": str(args.model), "bytes": args.model.stat().st_size, "sha256": file_sha256(args.model)},
        "prompts_file": str(args.prompts), "prompts_sha256": file_sha256(args.prompts),
        "reference": None if args.reference is None else str(args.reference), "per_engine": args.per_engine,
        "max_new_tokens": args.max_new_tokens, "lenience": 0.0, "sampler": "top-k 1 (argmax), seed 0",
        "thinking": "off" if thinking else "not supported by the file", "stray_rate_lines": stray})
    write_json(args.out / "summary.json", summary)
    return summary


def engine_summary(engines: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Over an engine run: rounds, drafted and accepted drafts, the share accepted, accepted drafts per round,
    tokens per round (accepted drafts and one), the largest residual of the integers, and exactness."""
    rounds = sum(e["rounds"] for e in engines)
    accepted = sum(e["accepted"] for e in engines)
    same = [r["same_text_as_reference"] for r in records if "same_text_as_reference" in r]
    return {"prompts": len(records), "engines": list(engines), "drafts_per_round": DRAFTS_PER_ROUND,
            "rounds": rounds, "drafted": DRAFTS_PER_ROUND * rounds, "accepted": accepted,
            "rate": accepted / (DRAFTS_PER_ROUND * rounds) if rounds else None,
            "accepted_per_round": accepted / rounds if rounds else None,
            "tokens_per_round": 1 + accepted / rounds if rounds else None,
            "largest_residual": max((e["residual"] for e in engines), default=0.0),
            "same_text_as_reference": sum(same) if same else None, "compared": len(same)}


def render_engine(summary: dict[str, Any]) -> str:
    same = ("--" if summary["same_text_as_reference"] is None
            else f"{summary['same_text_as_reference']} of {summary['compared']}")
    rate = "--" if summary["rate"] is None else f"{summary['rate']:.4f}"
    per = "--" if summary["accepted_per_round"] is None else f"{summary['accepted_per_round']:.3f}"
    return "\n".join([
        f"# `{summary['model']['file']}` in {summary['environment']['runtime']}: the drafter's own counters "
        "(docs/e1.md, Section 11.18)", "",
        f"{summary['prompts']} prompts, {summary['per_engine']} per engine; {summary['environment']['backend']}, "
        f"{summary['environment']['cpu_threads']} threads. *Measured* by the runtime's counters, not timed.", "",
        "| rounds | drafted | accepted | share accepted | accepted drafts per round | the same text as the "
        "reference's off | largest residual |", "|---|---|---|---|---|---|---|",
        f"| {summary['rounds']} | {summary['drafted']} | {summary['accepted']} | {rate} | {per} | {same} | "
        f"{summary['largest_residual']:.3f} |"])


# ---------------------------------------------------------------------------------------------
# The rules W1 to W4
# ---------------------------------------------------------------------------------------------

def _comparison(count: dict[str, Any], later: str, earlier: str, g: int) -> dict[str, Any] | None:
    return next((x for x in count.get("comparisons_whole_vocabulary", [])
                 if x["later"] == later and x["earlier"] == earlier and x["g"] == g), None)


def _accepted_per_cycle(count: dict[str, Any], label: str, g: int) -> float | None:
    c = count.get("drafters", {}).get(label)
    if c is None or str(g) not in c["whole_vocabulary"]["tokens_per_cycle"]:
        return None
    return c["whole_vocabulary"]["tokens_per_cycle"][str(g)] - 1.0


def _kept_reading(x: dict[str, Any] | None) -> tuple[str, dict[str, float] | None]:
    if x is None or x.get("kept") is None:
        return "not counted", None
    k = x["kept"]
    if k["low"] >= W2_NOTHING:
        return "nothing", k
    if k["high"] <= W2_COSTS:
        return "at least half", k
    return "part", k


W2_TEXT = {"nothing": f"at or above {W2_NOTHING}: the engine's position costs it nothing that matters",
           "at least half": f"at or below {W2_COSTS}: the engine's position costs it at least half of its accepted "
                            "drafts",
           "part": "between: the engine's position costs it part of its accepted drafts",
           "not counted": "not counted"}


def _engine_units(run: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Per engine of a run (one prompt each unless ``per_engine`` said otherwise), keyed by its prompts: accepted
    drafts and rounds."""
    return {",".join(e["ids"]): (float(e["accepted"]), float(e["rounds"])) for e in run["engines"]}


def _measured(run: dict[str, Any], resamples: int, seed: int) -> dict[str, Any]:
    from chat_vpa.e0_report import paired_bootstrap

    units = list(_engine_units(run).values())
    out: dict[str, Any] = {"accepted": run["accepted"], "rounds": run["rounds"]}
    if run["rounds"]:
        point, low, high = paired_bootstrap([[a for a, _ in units], [r for _, r in units]], lambda a, r: a / r,
                                            resamples, seed)
        out["accepted_per_round"] = {"point": run["accepted"] / run["rounds"], "low": low, "high": high,
                                     "bootstrap_point": point}
    else:
        out["accepted_per_round"] = None
    return out


def _ratio_of_runs(a: dict[str, Any], b: dict[str, Any], resamples: int, seed: int) -> dict[str, float] | None:
    """Accepted drafts per round of ``a`` over ``b``'s, paired over the engines (prompts) that both ran."""
    from chat_vpa.e0_report import paired_bootstrap

    ua, ub = _engine_units(a), _engine_units(b)
    keys = [k for k in ua if k in ub]
    if not keys or not sum(ub[k][0] for k in keys) or not sum(ub[k][1] for k in keys):
        return None
    vectors = [[ua[k][0] for k in keys], [ua[k][1] for k in keys], [ub[k][0] for k in keys], [ub[k][1] for k in keys]]
    point, low, high = paired_bootstrap(vectors, lambda w, x, y, z: (w / x) / (y / z), resamples, seed)
    return {"point": point, "low": low, "high": high, "units": len(keys)}


def read(count: dict[str, Any] | None, engines: dict[str, dict[str, Any]], speed: dict[str, Any] | None,
         resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """W1 to W4 (docs/e1.md, Section 11.18) over the count (``count``'s result), the engine runs (``engine``'s
    summaries by tag: google, control, a1-cal, a2-cal, a1-fold, a2-fold) and 11.17's engine reading (``speed``,
    ``e1_p3_route read-engine``'s engine.json). Whatever is missing is reported as not read; the folded copies are
    to be written (``make_copies``) for a drafter whose W2a (float) is not "nothing" and whose W3 holds."""
    out: dict[str, Any] = {"what": "the rules W1 to W4 (docs/e1.md, Section 11.18)", "g": G, "w2": {}, "w3": {},
                           "w2c": None, "w1": None, "w4": {}, "make_copies": {"a1": False, "a2": False}}
    if count is not None:
        for drafter in ("a1-held", "a2-held"):
            for kind, later, earlier in (("float", f"{drafter}@lt", drafter),
                                         ("static", f"{drafter}+own@lt", f"{drafter}+own"),
                                         ("static, the engine's cache", f"{drafter}+own@lt+kv", f"{drafter}+own")):
                x = _comparison(count, later, earlier, G)
                if kind == "static, the engine's cache" and x is None:
                    continue
                reading, kept = _kept_reading(x)
                out["w2"].setdefault(drafter, {})[kind] = {"later": later, "earlier": earlier, "kept": kept,
                                                           "reading": reading, "text": W2_TEXT[reading]}
        for kind, later, earlier in (("float", "litert@lt", "litert"), ("static", "litert+file@lt", "litert+file"),
                                     ("static, the engine's cache", "litert+file@lt+kv", "litert+file")):
            x = _comparison(count, later, earlier, G)
            if x is None:
                if kind != "static, the engine's cache":
                    out["w2"].setdefault("litert", {})[kind] = {"reading": "not counted"}
                continue
            d = x["difference"]
            text = ("it accepts more at LiteRT-LM's position" if d["low"] > 0 else
                    "it accepts fewer at LiteRT-LM's position" if d["high"] < 0 else "undecided")
            out["w2"].setdefault("litert", {})[kind] = {"later": later, "earlier": earlier, "difference": d,
                                                        "kept": x.get("kept"), "reading": text}
        for short, drafter in (("a1", "a1-held"), ("a2", "a2-held")):
            x = _comparison(count, f"{short}-fold@lt", drafter, G)
            if x is None or x.get("kept") is None:
                out["w3"][short] = {"reading": "not counted", "holds": False}
            else:
                holds = x["kept"]["low"] >= W3_RESTORES
                out["w3"][short] = {"kept": x["kept"], "holds": holds, "reading": (
                    f"at or above {W3_RESTORES}: the fold puts the drafter back where it was trained, at the engine's "
                    "position" if holds else f"below {W3_RESTORES}: the fold does not restore the drafter")}
            costs = out["w2"].get(drafter, {}).get("float", {}).get("reading") in ("at least half", "part")
            out["make_copies"][short] = bool(costs and out["w3"][short]["holds"])
    measured = {tag: _measured(run, resamples, seed) for tag, run in engines.items()}
    out["engines"] = measured
    misfits = {tag: run["largest_residual"] for tag, run in engines.items()
               if run.get("largest_residual", 0.0) > RESIDUAL_LIMIT}
    out["accounting"] = {"fits": not misfits, "residual_limit": RESIDUAL_LIMIT, "misfits": misfits}
    if misfits:
        why = ("not read: the counters do not fit the accounting of rounds (largest residual "
               + ", ".join(f"{tag} {x:.3f}" for tag, x in misfits.items()) + f", above {RESIDUAL_LIMIT})")
        out["w1"] = {"files": {}, "holds": False, "reading": why}
        out["w2c"] = {"rows": [], "transformers_convention": [], "reproduced": False, "reading": why}
        return out
    if speed is not None and all(t in engines for t in ("google", "control", "a1-cal", "a2-cal")):
        rows, fine = {}, True
        for tag in ("google", "a1-cal", "a2-cal", "control"):
            m = measured[tag]["accepted_per_round"]
            m_point = 0.0 if m is None else m["point"]
            by_speed = 0.0 if tag == "control" else speed["tokens_per_round"][tag]["point"] - 1.0
            ok = (m_point <= W1_CONTROL) if tag == "control" else abs(m_point - by_speed) <= W1_TOLERANCE
            fine = fine and ok
            rows[tag] = {"counters": m, "by_speed": by_speed, "agrees": ok}
        out["w1"] = {"files": rows, "holds": fine, "reading": (
            f"the speed reading of 11.14 and 11.17 is confirmed by the engine's own counters (within {W1_TOLERANCE}"
            f" accepted drafts per round, the control at most {W1_CONTROL})" if fine else
            "the counters disagree with the speed reading: they replace it in every later comparison")}
    if count is not None and engines:
        control = _comparison(count, "litert+file@lt+kv", "litert+file@lt", G)
        cache_holds = bool(control and control.get("kept") and control["kept"]["low"] >= KV_CONTROL)
        rows, reproduced, complete = [], True, True
        for label, tag in (ENGINE_OF if cache_holds else ENGINE_OF_WITHOUT_CACHE):
            simulated, run = _accepted_per_cycle(count, label, G), measured.get(tag)
            engine = None if run is None or run["accepted_per_round"] is None else run["accepted_per_round"]["point"]
            if tag in ("a1-fold", "a2-fold"):
                if simulated is not None and engine is not None:
                    rows.append({"simulation": label, "engine": tag, "simulated": simulated, "measured": engine,
                                 "ratio": engine / simulated if simulated else None, "registered": False})
                continue
            if simulated is None or engine is None:
                complete = False
                continue
            ratio = engine / simulated if simulated else None
            inside = ratio is not None and 1 / W2C_FACTOR <= ratio <= W2C_FACTOR
            reproduced = reproduced and inside
            rows.append({"simulation": label, "engine": tag, "simulated": simulated, "measured": engine,
                         "ratio": ratio, "inside": inside, "registered": True})
        before = []
        for label, tag in BEFORE_OF:
            simulated, run = _accepted_per_cycle(count, label, G), measured.get(tag)
            if simulated is not None and run is not None and run["accepted_per_round"] is not None:
                before.append({"simulation": label, "engine": tag, "simulated": simulated,
                               "measured": run["accepted_per_round"]["point"],
                               "ratio": run["accepted_per_round"]["point"] / simulated if simulated else None})
        out["w2c"] = {"rows": rows, "transformers_convention": before, "reproduced": reproduced and complete,
                      "cache_control": {"kept": None if control is None else control.get("kept"),
                                        "holds": cache_holds, "reading": (
                                            f"the LiteRT drafter keeps at least {KV_CONTROL} under the simulated "
                                            "cache: the simulations with it are read" if cache_holds else
                                            f"the LiteRT drafter does not keep {KV_CONTROL} under the simulated cache"
                                            " (or it is not counted): its scales are not the float target's, and "
                                            "the simulations without the cache are read")},
                      "reading": ("not read: a simulation or an engine run is missing" if not complete else
                                  f"the simulation reproduces the engine: every engine value within a factor of "
                                  f"{W2C_FACTOR} of its simulation" if reproduced else
                                  f"the simulation does not reproduce the engine (a value outside a factor of "
                                  f"{W2C_FACTOR}): something it leaves out acts, the LiteRT target's states (Q3) "
                                  "or another difference")}
    for short in ("a1", "a2"):
        fold, cal = engines.get(f"{short}-fold"), engines.get(f"{short}-cal")
        if fold is None or cal is None:
            continue
        ratio = _ratio_of_runs(fold, cal, resamples, seed)
        if ratio is None:
            reading = "not read: the calibrated copy accepts no draft"
        elif ratio["low"] >= W4_MOST:
            reading = (f"at or above {W4_MOST}: the engine's position was most of the gap, and the fold repairs it")
        elif ratio["high"] < 1.0:
            reading = "below 1: the fold costs in the engine"
        elif ratio["low"] <= 1.0 <= ratio["high"]:
            reading = "the interval holds 1: the fold changes nothing in the engine; the position is not its fault"
        else:
            reading = "above 1, below 2: the fold repairs part of the gap"
        exact = fold["same_text_as_reference"]
        out["w4"][short] = {"ratio": ratio, "reading": reading,
                            "exact": None if exact is None else exact == fold["compared"],
                            "same_text": exact, "compared": fold["compared"]}
    if "a1-fold" in engines and "a2-fold" in engines:
        e3 = _ratio_of_runs(engines["a2-fold"], engines["a1-fold"], resamples, seed)
        if e3 is not None:
            out["w4"]["e3"] = {"ratio": e3, "reading": ("a2-fold accepts more than a1-fold clearly" if e3["low"] > 1
                                                        else "a2-fold accepts fewer than a1-fold clearly"
                                                        if e3["high"] < 1 else "not resolved (the interval holds 1)")}
    shares = {}
    for tag in ("a1-cal", "a2-cal", "a1-fold", "a2-fold", "control"):
        if tag in engines and "google" in engines:
            shares[tag] = _ratio_of_runs(engines[tag], engines["google"], resamples, seed)
    out["shares_of_google"] = shares
    return out


def _interval(x: dict[str, float] | None, digits: int = 3) -> str:
    if x is None:
        return "--"
    return f"{x['point']:.{digits}f} [{x['low']:.{digits}f}, {x['high']:.{digits}f}]"


def render_read(r: dict[str, Any]) -> str:
    lines = [f"# Rules W1 to W4 (docs/e1.md, Section 11.18), at G = {r['g']} (the engine's drafts per round)", ""]
    if r["w1"] is not None:
        lines += ["**W1, the engine's counters against the speed reading** (accepted drafts per round; counters "
                  "*measured*, the speed reading *computed* in 11.17):", ""]
        for tag, x in r["w1"]["files"].items():
            m = x["counters"]
            lines.append(f"- {tag}: counters {_interval(m)}, by speed {x['by_speed']:.3f}"
                         + ("" if x["agrees"] else " (disagrees)"))
        lines += ["", f"W1: {r['w1']['reading']}.", ""]
    else:
        lines += ["W1: not read (the engine runs of google, control, a1-cal and a2-cal, or 11.17's reading, are "
                  "missing).", ""]
    if r["w2"]:
        lines += ["**W2, the engine's position** (the share of accepted drafts per cycle kept at LiteRT-LM's "
                  "convention, *counted*):", ""]
        for drafter, kinds in r["w2"].items():
            for kind, x in kinds.items():
                if drafter == "litert":
                    d = x.get("difference")
                    detail = "" if d is None else (f": {d['point']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] tokens "
                                                   f"per cycle, kept {_interval(x.get('kept'))}")
                    lines.append(f"- W2b, the LiteRT drafter ({kind}){detail}: {x['reading']}")
                else:
                    lines.append(f"- W2a, {drafter} ({kind}): kept {_interval(x['kept'])}: {x['text']}")
        lines.append("")
    if r["w2c"] is not None:
        lines += ["**W2c, the simulation against the engine** (accepted drafts per cycle simulated at G = 3, "
                  "*counted*; per round in the engine, *measured*):", ""]
        if r["w2c"].get("cache_control"):
            c = r["w2c"]["cache_control"]
            lines += [f"- the cache's control (`litert+file@lt+kv` of `litert+file@lt`): kept {_interval(c['kept'])}: "
                      f"{c['reading']}"]
        for x in r["w2c"]["rows"]:
            ratio = "--" if x["ratio"] is None else f"{x['ratio']:.2f}"
            mark = "" if x.get("registered") else " (described)"
            lines.append(f"- {x['simulation']}: {x['simulated']:.3f}; {x['engine']} in the engine: "
                         f"{x['measured']:.3f}; engine over simulation {ratio}{mark}")
        for x in r["w2c"]["transformers_convention"]:
            ratio = "--" if x["ratio"] is None else f"{x['ratio']:.2f}"
            lines.append(f"- beside it, at Transformers' convention: {x['simulation']}: {x['simulated']:.3f}; "
                         f"{x['engine']}: {x['measured']:.3f}; ratio {ratio}")
        lines += ["", f"W2c: {r['w2c']['reading']}.", ""]
    if r["w3"]:
        lines += ["**W3, the fold** (the folded drafter at LiteRT-LM's convention over the drafter at Transformers', "
                  "float, *counted*):", ""]
        for short, x in r["w3"].items():
            lines.append(f"- {short}: kept {_interval(x.get('kept'))}: {x['reading']}")
        lines += ["", "The folded copies: " + ", ".join(f"{k} {'written' if v else 'not written'}"
                                                         for k, v in r["make_copies"].items()) + ".", ""]
    if r["w4"]:
        lines += ["**W4, the folded copies in the engine** (accepted drafts per round over the calibrated copy's, "
                  "*measured*):", ""]
        for short, x in r["w4"].items():
            if short == "e3":
                lines.append(f"- E3, a2-fold over a1-fold: {_interval(x['ratio'])}: {x['reading']}")
                continue
            exact = ("--" if x["exact"] is None else
                     f"{x['same_text']} of {x['compared']} the reference's text" + ("" if x["exact"] else " (NOT exact)"))
            lines.append(f"- {short}-fold over {short}-cal: {_interval(x['ratio'])}: {x['reading']}; {exact}")
        lines.append("")
    if r.get("shares_of_google"):
        lines += ["Beside them (described): accepted drafts per round as a share of Google's drafter's, *measured*: "
                  + "; ".join(f"{tag} {_interval(x)}" for tag, x in r["shares_of_google"].items()) + "."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------

def _labelled(items: Sequence[str], what: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"{what} takes LABEL=PATH, not {item!r}")
        if label in out:
            raise SystemExit(f"{label} is named twice")
        out[label] = Path(path)
    return out


def _calibrate(args: argparse.Namespace) -> int:
    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import load_target, torch_dtype
    from chat_vpa.e1_rollouts import read_rollouts
    from chat_vpa.e1_static import _calibration_text, calibrate, read_ranges
    from chat_vpa.e1_train import prepare

    drafters = _labelled(args.drafter, "--drafter")
    if not drafters:
        raise SystemExit("calibrate needs at least one --drafter")
    file_ranges = read_ranges(args.ranges)
    device = resolve_device(args.device)
    target, tokenizer = load_target(args.model, "fp32", device)
    scales = kv_scales(file_ranges, target.config.get_text_config().layer_types)
    examples, _ = prepare(read_rollouts(args.rollouts, args.limit))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    args.out.mkdir(parents=True, exist_ok=True)
    text = ["# Calibration at a runtime's convention (docs/e1.md, Section 11.18)", "",
            f"The file's ranges: `{args.ranges}`. Rollouts: `{args.rollouts}`, the first {len(examples)}. "
            f"Convention: `{args.convention}`.", ""]
    for label, path in drafters.items():
        drafter = Gemma4AssistantForCausalLM.from_pretrained(str(path), dtype=torch_dtype("fp32")).to(device).eval()
        rule = convention(args.convention, scales if args.convention == "lt+kv" else None)
        handle = rule.install(drafter)
        try:
            result = calibrate(target, drafter, file_ranges["modules"], examples, args.depths, pad, device)
        finally:
            handle.remove()
        write_json(args.out / label / "ranges.json",
                   {"version": 1, "what": f"{label}'s own activation ranges at the convention {args.convention} "
                                          "(TFLite's min/max rule; Sections 11.17, 11.18)",
                    "drafter": str(path), "calibrated_on": str(args.rollouts), "examples": len(examples),
                    "file_ranges": str(args.ranges), "convention": rule.report(), "modules": result["modules"]})
        text += _calibration_text(label, result)
        del drafter
        print(f"{label}: calibrated on {len(examples)} rollouts at {args.convention}", file=sys.stderr, flush=True)
    (args.out / "calibration.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E1: the gap between the static simulation and the engine",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fold", help="a drafter with its query projections turned by one position")
    f.add_argument("--drafter", type=Path, required=True)
    f.add_argument("--offset", type=int, default=1)
    f.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("calibrate", help="the drafters' own ranges at a runtime's convention")
    c.add_argument("--model", type=Path, required=True, help="the target")
    c.add_argument("--ranges", type=Path, required=True, help="the file's ranges (e1_p3_route ranges)")
    c.add_argument("--rollouts", type=Path, required=True)
    c.add_argument("--limit", type=int, default=200)
    c.add_argument("--depths", type=int, default=4)
    c.add_argument("--drafter", action="append", default=[], metavar="LABEL=PATH")
    c.add_argument("--convention", default="lt+kv", choices=CONVENTIONS)
    c.add_argument("--device", default="auto")
    c.add_argument("--out", type=Path, required=True)
    n = sub.add_parser("count", help="the registered counts of W2 and W3")
    n.add_argument("--model", type=Path, required=True)
    n.add_argument("--table", type=Path, required=True)
    n.add_argument("--prompts", type=Path, required=True)
    n.add_argument("--ranges", type=Path, required=True, help="the file's ranges, with its cache inputs")
    for name in ("litert", "a1", "a2", "a1-fold", "a2-fold"):
        n.add_argument(f"--{name}", type=Path, default=None, help=f"the drafter directory of {name}")
    for name in ("a1-own", "a2-own", "a1-fold-own", "a2-fold-own"):
        n.add_argument(f"--{name}", type=Path, default=None, help="a ranges file (e1_static or this calibrate)")
    n.add_argument("--lengths", type=int, nargs="+", default=[2, 3, 4])
    n.add_argument("--dtype", default=None, choices=["bf16", "fp32"], help="default: the table's")
    n.add_argument("--batch-size", type=int, default=4)
    n.add_argument("--device", default="auto")
    n.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("engine", help="one file in LiteRT-LM, the drafter's counters (LiteRT-LM's environment)")
    e.add_argument("--model", type=Path, required=True, help="the .litertlm file")
    e.add_argument("--prompts", type=Path, required=True)
    e.add_argument("--limit", type=int, default=50)
    e.add_argument("--max-new-tokens", type=int, default=256)
    e.add_argument("--per-engine", type=int, default=1, help="prompts per engine (each engine logs one rate)")
    e.add_argument("--backend", default="cpu", choices=("cpu", "gpu"))
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--cache-dir", type=Path, required=True)
    e.add_argument("--reference", type=Path, default=None, help="samples.jsonl with the reference's off texts")
    e.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("recount", help="an engine run counted again by the runtime's rollback (Section 11.20)")
    k.add_argument("--run", type=Path, required=True, help="the engine run's directory")
    k.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read", help="the rules W1 to W4")
    r.add_argument("--count", type=Path, default=None, help="the count's directory (count.json)")
    r.add_argument("--speed", type=Path, default=None, help="11.17's engine reading (engine.json)")
    r.add_argument("--engine", action="append", default=[], metavar="TAG=DIR", help="an engine run (summary.json)")
    r.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.command == "fold":
        if args.offset == 0:
            raise SystemExit("--offset 0 folds nothing")
        result = write_folded(args.drafter, args.out, args.offset)
        text = render_fold(result)
        (args.out / "fold.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "count":
        if min(args.lengths) < 1:
            raise SystemExit("--lengths must be positive")
        result = count(args)
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "count.json", result)
        text = render_count(result)
        (args.out / "count.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.command == "engine":
        if args.per_engine < 1:
            raise SystemExit("--per-engine must be positive")
        summary = run_engine(args)
        text = render_engine(summary)
        (args.out / "engine.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.command == "recount":
        try:
            summary = recount(args.run)
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(f"{args.run} cannot be counted again: {error}") from None
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "summary.json", summary)
        text = render_recount(summary)
        (args.out / "engine.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    count_result = None
    if args.count is not None:
        count_result = json.loads((args.count / "count.json").read_text(encoding="utf-8"))
    speed = None if args.speed is None else json.loads(args.speed.read_text(encoding="utf-8"))
    runs = {tag: json.loads((path / "summary.json").read_text(encoding="utf-8"))
            for tag, path in _labelled(args.engine, "--engine").items()}
    result = read(count_result, runs, speed)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "decision.json", result)
    text = render_read(result)
    (args.out / "reading.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
