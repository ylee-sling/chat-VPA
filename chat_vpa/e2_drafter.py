# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_drafter.py -- E2's drafter (docs/e2.md, Section 3): a light block-diffusion drafter that reads the frozen
target through KV injection of several of its intermediate layers and drafts a whole block in one pass (K = 1).

The design is DFlash's (Chen, Liang and Liu, arXiv:2602.06036, Section 3 and Appendix A.3; the same design is in
Transformers 5.21 as ``DFlashTokenCandidateGenerator`` and its assistant model), written here for Gemma 4:

    context   For every position the target has read, the hidden states of ``taps`` of its layers are
              concatenated and projected once: c = RMSNorm(W_c [h^(l1); ...; h^(ln)]). The same c serves every
              drafter layer.
    block     B slots at positions a, a + 1, ..., a + B - 1. Slot 0 is the anchor, the last accepted token, which
              the target has not read yet: its input is the target's own (scaled) input embedding. Slots 1 to
              B - 1 are a trainable mask vector. The context of a block is every position before a.
    layer     Pre-norm. Queries come from the block's slots only. Keys and values are this layer's projections
              of the context c and of the block's slots, side by side (KV injection): the context never passes
              through the drafter's queries, its attention update or its MLP. RMS-normalised queries and keys,
              rotary positions (absolute token positions), attention over the whole context and, in both
              directions, over the block's own slots. Blocks do not see each other. Gated MLP.
    output    The drafter's own final norm, then the target's output embedding, frozen (``block_logits``; the
              target's logit soft cap is applied in the loss and left out of the argmax, which it cannot change).

Two ways to run it give the same hidden states (tested):

    ``hidden``                       many blocks of many sequences at once, each seeing its own prefix of the
                                     context (training, and the count of ``e2_count``); with ``checkpoint`` (the
                                     trainer's default) each layer keeps only its input for the backward pass and
                                     is computed again there: the same states and gradients (tested), for the
                                     memory of one layer's activations instead of five
    ``ContextCache`` + ``draft``     one block after a cache of every layer's context keys and values, which a
                                     decoding loop extends by the positions accepted in each cycle (``e2_decode``)

Nothing here touches the target: the drafter holds no reference to it, and the target's embedding and output
matrices are arguments.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as recompute

__all__ = ["STAGE", "ContextCache", "DrafterSpec", "KVBlockDrafter", "RMSNorm", "block_logits", "build_drafter",
           "load_drafter", "rotate", "save_drafter", "spec_for", "tap_features", "tap_layers", "text_model"]

STAGE = "e2-kv"                                    # the checkpoints' stage name


def tap_layers(num_layers: int, count: int = 5) -> tuple[int, ...]:
    """``count`` zero-indexed layers spread evenly from the second layer to the third-to-last (DFlash's rule: 36
    layers give 1, 9, 17, 25, 33). A half rounds up."""
    if count < 1 or num_layers < 4 or count > num_layers - 3:
        raise ValueError(f"cannot spread {count} taps over the layers 1 to {num_layers - 3} of {num_layers}")
    if count == 1:
        return ((num_layers - 2) // 2,)
    taps = tuple(int(math.floor(1 + i * (num_layers - 4) / (count - 1) + 0.5)) for i in range(count))
    if len(set(taps)) != count:
        raise ValueError(f"{count} taps over {num_layers} layers are not distinct: {taps}")
    return taps


@dataclass(frozen=True)
class DrafterSpec:
    """What fixes the drafter's shape and its interface to the target."""

    hidden_size: int                     # the target's width: the output embedding is shared
    taps: tuple[int, ...]                # zero-indexed target layers whose outputs are injected
    mask_id: int                         # the tokenizer's mask token (its embedding starts the mask vector)
    banned: tuple[int, ...] = ()         # tokens never drafted: <mask>, <pad>, <bos>
    num_layers: int = 5
    num_heads: int = 8
    intermediate_size: int = 0           # 0: four times the width
    block_size: int = 16                 # B: the anchor and B - 1 drafted slots
    rope_theta: float = 10_000.0
    eps: float = 1e-6
    softcap: float | None = None         # the target's final logit soft cap

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
            raise ValueError("the width must split into heads of even size (rotary positions)")
        if self.block_size < 2 or not self.taps:
            raise ValueError("a block is an anchor and at least one drafted slot, and needs at least one tap")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def mlp_size(self) -> int:
        return self.intermediate_size or 4 * self.hidden_size

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "taps": list(self.taps), "banned": list(self.banned)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> DrafterSpec:
        return cls(**{**values, "taps": tuple(values["taps"]), "banned": tuple(values.get("banned", ()))})


class RMSNorm(nn.Module):
    """x / rms(x) * weight over the last dimension, computed in float32 whatever the input's precision."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rotate(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    """Rotary position embedding of ``x`` ``[..., T, D]`` (D even) at ``positions`` ``[..., T]``: the pair
    (x_i, x_{i + D/2}) is turned by the angle positions * theta^(-i / (D/2)). The angles are float32."""
    half = x.shape[-1] // 2
    frequencies = theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = positions.to(torch.float32)[..., None] * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    first, second = x[..., :half], x[..., half:]
    return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)


class DraftLayer(nn.Module):
    def __init__(self, spec: DrafterSpec) -> None:
        super().__init__()
        d, self.heads, self.head_dim, self.theta = spec.hidden_size, spec.num_heads, spec.head_dim, spec.rope_theta
        self.norm1, self.norm2 = RMSNorm(d, spec.eps), RMSNorm(d, spec.eps)
        self.q_proj, self.k_proj = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.v_proj, self.o_proj = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim, spec.eps), RMSNorm(self.head_dim, spec.eps)
        self.gate_proj, self.up_proj = nn.Linear(d, spec.mlp_size, bias=False), nn.Linear(d, spec.mlp_size, bias=False)
        self.down_proj = nn.Linear(spec.mlp_size, d, bias=False)

    def _heads(self, x: Tensor) -> Tensor:
        """``[..., T, d]`` to ``[..., H, T, d / H]``."""
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(-2, -3)

    def keys_values(self, states: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """This layer's keys (normalised, rotated to ``positions``) and values of ``states`` ``[..., T, d]``:
        ``[..., H, T, d / H]`` each. ``states`` are the context c, or the block's slots after ``norm1``."""
        keys = rotate(self.k_norm(self._heads(self.k_proj(states))), positions[..., None, :], self.theta)
        return keys, self._heads(self.v_proj(states))

    def with_context(self, h: Tensor, positions: Tensor, context: Tensor, context_positions: Tensor,
                     visible: Tensor | None) -> Tensor:
        """The layer after computing its own keys and values of the context ``context`` ``[S, T, d]`` at
        ``context_positions``: what a checkpoint of the layer computes again in the backward pass."""
        return self(h, positions, self.keys_values(context, context_positions), visible)

    def forward(self, h: Tensor, positions: Tensor, context: tuple[Tensor, Tensor], visible: Tensor | None
                ) -> Tensor:
        """``h`` ``[S, A, B, d]``: A blocks of B slots at ``positions`` ``[S, A, B]``. ``context`` is this layer's
        keys and values of the context, ``[S, H, T, d / H]``; ``visible`` ``[S, A, T]`` says which of them a block
        sees (None: all)."""
        s, a, b, _ = h.shape
        x = self.norm1(h)
        queries = rotate(self.q_norm(self._heads(self.q_proj(x))), positions[..., None, :], self.theta)
        block_keys, block_values = self.keys_values(x, positions)                    # [S, A, H, B, hd]
        scale = self.head_dim ** -0.5
        flat = queries.transpose(1, 2).reshape(s, self.heads, a * b, self.head_dim)  # [S, H, A B, hd]
        to_context = (flat @ context[0].transpose(-1, -2)) * scale                   # [S, H, A B, T]
        to_context = to_context.view(s, self.heads, a, b, -1).transpose(1, 2)        # [S, A, H, B, T]
        if visible is not None:
            to_context = to_context.masked_fill(~visible[:, :, None, None, :], float("-inf"))
        to_block = (queries @ block_keys.transpose(-1, -2)) * scale                  # [S, A, H, B, B]
        weights = torch.softmax(torch.cat([to_context, to_block], dim=-1).float(), dim=-1).to(h.dtype)
        width = to_context.shape[-1]
        from_context = weights[..., :width].transpose(1, 2).reshape(s, self.heads, a * b, width) @ context[1]
        from_context = from_context.view(s, self.heads, a, b, self.head_dim).transpose(1, 2)
        attended = from_context + weights[..., width:] @ block_values                # [S, A, H, B, hd]
        h = h + self.o_proj(attended.transpose(-2, -3).flatten(-2))
        x = self.norm2(h)
        return h + self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class KVBlockDrafter(nn.Module):
    """The drafter (module docstring). ``mask_init`` is the vector the mask slot starts from."""

    def __init__(self, spec: DrafterSpec, mask_init: Tensor | None = None, seed: int = 0) -> None:
        super().__init__()
        self.spec = spec
        d = spec.hidden_size
        self.context_proj = nn.Linear(len(spec.taps) * d, d, bias=False)
        self.context_norm = RMSNorm(d, spec.eps)
        self.layers = nn.ModuleList(DraftLayer(spec) for _ in range(spec.num_layers))
        self.norm_out = RMSNorm(d, spec.eps)
        self.mask = nn.Parameter(torch.zeros(d))
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.ndim < 2:
                    continue
                std = 0.02 / math.sqrt(2 * spec.num_layers) if name.endswith(("o_proj.weight", "down_proj.weight")) \
                    else 0.02
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)
            if mask_init is not None:
                self.mask.copy_(mask_init.detach().float().reshape(d).cpu())
            else:
                self.mask.copy_(torch.randn(d, generator=generator) * 0.02)

    # ---- the context -------------------------------------------------------------------------------------

    def encode_context(self, features: Tensor) -> Tensor:
        """c of the module docstring from the concatenated tap states ``[..., T, taps * d]``."""
        return self.context_norm(self.context_proj(features.to(self.context_proj.weight.dtype)))

    def context_keys_values(self, context: Tensor, positions: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Every layer's keys and values of ``context`` ``[S, T, d]`` at ``positions`` ``[S, T]``."""
        return [layer.keys_values(context, positions) for layer in self.layers]

    # ---- the blocks --------------------------------------------------------------------------------------

    def block_inputs(self, anchor_embeddings: Tensor, slots: int | None = None) -> Tensor:
        """``[..., B, d]``: the anchor's embedding, then the mask vector B - 1 times."""
        b = self.spec.block_size if slots is None else slots
        if not 2 <= b <= self.spec.block_size:
            raise ValueError(f"a block has 2 to {self.spec.block_size} slots, not {b}")
        anchor = anchor_embeddings.to(self.mask.dtype)
        masks = self.mask.expand(*anchor.shape[:-1], b - 1, -1)
        return torch.cat([anchor[..., None, :], masks], dim=-2)

    def run_blocks(self, inputs: Tensor, positions: Tensor, context: Sequence[tuple[Tensor, Tensor]],
                   visible: Tensor | None) -> Tensor:
        """The slots' final hidden states (after ``norm_out``) ``[S, A, B, d]``."""
        h = inputs
        for layer, layer_context in zip(self.layers, context, strict=True):
            h = layer(h, positions, layer_context, visible)
        return self.norm_out(h)

    def hidden(self, features: Tensor, anchor_embeddings: Tensor, anchors: Tensor, valid: Tensor | None = None,
               checkpoint: bool = False) -> Tensor:
        """Many blocks at once. ``features`` ``[S, T, taps * d]`` are the target's tap states of each sequence;
        block ``[s, a]`` has its anchor at position ``anchors[s, a]`` (``[S, A]``), the anchor's embedding
        ``anchor_embeddings[s, a]`` (``[S, A, d]``), and sees the context of every position before its anchor
        that ``valid`` ``[S, T]`` (None: all) marks as a real token. Returns ``[S, A, B, d]``. With ``checkpoint``
        and gradients on, each layer (its keys and values of the context included) is computed again in the
        backward pass from its input, which is all it keeps; the drafter draws nothing at random, so the
        recomputation is the same function."""
        s, t = features.shape[:2]
        device = features.device
        positions = torch.arange(t, device=device).expand(s, t)
        context = self.encode_context(features)
        visible = positions[:, None, :] < anchors[:, :, None]                       # [S, A, T]
        if valid is not None:
            visible = visible & valid[:, None, :]
        offsets = torch.arange(self.spec.block_size, device=device)
        block_positions = anchors[:, :, None] + offsets
        inputs = self.block_inputs(anchor_embeddings)
        if not (checkpoint and torch.is_grad_enabled()):
            return self.run_blocks(inputs, block_positions, self.context_keys_values(context, positions), visible)
        h = inputs
        for layer in self.layers:
            h = recompute(layer.with_context, h, block_positions, context, positions, visible, use_reentrant=False,
                          preserve_rng_state=False)
        return self.norm_out(h)

    def draft(self, cache: ContextCache, anchor_embedding: Tensor, slots: int | None = None) -> Tensor:
        """One block after ``cache`` (every position before the anchor): the hidden states of its drafted slots
        ``[slots - 1, d]``. ``anchor_embedding`` is ``[d]``."""
        inputs = self.block_inputs(anchor_embedding.reshape(1, 1, -1), slots)
        offsets = torch.arange(inputs.shape[-2], device=inputs.device)
        hidden = self.run_blocks(inputs, (cache.length + offsets)[None, None], cache.keys_values(), None)
        return hidden[0, 0, 1:]


class ContextCache:
    """Every layer's keys and values of the context so far, for one sequence. ``extend`` appends the positions a
    cycle accepted; the block of a cycle is never stored. The buffers grow by doubling, so a cycle copies only what
    it adds."""

    def __init__(self, drafter: KVBlockDrafter, capacity: int = 1024) -> None:
        self.drafter, self.length, self._capacity = drafter, 0, max(1, capacity)
        self._keys: list[Tensor] = []
        self._values: list[Tensor] = []

    def _reserve(self, needed: int, like: Tensor) -> None:
        if self._keys and needed <= self._capacity:
            return
        while self._capacity < needed:
            self._capacity *= 2
        spec = self.drafter.spec
        shape = (1, spec.num_heads, self._capacity, spec.head_dim)
        keys = [like.new_zeros(shape) for _ in range(spec.num_layers)]
        values = [like.new_zeros(shape) for _ in range(spec.num_layers)]
        for index in range(len(self._keys)):
            keys[index][:, :, :self.length] = self._keys[index][:, :, :self.length]
            values[index][:, :, :self.length] = self._values[index][:, :, :self.length]
        self._keys, self._values = keys, values

    @torch.no_grad()
    def extend(self, features: Tensor) -> None:
        """Append the tap states ``[1, n, taps * d]`` of the next n positions."""
        n = features.shape[1]
        if n == 0:
            return
        context = self.drafter.encode_context(features)
        positions = torch.arange(self.length, self.length + n, device=features.device)[None]
        self._reserve(self.length + n, context)
        for index, (keys, values) in enumerate(self.drafter.context_keys_values(context, positions)):
            self._keys[index][:, :, self.length:self.length + n] = keys
            self._values[index][:, :, self.length:self.length + n] = values
        self.length += n

    def keys_values(self) -> list[tuple[Tensor, Tensor]]:
        if not self._keys:
            raise ValueError("the cache is empty: a block needs the context before its anchor")
        return [(k[:, :, :self.length], v[:, :, :self.length]) for k, v in zip(self._keys, self._values, strict=True)]


def block_logits(hidden: Tensor, head_weight: Tensor, softcap: float | None = None, banned: Sequence[int] = ()
                 ) -> Tensor:
    """The target's output layer on the drafter's hidden states ``[..., d]``: ``hidden @ head_weight.T``, soft
    capped as the target caps its own logits when ``softcap`` is given, and with ``banned`` tokens at -inf."""
    logits = hidden.to(head_weight.dtype) @ head_weight.T
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    if banned:
        logits = logits.index_fill(-1, torch.as_tensor(list(banned), device=logits.device), float("-inf"))
    return logits


# ---------------------------------------------------------------------------------------------
# the target's side
# ---------------------------------------------------------------------------------------------

def text_model(target: Any) -> Any:
    """The target's text decoder without its output layer (``Gemma4TextModel``)."""
    inner = getattr(target, "model", target)
    return getattr(inner, "language_model", inner)


@torch.no_grad()
def tap_features(target: Any, input_ids: Tensor, attention_mask: Tensor | None, taps: Sequence[int]) -> Tensor:
    """The frozen target's tap states ``[S, T, taps * d]`` of ``input_ids`` ``[S, T]`` in one causal pass, without
    its output layer. Pad on the right: positions then count from 0 on every row, and no real token sees a pad."""
    out = text_model(target)(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=list(taps))
    states = out.hidden_states
    if any(states[i] is None for i in taps):
        raise ValueError("the target did not return the tapped layers' states")
    return torch.cat([states[i] for i in taps], dim=-1)


def spec_for(target: Any, tokenizer: Any, **overrides: Any) -> DrafterSpec:
    """The drafter's shape for ``target``: its width, five taps over its layers, its tokenizer's mask token, and
    its logit soft cap; ``overrides`` replace fields (``taps`` may be a count)."""
    from chat_vpa.data import HFTokenizer

    config = target.config.get_text_config() if hasattr(target.config, "get_text_config") else target.config
    ids = HFTokenizer(tokenizer)          # E0's rule: <mask> by name where the tokenizer registers no mask token
    taps = overrides.pop("taps", 5)
    if isinstance(taps, int):
        taps = tap_layers(int(config.num_hidden_layers), taps)
    banned = sorted({int(ids.mask_id), int(ids.pad_id), int(ids.bos_id)})
    values = {"hidden_size": int(config.hidden_size), "taps": tuple(int(t) for t in taps), "mask_id": int(ids.mask_id),
              "banned": tuple(banned), "softcap": getattr(config, "final_logit_softcapping", None), **overrides}
    return DrafterSpec(**values)


def build_drafter(target: Any, spec: DrafterSpec, seed: int = 0) -> KVBlockDrafter:
    """A new drafter for ``target`` (on the CPU, float32). Two of its vectors start from the target's: the mask
    vector from the target's input embedding of the mask token, and the final norm's scale from the target's own
    final norm (its output on a vector of ones, which is that norm's scale whatever its parameters are called), so
    that the shared output layer meets states of the size it was trained on."""
    with torch.no_grad():
        mask = target.get_input_embeddings()(torch.tensor([spec.mask_id], device=target.device))[0]
        final = getattr(text_model(target), "norm", None)
        scale = None if final is None else final(torch.ones(1, 1, spec.hidden_size, device=target.device,
                                                            dtype=mask.dtype))[0, 0]
    drafter = KVBlockDrafter(spec, mask_init=mask, seed=seed)
    if scale is not None and bool(torch.isfinite(scale).all()):
        with torch.no_grad():
            drafter.norm_out.weight.copy_(scale.float().cpu())
    return drafter


def save_drafter(path: str | Path, drafter: KVBlockDrafter, **extra: Any) -> None:
    """A checkpoint of stage ``e2-kv``: the spec, the weights (float32, CPU) and ``extra`` (step, config, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu() for k, v in drafter.state_dict().items()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"stage": STAGE, "spec": drafter.spec.to_dict(), "state": state, **extra}, tmp)
    tmp.replace(path)


def load_drafter(path: str | Path, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
                 ) -> tuple[KVBlockDrafter, dict[str, Any]]:
    """The drafter of a checkpoint (a file, or a run directory's ``last.pt``) in eval mode, and the checkpoint's
    other fields."""
    path = Path(path)
    if path.is_dir():
        path = path / "last.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("stage") != STAGE:
        raise ValueError(f"{path} is not an E2 drafter checkpoint (stage {payload.get('stage')!r})")
    drafter = KVBlockDrafter(DrafterSpec.from_dict(payload["spec"]))
    drafter.load_state_dict(payload["state"])
    extra = {k: v for k, v in payload.items() if k not in ("state", "optimizer")}
    return drafter.to(device=device, dtype=dtype).eval(), {**extra, "path": str(path)}
