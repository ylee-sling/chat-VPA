# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_quant.py -- GGML's block quantisers in PyTorch, for E2 Track 2 (``docs/e2_qat.md``): what llama.cpp at
``b13002`` (``e339c7d``) stores and computes, so that a drafter can be trained against it (Q4) and the deployed
target can be mirrored in Transformers (Q3).

**Weights**, as ``ggml-quants.c`` quantises them (``quantize_row_q4_0_ref``, ``quantize_row_q8_0_ref``; gguf-py's
``quants.py`` is their numpy transcription and the tests' reference):

- Q4_0: blocks of 32 along a row. ``d`` = (the element of largest magnitude, its sign kept) / -8, in float32, and
  stored as float16; ``q = min(15, trunc(x * (1 / d) + 8.5))``, in 0 .. 15. A weight is ``(q - 8) * d16``.
- Q8_0: blocks of 32. ``d = max|x| / 127``, stored as float16; ``q = roundf(x * (1 / d))`` (half away from zero).

**Activations**, as the CPU backend hands a float input to a quantised matrix (its ``vec_dot_type``):

- a Q8_0 input (weights in Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL): AVX2's ``quantize_row_q8_0``: blocks of 32,
  ``d16 = fp16(amax / 127)``, ``q = round-half-even(x * (127 / amax))``; the dot product uses ``d16``;
- a Q8_K input (k-quant and i-quant weights): ``quantize_row_q8_K_ref``: blocks of 256, ``iscale = -127 /`` (the
  element of largest magnitude, sign kept), ``q = min(127, nearest-even(iscale * x))``, ``d = 1 / iscale`` in
  float32;
- float16 and bfloat16 weights: the input rounded to that type; float32 weights: the input as it is.

The CUDA and Vulkan backends quantise activations by rules of their own (CUDA's ``q8_1``: ``roundf(x / d)``); a
mirror built with these rules is the CPU's arithmetic and is reported as such.

Fake quantisation passes the gradient straight through (STE): the forward pass quantises and dequantises, the
backward pass is the identity.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

import torch
from torch import Tensor, nn

__all__ = ["ACTIVATION_RULES", "QK", "QK_K", "activation_rule", "engine_inputs", "fake_q4_0", "fake_q8_0",
           "q4_0_dequantize", "q4_0_quantize", "q8_0_dequantize", "q8_0_input", "q8_0_quantize", "q8_k_input",
           "quantize_input", "roundf"]

QK = 32                                     # QK4_0 = QK8_0
QK_K = 256

# A weight type's input rule on the CPU (ggml-cpu.c's type_traits_cpu[...].vec_dot_type), by GGML type name.
ACTIVATION_RULES: dict[str, str | None] = {
    "F32": None, "F16": "f16", "BF16": "bf16",
    "Q4_0": "q8_0", "Q4_1": "q8_0", "Q5_0": "q8_0", "Q5_1": "q8_0", "Q8_0": "q8_0", "IQ4_NL": "q8_0",
    "Q2_K": "q8_k", "Q3_K": "q8_k", "Q4_K": "q8_k", "Q5_K": "q8_k", "Q6_K": "q8_k", "IQ4_XS": "q8_k",
    "IQ3_S": "q8_k", "IQ3_XXS": "q8_k", "IQ2_S": "q8_k", "IQ2_XS": "q8_k", "IQ2_XXS": "q8_k", "IQ1_S": "q8_k",
    "IQ1_M": "q8_k",
}


def activation_rule(type_name: str) -> str | None:
    """The input rule of a matrix stored as ``type_name`` (``ACTIVATION_RULES``); unknown types raise."""
    if type_name not in ACTIVATION_RULES:
        raise ValueError(f"no activation rule for GGML type {type_name!r}")
    return ACTIVATION_RULES[type_name]


def _blocks(x: Tensor, size: int) -> Tensor:
    if x.shape[-1] % size:
        raise ValueError(f"the last dimension ({x.shape[-1]}) is not a multiple of the block size {size}")
    return x.reshape(*x.shape[:-1], x.shape[-1] // size, size)


def roundf(x: Tensor) -> Tensor:
    """C's ``roundf``: to the nearest integer, halves away from zero (gguf-py's ``np_roundf``)."""
    a = x.abs()
    floored = torch.floor(a)
    return torch.sign(x) * (floored + torch.floor(2.0 * (a - floored)))


def _signed_max(blocks: Tensor) -> Tensor:
    """Per block, the first element of largest magnitude with its sign (the C loops keep the first on ties)."""
    index = blocks.abs().argmax(dim=-1, keepdim=True)
    return blocks.gather(-1, index)


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------

def q4_0_quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Q4_0 of ``x`` along its last dimension: the scales ``[..., n / 32]`` (float16) and the codes ``[..., n]``
    (uint8 in 0 .. 15), as ``quantize_row_q4_0_ref`` computes them in float32."""
    blocks = _blocks(x.detach().to(torch.float32), QK)
    d = _signed_max(blocks) / -8.0
    inverse = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    codes = torch.trunc(blocks * inverse + 8.5).clamp(0, 15).to(torch.uint8)
    return d.squeeze(-1).to(torch.float16), codes.reshape(x.shape)


def q4_0_dequantize(scales: Tensor, codes: Tensor) -> Tensor:
    """Float32 weights from Q4_0 scales ``[..., n / 32]`` and codes ``[..., n]``: ``(q - 8) * d16``."""
    blocks = _blocks(codes.to(torch.float32), QK) - 8.0
    return (blocks * scales.to(torch.float32)[..., None]).reshape(codes.shape)


def q8_0_quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Q8_0 of ``x`` along its last dimension: scales ``[..., n / 32]`` (float16), codes ``[..., n]`` (int8), as
    ``quantize_row_q8_0_ref`` (and gguf-py) compute them."""
    blocks = _blocks(x.detach().to(torch.float32), QK)
    d = blocks.abs().amax(dim=-1, keepdim=True) / 127.0
    inverse = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    codes = roundf(blocks * inverse).clamp(-128, 127).to(torch.int8)
    return d.squeeze(-1).to(torch.float16), codes.reshape(x.shape)


def q8_0_dequantize(scales: Tensor, codes: Tensor) -> Tensor:
    blocks = _blocks(codes.to(torch.float32), QK)
    return (blocks * scales.to(torch.float32)[..., None]).reshape(codes.shape)


def _straight_through(x: Tensor, value: Tensor) -> Tensor:
    return x + (value.to(x.dtype) - x).detach()


def fake_q4_0(w: Tensor) -> Tensor:
    """``w`` as llama.cpp stores it in Q4_0, with the gradient passed straight through (T5's token table)."""
    return _straight_through(w, q4_0_dequantize(*q4_0_quantize(w)))


def fake_q8_0(w: Tensor) -> Tensor:
    return _straight_through(w, q8_0_dequantize(*q8_0_quantize(w)))


# ---------------------------------------------------------------------------------------------
# Activations: what a quantised matrix multiplies on the CPU
# ---------------------------------------------------------------------------------------------

def q8_0_input(x: Tensor) -> Tensor:
    """``x`` as the CPU's AVX2 ``quantize_row_q8_0`` hands it to a Q8_0 dot product (module docstring), with the
    gradient passed straight through."""
    blocks = _blocks(x.detach().to(torch.float32), QK)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).to(torch.float16).to(torch.float32)
    # A scalar over a tensor is the tensor's reciprocal times the scalar in PyTorch, one rounding more than C's
    # 127.f / amax: the division is written tensor over tensor.
    inverse = torch.where(amax != 0, torch.full_like(amax, 127.0) / torch.where(amax != 0, amax, torch.ones_like(amax)),
                          torch.zeros_like(amax))
    codes = torch.round(blocks * inverse).clamp(-128, 127)
    return _straight_through(x, (codes * scale).reshape(x.shape))


def q8_k_input(x: Tensor) -> Tensor:
    """``x`` as ``quantize_row_q8_K_ref`` hands it to a k-quant dot product (module docstring), gradient straight
    through."""
    blocks = _blocks(x.detach().to(torch.float32), QK_K)
    largest = _signed_max(blocks)
    nonzero = largest != 0
    iscale = torch.where(nonzero, torch.full_like(largest, -127.0) / torch.where(nonzero, largest,
                                                                                    torch.ones_like(largest)),
                         torch.zeros_like(largest))
    codes = torch.round(iscale * blocks).clamp(max=127)
    d = torch.where(nonzero, 1.0 / torch.where(nonzero, iscale, torch.ones_like(iscale)), torch.zeros_like(iscale))
    return _straight_through(x, (codes * d).reshape(x.shape))


def quantize_input(x: Tensor, rule: str | None) -> Tensor:
    """``x`` under an input rule of ``ACTIVATION_RULES`` (None: unchanged)."""
    if rule is None:
        return x
    if rule == "q8_0":
        return q8_0_input(x)
    if rule == "q8_k":
        return q8_k_input(x)
    if rule == "f16":
        return _straight_through(x, x.detach().to(torch.float16).to(torch.float32))
    if rule == "bf16":
        return _straight_through(x, x.detach().to(torch.bfloat16).to(torch.float32))
    raise ValueError(f"unknown input rule {rule!r}")


@contextlib.contextmanager
def engine_inputs(model: nn.Module, types: Mapping[str, str]) -> Iterator[dict[str, int]]:
    """Inside the context every ``nn.Linear`` of ``model`` named in ``types`` (module name -> GGML type of its
    weight in the deployed file) receives its input as the CPU backend hands it to that type's dot product.
    Yields the count of inputs quantised per rule. Embedding lookups are exact in llama.cpp and stay untouched."""
    modules = dict(model.named_modules())
    counts: dict[str, int] = {}
    handles: list[Any] = []
    for name, type_name in types.items():
        module = modules.get(name)
        if module is None:
            raise ValueError(f"the model has no module {name!r}")
        if not isinstance(module, nn.Linear):
            continue
        rule = activation_rule(type_name)
        if rule is None:
            continue

        def hook(_module: nn.Module, args: tuple[Any, ...], rule: str = rule) -> tuple[Any, ...]:
            counts[rule] = counts.get(rule, 0) + 1
            return (quantize_input(args[0], rule), *args[1:])

        handles.append(module.register_forward_pre_hook(hook))
    try:
        yield counts
    finally:
        for handle in handles:
            handle.remove()
