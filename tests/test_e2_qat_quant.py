# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2 Track 2's quantisers (chat_vpa/e2_qat_quant.py) against independent references: gguf-py's numpy
transcription of ggml-quants.c for the weights, and explicit per-block loops of the CPU backend's activation rules
(docs/e2_qat.md, Section 3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from chat_vpa.e2_qat_quant import (
    ACTIVATION_RULES,
    activation_rule,
    engine_inputs,
    fake_q4_0,
    fake_q8_0,
    q4_0_dequantize,
    q4_0_quantize,
    q8_0_dequantize,
    q8_0_input,
    q8_0_quantize,
    q8_k_input,
    quantize_input,
    roundf,
)

gguf = pytest.importorskip("gguf")


def _rows(seed: int, rows: int = 6, width: int = 128) -> np.ndarray:
    """Rows with the cases that decide a block's rounding: a zero block, a block whose largest element is
    negative, exact ties, and ordinary Gaussian values."""
    x = np.random.default_rng(seed).standard_normal((rows, width)).astype(np.float32)
    x[0, :32] = 0.0
    x[1, 32:64] = -np.abs(x[1, 32:64])
    x[1, 40] = -5.0
    x[2, :32] = np.arange(32, dtype=np.float32) / 4.0 - 4.0          # quarter steps: many exact halves after scaling
    return x


def _unpack_q4_0(raw: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """gguf-py's Q4_0 bytes as (scales float16 [rows, blocks], codes [rows, width]), by an explicit loop: each block
    is a float16 scale, then 16 bytes whose low nibbles are elements 0 .. 15 and high nibbles 16 .. 31."""
    rows = raw.shape[0]
    blocks = width // 32
    scales = np.zeros((rows, blocks), dtype=np.float16)
    codes = np.zeros((rows, width), dtype=np.uint8)
    for r in range(rows):
        for b in range(blocks):
            chunk = raw[r, b * 18:(b + 1) * 18]
            scales[r, b] = chunk[:2].view(np.float16)[0]
            for j in range(16):
                codes[r, b * 32 + j] = chunk[2 + j] & 0x0F
                codes[r, b * 32 + j + 16] = chunk[2 + j] >> 4
    return scales, codes


def _unpack_q8_0(raw: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    rows = raw.shape[0]
    blocks = width // 32
    scales = np.zeros((rows, blocks), dtype=np.float16)
    codes = np.zeros((rows, width), dtype=np.int8)
    for r in range(rows):
        for b in range(blocks):
            chunk = raw[r, b * 34:(b + 1) * 34]
            scales[r, b] = chunk[:2].view(np.float16)[0]
            codes[r, b * 32:(b + 1) * 32] = chunk[2:].view(np.int8)
    return scales, codes


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_q4_0_is_ggml_bit_for_bit(seed: int) -> None:
    x = _rows(seed)
    scales, codes = _unpack_q4_0(gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q4_0), x.shape[1])
    d, q = q4_0_quantize(torch.from_numpy(x))
    assert d.dtype == torch.float16 and q.dtype == torch.uint8
    np.testing.assert_array_equal(d.numpy().view(np.uint16), scales.view(np.uint16))
    np.testing.assert_array_equal(q.numpy(), codes)
    reference = gguf.quants.dequantize(gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q4_0),
                                       gguf.GGMLQuantizationType.Q4_0)
    np.testing.assert_array_equal(q4_0_dequantize(d, q).numpy(), reference)


@pytest.mark.parametrize("seed", [0, 1])
def test_q8_0_is_ggml_bit_for_bit(seed: int) -> None:
    x = _rows(seed)
    scales, codes = _unpack_q8_0(gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0), x.shape[1])
    d, q = q8_0_quantize(torch.from_numpy(x))
    np.testing.assert_array_equal(d.numpy().view(np.uint16), scales.view(np.uint16))
    np.testing.assert_array_equal(q.numpy(), codes)
    reference = gguf.quants.dequantize(gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0),
                                       gguf.GGMLQuantizationType.Q8_0)
    np.testing.assert_array_equal(q8_0_dequantize(d, q).numpy(), reference)


def test_roundf_rounds_half_away_from_zero() -> None:
    x = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.49, -0.49, 3.0])
    expected = torch.tensor([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 0.0, -0.0, 3.0])
    assert torch.equal(roundf(x), expected)


def test_fake_quantisers_pass_the_gradient_straight_through() -> None:
    w = torch.randn(4, 64, requires_grad=True)
    upstream = torch.randn(4, 64)
    for fake in (fake_q4_0, fake_q8_0):
        w.grad = None
        out = fake(w)
        (out * upstream).sum().backward()
        assert torch.equal(w.grad, upstream)
    np.testing.assert_array_equal(fake_q4_0(w).detach().numpy(),
                                  gguf.quants.dequantize(gguf.quants.quantize(w.detach().numpy(),
                                                                              gguf.GGMLQuantizationType.Q4_0),
                                                         gguf.GGMLQuantizationType.Q4_0))


def _q8_0_input_loop(x: np.ndarray) -> np.ndarray:
    """AVX2's quantize_row_q8_0 as the dot product sees it, one block at a time: d16 = fp16(amax / 127), codes =
    round-half-even(x * (127 / amax)) in float32, value = code * d16."""
    out = np.zeros_like(x)
    for r in range(x.shape[0]):
        for b in range(x.shape[1] // 32):
            block = x[r, b * 32:(b + 1) * 32].astype(np.float32)
            amax = np.float32(np.max(np.abs(block)))
            d16 = np.float32(np.float16(amax / np.float32(127.0)))
            inverse = np.float32(127.0) / amax if amax != 0 else np.float32(0.0)
            codes = np.rint(block * inverse).astype(np.float32)
            out[r, b * 32:(b + 1) * 32] = codes * d16
    return out


def _q8_k_input_loop(x: np.ndarray) -> np.ndarray:
    """quantize_row_q8_K_ref, one block of 256 at a time: the first element of largest magnitude (sign kept),
    iscale = -127 / max, codes = min(127, nearest-even(iscale * x)), value = code * (1 / iscale)."""
    out = np.zeros_like(x)
    for r in range(x.shape[0]):
        for b in range(x.shape[1] // 256):
            block = x[r, b * 256:(b + 1) * 256].astype(np.float32)
            amax, largest = np.float32(0.0), np.float32(0.0)
            for v in block:
                if abs(v) > amax:
                    amax, largest = np.float32(abs(v)), v
            if amax == 0:
                continue
            iscale = np.float32(-127.0) / largest
            codes = np.minimum(np.rint(iscale * block), 127).astype(np.float32)
            out[r, b * 256:(b + 1) * 256] = codes * (np.float32(1.0) / iscale)
    return out


@pytest.mark.parametrize("seed", [0, 3])
def test_activation_rules_match_explicit_loops(seed: int) -> None:
    x = _rows(seed, rows=4, width=512)
    np.testing.assert_array_equal(q8_0_input(torch.from_numpy(x)).numpy(), _q8_0_input_loop(x))
    np.testing.assert_array_equal(q8_k_input(torch.from_numpy(x)).numpy(), _q8_k_input_loop(x))
    t = torch.from_numpy(x)
    assert torch.equal(quantize_input(t, "f16"), t.half().float())
    assert torch.equal(quantize_input(t, "bf16"), t.bfloat16().float())
    assert quantize_input(t, None) is t
    with pytest.raises(ValueError):
        quantize_input(t, "q4_0")


def test_activation_rule_follows_the_cpu_vec_dot_types() -> None:
    assert activation_rule("Q4_0") == "q8_0" and activation_rule("Q8_0") == "q8_0"
    assert activation_rule("Q4_K") == "q8_k" and activation_rule("Q6_K") == "q8_k"
    assert activation_rule("F16") == "f16" and activation_rule("BF16") == "bf16" and activation_rule("F32") is None
    assert set(ACTIVATION_RULES.values()) == {None, "f16", "bf16", "q8_0", "q8_k"}
    with pytest.raises(ValueError):
        activation_rule("Q4_0_4_4")


def test_engine_inputs_hooks_only_the_named_linears_and_removes_its_hooks() -> None:
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.Linear(32, 32))
    x = torch.randn(3, 64)
    plain = model(x)
    with engine_inputs(model, {"0": "Q4_0", "2": "F16", "3": "F32"}) as counts:
        hooked = model(x)
    first = model[0](q8_0_input(x))
    second = model[2](model[1](first).half().float())
    np.testing.assert_allclose(hooked.detach().numpy(), model[3](second).detach().numpy(), rtol=0, atol=0)
    assert counts == {"q8_0": 1, "f16": 1}
    assert torch.equal(model(x), plain)                          # the hooks are gone
    with pytest.raises(ValueError), engine_inputs(model, {"missing": "Q4_0"}):
        pass
