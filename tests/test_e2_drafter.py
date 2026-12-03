# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""E2's drafter (chat_vpa/e2_drafter.py) against references computed independently: an explicit float64
implementation of one block over its own prefix of the context (one sequence, one block, one head at a time, keys
concatenated), complex-number rotations, and the tiny Gemma 4's own outputs. CPU, fixed seeds.

Tolerances: the module computes in float32 with float32 rotation angles; two layers of attention against the
float64 reference agree to rtol=1e-4, atol=1e-5 (the tolerance ``test_block_dfm`` uses for the same reason).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4ForConditionalGeneration"):          # pragma: no cover
    pytest.skip("this transformers release has no Gemma 4", allow_module_level=True)

from test_e1 import CHAT_TEMPLATE  # noqa: E402
from test_stage0_cli import write_checkpoint  # noqa: E402

from chat_vpa.e1_common import load_target  # noqa: E402
from chat_vpa.e2_drafter import (  # noqa: E402
    ContextCache,
    DrafterSpec,
    KVBlockDrafter,
    block_logits,
    build_drafter,
    load_drafter,
    rotate,
    save_drafter,
    spec_for,
    tap_features,
    tap_layers,
    text_model,
)

RTOL, ATOL = 1e-4, 1e-5
SHAPE = {"taps": 3, "num_layers": 2, "num_heads": 4, "block_size": 6}
HEAD_SCALE = 10.0


def write_tiny(root: Path, prompts: int = 6, head_scale: float = HEAD_SCALE) -> Path:
    """The tiny Gemma 4 with a chat template, and a prompt file, under ``root``. Its token matrix (the input
    embedding and, tied to it, the output layer) is scaled up: as initialised its logits have a standard deviation
    of 0.16 and its greedy choice is a near tie among 320 tokens, unlike a trained model's."""
    write_checkpoint(root / "model")
    model = transformers.Gemma4ForConditionalGeneration.from_pretrained(root / "model")
    with torch.no_grad():
        model.get_input_embeddings().weight.mul_(head_scale)
    model.save_pretrained(root / "model")
    tokenizer = transformers.AutoTokenizer.from_pretrained(root / "model")
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(root / "model")
    with open(root / "prompts.jsonl", "w", encoding="utf-8") as handle:
        for i in range(prompts):
            handle.write(json.dumps({"id": f"dev-{i}", "prompt": f"Count to {i + 3}, then count to {i + 3} again."}) + "\n")
    return root


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = write_tiny(tmp_path_factory.mktemp("e2"))
    model, tokenizer = load_target(root / "model", "fp32", torch.device("cpu"))
    return model, tokenizer


def randomized(target, tokenizer, seed: int = 3, **shape) -> KVBlockDrafter:
    """A drafter whose norms and mask vector are not at their initial values, so that every weight matters."""
    drafter = build_drafter(target, spec_for(target, tokenizer, **{**SHAPE, **shape}), seed).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in drafter.parameters():
            if parameter.ndim < 2:
                parameter.copy_(1.0 + 0.3 * torch.randn(parameter.shape, generator=generator))
            else:
                parameter.mul_(8.0)                      # attention far from uniform
    return drafter


def test_tap_layers_spread_from_the_second_layer_to_the_third_to_last():
    assert tap_layers(36) == (1, 9, 17, 25, 33)          # DFlash's ids for a 36-layer target
    assert tap_layers(52) == (1, 13, 25, 37, 49)         # Transformers' default for a 52-layer target
    assert tap_layers(35) == (1, 9, 17, 24, 32)          # Gemma 4 E2B; 16.5 rounds up
    assert tap_layers(7, 3) == (1, 3, 4)
    assert tap_layers(7, 1) == (2,)
    with pytest.raises(ValueError):
        tap_layers(7, 5)
    with pytest.raises(ValueError):
        tap_layers(3, 1)


def test_rotation_is_a_complex_multiplication():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    positions = torch.tensor([[0, 1, 2, 7, 30], [3, 3, 4, 100, 2000]])
    half = 4
    frequencies = 50.0 ** (-torch.arange(half, dtype=torch.float64) / half)
    z = torch.complex(x[..., :half].double(), x[..., half:].double())
    turned = z * torch.polar(torch.ones(2, 5, half, dtype=torch.float64), positions[..., None].double() * frequencies)
    expected = torch.cat([turned.real, turned.imag], dim=-1)
    torch.testing.assert_close(rotate(x, positions, 50.0).double(), expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(rotate(x, torch.zeros_like(positions), 50.0), x)


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * weight


def reference_block(drafter: KVBlockDrafter, features: torch.Tensor, anchor_embedding: torch.Tensor, anchor: int
                    ) -> torch.Tensor:
    """One block's final hidden states ``[B, d]`` in float64, written out: the context is the positions before
    ``anchor``; per head, the block's queries attend over the context's and the block's keys, concatenated."""
    spec = drafter.spec
    w = {k: v.double() for k, v in drafter.state_dict().items()}
    d, heads, hd, b = spec.hidden_size, spec.num_heads, spec.head_dim, spec.block_size
    half = hd // 2
    frequencies = spec.rope_theta ** (-torch.arange(half, dtype=torch.float64) / half)

    def turn(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        z = torch.complex(x[:, :half], x[:, half:]) * torch.polar(torch.ones(len(positions), half, dtype=torch.float64),
                                                                 positions[:, None].double() * frequencies)
        return torch.cat([z.real, z.imag], dim=-1)

    context = _rms(features[:anchor].double() @ w["context_proj.weight"].T, w["context_norm.weight"], spec.eps)
    h = torch.cat([anchor_embedding.double()[None], w["mask"].expand(b - 1, d)])
    context_positions, block_positions = torch.arange(anchor), anchor + torch.arange(b)
    for layer in range(spec.num_layers):
        p = f"layers.{layer}."
        x = _rms(h, w[p + "norm1.weight"], spec.eps)
        states, positions = torch.cat([context, x]), torch.cat([context_positions, block_positions])
        attended = []
        for head in range(heads):
            dims = slice(head * hd, (head + 1) * hd)
            q = turn(_rms((x @ w[p + "q_proj.weight"].T)[:, dims], w[p + "q_norm.weight"], spec.eps), block_positions)
            k = turn(_rms((states @ w[p + "k_proj.weight"].T)[:, dims], w[p + "k_norm.weight"], spec.eps), positions)
            v = (states @ w[p + "v_proj.weight"].T)[:, dims]
            attended.append(torch.softmax(q @ k.T / math.sqrt(hd), dim=-1) @ v)
        h = h + torch.cat(attended, dim=-1) @ w[p + "o_proj.weight"].T
        x = _rms(h, w[p + "norm2.weight"], spec.eps)
        gate = x @ w[p + "gate_proj.weight"].T
        gelu = 0.5 * gate * (1 + torch.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate ** 3)))
        h = h + (gelu * (x @ w[p + "up_proj.weight"].T)) @ w[p + "down_proj.weight"].T
    return _rms(h, w["norm_out.weight"], spec.eps)


def _case(tiny, seed: int = 0):
    target, tokenizer = tiny
    drafter = randomized(target, tokenizer)
    torch.manual_seed(seed)
    ids = torch.randint(6, 300, (2, 23))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[1, 17:] = False                                 # the second sequence is padded on the right
    features = tap_features(target, ids, valid.long(), drafter.spec.taps)
    anchors = torch.tensor([[5, 1, 16, 22], [9, 3, 12, 15]])
    embeddings = target.get_input_embeddings()(ids.gather(1, anchors)).detach()
    return target, drafter, ids, valid, features, anchors, embeddings


def test_many_blocks_at_once_are_each_the_explicit_block(tiny):
    _, drafter, _, valid, features, anchors, embeddings = _case(tiny)
    with torch.no_grad():
        hidden = drafter.hidden(features, embeddings, anchors, valid)
    assert hidden.shape == (2, 4, drafter.spec.block_size, drafter.spec.hidden_size)
    for s in range(2):
        for a in range(4):
            expected = reference_block(drafter, features[s], embeddings[s, a], int(anchors[s, a]))
            torch.testing.assert_close(hidden[s, a].double(), expected, rtol=RTOL, atol=ATOL)
    # The reference depends on what it must depend on: another anchor gives other states.
    other = reference_block(drafter, features[0], embeddings[0, 0], int(anchors[0, 0]) + 1)
    assert (other - hidden[0, 0].double()).abs().max() > 1e-2


def test_a_block_sees_only_its_own_slots_and_the_context_before_its_anchor(tiny):
    _, drafter, _, valid, features, anchors, embeddings = _case(tiny)
    with torch.no_grad():
        base = drafter.hidden(features, embeddings, anchors, valid)
        later = features.clone()
        later[0, 5:] += 1.0                                # positions 5 and after: unseen by the block anchored at 5
        changed = drafter.hidden(later, embeddings, anchors, valid)
        torch.testing.assert_close(changed[0, 0], base[0, 0])       # anchor 5
        torch.testing.assert_close(changed[0, 1], base[0, 1])       # anchor 1
        assert (changed[0, 2] - base[0, 2]).abs().max() > 1e-3      # anchor 16 sees positions 5 to 15
        swapped = embeddings.clone()
        swapped[0, 1] += 1.0                               # another block's anchor
        moved = drafter.hidden(features, swapped, anchors, valid)
        torch.testing.assert_close(moved[0, 0], base[0, 0])
        assert (moved[0, 1] - base[0, 1]).abs().max() > 1e-3
        padded = features.clone()
        padded[1, 17:] += 5.0                              # the padding's states are never read
        torch.testing.assert_close(drafter.hidden(padded, embeddings, anchors, valid)[1], base[1])


@pytest.mark.parametrize("pieces", [(9,), (4, 5), (1, 1, 3, 4)])
def test_the_cache_grown_in_pieces_drafts_what_the_batched_pass_computes(tiny, pieces):
    _, drafter, _, valid, features, anchors, embeddings = _case(tiny)
    with torch.no_grad():
        base = drafter.hidden(features, embeddings, anchors, valid)
        cache, start = ContextCache(drafter, capacity=2), 0   # a small capacity: the buffers must grow
        for piece in pieces:
            cache.extend(features[1:2, start:start + piece])
            start += piece
        assert cache.length == 9 == int(anchors[1, 0])
        drafted = drafter.draft(cache, embeddings[1, 0])
        torch.testing.assert_close(drafted, base[1, 0, 1:], rtol=1e-5, atol=1e-6)
        shorter = drafter.draft(cache, embeddings[1, 0], slots=3)     # a block of 3 slots is another block
        assert shorter.shape == (2, drafter.spec.hidden_size)
        assert cache.length == 9                            # a block is never stored
    with pytest.raises(ValueError):
        drafter.draft(ContextCache(drafter), embeddings[1, 0])
    with pytest.raises(ValueError):
        drafter.block_inputs(embeddings[1, 0], slots=drafter.spec.block_size + 1)


def test_the_tap_states_are_the_targets_layer_outputs(tiny):
    target, tokenizer = tiny
    torch.manual_seed(1)
    ids = torch.randint(6, 300, (2, 14))
    mask = torch.ones_like(ids)
    mask[1, 10:] = 0
    taps = (1, 3, 4)
    features = tap_features(target, ids, mask, taps)
    with torch.no_grad():
        everything = text_model(target)(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        alone = text_model(target)(input_ids=ids[1:, :10], attention_mask=mask[1:, :10],
                                   output_hidden_states=True).hidden_states
    assert len(everything) == 8                             # the embeddings, then the 7 layers
    expected = torch.cat([everything[i + 1] for i in taps], dim=-1)
    torch.testing.assert_close(features, expected)
    # Right padding leaves a row's real positions what they are without the padding.
    torch.testing.assert_close(features[1, :10], torch.cat([alone[i + 1][0] for i in taps], dim=-1), rtol=RTOL, atol=ATOL)


def test_block_logits_is_the_targets_own_output_layer(tiny):
    target, _ = tiny
    torch.manual_seed(2)
    ids = torch.randint(6, 300, (1, 9))
    with torch.no_grad():
        out = target(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
        last = text_model(target)(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
    head = target.get_output_embeddings().weight
    cap = target.config.get_text_config().final_logit_softcapping
    assert cap == 30.0
    torch.testing.assert_close(block_logits(last, head, cap), out.logits, rtol=1e-5, atol=1e-6)
    banned = block_logits(last, head, None, (0, 2, 4))
    assert torch.isinf(banned[..., [0, 2, 4]]).all() and torch.isfinite(banned[..., 5:]).all()
    assert torch.equal(block_logits(last, head, None)[..., 5:].argmax(-1), block_logits(last, head, cap)[..., 5:].argmax(-1))


def test_the_spec_follows_the_target_and_a_checkpoint_round_trips(tiny, tmp_path):
    target, tokenizer = tiny
    spec = spec_for(target, tokenizer, **SHAPE)
    assert spec == DrafterSpec(hidden_size=64, taps=(1, 3, 4), mask_id=4, banned=(0, 2, 4), num_layers=2, num_heads=4,
                               block_size=6, softcap=30.0)
    assert spec_for(target, tokenizer, taps=(2, 5)).taps == (2, 5)
    assert DrafterSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec
    with pytest.raises(ValueError):
        DrafterSpec(hidden_size=64, taps=(1,), mask_id=4, num_heads=5)
    drafter = build_drafter(target, spec, seed=5)
    with torch.no_grad():
        mask = target.get_input_embeddings()(torch.tensor([4]))[0]
    torch.testing.assert_close(drafter.mask.detach(), mask)             # starts from the target's mask embedding
    assert all(torch.equal(a, b) for a, b in zip(drafter.parameters(), build_drafter(target, spec, seed=5).parameters(),
                                                 strict=True))
    assert not any(q is r for q in drafter.parameters() for r in target.parameters())   # nothing of the target's
    save_drafter(tmp_path / "run" / "last.pt", drafter, step=3, steps=3, config={"gamma": 7.0})
    loaded, extra = load_drafter(tmp_path / "run")
    assert extra["step"] == 3 and extra["config"] == {"gamma": 7.0} and loaded.spec == spec and not loaded.training
    for (name, a), (_, b) in zip(drafter.state_dict().items(), loaded.state_dict().items(), strict=True):
        assert torch.equal(a, b), name
    torch.save({"stage": "e0"}, tmp_path / "other.pt")
    with pytest.raises(ValueError):
        load_drafter(tmp_path / "other.pt")


def test_the_mask_token_is_found_by_name_where_the_tokenizer_registers_none(tiny, tmp_path):
    target, tokenizer = tiny
    tokenizer.save_pretrained(tmp_path)
    bare = transformers.AutoTokenizer.from_pretrained(tmp_path)
    bare.mask_token = None                                  # as a released tokenizer may be: <mask> is only a token
    assert bare.mask_token_id is None
    assert spec_for(target, bare, **SHAPE) == spec_for(target, tokenizer, **SHAPE)


def test_recomputed_layers_give_the_same_states_and_gradients_and_keep_far_less(tiny):
    """hidden(checkpoint=True), the trainer's path: each layer, with its own keys and values of the context, is
    computed again in the backward pass. The states and every gradient are the plain path's; what autograd keeps
    outside the recomputed layers is a small part of what the plain path keeps."""
    _, drafter, _, valid, features, anchors, embeddings = _case(tiny)
    drafter.train()
    weights = torch.randn(2, 4, drafter.spec.block_size, drafter.spec.hidden_size,
                          generator=torch.Generator().manual_seed(4))
    parameters = {q.untyped_storage().data_ptr() for q in drafter.parameters()}

    def run(checkpoint: bool):
        drafter.zero_grad(set_to_none=True)
        kept: dict[int, int] = {}

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in parameters:
                kept[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            out = drafter.hidden(features, embeddings, anchors, valid, checkpoint=checkpoint)
        (out * weights).sum().backward()
        return out.detach(), {n: q.grad.clone() for n, q in drafter.named_parameters()}, sum(kept.values())

    plain, plain_grads, plain_kept = run(False)
    again, grads, kept = run(True)
    torch.testing.assert_close(again, plain, rtol=1e-6, atol=1e-7)
    assert set(grads) == set(plain_grads)
    for name, value in plain_grads.items():
        torch.testing.assert_close(grads[name], value, rtol=1e-5, atol=1e-7, msg=name)
    assert kept < plain_kept / 4, (kept, plain_kept)
    with torch.no_grad():                                   # without gradients there is nothing to recompute
        torch.testing.assert_close(drafter.hidden(features, embeddings, anchors, valid, checkpoint=True), plain,
                                   rtol=1e-6, atol=1e-7)
