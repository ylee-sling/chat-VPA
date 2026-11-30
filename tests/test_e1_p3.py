# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""P3's route (a) (``chat_vpa.e1_p3_route``, docs/e1.md Sections 11.7 and 11.13), the parts that need no LiteRT-LM
package: the integer codec against bytes written by hand (two 4-bit values per byte, the first in the low four
bits), symmetric max-abs quantisation per channel against an explicit loop, and the proposed mapping on a section
built by hand, whose weights are a reference's quantised, or its norm scales minus one. The parts that read a real
``.litertlm`` file (``drafter_section``, ``codec``, ``patch``, ``compare``) run in LiteRT-LM's environment; their dry
run on a stand-in file is in docs/e1.md, Section 11.13."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from chat_vpa import e1_p3
from chat_vpa import e1_p3_route as rt


def test_the_integer_codec_by_hand():
    # int4: 1, -2 -> low 0x1, high 0xE -> 0xE1; 7, -8 -> 0x07 | 0x80 = 0x87; an odd count leaves the high bits 0.
    assert rt.encode_integers(np.array([1, -2, 7, -8]), "INT4", 2) == bytes([0xE1, 0x87])
    assert rt.encode_integers(np.array([3, -1, 5]), "INT4", 2) == bytes([0xF3, 0x05])
    assert rt.decode_integers(np.frombuffer(bytes([0xE1, 0x87]), np.uint8), "INT4", 4).tolist() == [1, -2, 7, -8]
    assert rt.decode_integers(np.frombuffer(bytes([0xF3, 0x05]), np.uint8), "INT4", 3).tolist() == [3, -1, 5]
    assert rt.encode_integers(np.array([-128, 127, -1]), "INT8", 3) == bytes([0x80, 0x7F, 0xFF])
    rng = np.random.default_rng(0)
    for kind, low, high in (("INT4", -8, 8), ("INT8", -128, 128), ("INT16", -32768, 32768)):
        values = rng.integers(low, high, 37)
        size = {"INT4": 19, "INT8": 37, "INT16": 74}[kind]
        data = rt.encode_integers(values, kind, size)
        assert rt.decode_integers(np.frombuffer(data, np.uint8), kind, 37).tolist() == values.tolist()
    with pytest.raises(ValueError, match="bytes encoded"):
        rt.encode_integers(np.array([1, 2]), "INT8", 3)
    # The same unpacking as inspect's dequantisation (e1_p3.dequantise) with unit scales.
    raw = np.frombuffer(bytes([0xE1, 0x87]), np.uint8)
    q = {"details": "NONE", "dimension": 0, "scales": 1}
    assert e1_p3.dequantise(raw, "INT4", [4], q, np.ones(1, np.float32)).tolist() == [1, -2, 7, -8]


def test_quantisation_per_channel_is_an_explicit_loop():
    rng = np.random.default_rng(1)
    values = rng.normal(size=(4, 6))
    for dimension in (0, 1):
        integers, scales = rt.quantise(values, "INT4", dimension)
        integers = integers.reshape(values.shape)
        for c in range(values.shape[dimension]):
            channel = np.take(values, c, axis=dimension)
            scale = np.float32(np.abs(channel).max() / 7)
            assert scales[c] == scale
            expected = np.clip(np.rint(channel / np.float64(scale)), -7, 7)
            assert np.take(integers, c, axis=dimension).tolist() == expected.astype(int).tolist()
        # Dequantised, every value is within half a step of its channel's scale.
        shape = [scales.size if i == dimension else 1 for i in range(2)]
        assert np.all(np.abs(integers * scales.reshape(shape) - values) <= scales.reshape(shape) / 2 + 1e-6)
    zero = rt.quantise(np.zeros((2, 3)), "INT8", 0)
    assert zero[1].tolist() == [1.0, 1.0] and not zero[0].any()                   # a channel of zeros: scale 1


def _section(reference):
    """A section of two weights written by hand: q_proj of layer 0 as 8-bit per channel, and a norm stored as the
    reference's minus one; their weight rows, and a mapping of both."""
    q_integers, q_scales = rt.quantise(reference["model.layers.0.self_attn.q_proj.weight"], "INT8", 0)
    data = rt.encode_integers(q_integers, "INT8", q_integers.size)
    norm = (reference["model.layers.0.input_layernorm.weight"] - 1.0).astype(np.float32).tobytes()
    view = memoryview(data + q_scales.astype(np.float32).tobytes() + norm)
    q = {"buffer": 1, "short": "q", "shape": [4, 6], "type": "INT8", "quantised": True, "position": 0,
         "bytes": len(data), "quantisation": {"details": "NONE", "dimension": 0, "scales": 4},
         "tensors": [{"shape": [4, 6], "quantisation": {"details": "NONE", "dimension": 0, "scales": 4},
                      "scales": 4, "scale_position": len(data), "zero_points_zero": True}]}
    n = {"buffer": 2, "short": "n", "shape": [6], "type": "FLOAT32", "quantised": False, "quantisation": None,
         "position": len(data) + 16, "bytes": 24, "tensors": [{"shape": [6], "quantisation": None}]}
    mapping = [{"buffer": 1, "short": "q", "sources": [{"source": "model.layers.0.self_attn.q_proj.weight",
                                                         "kind": "matrix", "layout": "as is", "convention": "as is"}]},
               {"buffer": 2, "short": "n", "sources": [{"source": "model.layers.0.input_layernorm.weight",
                                                         "kind": "vector", "layout": "as is",
                                                         "convention": "minus one"}]}]
    return view, [q, n], mapping


def test_the_evidence_beside_a_placement():
    rng = np.random.default_rng(2)
    reference = {"model.layers.0.self_attn.q_proj.weight": rng.normal(size=(4, 6)),
                 "model.layers.0.input_layernorm.weight": 1.0 + rng.uniform(1, 3, 6)}
    view, weights, mapping = _section(reference)
    rows = {e["short"]: e for e in rt.evidence_for(view, weights, mapping, reference)}
    q = rows["q"]
    # The section holds the reference quantised at 8 bits: its error is what quantising the reference costs.
    assert q["relative_error"] == pytest.approx(q["quantising_the_reference"], rel=1e-6)
    assert q["relative_error"] < 0.02 and q["cosine"] > 0.999
    assert q["after_row_scales"] <= q["relative_error"] + 1e-12
    assert all(abs(r - 1) < 0.02 for r in q["spectrum_ratio"])
    n = rows["n"]["by_convention"]
    assert n["minus one"] < 1e-6 < n["as is"] and n["plus one"] > n["as is"]
    assert rows["n"]["relative_error"] == pytest.approx(n["minus one"])


class _Graph:
    """A TFLite subgraph written by hand, in ``read_graph``'s plain form."""

    def __init__(self, index: int = 0):
        self.index, self.ops, self.constants, self.count = index, [], {}, 0

    def tensor(self) -> int:
        self.count += 1
        return self.count - 1

    def const(self, name, shape, kind="FLOAT32", values=None, buffer=None) -> int:
        t = self.tensor()
        self.constants[t] = {"name": name, "shape": list(shape), "type": kind, "buffer": 1000 + t if buffer is None
                             else buffer, "quantised": kind in ("INT4", "INT8"), "values": values}
        return t

    def op(self, kind, *inputs, composite=None, body=None) -> int:
        out = self.tensor()
        self.ops.append({"kind": kind, "inputs": list(inputs), "outputs": [out], "composite": composite,
                         "body": body})
        return out

    def plain(self, inputs=()) -> dict:
        return {"index": self.index, "ops": self.ops, "constants": self.constants, "inputs": list(inputs)}


def _rms(g, x, w, minus_one=False):
    """Gemma's RMS normalisation, decomposed; ``minus_one``: the weight is stored minus one and 1 added back."""
    mean = g.op("MEAN", g.op("MUL", x, x), g.const("axis", [1], "INT32"))
    normed = g.op("MUL", x, g.op("RSQRT", g.op("ADD", mean, g.const("eps", [], values=[1e-6]))))
    if minus_one:
        w = g.op("ADD", w, g.const("one", [], values=[1.0]))
    return g.op("MUL", normed, w)


def _drafter_graph(activated_second=(), scalar_layers=(0, 1, 2, 3), scalars="argument", scalar_on="output"):
    """Google's drafter as the roles of route (a) see it: the input projection, four KV-shared layers (three
    sliding ones whose query norms share one buffer, one full), the final norm, the output projection and the
    output embedding as a composite. Every vector is a ``jax2tf_arg_*``; the input norms are stored minus one, the
    others as they are. In the layers of ``activated_second`` the second gating matrix is the activated one. A
    layer's scalar is an argument of one element or (``scalars="google"``) a constant named as Google's file names
    it, one value broadcast to [1, 1, 8]; it multiplies the layer's output, as Transformers' ``layer_scalar`` does,
    or (``scalar_on="skip"``) only the skip side of the feed-forward sum."""
    g = _Graph()
    n = iter(range(100))
    arg = lambda shape: g.const(f"jax2tf_arg_{next(n)}/ReadVariableOp", shape)  # noqa: E731
    mat = lambda name, shape: g.const(name, shape, "INT4")  # noqa: E731
    shared_q = arg([4])
    h = g.op("FULLY_CONNECTED", g.tensor(), mat("mtp/mtp_pre_proj/btm,md->btd/dot_general", [8, 24]))
    for layer in range(4):
        x = _rms(g, h, arg([8]), minus_one=True)
        q = g.op("RESHAPE", g.op("FULLY_CONNECTED", x, mat(f"layer_{layer}/attn/_pre_attention_query_fn/q_einsum/"
                                                                "reshape", [8, 8])), g.const("shape", [3], "INT32"))
        q = _rms(g, q, shared_q if layer < 3 else arg([8]))
        scores = g.op("SOFTMAX", g.op("BATCH_MATMUL", g.op("MUL", q, g.tensor()), g.tensor()))
        attention = g.op("RESHAPE", g.op("BATCH_MATMUL", scores, g.tensor()), g.const("shape", [2], "INT32"))
        o = g.op("FULLY_CONNECTED", attention, mat(f"layer_{layer}/attn/attn_vec_einsum/btH,Hd->btd/dot_general",
                                                   [8, 8]))
        h = g.op("ADD", h, _rms(g, o, arg([8])))
        x = _rms(g, h, arg([8]))
        first = g.op("FULLY_CONNECTED", x, mat(f"layer_{layer}/mlp/gating_einsum1/btd,df->btf/dot_general", [16, 8]))
        second = g.op("FULLY_CONNECTED", x, mat(f"layer_{layer}/mlp/gating_einsum2/btd,df->btf/dot_general", [16, 8]))
        if layer in activated_second:
            first, second = second, first
        down = g.op("FULLY_CONNECTED", g.op("MUL", g.op("GELU", first), second),
                    mat(f"layer_{layer}/mlp/linear/btf,fd->btd/dot_general", [8, 16]))
        branch = _rms(g, down, arg([8]))
        scalar = None
        if layer in scalar_layers:
            scalar = (arg([1]) if scalars == "argument" else g.const(
                f"layer_{layer}/post_qkv/_maybe_apply_skip_scale/broadcast_in_dim", [1, 1, 8],
                values=[0.5 + layer] * 8))
        if scalar is not None and scalar_on == "skip":
            h = g.op("ADD", g.op("MUL", h, scalar), branch)
        else:
            h = g.op("ADD", h, branch)
            if scalar is not None:
                h = g.op("MUL", h, scalar)
    x = _rms(g, h, arg([8]))
    g.op("FULLY_CONNECTED", x, mat("mtp/mtp_post_proj/btd,dm->btm/dot_general", [12, 8]))
    g.op("STABLEHLO_COMPOSITE", x, mat("decode_softmax/decode/composite", [40, 8]), composite="odml.decode_softmax")
    return g


def _roles(result):
    return {(p["role"], p["layer"]): p for p in result["placed"]}


def test_role_of_reads_fused_names_by_their_segments():
    assert rt.role_of("a/b/layer_0/mlp/linear/btf,fd->btd/dot_general") == "down"
    assert rt.role_of("a/nonlinear/x") is None                               # a segment, not a substring
    assert rt.role_of("x.y.Model_model/q_einsum/reshape") == "q"            # module prefixes are dropped
    patterns = ((("Linear_up_proj",), "up"), (("Linear_gate_proj",), "gate"))
    fused = "m/torch.nn.Linear_gate_proj;m/torch.nn.Linear_up_proj"
    assert rt.role_of(fused, patterns) == "gate"                             # the first origin that matches
    assert rt.role_of("m/Attention_self_attn;m/torch.nn.Linear_up_proj", patterns) == "up"
    roles, disagreeing = rt.buffer_roles([{"constants": {
        0: {"name": fused, "shape": [4, 4], "type": "INT4", "buffer": 7, "quantised": True},
        1: {"name": "m/torch.nn.Linear_up_proj", "shape": [4, 4], "type": "INT4", "buffer": 7, "quantised": True},
        2: {"name": "m/torch.nn.Linear_up_proj", "shape": [4, 4], "type": "INT4", "buffer": 7, "quantised": True},
        3: {"name": "m/torch.nn.Linear_up_proj", "shape": [2], "type": "INT32", "buffer": 8, "quantised": False}}}],
        patterns)
    assert roles == {7: "up"}                                            # most names win; shapes name nothing
    assert disagreeing == ["m/Linear_gate_proj: gate, up (read as up)"]


def test_every_weight_of_a_drafter_built_by_hand_gets_its_role():
    g = _drafter_graph()
    result = rt.assign_roles(g.plain(), {})
    assert result["unresolved"] == []
    assert result["layers"] == {"q": 4, "o": 4, "gating1": 4, "gating2": 4, "down": 4}
    roles = _roles(result)
    for layer in range(4):
        for role in ("q", "o", "gate", "up", "down", "input_layernorm", "q_norm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm", "layer_scalar"):
            assert (role, layer) in roles, (role, layer)
        assert roles[("input_layernorm", layer)]["convention"] == "minus one"
        assert roles[("post_feedforward_layernorm", layer)]["convention"] == "as is"
        assert roles[("layer_scalar", layer)]["kind"] == "scalar"
    for role in ("pre_projection", "post_projection", "embedding", "norm"):
        assert (role, None) in roles, role
    # The gating matrices: the first is the gate (it is activated); the names say which layer by rank.
    gate = g.constants[roles[("gate", 2)]["tensor"]]["name"]
    assert "layer_2/mlp/gating_einsum1" in gate
    # The query norms of the three sliding layers are one tensor read three times; the full layer's is its own.
    tensors = {layer: roles[("q_norm", layer)]["tensor"] for layer in range(4)}
    assert tensors[0] == tensors[1] == tensors[2] != tensors[3]
    # Each vector is considered once per reader (4 layers x 5 and the final norm), each scalar once.
    assert len(result["normalising"]) == 4 * 5 + 1 and len(result["scalars"]) == 4
    assert roles[("layer_scalar", 1)]["why"] == "after down1, before q2"
    assert roles[("layer_scalar", 3)]["why"] == "after down3, before post_projection"
    # In a layer whose second gating matrix is the activated one, that one is the gate.
    other = rt.assign_roles(_drafter_graph(activated_second=(1,)).plain(), {})
    swapped = _roles(other)
    assert "gating_einsum2" in _drafter_graph(activated_second=(1,)).constants[swapped[("gate", 1)]["tensor"]]["name"]
    assert "gating_einsum1" in g.constants[_roles(result)[("gate", 1)]["tensor"]]["name"]
    # Without the layers' scalars (folded away by a converter), every norm is still placed.
    bare = _roles(rt.assign_roles(_drafter_graph(scalar_layers=()).plain(), {}))
    assert ("layer_scalar", 0) not in bare and ("input_layernorm", 3) in bare and ("norm", None) in bare


def test_the_mapping_unites_sources_by_buffer_and_lists_what_must_be_written():
    g = _drafter_graph()
    plain = g.plain()
    result = rt.assign_roles(plain, {})
    weights, reference = [], {}
    for t, c in sorted(g.constants.items()):
        if c["type"] == "INT32" or (c["type"] == "FLOAT32" and not c["name"].startswith("jax2tf_arg_")):
            continue
        weights.append({"buffer": c["buffer"], "name": c["name"], "short": c["name"], "shape": c["shape"],
                        "type": c["type"], "quantised": c["quantised"], "argument": c["name"].startswith("jax2tf"),
                        "position": t})
    for p in result["placed"]:
        shape = g.constants[p["tensor"]]["shape"]
        reference[p["source"]] = np.ones((1,) if p["kind"] == "scalar" else shape)
    out = rt.mapping_for(weights, [result], {0: plain}, reference)
    assert out["problems"] == []
    assert {w["buffer"] for w in weights} == set(out["required"])
    shared = [m for m in out["mapping"] if m["shared"]]
    assert len(shared) == 1 and [s["source"] for s in shared[0]["sources"]] == [
        f"model.layers.{k}.self_attn.q_norm.weight" for k in range(3)]
    assert len(out["mapping"]) == len(weights)
    # A source that the drafter does not have, or of another shape, is a problem, and its buffer is left out.
    del reference["model.norm.weight"]
    reference["model.layers.0.mlp.down_proj.weight"] = np.ones((3, 3))
    worse = rt.mapping_for(weights, [result], {0: plain}, reference)
    whys = " ".join(p["why"] for p in worse["problems"])
    assert "model.norm.weight is not among" in whys and "has shape [3, 3]" in whys
    assert len(worse["mapping"]) == len(weights) - 2


def test_what_does_not_fit_is_left_unresolved():
    g = _drafter_graph()
    # An argument read between a query and its attention, beside the query norm: neither is placed.
    q = next(i for i, op in enumerate(g.ops) if op["kind"] == "FULLY_CONNECTED" and "q_einsum" in str(
        [g.constants.get(t, {}).get("name") for t in op["inputs"]]))
    out, scaled = g.ops[q]["outputs"][0], g.tensor()
    g.ops[q + 1]["inputs"][0] = scaled                                   # the query's reshape reads the product
    g.ops.insert(q + 1, {"kind": "MUL", "inputs": [out, g.const("jax2tf_arg_99", [8])], "outputs": [scaled],
                         "composite": None, "body": None})
    result = rt.assign_roles(g.plain(), {})
    assert len(result["unresolved"]) == 2 and all("before o0: 2 vectors" in u["why"] for u in result["unresolved"])
    assert ("q_norm", 0) not in _roles(result) and ("q_norm", 1) in _roles(result)
    # A constant that nothing downstream reads joins the output side's group, which then does not fit.
    g = _drafter_graph()
    g.op("MUL", g.tensor(), g.const("jax2tf_arg_98", [8]))
    result = rt.assign_roles(g.plain(), {})
    assert {u["why"] for u in result["unresolved"]} == {"before output: 3 vectors where 2 are expected"}
    assert ("layer_scalar", 3) in _roles(result)                         # the scalars are placed on their own


def test_googles_skip_scales_are_the_layers_scalars_where_they_multiply_a_layers_output():
    g = _drafter_graph(scalars="google")
    plain = g.plain()
    result = rt.assign_roles(plain, {})
    assert result["unresolved"] == []
    roles = _roles(result)
    for layer in range(4):
        p = roles[("layer_scalar", layer)]
        assert (p["kind"], p["convention"], p["source"]) == ("scalar", "as is", f"model.layers.{layer}.layer_scalar")
        assert g.constants[p["tensor"]]["values"] == [0.5 + layer] * 8      # each layer's own constant
    # They are not arguments, and a patch must still write them: the mapping lists them and broadcasts the source.
    weights = [{"buffer": c["buffer"], "name": c["name"], "short": c["name"], "shape": c["shape"], "type": c["type"],
                "quantised": c["quantised"], "argument": c["name"].startswith("jax2tf"), "position": t}
               for t, c in sorted(g.constants.items())
               if c["type"] == "INT4" or c["name"].startswith("jax2tf") or "skip_scale" in c["name"]]
    reference = {p["source"]: np.full((1,), 2.0 + p["layer"]) if p["kind"] == "scalar"
                 else np.ones(g.constants[p["tensor"]]["shape"]) for p in result["placed"]}
    out = rt.mapping_for(weights, [result], {0: plain}, reference)
    assert out["problems"] == []
    scalar_buffers = {roles[("layer_scalar", k)]["buffer"] for k in range(4)}
    assert scalar_buffers <= set(out["required"])
    rows = {m["buffer"]: m["sources"][0] for m in out["mapping"]}
    assert all(rows[b]["layout"] == "broadcast" for b in scalar_buffers)
    assert rt.transformed(reference["model.layers.2.layer_scalar"], "broadcast", "as is", [1, 1, 8]).tolist() == [
        [[4.0] * 8]]
    with pytest.raises(ValueError, match="not one scalar"):
        rt.transformed(np.ones(3), "broadcast", "as is", [1, 1, 8])
    # Without the drafter's scalar the buffer is a problem, and a plan refuses the mapping that leaves it out.
    del reference["model.layers.2.layer_scalar"]
    worse = rt.mapping_for(weights, [result], {0: plain}, reference)
    assert any("model.layers.2.layer_scalar is not among" in p["why"] for p in worse["problems"])
    assert len(worse["mapping"]) == len(out["mapping"]) - 1


def test_a_scalar_elsewhere_on_the_residual_stream_is_not_placed():
    # On the skip side of the feed-forward sum only: its product is read by the sum alone.
    result = rt.assign_roles(_drafter_graph(scalars="google", scalar_on="skip").plain(), {})
    whys = [u["why"] for u in result["unresolved"]]
    assert len(whys) == 4 and all("its product is read only by a sum" in w for w in whys)
    roles = _roles(result)
    assert not any(role == "layer_scalar" for role, _ in roles)
    for layer in range(4):                                               # the norms are placed all the same
        assert ("post_feedforward_layernorm", layer) in roles and ("input_layernorm", layer) in roles
    # Elements that differ are no scalar.
    g = _drafter_graph(scalars="google")
    scalar = next(t for t, c in g.constants.items() if "layer_1/post_qkv" in c["name"])
    g.constants[scalar]["values"] = [1.5] * 7 + [1.25]
    result = rt.assign_roles(g.plain(), {})
    assert [u["why"] for u in result["unresolved"]] == [
        "a scalar on the residual stream (after down1, before q2): its elements are not all equal: not one scalar"]
    assert ("layer_scalar", 0) in _roles(result) and ("layer_scalar", 1) not in _roles(result)


def test_a_buffer_with_a_reader_that_was_not_understood_is_not_written():
    # One skip scale read twice: once on the layer's output (placed) and once on the skip side of a sum.
    g = _drafter_graph(scalars="google")
    scalar = next(t for t, c in g.constants.items() if "layer_1/post_qkv" in c["name"])
    add = next(i for i, op in enumerate(g.ops) if op["kind"] == "MUL" and scalar in op["inputs"]) - 1
    assert g.ops[add]["kind"] == "ADD"                                    # layer 1's feed-forward sum
    skip, scaled = g.ops[add]["inputs"][0], g.tensor()
    g.ops[add]["inputs"][0] = scaled
    g.ops.insert(add, {"kind": "MUL", "inputs": [skip, scalar], "outputs": [scaled], "composite": None,
                       "body": None})
    plain = g.plain()
    result = rt.assign_roles(plain, {})
    assert ("layer_scalar", 1) in _roles(result) and len(result["unresolved"]) == 1
    weights = [{"buffer": c["buffer"], "name": c["name"], "short": c["name"], "shape": c["shape"], "type": c["type"],
                "quantised": c["quantised"], "argument": c["name"].startswith("jax2tf"), "position": t}
               for t, c in sorted(g.constants.items())
               if c["type"] == "INT4" or c["name"].startswith("jax2tf") or "skip_scale" in c["name"]]
    reference = {p["source"]: np.ones((1,)) if p["kind"] == "scalar" else np.ones(g.constants[p["tensor"]]["shape"])
                 for p in result["placed"]}
    out = rt.mapping_for(weights, [result], {0: plain}, reference)
    buffer = g.constants[scalar]["buffer"]
    assert buffer in out["required"] and buffer not in {m["buffer"] for m in out["mapping"]}
    assert any("unresolved at another" in p["why"] for p in out["problems"])


def test_a_one_broadcast_to_the_vectors_length_still_means_minus_one():
    g = _Graph()
    h = g.op("FULLY_CONNECTED", g.tensor(), g.const("mtp_pre_proj/w", [8, 24], "INT4"))
    w = g.op("ADD", g.const("ones", [8], values=[1.0] * 8), g.const("model/scale", [8]))
    mean = g.op("MEAN", g.op("MUL", h, h), g.const("axis", [1], "INT32"))
    x = g.op("MUL", g.op("MUL", h, g.op("RSQRT", g.op("ADD", mean, g.const("eps", [], values=[1e-6])))), w)
    g.op("FULLY_CONNECTED", x, g.const("q_einsum/w", [8, 8], "INT4"))
    placed = _roles(rt.assign_roles(g.plain(), {}))
    assert placed[("input_layernorm", 0)]["convention"] == "minus one"


def test_a_weight_reshaped_before_its_product_is_still_read():
    g = _Graph()
    h = g.op("FULLY_CONNECTED", g.tensor(), g.const("mtp_pre_proj/w", [8, 24], "INT4"))
    w = g.op("RESHAPE", g.const("model/scale", [8]), g.const("shape", [3], "INT32"))
    x = _rms(g, h, w, minus_one=True)
    g.op("FULLY_CONNECTED", x, g.const("q_einsum/w", [8, 8], "INT4"))
    placed = _roles(rt.assign_roles(g.plain(), {}))
    assert placed[("input_layernorm", 0)]["convention"] == "minus one"
    assert g.constants[placed[("input_layernorm", 0)]["tensor"]]["name"] == "model/scale"


def test_a_matrix_inside_a_composites_decomposition_is_applied_by_the_composite():
    g = _drafter_graph()
    plain = g.plain()
    composite = next(op for op in plain["ops"] if op["composite"] == "odml.decode_softmax")
    embedding = composite["inputs"].pop(1)                          # the table lives in the decomposition instead
    constant = plain["constants"].pop(embedding)
    body = _Graph(index=1)
    body.const(constant["name"], constant["shape"], "INT4", buffer=constant["buffer"])
    composite["body"] = 1
    result = rt.assign_roles(plain, {1: body.plain()})
    roles = _roles(result)
    assert roles[("embedding", None)]["buffer"] == constant["buffer"] and roles[("embedding", None)]["tensor"] == -1
    assert ("norm", None) in roles and result["unresolved"] == []


def test_how_a_composite_norm_stores_its_weight():
    for minus_one, expected in ((False, "as is"), (True, "minus one")):
        body = _Graph(index=1)
        x, w = body.tensor(), body.tensor()
        _rms(body, x, w, minus_one)
        g = _Graph()
        h = g.op("FULLY_CONNECTED", g.tensor(), g.const("mtp_pre_proj/w", [8, 24], "INT4"))
        weight = g.const("model/RMSNorm_input_layernorm", [8])
        normed = g.op("STABLEHLO_COMPOSITE", h, weight, composite="odml.rms_norm", body=1)
        g.op("FULLY_CONNECTED", normed, g.const("q_einsum/w", [8, 8], "INT4"))
        result = rt.assign_roles(g.plain(), {1: body.plain(inputs=[x, w])})
        assert _roles(result)[("input_layernorm", 0)]["convention"] == expected


def test_layouts():
    assert rt._layout([8, 24], [8, 24], "BATCH_MATMUL") == "as is"
    assert rt._layout([24, 8], [8, 24], None) == "transposed"
    assert rt._layout([8, 8], [8, 8], "FULLY_CONNECTED") == "as is"
    assert rt._layout([8, 8], [8, 8], "BATCH_MATMUL") is None            # a square matrix's layout is not seen
    assert rt._layout([1, 1, 8], [8], None) == "as is" and rt._layout([], [1], "MUL") == "as is"
    assert rt._layout([4, 6], [6, 5], None) is None


def _weight(buffer, shape, kind, positions, dimension=0):
    tensors = [{"shape": list(shape), "quantisation": {"details": "NONE", "dimension": dimension,
                                                       "scales": shape[dimension]},
                "scales": shape[dimension], "scale_position": p, "zero_points_zero": True} for p in positions]
    size = int(np.prod(shape))
    return {"buffer": buffer, "short": f"w{buffer}", "shape": list(shape), "type": kind, "quantised": True,
            "argument": False, "position": 0, "bytes": size // 2 if kind == "INT4" else size, "tensors": tensors}


def test_the_plan_writes_every_tensors_scales_and_refuses_what_it_must():
    rng = np.random.default_rng(3)
    w = _weight(5, (4, 6), "INT4", positions=(100, 200))
    norm = {"buffer": 6, "short": "w6", "shape": [6], "type": "FLOAT32", "quantised": False, "argument": True,
            "position": 300, "bytes": 24, "tensors": [{"shape": [6]}]}
    a = rng.normal(size=(4, 6))
    reference = {"m.a": a, "m.n1": rng.normal(size=6), "m.n2": rng.normal(size=6)}
    mapping = {"required": [5, 6], "mapping": [
        {"buffer": 5, "short": "w5", "position": 0, "sources": [{"source": "m.a", "layout": "transposed",
                                                                 "convention": "as is"}]},
        {"buffer": 6, "short": "w6", "position": 300, "sources": [{"source": "m.n1", "layout": "as is",
                                                                   "convention": "minus one"}]}]}
    with pytest.raises(ValueError, match=r"shape \[6, 4\] \(transposed\) where the file has \[4, 6\]"):
        rt._plan([w, norm], mapping, reference, "refuse")
    reference["m.a"] = a.T.copy()
    writes, rows = rt._plan([w, norm], mapping, reference, "refuse")
    by_position = dict(writes)
    assert set(by_position) == {0, 100, 200, 300}                       # the bytes, both tensors' scales, the norm
    assert by_position[100] == by_position[200]
    integers, scales = rt.quantise(a, "INT4", 0)
    assert by_position[0] == rt.encode_integers(integers, "INT4", 12) and by_position[100] == scales.tobytes()
    assert np.frombuffer(by_position[300], np.float32).tolist() == (reference["m.n1"] - 1).astype(
        np.float32).tolist()
    assert rows[0]["quantisation_error"] == pytest.approx(rt._relative(
        integers.reshape(4, 6) * scales[:, None].astype(np.float64), a))
    # A float weight must fill its buffer exactly.
    with pytest.raises(ValueError, match="24 bytes to write where the file has 20"):
        rt._plan([w, {**norm, "bytes": 20}], mapping, reference, "refuse")
    # A buffer the mapping must write but leaves out; a shared buffer whose sources differ.
    with pytest.raises(ValueError, match="leaves 1 of the 2"):
        rt._plan([w, norm], {**mapping, "mapping": mapping["mapping"][:1]}, reference, "refuse")
    mapping["mapping"][1]["sources"].append({"source": "m.n2", "layout": "as is", "convention": "minus one"})
    with pytest.raises(ValueError, match="2 sources that differ"):
        rt._plan([w, norm], mapping, reference, "refuse")
    writes, rows = rt._plan([w, norm], mapping, reference, "mean")
    mean = ((reference["m.n1"] + reference["m.n2"]) / 2 - 1).astype(np.float32)
    assert np.frombuffer(dict(writes)[300], np.float32).tolist() == mean.tolist()
    assert rows[1]["shared_spread"] == pytest.approx(rt._relative(reference["m.n1"] - 1, mean.astype(np.float64)),
                                                     rel=1e-6)


def test_the_least_squared_error_rule_is_an_explicit_search():
    rng = np.random.default_rng(4)
    values = rng.standard_t(3, size=(5, 40))                             # heavy tails: clipping pays
    values[4] = 0.0
    for dimension in (0, 1):
        integers, scales = rt.quantise(values, "INT4", dimension, "mse")
        integers = integers.reshape(values.shape)
        assert integers.min() >= -8 and integers.max() <= 7
        plain, plain_scales = rt.quantise(values, "INT4", dimension)
        plain = plain.reshape(values.shape)
        for c in range(values.shape[dimension]):
            channel = np.take(values, c, axis=dimension)
            top = np.abs(channel).max() / 7 or 1.0
            best = None
            for factor in rt.MSE_FACTORS:
                scale = np.float32(top * factor)
                q = np.clip(np.rint(channel / np.float64(scale)), -8, 7)
                error = float(np.square(q * np.float64(scale) - channel).sum())
                if best is None or error < best[0]:
                    best = (error, scale, q)
            assert scales[c] == best[1]
            assert np.take(integers, c, axis=dimension).tolist() == best[2].astype(int).tolist()
            before = np.square(np.take(plain, c, axis=dimension) * np.float64(plain_scales[c]) - channel).sum()
            assert best[0] <= before + 1e-12                             # never worse than max-abs
    rows = rt.quantise(values, "INT4", 0, "mse")
    assert (rows[1][:4] < rt.quantise(values, "INT4", 0)[1][:4]).any()   # some channel is clipped
    assert rows[1][4] == 1.0 and not rows[0].reshape(5, 40)[4].any()     # a channel of zeros
    with pytest.raises(ValueError, match="no quantisation rule"):
        rt.quantise(values, "INT4", 0, "octav")


def test_the_plans_four_bit_rule_and_its_control():
    rng = np.random.default_rng(5)
    table = _weight(7, (6, 4), "INT4", positions=(100,))
    other = _weight(8, (4, 6), "INT8", positions=(200,))
    other["position"] = 50
    reference = {"model.embed_tokens.weight": rng.standard_t(3, size=(6, 4)), "m.o": rng.normal(size=(4, 6))}
    mapping = {"required": [7, 8], "mapping": [
        {"buffer": 7, "short": "w7", "position": 0, "sources": [{
            "source": "model.embed_tokens.weight", "role": "embedding", "layout": "as is", "convention": "as is"}]},
        {"buffer": 8, "short": "w8", "position": 50, "sources": [{
            "source": "m.o", "role": "o", "layout": "as is", "convention": "as is"}]}]}
    writes, rows = rt._plan([table, other], mapping, reference, "refuse", "mse")
    integers, scales = rt.quantise(reference["model.embed_tokens.weight"], "INT4", 0, "mse")
    assert dict(writes)[0] == rt.encode_integers(integers, "INT4", 12) and dict(writes)[100] == scales.tobytes()
    eight, eight_scales = rt.quantise(reference["m.o"], "INT8", 0)       # 8 bits stay max-abs
    assert dict(writes)[50] == rt.encode_integers(eight, "INT8", 24) and dict(writes)[200] == eight_scales.tobytes()
    assert (rows[0]["rule"], rows[1]["rule"]) == ("mse", "maxabs")
    assert rows[0]["quantisation_error"] <= rows[0]["maxabs_error"] and "maxabs_error" not in rows[1]
    # The control: row i of the output table takes row i - 1's values; nothing else changes.
    shifted, rows = rt._plan([table, other], mapping, reference, "refuse", "mse", control=True)
    rolled = np.concatenate([reference["model.embed_tokens.weight"][-1:], reference["model.embed_tokens.weight"][:-1]])
    integers, scales = rt.quantise(rolled, "INT4", 0, "mse")
    assert dict(shifted)[0] == rt.encode_integers(integers, "INT4", 12) and dict(shifted)[100] == scales.tobytes()
    assert dict(shifted)[50] == dict(writes)[50] and [r["shifted"] for r in rows] == [True, False]
    with pytest.raises(ValueError, match="the mapping places none"):
        rt._plan([other], {"required": [8], "mapping": mapping["mapping"][1:]}, reference, "refuse", "mse", True)
    # A mapping of another version is refused before anything is read.
    with pytest.raises(ValueError, match="version 1, not 2"):
        rt.patch(Path("nowhere.litertlm"), Path("copy.litertlm"), Path("weights"), {"version": 1})


def _engine_dir(path, on_seconds, off_text=None, failed=None):
    """A run of e1_litert.py written by hand: 3 prompts of 100 tokens, off at 10 s each, on at ``on_seconds``."""
    path.mkdir(parents=True)
    with open(path / "samples.jsonl", "w", encoding="utf-8") as handle:
        for k, prompt in enumerate("abc"):
            text = (off_text or {}).get(prompt, f"answer {prompt}")
            modes = [("off", 10.0)] + ([("on", on_seconds[k])] if on_seconds else [])
            for mode, seconds in modes:
                handle.write(json.dumps({"id": prompt, "mode": mode, "text": text, "decode_tokens": 100,
                                         "decode_tokens_per_second": 100 / seconds}) + "\n")
    (path / "summary.json").write_text(json.dumps({
        "environment": {"runtime": "LiteRT-LM 0.20.0", "backend": "cpu", "cpu_threads": 4},
        "model": {"sha256": path.name}, "failed": failed or {}}))
    return path


def test_the_engine_tests_reading_by_hand(tmp_path):
    runs = {"google": _engine_dir(tmp_path / "google", [9.0, 10.0, 11.0]),
            "a1": _engine_dir(tmp_path / "a1", [12.0, 12.0, 12.0]),
            "a2": _engine_dir(tmp_path / "a2", [10.0, 10.0, 10.0], off_text={"b": "another answer"}),
            "control": _engine_dir(tmp_path / "control", [20.0, 20.0, 20.0]),
            "broken": _engine_dir(tmp_path / "broken", None, failed={"on": "no drafter"})}
    r = rt.read_engine(runs, resamples=400)
    assert r["prompts"] == 3 and r["without_on"] == {"broken": "no drafter"}
    files = r["files"]
    assert files["google"]["s"]["point"] == pytest.approx(1.0) and files["a1"]["s"]["point"] == pytest.approx(10 / 12)
    assert files["control"]["s"]["point"] == pytest.approx(0.5) and files["a1"]["on_tokens_per_second"] == \
        pytest.approx(100 / 12)
    ratios = {(x["rule"], x["numerator"], x["denominator"]): x for x in r["ratios"]}
    e2 = ratios[("E2", "control", "google")]
    assert e2["ratio"]["point"] == pytest.approx(0.5) and e2["ratio"]["high"] < 1 and "runs the patched" in e2["reading"]
    e3 = ratios[("E3", "a2", "a1")]
    assert e3["ratio"] == {"point": pytest.approx(1.2), "low": pytest.approx(1.2), "high": pytest.approx(1.2)}
    assert e3["reading"] == "a2's copy pays over a1's clearly"
    assert ratios[("E4", "a1", "google")]["ratio"]["point"] == pytest.approx(10 / 12)
    # Tokens per round: s over the control's s (the control's rounds yield one token each).
    assert r["tokens_per_round"]["google"]["point"] == pytest.approx(2.0)
    assert r["tokens_per_round"]["a1"]["point"] == pytest.approx((10 / 12) / 0.5) and "control" not in \
        r["tokens_per_round"]
    # E1: on is off's text in every file, but a2's off is not the reference's on one prompt.
    assert files["a2"]["on_same_text_as_off"] == 3 and files["a2"]["off_same_text_as_reference"] == 2
    assert r["e1"]["reading"] == "NOT exact everywhere: a2 (3 of 3 on = off, 2 of 3 off = the reference's)"
    text = rt.render_engine(r)
    assert "| control | 10.0 | 5.0 | 0.500 [0.500, 0.500] | 3 of 3 | 3 of 3 | 1 (assumed) |" in text
    assert "broken: speculative decoding could not start (no drafter)" in text
    assert r["e2"] == "holds" and "E2 " not in text.split("- E2:")[1].split("\n", 1)[1]
    # Without the control there is no E2 and no tokens per round; the reference is needed.
    fewer = rt.read_engine({k: runs[k] for k in ("google", "a1", "a2")}, resamples=200)
    assert fewer["tokens_per_round"] == {} and [x["rule"] for x in fewer["ratios"]] == ["E3", "E4", "E4"]
    assert "- E2 not checked: no run of the control; E3 and E4 stand without it." in rt.render_engine(fewer)
    # A control that is as fast as Google's file: the patched bytes are not shown to run, and nothing else is read.
    idle = dict(runs, control=_engine_dir(tmp_path / "idle", [9.0, 10.0, 11.0]))
    unread = rt.read_engine(idle, resamples=200)
    assert unread["e2"] == "does not hold"
    assert "- E2 does not hold: by the rule, E3 and E4 are not read." in rt.render_engine(unread)
    with pytest.raises(ValueError, match="needs the run of the reference"):
        rt.read_engine({"a1": runs["a1"]})


# ---------------------------------------------------------------------------------------------
# Section 11.15: the file's own drafter read out and written again, and the route read backwards
# ---------------------------------------------------------------------------------------------

def test_a_weight_of_the_file_goes_back_to_transformers_layout():
    rng = np.random.default_rng(6)
    matrix, vector = rng.normal(size=(4, 6)), rng.normal(size=6)
    cases = [(matrix, "as is", "as is", [4, 6]), (matrix, "transposed", "as is", [6, 4]),
             (vector, "as is", "minus one", [1, 1, 6]), (vector, "as is", "plus one", [6])]
    for values, layout, convention, shape in cases:
        held = rt.transformed(values, layout, convention, shape)
        assert list(held.shape) == shape
        assert np.allclose(rt._as_source(held, layout, convention), values, rtol=0, atol=1e-15)
    # By hand: a transposed matrix, and a weight the file stores minus one.
    assert rt._as_source(np.array([[1.0, 2.0, 3.0]]), "transposed", "as is").tolist() == [[1.0], [2.0], [3.0]]
    assert rt._as_source(np.array([[[0.5, -0.25]]]), "as is", "minus one").tolist() == [1.5, 0.75]
    # One value broadcast over a constant comes back as that value; a constant that is not one value does not.
    held = rt.transformed(np.array([0.25]), "broadcast", "as is", [1, 1, 3])
    assert rt._as_source(held, "broadcast", "as is").tolist() == [0.25]
    with pytest.raises(ValueError, match="holds different values"):
        rt._as_source(np.array([0.25, 0.5]), "broadcast", "as is")


def test_the_files_own_drafter_is_read_out_by_the_mapping():
    rng = np.random.default_rng(7)
    reference = {"model.layers.0.self_attn.q_proj.weight": rng.normal(size=(4, 6)),
                 "model.layers.0.input_layernorm.weight": 1.0 + rng.uniform(1, 3, 6)}
    view, weights, mapping = _section(reference)
    state = rt.extract(view, weights, mapping)
    assert set(state) == set(reference)
    # What the file holds, by hand: the 8-bit integers times their scales; the norm as float32 plus one.
    integers, scales = rt.quantise(reference["model.layers.0.self_attn.q_proj.weight"], "INT8", 0)
    by_hand = integers.reshape(4, 6).astype(np.float64) * scales.astype(np.float64)[:, None]
    assert np.array_equal(state["model.layers.0.self_attn.q_proj.weight"], by_hand)
    norm = (reference["model.layers.0.input_layernorm.weight"] - 1.0).astype(np.float32).astype(np.float64) + 1.0
    assert np.array_equal(state["model.layers.0.input_layernorm.weight"], norm)
    # Written again by the plan, the weights are the file's bytes: the route's null test through its own quantiser.
    for w in weights:
        w.setdefault("argument", False)
    plan = {"required": [1, 2], "mapping": [{**m, "position": w["position"]}
                                            for m, w in zip(mapping, weights, strict=True)]}
    writes, rows = rt._plan(weights, plan, state, "refuse", "mse")
    for position, data in writes:
        assert bytes(view[position:position + len(data)]) == data
    assert max(r["quantisation_error"] for r in rows) < 1e-7
    # A shared buffer gives each source its values; one source in two buffers must agree with itself.
    shared = [{**mapping[1], "sources": [mapping[1]["sources"][0],
                                         {**mapping[1]["sources"][0], "source": "model.layers.1.input_layernorm.weight"}]}]
    both = rt.extract(view, weights, shared)
    assert np.array_equal(both["model.layers.0.input_layernorm.weight"], both["model.layers.1.input_layernorm.weight"])
    twice = [mapping[1], {**mapping[1], "sources": [{**mapping[1]["sources"][0], "convention": "as is"}]}]
    with pytest.raises(ValueError, match="several buffers whose values differ"):
        rt.extract(view, weights, twice)
    with pytest.raises(ValueError, match="not this file's"):
        rt.extract(view, weights, [{**mapping[0], "buffer": 9}])


def test_four_bit_weights_of_the_file_come_back_under_a_permutation():
    """A 4-bit weight whose channels reach an end of [-8, 7] (Google's do, ``codec``) is written again without an
    error by the least-squared-error rule, and a permutation of its channels or within them permutes its integers
    and scales and changes none."""
    rng = np.random.default_rng(8)
    integers = rng.integers(-6, 7, size=(5, 8))
    integers[:, 0] = [-8, 7, -8, -7, 7]                                  # an end of the range in every channel
    scales = rng.uniform(0.01, 0.2, 5).astype(np.float32)
    values = integers * scales.astype(np.float64)[:, None]
    again, again_scales = rt.quantise(values, "INT4", 0, "mse")
    assert again.reshape(5, 8).tolist() == integers.tolist() and again_scales.tolist() == scales.tolist()
    rows, columns = rng.permutation(5), rng.permutation(8)
    moved, moved_scales = rt.quantise(values[rows][:, columns], "INT4", 0, "mse")
    assert moved.reshape(5, 8).tolist() == integers[rows][:, columns].tolist()
    assert moved_scales.tolist() == scales[rows].tolist()
    # A uniform factor moves the scales and no integer.
    scaled, scaled_scales = rt.quantise(values / 2.0, "INT4", 0, "mse")
    assert scaled.reshape(5, 8).tolist() == integers.tolist()
    assert np.allclose(scaled_scales, scales / 2.0, rtol=1e-7, atol=0)
    # 8-bit weights by max-abs, the file's own rule there.
    eight = rng.integers(-100, 101, size=(3, 6))
    eight[:, 1] = [127, -127, 127]
    eight_scales = rng.uniform(0.001, 0.01, 3).astype(np.float32)
    back, back_scales = rt.quantise(eight * eight_scales.astype(np.float64)[:, None] * 3.0, "INT8", 0)
    assert back.reshape(3, 6).tolist() == eight.tolist()
    assert np.allclose(back_scales, eight_scales * 3.0, rtol=1e-7, atol=0)


def _tiny_drafter_and_call():
    """Transformers' own drafter (the tiny one of test_e1_train, float64, random weights and random layer scalars)
    and one call of it as its candidate generator makes it, on the tiny target's own keys and states."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4AssistantForCausalLM"):          # pragma: no cover
        pytest.skip("this transformers release has no Gemma 4 drafter")
    import tempfile

    from test_e1_train import VOCAB, _drafter_config
    from test_stage0_cli import write_checkpoint

    torch.manual_seed(5)
    drafter = transformers.Gemma4AssistantForCausalLM(_drafter_config()).double().eval()
    generator = torch.Generator().manual_seed(6)
    with torch.no_grad():
        for parameter in drafter.parameters():
            parameter.add_(0.2 * torch.randn(parameter.shape, generator=generator, dtype=torch.float64))
        for layer in drafter.model.layers:                              # buffers: ones unless a checkpoint sets them
            layer.layer_scalar.fill_(0.3 + float(torch.rand((), generator=generator)))
        drafter.masked_embedding.token_ordering.copy_(torch.randperm(VOCAB, generator=generator))
    with tempfile.TemporaryDirectory() as root:
        write_checkpoint(Path(root) / "model")
        target = transformers.Gemma4ForConditionalGeneration.from_pretrained(Path(root) / "model",
                                                                            dtype=torch.float64).eval()
    ids = [2] + torch.randint(6, VOCAB, (12,), generator=generator).tolist()
    q = 9
    with torch.no_grad():
        out = target(input_ids=torch.tensor([ids[:q]]), output_hidden_states=True, return_shared_kv_states=True,
                     use_cache=False)
    kv = {name: (v[0][:, :, :q + 1], v[1][:, :, :q + 1]) for name, v in out.shared_kv_states.items()}
    inputs = torch.cat([target.get_input_embeddings()(torch.tensor([[ids[q]]])), out.hidden_states[-1][:, -1:]], -1)

    def call(model):
        with torch.no_grad():
            return model(inputs_embeds=inputs, attention_mask=torch.ones(1, q + 1, dtype=torch.long),
                         position_ids=torch.tensor([[q]]), shared_kv_states=kv, use_cache=False)

    def with_state(state):
        other = transformers.Gemma4AssistantForCausalLM(_drafter_config()).double().eval()
        tensors = drafter.state_dict()
        for key, value in state.items():
            tensors[key] = torch.from_numpy(np.ascontiguousarray(value)).reshape(tensors[key].shape)
        other.load_state_dict(tensors)
        return other

    state = {k: v.numpy().copy() for k, v in drafter.state_dict().items() if v.is_floating_point()}
    return drafter, state, call, with_state


# Gemma 4's RMSNorm computes in float32 whatever the precision of its input, so two float64 drafters that are the
# same function agree to float32's rounding carried through four normalised layers (seen: 1.1e-6 on logits of
# order 5); a symmetry that is not one moves the logits at order 1 (the last assertions).
SAME = {"rtol": 1e-4, "atol": 2e-5}


def test_the_symmetries_leave_transformers_own_drafter_as_it_was():
    drafter, state, call, with_state = _tiny_drafter_and_call()
    before = call(drafter)
    assert float(before.logits.max() - before.logits.min()) > 1.0        # logits of a useful size
    for kinds in (["stream"], ["units"], ["scale"], list(rt.SYMMETRIES)):
        new, how = rt.symmetric(state, kinds, seed=1)
        assert set(new) == set(state) and how["seed"] == 1 and set(how) == {"seed", *kinds}
        after = call(with_state(new))
        assert np.allclose(after.logits.numpy(), before.logits.numpy(), **SAME), kinds
        assert np.allclose(after.last_hidden_state.numpy(), before.last_hidden_state.numpy(), **SAME), kinds
        assert int(after.logits.argmax()) == int(before.logits.argmax())
        # Other numbers: most weights moved, and by a lot.
        moved = [k for k in state if not np.allclose(new[k].reshape(-1), state[k].reshape(-1), rtol=0.05, atol=0)]
        assert len(moved) >= {"stream": 40, "units": 12, "scale": 30}[kinds[0]] or len(kinds) > 1, kinds
    new, how = rt.symmetric(state, rt.SYMMETRIES, seed=1)
    # On the stream: two projections, the table under both of its names, the centroids, the final norm, and per
    # layer five matrices and four norms: 6 + 4 * 9 = 42.
    assert how["stream"] == {"width": 32, "weights_moved": 42} and how["units"] == {str(k): 64 for k in range(4)}
    assert how["scale"]["stream"] == {"0": 2.0, "1": 3.0, "2": 4.0, "3": 5.0}
    # What the scalings are, by hand, on layer 1 (no permutation): the stream into it times 3.
    scaled, _ = rt.symmetric(state, ["scale"])
    layer = "model.layers.1."
    assert np.allclose(scaled["model.layers.0.layer_scalar"], state["model.layers.0.layer_scalar"] * 3 / 2)
    assert np.allclose(scaled[layer + "layer_scalar"], state[layer + "layer_scalar"] * 4 / 3)
    for name, factor in (("post_attention_layernorm", 3), ("post_feedforward_layernorm", 3), ("input_layernorm", 3),
                         ("pre_feedforward_layernorm", 2)):
        assert np.allclose(scaled[layer + name + ".weight"], state[layer + name + ".weight"] * factor)
    for name, factor in (("mlp.gate_proj", 0.5), ("mlp.up_proj", 0.5), ("mlp.down_proj", 1), ("self_attn.q_proj", 1),
                         ("self_attn.o_proj", 1), ("self_attn.q_norm", 1)):
        assert np.allclose(scaled[layer + name + ".weight"], state[layer + name + ".weight"] * factor)
    assert np.allclose(scaled["pre_projection.weight"], state["pre_projection.weight"] * 2)
    assert np.allclose(scaled["model.norm.weight"], state["model.norm.weight"] * 2)
    for name in ("lm_head.weight", "model.embed_tokens.weight", "post_projection.weight",
                 "masked_embedding.centroids.weight"):
        assert np.allclose(scaled[name], state[name] / 2)
    # The checks have teeth: each of these is the symmetric drafter with one piece left as it was, which is what a
    # weight in another role, or a vector stored under another convention, would amount to in a file.
    reference = before.logits.numpy()
    broken = [("a pre-feed-forward norm taken for another vector", "model.layers.2.pre_feedforward_layernorm.weight"),
              ("a post-attention norm left out", "model.layers.0.post_attention_layernorm.weight"),
              ("a layer scalar left out", "model.layers.1.layer_scalar"),
              ("an input projection left out", "pre_projection.weight"),
              ("a gate projection left out", "model.layers.3.mlp.gate_proj.weight"),
              ("a norm on the stream left unpermuted", "model.layers.1.input_layernorm.weight"),
              ("the token table left out", "lm_head.weight")]
    for what, key in broken:
        wrong = dict(new)
        wrong[key] = state[key]
        if key == "lm_head.weight":
            wrong["model.embed_tokens.weight"] = state[key]              # tied: one tensor in Transformers
        moved = call(with_state(wrong)).logits.numpy()
        assert float(np.abs(moved - reference).max()) > 0.05, what
    # A norm stored minus one does not survive the scalings: scaling (w - 1) is not scaling w.
    key = "model.layers.2.post_feedforward_layernorm.weight"
    wrong = dict(scaled)
    wrong[key] = (state[key] - 1.0) * 4.0 + 1.0
    assert float(np.abs(call(with_state(wrong)).logits.numpy() - reference).max()) > 0.05
    # What it refuses.
    with pytest.raises(ValueError, match="no symmetry called mirror"):
        rt.symmetric(state, ["mirror"])
    with pytest.raises(ValueError, match="where it meets the residual stream is not known"):
        rt.symmetric({**state, "model.layers.0.adapter.weight": np.zeros((2, 2))}, ["stream"])
    with pytest.raises(ValueError, match="needs model.layers.0.layer_scalar"):
        rt.symmetric({k: v for k, v in state.items() if k != "model.layers.0.layer_scalar"}, ["scale"])
    with pytest.raises(ValueError, match="its rows are not the stream's 32"):
        rt.symmetric({**state, "model.layers.0.mlp.down_proj.weight": np.zeros((31, 64))}, ["stream"])


def test_noise_of_the_size_asked_for_on_the_weights_named():
    rng = np.random.default_rng(9)
    state = {"a": rng.normal(size=(6, 8)), "b": rng.normal(size=(6, 8)) * 30.0, "c": rng.normal(size=5)}
    out = rt.with_noise(state, ["b", "a", "a"], 0.19, seed=3)
    assert out["c"] is state["c"]
    for key in ("a", "b"):
        assert np.linalg.norm(out[key] - state[key]) / np.linalg.norm(state[key]) == pytest.approx(0.19, rel=1e-12)
    # Its own draws per weight, the same for the same seed, others for another.
    assert not np.allclose((out["a"] - state["a"]) * 30.0, out["b"] - state["b"], rtol=0, atol=1e-3)
    assert np.array_equal(rt.with_noise(state, ["a", "b"], 0.19, seed=3)["a"], out["a"])
    assert not np.array_equal(rt.with_noise(state, ["a", "b"], 0.19, seed=4)["a"], out["a"])
    assert np.array_equal(rt.with_noise(state, ["a"], 0.0)["a"], state["a"])
    with pytest.raises(ValueError, match="cannot be negative"):
        rt.with_noise(state, ["a"], -0.1)
    # What a patch refuses before it reads anything.
    for arguments, why in (({"own": True, "weights": Path("a1")}, "goes with neither"),
                           ({"own": True, "control": True}, "goes with neither"),
                           ({"null": True, "noise": 0.1}, "takes neither"),
                           ({"null": True, "symmetry": ["units"]}, "takes neither")):
        given = {"weights": None, "mapping": {"version": rt.MAPPING_VERSION}, **arguments}
        with pytest.raises(ValueError, match=why):
            rt.patch(Path("nowhere.litertlm"), Path("copy.litertlm"), **given)
    with pytest.raises(ValueError, match="--weights or --own"):
        rt.patch(Path("nowhere.litertlm"), Path("copy.litertlm"), None, {"version": rt.MAPPING_VERSION})


def test_the_input_projection_by_half_of_its_input():
    rng = np.random.default_rng(10)
    a1 = rng.normal(size=(4, 12))                                        # Transformers: [width, 2 H], H = 6
    held = a1.copy()
    held[:, :6] *= 0.25                                                  # a file whose embedding half is 4x smaller
    held[:, 6:] = 0.5 * held[:, 6:] + rng.normal(size=(4, 6))            # and whose other half is only related
    by_hand = []
    for columns in (slice(0, 6), slice(6, 12)):
        p, r = held[:, columns], a1[:, columns]
        by_hand.append((np.linalg.norm(p) / np.linalg.norm(r), (p * r).sum() / np.linalg.norm(p) / np.linalg.norm(r)))
    halves = rt._halves(held, a1)
    assert [h["half"] for h in halves] == ["the token's embedding", "the activations"]
    assert [(h["norm_ratio"], h["cosine"]) for h in halves] == [pytest.approx(x) for x in by_hand]
    assert halves[0]["norm_ratio"] == pytest.approx(0.25) and halves[0]["cosine"] == pytest.approx(1.0)
    # Beside the placement of a file's input projection, which the file holds transposed here.
    data = np.ascontiguousarray(held.T, dtype=np.float32).tobytes()
    w = {"buffer": 3, "short": "pre", "shape": [12, 4], "type": "FLOAT32", "quantised": False, "quantisation": None,
         "position": 0, "bytes": len(data), "tensors": [{"shape": [12, 4], "quantisation": None}]}
    mapping = [{"buffer": 3, "short": "pre", "sources": [{"source": "pre_projection.weight", "role": "pre_projection",
                                                           "kind": "matrix", "layout": "transposed",
                                                           "convention": "as is"}]}]
    (row,) = rt.evidence_for(memoryview(data), [w], mapping, {"pre_projection.weight": a1})
    assert [(h["norm_ratio"], h["cosine"]) for h in row["halves"]] == [pytest.approx(x, rel=1e-6) for x in by_hand]
    result = {"model": "m", "section": 11, "subgraphs": [0], "assistant": "a1", "weights": 1, "required": [3],
              "mapped": 1, "layers": [], "unplaced": [], "reference_scalars": {}, "shared": [],
              "names_disagreeing": [], "sources_in_several_buffers": {}, "problems": [], "evidence": [row],
              "residual_scalars": [], "constants": []}
    assert ("pre by half of its input (the file's columns against A1's): the token's embedding: 0.250 of A1's size, "
            "cosine 1.000; the activations: ") in rt.render_relate(result)


def test_a_safetensors_file_written_by_hand_and_a_templates_tensors_replaced(tmp_path):
    numpy_files = pytest.importorskip("safetensors.numpy")
    rng = np.random.default_rng(11)
    table = rng.normal(size=(5, 4)).astype(np.float32)
    template = {"lm_head.weight": table, "model.norm.weight": rng.normal(size=4).astype(np.float16),
                "model.layers.0.layer_scalar": np.array([0.5], dtype=np.float32),
                "masked_embedding.centroids.weight": rng.normal(size=(2, 4)).astype(np.float32),
                "masked_embedding.token_ordering": np.arange(5, dtype=np.int64)[::-1].copy()}
    numpy_files.save_file(template, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    metadata, tensors = rt.read_safetensors_raw(tmp_path / "model.safetensors")
    assert metadata == {"format": "pt"} and tensors["masked_embedding.token_ordering"][:2] == ("I64", [5])
    assert tensors["model.norm.weight"][2] == template["model.norm.weight"].tobytes()
    # The file's drafter over its namesakes: the table under the name the template saved it by, a vector in the
    # template's shape, everything else kept byte for byte.
    state = {"model.embed_tokens.weight": rng.normal(size=(5, 4)), "model.norm.weight": rng.normal(size=(1, 1, 4)),
             "model.layers.0.layer_scalar": np.array([0.25])}
    new, replaced, kept = rt.replace_tensors(tensors, state)
    assert sorted(replaced) == ["lm_head.weight", "model.layers.0.layer_scalar", "model.norm.weight"]
    assert sorted(k["name"] for k in kept) == ["masked_embedding.centroids.weight", "masked_embedding.token_ordering"]
    rt.write_safetensors(tmp_path / "out.safetensors", new, metadata)
    back = numpy_files.load_file(str(tmp_path / "out.safetensors"))      # the safetensors package reads it
    assert set(back) == set(template)
    assert np.array_equal(back["lm_head.weight"], state["model.embed_tokens.weight"].astype(np.float32))
    assert back["model.norm.weight"].dtype == np.float32 and np.array_equal(
        back["model.norm.weight"], state["model.norm.weight"].reshape(4).astype(np.float32))
    assert back["model.layers.0.layer_scalar"].tolist() == [0.25]
    for name in ("masked_embedding.centroids.weight", "masked_embedding.token_ordering"):
        assert back[name].dtype == template[name].dtype and np.array_equal(back[name], template[name])
    assert rt.read_safetensors_raw(tmp_path / "out.safetensors")[0] == {"format": "pt"}
    # Refused: a matrix of another shape (a transposed one), and a tensor the template does not hold.
    with pytest.raises(ValueError, match=r"lm_head.weight: the file holds shape \[4, 5\], the template \[5, 4\]"):
        rt.replace_tensors(tensors, {"model.embed_tokens.weight": np.zeros((4, 5))})
    with pytest.raises(ValueError, match="the template does not hold model.layers.7.layer_scalar"):
        rt.replace_tensors(tensors, {"model.layers.7.layer_scalar": np.array([1.0])})


def test_the_self_tests_rule_by_hand(tmp_path):
    """S1 of Section 11.15: s(the same function in other numbers) / s(Google's file) inside [0.90, 1.10]."""
    google = _engine_dir(tmp_path / "google", [9.0, 10.0, 11.0])
    control = _engine_dir(tmp_path / "control", [20.0, 20.0, 20.0])
    cases = {"kept": ([9.5, 10.0, 10.5], "inside [0.90, 1.10]: the route keeps Google's drafter"),
             "lost": ([19.0, 20.0, 21.0], "below 0.90: the route does NOT keep Google's drafter"),
             "between": ([10.0, 10.0, 14.0], "not resolved (the interval is not inside [0.90, 1.10])")}
    for name, (seconds, reading) in cases.items():
        runs = {"google": google, "control": control, "sym": _engine_dir(tmp_path / name, seconds),
                "noise": _engine_dir(tmp_path / f"{name}-noise", [12.0, 12.0, 12.0])}
        r = rt.read_engine(runs, resamples=400)
        rules = {(x["rule"], x["numerator"]): x for x in r["ratios"]}
        s1 = rules[("S1", "sym")]
        assert s1["ratio"]["point"] == pytest.approx((300 / sum(seconds)) / (300 / 30.0))
        assert s1["reading"].startswith(reading), name
        assert ("E4", "sym") not in rules and ("E4", "noise") in rules   # the noise copy is described, not read
        assert r["tokens_per_round"]["noise"]["point"] == pytest.approx((10 / 12) / 0.5)
        assert f"- S1: s(sym) / s(google) = {s1['ratio']['point']:.3f}" in rt.render_engine(r)
    # By hand, the middle case: the three prompts' resamples run from 30 / 34 to 30 / 30, which leaves the band.
    assert 30 / 34 < 0.90 < 30 / 30
    # A copy of fewer symmetries (sym-units) is read by S1 too; another tag can be named as such a copy.
    r = rt.read_engine({"google": google, "sym-units": _engine_dir(tmp_path / "u", [9.0, 10.0, 11.0]),
                        "symbols": _engine_dir(tmp_path / "s", [9.0, 10.0, 11.0])}, resamples=200)
    assert [(x["rule"], x["numerator"]) for x in r["ratios"]] == [("S1", "sym-units"), ("E4", "symbols")]
    r = rt.read_engine({"google": google, "again": _engine_dir(tmp_path / "again", [9.0, 10.0, 11.0])},
                       resamples=200, same=("again",))
    assert [x["rule"] for x in r["ratios"]] == ["S1"] and r["ratios"][0]["ratio"]["point"] == pytest.approx(1.0)


def test_transformers_loads_a_drafter_written_over_its_template(tmp_path):
    """The route read backwards, without the file: a drafter's tensors written over a template's directory by
    ``replace_tensors`` and ``write_safetensors`` load in Transformers and compute what they should. The tensors
    written are the template's own drafter after the three symmetries, so the loaded drafter must be the
    template's function in other numbers; what the template alone holds (the token ordering) is kept."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    drafter, state, call, _ = _tiny_drafter_and_call()
    template = tmp_path / "template"
    drafter.save_pretrained(template)
    (file,) = sorted(template.glob("*.safetensors"))
    metadata, tensors = rt.read_safetensors_raw(file)
    new, how = rt.symmetric(state, rt.SYMMETRIES, seed=2)
    written, replaced, kept = rt.replace_tensors(tensors, new)
    assert [k["name"] for k in kept] == ["masked_embedding.token_ordering"]
    assert len(replaced) == len(tensors) - 1 and all(written[name][0] == "F32" for name in replaced)
    out = tmp_path / "read-out"
    out.mkdir()
    (out / "config.json").write_text((template / "config.json").read_text())
    rt.write_safetensors(out / file.name, written, metadata)
    loaded = transformers.Gemma4AssistantForCausalLM.from_pretrained(out, dtype=torch.float64).eval()
    assert torch.equal(loaded.masked_embedding.token_ordering, drafter.masked_embedding.token_ordering)
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight                 # still tied
    table = np.asarray(new["lm_head.weight"], dtype=np.float32)
    assert np.array_equal(loaded.lm_head.weight.detach().numpy().astype(np.float32), table)
    scalars = [float(layer.layer_scalar) for layer in loaded.model.layers]
    assert scalars == pytest.approx([float(new[f"model.layers.{k}.layer_scalar"][0]) for k in range(4)], rel=1e-6)
    assert scalars != pytest.approx([float(state[f"model.layers.{k}.layer_scalar"][0]) for k in range(4)], rel=1e-2)
    before, after = call(drafter), call(loaded)
    # float32 weights in a float64 drafter: its rounding beside the norms' (SAME's reason).
    assert np.allclose(after.logits.numpy(), before.logits.numpy(), **SAME)
    assert np.allclose(after.last_hidden_state.numpy(), before.last_hidden_state.numpy(), **SAME)
    assert int(after.logits.argmax()) == int(before.logits.argmax())


def test_how_a_graph_applies_each_quantised_matrix():
    """Section 11.16: where a quantised matrix meets a float input in a fully-connected or batch-matmul operator,
    LiteRT's XNNPACK delegate quantises that input to 8 bits; a DEQUANTIZE on the way, an integer input or another
    operator means it does not."""
    g = _Graph()
    x, ids, eight = g.tensor(), g.tensor(), g.tensor()
    direct = g.const("gating_einsum1/dot_general", [8, 4], "INT4")
    unpacked = g.const("q_einsum/dot_general", [8, 4], "INT8")
    turned = g.const("attn_vec_einsum/dot_general", [4, 8], "INT8")
    static = g.const("linear/dot_general", [8, 4], "INT8")
    table = g.const("decode_softmax/decode", [16, 4], "INT4")
    g.const("float_matrix", [8, 4], "FLOAT32")
    order = g.const("perm", [2], "INT32")
    g.op("FULLY_CONNECTED", x, direct)
    g.op("FULLY_CONNECTED", x, g.op("DEQUANTIZE", unpacked))
    g.op("BATCH_MATMUL", x, g.op("TRANSPOSE", turned, order))
    g.op("FULLY_CONNECTED", eight, static)
    g.op("GATHER", table, ids)
    g.op("FULLY_CONNECTED", x, table)                              # the same table applied to a float input
    graph = g.plain(inputs=[x, ids, eight])
    graph["tensors"] = {t: {"name": f"t{t}", "type": "FLOAT32", "shape": []} for t in range(g.count)}
    graph["tensors"][ids]["type"], graph["tensors"][eight]["type"] = "INT32", "INT8"
    rows = {(r["name"], r["applied_by"]): r for r in rt.readers_of(graph)}
    assert set(rows) == {("gating_einsum1/dot_general", "FULLY_CONNECTED"), ("q_einsum/dot_general", "FULLY_CONNECTED"),
                         ("attn_vec_einsum/dot_general", "BATCH_MATMUL"), ("linear/dot_general", "FULLY_CONNECTED"),
                         ("decode_softmax/decode", "GATHER"), ("decode_softmax/decode", "FULLY_CONNECTED")}
    expected = {("gating_einsum1/dot_general", "FULLY_CONNECTED"): ([], ["FLOAT32"], True),
                ("q_einsum/dot_general", "FULLY_CONNECTED"): (["DEQUANTIZE"], ["FLOAT32"], False),
                ("attn_vec_einsum/dot_general", "BATCH_MATMUL"): (["TRANSPOSE"], ["FLOAT32"], True),
                ("linear/dot_general", "FULLY_CONNECTED"): ([], ["INT8"], False),
                ("decode_softmax/decode", "GATHER"): ([], ["INT32"], False),
                ("decode_softmax/decode", "FULLY_CONNECTED"): ([], ["FLOAT32"], True)}
    for key, (through, inputs, dynamic) in expected.items():
        assert (rows[key]["through"], rows[key]["inputs"], rows[key]["dynamic"]) == (through, inputs, dynamic), key
    text = rt.render_readers({"model": "m", "section": 11, "signatures": [0], "matrices": list(rows.values()),
                              "inputs": [{"name": "activations", "type": "FLOAT32", "shape": [1, 1, 8],
                                          "read_by": ["FULLY_CONNECTED"]}], "operators": {"FULLY_CONNECTED": 4}})
    assert "6 applications of a quantised matrix; in 3 the matrix reaches" in text
    assert "| q_einsum/dot_general | INT8 | [8, 4] | DEQUANTIZE | FULLY_CONNECTED | FLOAT32 | no |" in text
    assert "| activations | FLOAT32 | [1, 1, 8] | FULLY_CONNECTED |" in text
    # A copy's layout is its weights' places, sizes, types and shapes, in order.
    weights = [{"buffer": 3, "position": 64, "bytes": 16, "type": "INT4", "shape": [8, 4], "short": "a"},
               {"buffer": 5, "position": 96, "bytes": 8, "type": "FLOAT32", "shape": [2], "short": "b"}]
    assert rt._placed(weights) == [(3, 64, 16, "INT4", (8, 4)), (5, 96, 8, "FLOAT32", (2,))]
    assert rt._placed(weights) != rt._placed([{**weights[0], "position": 72}, weights[1]])


# ---------------------------------------------------------------------------------------------
# Section 11.17: the activations as the graph quantises them
# ---------------------------------------------------------------------------------------------

def _tflite_drafter():
    """A TFLite drafter written with the schema's object API (LiteRT-LM's builder): the graph's input in float,
    QUANTIZE to 8 bits, the input projection (8-bit per channel) to an 8-bit output, a RESHAPE that keeps it, a
    DEQUANTIZE; QUANTIZE again, the output projection to an 8-bit output, DEQUANTIZE; and the token table (4-bit)
    on the float state, the engine's one dynamic input. Returns its bytes and the buffers of its three matrices."""
    t = pytest.importorskip("litert_lm_builder.tflite_schema_py_generated")
    flatbuffers = pytest.importorskip("flatbuffers")

    def quant(scale, zero):
        q = t.QuantizationParametersT()
        q.scale, q.zeroPoint, q.quantizedDimension = [float(x) for x in np.atleast_1d(scale)], \
            [int(x) for x in np.atleast_1d(zero)], 0
        return q

    model = t.ModelT()
    model.version, model.operatorCodes, model.buffers = 3, [], [t.BufferT()]
    codes = {}
    for name in ("QUANTIZE", "FULLY_CONNECTED", "RESHAPE", "DEQUANTIZE"):
        code = t.OperatorCodeT()
        code.builtinCode = getattr(t.BuiltinOperator, name)
        code.deprecatedBuiltinCode, code.version = min(code.builtinCode, 127), 1
        codes[name] = len(model.operatorCodes)
        model.operatorCodes.append(code)
    sub = t.SubGraphT()
    sub.tensors, sub.operators = [], []

    def buffer(raw):
        b = t.BufferT()
        b.data = list(np.frombuffer(raw, dtype=np.uint8))
        model.buffers.append(b)
        return len(model.buffers) - 1

    def tensor(name, shape, kind, q=None, buf=0):
        x = t.TensorT()
        x.name, x.shape, x.type, x.buffer, x.quantization = name, list(shape), kind, buf, q
        sub.tensors.append(x)
        return len(sub.tensors) - 1

    def op(kind, inputs, outputs):
        x = t.OperatorT()
        x.opcodeIndex, x.inputs, x.outputs = codes[kind], inputs, outputs
        sub.operators.append(x)

    rng = np.random.default_rng(0)
    i8, f32, i32, i4 = t.TensorType.INT8, t.TensorType.FLOAT32, t.TensorType.INT32, t.TensorType.INT4
    table = rng.integers(-8, 8, size=(8, 4)).astype(np.int8)
    packed = ((table[:, 0::2] & 0x0F) | ((table[:, 1::2] & 0x0F) << 4)).astype(np.uint8).tobytes()
    a = tensor("mtp_drafter_activations:0", [1, 1, 6], f32)
    xq = tensor("activations_quantised", [1, 1, 6], i8, quant(0.05, -3))
    wp = tensor("mtp_pre_proj/btm,md->btd/dot_general", [4, 6], i8, quant(rng.uniform(0.01, 0.02, 4), np.zeros(4)),
                buffer(rng.integers(-127, 128, size=(4, 6)).astype(np.int8).tobytes()))
    y = tensor("pre_out", [1, 1, 4], i8, quant(0.1, 2))
    shape = tensor("shape", [2], i32, None, buffer(np.array([1, 4], dtype=np.int32).tobytes()))
    yr = tensor("pre_out_reshaped", [1, 4], i8, quant(0.1, 2))
    yf = tensor("pre_out_float", [1, 4], f32)
    zq = tensor("post_in", [1, 4], i8, quant(0.07, 0))
    wq = tensor("mtp_post_proj/btd,dm->btm/dot_general", [3, 4], i8, quant(rng.uniform(0.01, 0.02, 3), np.zeros(3)),
                buffer(rng.integers(-127, 128, size=(3, 4)).astype(np.int8).tobytes()))
    o = tensor("post_out", [1, 3], i8, quant(0.2, 5))
    of = tensor("projected_state", [1, 3], f32)
    tb = tensor("decode_softmax/decode/composite", [8, 4], i4, quant(rng.uniform(0.01, 0.02, 8), np.zeros(8)),
                buffer(packed))
    logits = tensor("logits", [1, 8], f32)
    op("QUANTIZE", [a], [xq])
    op("FULLY_CONNECTED", [xq, wp, -1], [y])
    op("RESHAPE", [y, shape], [yr])
    op("DEQUANTIZE", [yr], [yf])
    op("QUANTIZE", [yf], [zq])
    op("FULLY_CONNECTED", [zq, wq, -1], [o])
    op("DEQUANTIZE", [o], [of])
    op("FULLY_CONNECTED", [yf, tb, -1], [logits])
    sub.inputs, sub.outputs, sub.name = [a], [of, logits], "main"
    model.subgraphs = [sub]
    signature = t.SignatureDefT()
    signature.signatureKey, signature.subgraphIndex = "mtp_drafter", 0
    signature.inputs, signature.outputs = [], []
    model.signatureDefs = [signature]
    builder = flatbuffers.Builder(4096)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    data = bytes(builder.Output())
    buffers = {name: sub.tensors[i].buffer for name, i in (("pre", wp), ("post", wq), ("table", tb))}
    return data, t.Model.GetRootAs(data, 0), buffers


def test_how_a_graph_quantises_its_activations_and_writing_new_ranges():
    data, model, buffers = _tflite_drafter()
    view = memoryview(data)
    graph = rt.read_graph(view, model, 0)
    sources = {buffers["pre"]: "pre_projection.weight", buffers["post"]: "post_projection.weight",
               buffers["table"]: "model.embed_tokens.weight"}
    points = {p["module"]: p for p in rt.quantisation_points(graph, sources)}
    assert set(points) == {"pre_projection", "post_projection", "lm_head"}
    pre, post, table = points["pre_projection"], points["post_projection"], points["lm_head"]
    # By hand: the input projection reads the QUANTIZE's 8-bit output and writes an 8-bit tensor that a RESHAPE
    # passes on to a DEQUANTIZE; the output projection likewise without the RESHAPE; the table reads a float.
    assert (pre["input"]["chain"], pre["input"]["ends"], pre["input"]["static"]) == ([1], ["QUANTIZE"], True)
    assert (pre["output"]["chain"], pre["output"]["ends"], pre["output"]["consistent"]) == ([3, 5], ["DEQUANTIZE"], True)
    assert pre["input"]["zero_point"] == [-3] and pre["input"]["scale"] == [pytest.approx(0.05)]
    assert post["input"]["chain"] == [7] and post["output"]["chain"] == [9] and post["output"]["zero_point"] == [5]
    assert table["input"]["type"] == "FLOAT32" and not table["input"]["static"]
    assert table["output"]["ends"] == ["graph output"]
    modules, problems = rt._module_sides(list(points.values()))
    assert problems == [] and modules["lm_head"] == {"input": {"dynamic": True}, "output": None}
    assert modules["pre_projection"]["input"]["low"] == pytest.approx(0.05 * (-128 + 3))
    assert modules["pre_projection"]["input"]["high"] == pytest.approx(0.05 * (127 + 3))
    assert modules["post_projection"]["output"]["tensors"] == [9]
    # Where the quantisation is stored: read back as float32 and int64 at those places.
    positions = rt.activation_positions(view, model)
    assert set(positions) == {(0, 1), (0, 3), (0, 5), (0, 7), (0, 9)}
    for (_, t), where in positions.items():
        q = graph["tensors"][t]["quantisation"]
        assert np.frombuffer(data, "<f4", 1, where["scale_position"]).tolist() == [pytest.approx(q["scale"][0])]
        assert np.frombuffer(data, "<i8", 1, where["zero_point_position"]).tolist() == q["zero_point"]
    # New ranges for the input projection's two sides: every tensor of each chain gets them, nothing else moves.
    mapping = {"mapping": [{"buffer": b, "sources": [{"source": x, "kind": "matrix"}]} for b, x in sources.items()]}
    given = {"modules": {"pre_projection": {"input": {"scale": 0.08, "zero_point": -10},
                                            "output": {"scale": 0.3, "zero_point": 0}}}}
    writes, rows = rt._range_writes(view, model, mapping, given)
    assert [(r["module"], r["side"], r["tensors"]) for r in rows] == [("pre_projection", "input", 1),
                                                                      ("pre_projection", "output", 2)]
    assert rows[1]["new"] == [pytest.approx(0.3 * -128), pytest.approx(0.3 * 127)]
    copy = bytearray(data)
    for position, raw in writes:
        copy[position:position + len(raw)] = raw
    written = {p for position, raw in writes for p in range(position, position + len(raw))}
    assert all(copy[i] == data[i] for i in range(len(data)) if i not in written)
    t = pytest.importorskip("litert_lm_builder.tflite_schema_py_generated")
    again = rt.read_graph(memoryview(bytes(copy)), t.Model.GetRootAs(bytes(copy), 0), 0)["tensors"]
    assert again[1]["quantisation"]["zero_point"] == [-10] and again[1]["quantisation"]["scale"] == [pytest.approx(0.08)]
    for i in (3, 5):
        assert again[i]["quantisation"]["zero_point"] == [0] and again[i]["quantisation"]["scale"] == [pytest.approx(0.3)]
    assert again[7]["quantisation"] == graph["tensors"][7]["quantisation"]
    # The file's own ranges written back: byte for byte the file (the null test of this write).
    own = {"modules": modules}
    copy = bytearray(data)
    for position, raw in rt._range_writes(view, model, mapping, own)[0]:
        copy[position:position + len(raw)] = raw
    assert bytes(copy) == data
    # What it refuses.
    for wrong, why in (({"modules": {"model.norm": {"input": {"scale": 1.0, "zero_point": 0}}}}, "does not apply"),
                       ({"modules": {"lm_head": {"input": {"scale": 1.0, "zero_point": 0}}}}, "static 8-bit"),
                       ({"modules": {"pre_projection": {"input": {"scale": 1.0, "zero_point": 200}}}}, "not an 8-bit"),
                       ({"modules": {"pre_projection": {"input": {"scale": -1.0, "zero_point": 0}}}}, "not an 8-bit")):
        with pytest.raises(ValueError, match=why):
            rt._range_writes(view, model, mapping, wrong)


def test_tflites_rule_for_an_activations_range_by_hand():
    # [-1, 3]: 255 steps over 4 (a float32 scale); 0 falls 63.75 steps above -128, so the zero point is -64.
    scale, zero = rt.calibrated(-1.0, 3.0)
    assert scale == pytest.approx(4 / 255, rel=1e-6) and zero == -64
    # By hand: from -128 - (-64) = -64 steps to 127 - (-64) = 191 steps, [-1.004, 2.996]: [-1, 3] to a step.
    assert rt.representable(scale, zero) == (pytest.approx(-64 * 4 / 255), pytest.approx(191 * 4 / 255))
    # A range that does not hold 0 is widened to hold it; one that is a point is the unit scale.
    assert rt.calibrated(2.0, 6.0) == (pytest.approx(6 / 255, rel=1e-6), -128)
    assert rt.calibrated(-6.0, -2.0) == (pytest.approx(6 / 255, rel=1e-6), 127)
    assert rt.calibrated(0.0, 0.0) == (1.0, 0)
    for low, high in ((-0.3, 7.1), (-5.0, 0.2), (-2.5, 2.5)):
        scale, zero = rt.calibrated(low, high)
        lo, hi = rt.representable(scale, zero)
        assert lo <= low + scale and hi >= high - scale and -128 <= zero <= 127
    assert rt.module_of("model.layers.2.mlp.down_proj.weight") == "model.layers.2.mlp.down_proj"
    assert rt.module_of("lm_head.weight") == rt.module_of("model.embed_tokens.weight") == "lm_head"
    with pytest.raises(ValueError, match="not a matrix"):
        rt.module_of("model.layers.0.layer_scalar")


def test_the_calibrated_copies_rules_by_hand(tmp_path):
    """E3 for every pair whose runs exist, and V3 on the calibrated copies (Section 11.17)."""
    runs = {"google": _engine_dir(tmp_path / "google", [9.0, 10.0, 11.0]),
            "control": _engine_dir(tmp_path / "control", [20.0, 20.0, 20.0]),
            "a1": _engine_dir(tmp_path / "a1", [20.0, 20.0, 20.0]),
            "a1-cal": _engine_dir(tmp_path / "a1-cal", [12.0, 12.0, 12.0]),
            "a2-cal": _engine_dir(tmp_path / "a2-cal", [19.0, 20.0, 21.0])}
    r = rt.read_engine(runs, resamples=400)
    e3 = {(x["numerator"], x["denominator"]): x for x in r["ratios"] if x["rule"] == "E3"}
    assert set(e3) == {("a2-cal", "a1-cal")}                       # a2 has no run: its pair is not read
    assert e3["a2-cal", "a1-cal"]["ratio"]["point"] == pytest.approx(12 / 20)
    assert e3["a2-cal", "a1-cal"]["reading"] == "a2-cal's copy costs against a1-cal's clearly"
    assert set(r["v3"]) == {"a1-cal", "a2-cal"}
    assert r["v3"]["a1-cal"]["tokens_per_round"]["point"] == pytest.approx(20 / 12)
    assert r["v3"]["a1-cal"]["reading"] == "above 1.10: a1-cal drafts in the engine"
    assert r["v3"]["a2-cal"]["reading"].startswith("not resolved")      # 1.0 inside its interval, by hand: 60/60
    text = rt.render_engine(r)
    assert "- V3: tokens per round of a1-cal = 1.67 [1.67, 1.67]: above 1.10: a1-cal drafts in the engine." in text
    runs["a2-cal"] = _engine_dir(tmp_path / "a2-cal-again", [20.0, 20.0, 20.0])
    assert rt.read_engine(runs, resamples=200)["v3"]["a2-cal"]["reading"] == \
        "at or below 1: a2-cal drafts nothing that the engine accepts"
