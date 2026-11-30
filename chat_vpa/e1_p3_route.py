# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e1_p3_route.py -- route (a) of P3 (docs/e1.md, Sections 11.7 and 11.13): a drafter's weights written into the
drafter section of Google's LiteRT-LM file, in place, in a copy of the file. It runs in LiteRT-LM's environment,
without torch (``litert-lm-builder``, a dependency of ``litert-lm``, carries the schemas).

    python -m chat_vpa.e1_p3_route relate --model FILE --assistant A1_DIR --out runs/e1-p3/route/relate
    python -m chat_vpa.e1_p3_route codec --model FILE --out runs/e1-p3/route/codec
    python -m chat_vpa.e1_p3_route patch --model FILE --null --out runs/e1-p3/route/null/FILE_NAME
    python -m chat_vpa.e1_p3_route patch --model FILE --weights DRAFTER_DIR --mapping .../relate/mapping.json \\
        --out runs/e1-p3/a2/FILE_NAME
    python -m chat_vpa.e1_p3_route patch ... --weights A1_DIR --control --out runs/e1-p3/control/FILE_NAME
    python -m chat_vpa.e1_p3_route read-engine --run google=DIR --run a1=DIR --run a2=DIR --run control=DIR \\
        --out runs/e1-p3/engine
    python -m chat_vpa.e1_p3_route compare --a FILE --b FILE --out runs/e1-p3/route/compare
    python -m chat_vpa.e1_p3_route patch --model FILE --mapping .../mapping.json --own \\
        --symmetry stream units scale --out runs/e1-p3/sym/FILE_NAME
    python -m chat_vpa.e1_p3_route patch --model FILE --mapping .../mapping.json --own --noise 0.19 \\
        --out runs/e1-p3/noise/FILE_NAME
    python -m chat_vpa.e1_p3_route extract --model FILE --mapping .../mapping.json --template A1_DIR \\
        --out runs/e1-p3/litert-drafter

**The drafter's weights** are the buffers of the drafter section that hold bytes in it: quantised matrices (4- and
8-bit with per-channel scales in Google's file) and float vectors and scalars. A buffer can be read by several
tensors (one per signature's subgraph, or several in one subgraph where the converter merged equal constants); each
tensor has its own scales, and all of them are written.

**What each weight is** (``relate``) is read from the graph, not from the values, because the values of Google's
drafter are not A1's (11.7). The matrices are named by their role in Google's file (``ROLES``): the input and
output projections, each layer's query, output, two gating and down projections, the output embedding; an operator
that only dequantises, reshapes or transposes a matrix hands its role to the operator that reads its output. A
layer is the rank of its operator among those of the same role in execution order; of a layer's two gating
matrices, the gate is the one whose branch to the product of the two passes through the activation (GELU, TANH,
LOGISTIC) or is the longer. Every other float constant that a normalisation multiplies (an ``rms_norm`` composite,
or a product with a value computed through RSQRT, SQRT or POW at most four operators upstream), and every argument
of the converted function (``jax2tf_arg_*``) that is not a matrix, is placed by the nearest matrix downstream of
the operator that reads it (ties to the earliest in execution order; upstream, the residual stream would make the
nearest matrix the wrong one), in execution order within its group:

    downstream                     what it is, in execution order
    the first layer's query,       the layer's input norm
    key or value
    a later layer's query, key     the previous layer's post-feed-forward norm, then this layer's input norm;
    or value                       a scalar between them: the previous layer's scalar
    an output projection           the layer's query (key, value) norm, by the matrix nearest upstream
    a gating matrix                the post-attention norm, then the pre-feed-forward norm
    the output side, or none       the last layer's post-feed-forward norm, then the final norm; a scalar between
                                   them: the last layer's scalar (with no matrix downstream but a query, key or
                                   value upstream, a norm is that matrix's: a prefill graph's last layer writes
                                   only its keys and values)

A group with more or fewer vectors than its row lists is not placed (*unresolved*). **A scalar on the residual
stream** (an argument of one element, or a constant whose name holds ``skip_scale``, Google's name, with all its
elements equal) is Transformers' ``layer_scalar`` of layer L, a buffer of the checkpoint, where it multiplies the
layer's output: a product that more than a sum reads, with the next layer's query (after the last layer: the
output side) as the nearest matrix downstream. Anywhere else it is unresolved. One value fills the constant's
shape (``broadcast``). How a vector is stored is
read from the operator that uses it (past operators that only reshape, cast or dequantise it): a product (or the product inside a composite's decomposition) stores
Transformers' weight as it is (``as is``); a sum with 1 before the product stores the weight minus one (``minus
one``: Gemma's JAX normalisation multiplies by 1 + scale, Transformers' Gemma 4 by its weight). How a matrix is laid
out is read from the shapes: Transformers' (``as is``) or transposed; a square matrix is placed only where a fully
connected operator reads it (TFLite's [out, in] is PyTorch's). Beside every placement the values are compared with
A1's tensor of that role: the relative error ||x - a|| / ||a||, the cosine, the error left after the best scale per
row, per column and both, what quantising A1's own tensor the same way costs, the singular values against A1's
(equal under any permutation of rows or columns), and for vectors the errors under each of the three conventions.
They are evidence, never the rule. ``mapping.json`` lists, per buffer, every source and how it is written (a buffer
with several sources is *shared*), and the buffers a patch must write: every quantised matrix, every argument,
every normalisation's constant and every scalar on the residual stream, placed or not. The report also lists the
drafter's layer scalars, and every float constant that is left as it is, with its values.

``codec`` is the null test of the integer codec: every quantised weight is decoded to its integers and encoded
again, and its bytes must come back unchanged (two 4-bit values per byte, the first in the low four bits). It also
reports whether every tensor that reads a weight has the same scales, and how the file's scales sit on its
integers: the share of channels whose largest |integer| is qmax (7 or 127; what max-abs scales give), of channels
that hold -qmax - 1 or both ends of the range, and of all values on an end (what clipping scales give).

``patch`` copies the file and writes, at the same offsets: each mapped weight from ``--weights``' safetensors
(transposed, shifted or broadcast as the mapping says), quantised per channel along the file's quantised dimension
at the file's bit width (or written as float32); its scales into every tensor that reads it; and, if the drafter
section's ``sha256`` item is the hash of its bytes, the section's new hash. 8-bit weights get symmetric max-abs
scales, the rule of Google's file (``codec``: every channel at 127, none at -128). 4-bit weights get ``--int4``:
``mse`` (the default: integers in [-8, 7], the range Google's 4-bit weights use, and per channel the scale of
``MSE_FACTORS`` times max-abs with the least squared error) or ``maxabs`` (integers in [-7, 7]). A shared buffer
whose sources differ is refused (``--shared refuse``) or written with their mean (``--shared mean``), with the
largest relative difference of a source from the mean reported. It refuses a mapping of another version, one made
for another file and one that leaves a buffer it must write out. It then checks that every byte outside the
written ranges is the original's and that every tensor of a written weight decodes alike. ``--null`` writes the
file's own integers and scales back: the copy must be the original byte for byte. ``--control`` writes the drafter
with its output table shifted by one token: every draft is then the token after the drafter's choice, so the copy
is a drafter of the same weights' statistics whose drafts are wrong. LiteRT-LM reports no acceptance, and the
control gives the engine test its two anchors: that the engine runs the patched bytes, and what a round without an
accepted draft costs.

``read-engine`` reads the engine test (runs of ``e1_litert.py``, modes off and on, one per file) by the rules E1
to E4 of docs/e1.md, Section 11.14 (``read_engine``).

``compare`` sets two files side by side: each section's bytes and items and, for the LLM metadata, its fields.

**The route tested on the file's own drafter** (docs/e1.md, Section 11.15). The engine test found A1's and A2's
copies drafting nothing that verification accepts. Three tools tell the route's own faults from the rest:

- ``patch --own`` writes the file's own drafter: ``extract`` reads every mapped weight out under Transformers'
  names and in Transformers' layout (the mapping read backwards), and the plan writes it as it writes any drafter.
  ``--symmetry`` first puts the drafter through exact symmetries of Transformers' drafter (``symmetric``: a
  permutation of the residual stream, permutations of the feed-forward units, scalings that cancel), so the copy
  holds the same function in other numbers: nearly every byte of the drafter changes, and LiteRT-LM must draft
  with it as with Google's file if every weight is what the mapping says, lies as it says, is stored as it says,
  and its scales are read as written. Rule S1 (``read_engine``) reads it. A weight in another role, a vector
  stored under another convention or a scale the engine ignores does not survive it (tested on Transformers'
  drafter, with each broken in turn).
- ``patch --own --noise R`` adds Gaussian noise of R times each 4-bit weight's size before quantisation: what a
  perturbation of the size of the copies' quantisation errors costs a drafter that works.
- ``extract`` writes the file's own drafter as a directory that Transformers loads (``as_transformers``), on
  A1's directory as the template. ``e1_count`` then counts what it accepts on the float target in PyTorch, with
  each draft its best token over the whole vocabulary, as the LiteRT graph drafts: the route read backwards.

``relate`` also reports the input projection by half of its input (the columns that read the last token's
embedding, and those that read the previous activations), against A1's.

**The copies read back** (Section 11.16). The self-test found the route sound, so what the copies hold is the
question. ``extract --original FILE`` reads a copy that ``patch`` wrote of FILE into a Transformers directory: the
drafter as the copy holds it, with every tensor's difference from its float original. ``readers`` reports how the
drafter's graph applies each quantised matrix: where one meets a float input in a fully-connected or batch-matmul
operator, LiteRT's XNNPACK delegate quantises that input to 8 bits for the call (``e1_count``'s ``qd8`` is that
quantisation in Transformers). ``extract --symmetry`` writes the read-out drafter after ``symmetric``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import mmap
import shutil
import struct
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from chat_vpa.e1_p3 import (
    DRAFTER,
    _names,
    _schema,
    _short,
    _storage,
    _tensor_info,
    _weight_bytes,
    read_safetensors,
    section_table,
)

__all__ = ["ROLES", "SYMMETRIES", "activation_positions", "as_transformers", "assign_roles", "buffer_roles",
           "calibrated", "codec", "compare", "decode_integers", "encode_integers", "extract", "mapping_for",
           "module_of", "patch", "quantisation_points", "quantise", "ranges", "read_engine", "read_graph", "readers",
           "readers_of", "relate", "replace_tensors", "representable", "role_of", "symmetric", "weights_of",
           "with_noise", "write_safetensors"]

QMAX = {"INT4": 7, "INT8": 127, "INT16": 32_767}
RULES = ("maxabs", "mse")
MSE_FACTORS = tuple(round(1.0 - 0.025 * k, 3) for k in range(27))      # 1 down to 0.35 of the max-abs scale
FLOATS = ("FLOAT32", "FLOAT16", "BFLOAT16")
CONVENTIONS = {"as is": 0.0, "minus one": -1.0, "plus one": 1.0}   # what the file holds: a + shift
# Google's names of the drafter's matrices (11.7): path segments that appear in a row in a tensor's name, the role.
ROLES = (
    (("mtp_pre_proj",), "pre_projection"),
    (("mtp_post_proj",), "post_projection"),
    (("decode_softmax",), "embedding"),
    (("q_einsum",), "q"),
    (("attn_vec_einsum",), "o"),
    (("gating_einsum1",), "gating1"),
    (("gating_einsum2",), "gating2"),
    (("linear",), "down"),
)
PER_LAYER = ("q", "k", "v", "o", "gate", "up", "gating1", "gating2", "down")
INPUT_SIDE = ("start", "pre_projection", "embedding_lookup")
ATTENTION_IN = ("q", "k", "v")
MLP_IN = ("gate", "up", "gating1", "gating2")
OUTPUT_SIDE = ("end", "post_projection", "embedding", "lm_head")
TABLES = ("embedding", "embedding_lookup", "lm_head")          # the token table, whichever operator reads it
WEIGHT_TRANSFORMS = ("DEQUANTIZE", "RESHAPE", "TRANSPOSE", "CAST", "SQUEEZE", "EXPAND_DIMS")
SOURCES = {
    "pre_projection": "pre_projection.weight",
    "post_projection": "post_projection.weight",
    "embedding": "model.embed_tokens.weight",
    "embedding_lookup": "model.embed_tokens.weight",
    "lm_head": "lm_head.weight",
    "q": "model.layers.{L}.self_attn.q_proj.weight",
    "k": "model.layers.{L}.self_attn.k_proj.weight",
    "v": "model.layers.{L}.self_attn.v_proj.weight",
    "o": "model.layers.{L}.self_attn.o_proj.weight",
    "gate": "model.layers.{L}.mlp.gate_proj.weight",
    "up": "model.layers.{L}.mlp.up_proj.weight",
    "down": "model.layers.{L}.mlp.down_proj.weight",
    "input_layernorm": "model.layers.{L}.input_layernorm.weight",
    "q_norm": "model.layers.{L}.self_attn.q_norm.weight",
    "k_norm": "model.layers.{L}.self_attn.k_norm.weight",
    "v_norm": "model.layers.{L}.self_attn.v_norm.weight",
    "post_attention_layernorm": "model.layers.{L}.post_attention_layernorm.weight",
    "pre_feedforward_layernorm": "model.layers.{L}.pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm": "model.layers.{L}.post_feedforward_layernorm.weight",
    "layer_scalar": "model.layers.{L}.layer_scalar",
    "norm": "model.norm.weight",
}
# Google's name of the scalar that multiplies a layer's output on the residual stream (Transformers' layer_scalar,
# a buffer of the checkpoint): a path segment that holds this text.
SKIP_SCALE = "skip_scale"
NORM_MARKERS = ("RSQRT", "SQRT", "POW")
MAPPING_VERSION = 2                # relate's mapping.json: 2 places the residual stream's scalars
# Activations (Section 11.17): a tensor without weight bytes whose quantisation has at most this many scales is read
# as an activation's; the operators that pass a quantised activation on without changing a number (TFLite gives
# their input and output one scale and zero point); the integer range of an 8-bit activation.
ACTIVATION_SCALES = 16
SHAPE_ONLY = ("RESHAPE", "SQUEEZE", "EXPAND_DIMS", "TRANSPOSE")
ACTIVATION_QMIN, ACTIVATION_QMAX = -128, 127
# The exact symmetries of ``symmetric`` (docs/e1.md, Section 11.15), and where the drafter's residual stream meets
# each of Transformers' tensors: by the end of its name.
SYMMETRIES = ("stream", "units", "scale")
SCALES = (2.0, 3.0, 4.0, 5.0)      # the stream entering layer L is multiplied by SCALES[L % 4]
INPUT_SCALE, MLP_SCALE, OUTPUT_SCALE = 3.0, 2.0, 2.0
STREAM_ROWS = ("pre_projection.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight")
TABLE_KEYS = ("model.embed_tokens.weight", "lm_head.weight")
OUTPUT_READERS = ("post_projection.weight", *TABLE_KEYS, "masked_embedding.centroids.weight")
STREAM_COLUMNS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                  "mlp.gate_proj.weight", "mlp.up_proj.weight", *OUTPUT_READERS)
STREAM_VECTORS = ("input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight",
                  "post_feedforward_layernorm.weight", "model.norm.weight")
OFF_STREAM = ("layer_scalar", "q_norm.weight", "k_norm.weight", "v_norm.weight", "token_ordering")
SMALL = 4_096                      # float32 constants up to this size carry their values (a broadcast 1, a scale)
ACTIVATIONS = ("GELU", "TANH", "LOGISTIC")
ARGUMENT = "jax2tf_arg_"


def _source(role: str, layer: int | None) -> str:
    return SOURCES[role].format(L=layer)


# ---------------------------------------------------------------------------------------------
# The drafter section, its graphs and its weights
# ---------------------------------------------------------------------------------------------

def _address(array: np.ndarray) -> int:
    return int(array.__array_interface__["data"][0])


@contextmanager
def drafter_section(path: Path) -> Iterator[tuple[dict[str, Any], memoryview, Any]]:
    """The drafter's section of a LiteRT-LM file (its table row), a read-only view of its bytes and its TFLite
    model, the file mapped into memory."""
    table = section_table(path)
    rows = [s for s in table["sections"] if s["model_type"] == DRAFTER]
    if len(rows) != 1:
        raise ValueError(f"{path} has {len(rows)} sections of model type {DRAFTER}, not one")
    section = rows[0]
    _, _, tfl = _schema()
    handle = open(path, "rb")
    mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm)[section["begin"]:section["end"]]
    try:
        yield section, view, tfl.Model.GetRootAs(view, 0)
    finally:
        import gc

        gc.collect()
        try:
            view.release()
            mm.close()
        except BufferError:                                      # pragma: no cover - freed with the process
            pass
        handle.close()


def _origins(name: str) -> list[list[str]]:
    """A tensor's name as the converter's list of origins (fused names are joined by ';'), each as its path's
    segments without module prefixes."""
    return [[part.rsplit(".", 1)[-1] for part in origin.split("/") if part] for origin in name.split(";") if origin]


def role_of(name: str, patterns: Sequence[tuple[tuple[str, ...], str]] = ROLES) -> str | None:
    """The role of the first origin of ``name`` that a pattern matches (its segments appear in a row), by the first
    such pattern."""
    for segments in _origins(name):
        for pattern, role in patterns:
            n = len(pattern)
            if any(tuple(segments[i:i + n]) == tuple(pattern) for i in range(len(segments) - n + 1)):
                return role
    return None


def _is_argument(name: str) -> bool:
    return any(segment.startswith(ARGUMENT) for origin in _origins(name) for segment in origin)


def _is_skip_scale(name: str) -> bool:
    return any(SKIP_SCALE in segment for origin in _origins(name) for segment in origin)


def _small_values(view: memoryview, model: Any, tensor: Any, kind: str) -> list[float] | None:
    storage = _storage(model, tensor)
    count = 1 if tensor.ShapeIsNone() else int(np.prod([int(x) for x in tensor.ShapeAsNumpy()]))
    if kind != "FLOAT32" or count > SMALL or not _weight_bytes(storage):
        return None
    if "inline" in storage:
        data = model.Buffers(storage["buffer"]).DataAsNumpy()
        return np.frombuffer(data.tobytes(), dtype=np.float32)[:count].astype(float).tolist()
    return np.frombuffer(view, dtype=np.float32, count=count, offset=int(storage["offset"])).astype(float).tolist()


def read_graph(view: memoryview, model: Any, s: int) -> dict[str, Any]:
    """Subgraph ``s`` as plain data: its operators in execution order (kind, inputs, outputs, and for a composite
    its name and decomposition), its inputs, and its constants (name, shape, type, buffer; values up to SMALL)."""
    _, _, tfl = _schema()
    operators = _names(tfl.BuiltinOperator)
    sub = model.Subgraphs(s)
    ops = []
    for i in range(sub.OperatorsLength()):
        op = sub.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        builtin = max(int(code.BuiltinCode()), int(code.DeprecatedBuiltinCode()))
        kind = code.CustomCode().decode() if code.CustomCode() else operators.get(builtin, str(builtin))
        row = {"kind": kind, "inputs": [int(t) for t in (op.InputsAsNumpy() if op.InputsLength() else [])],
               "outputs": [int(t) for t in (op.OutputsAsNumpy() if op.OutputsLength() else [])],
               "composite": None, "body": None}
        if kind == "STABLEHLO_COMPOSITE":
            table = op.BuiltinOptions2()
            if table is not None:
                options = tfl.StableHLOCompositeOptions()
                options.Init(table.Bytes, table.Pos)
                row["composite"] = (options.Name() or b"").decode("utf-8", "replace")
                row["body"] = int(options.DecompositionSubgraphIndex())
        ops.append(row)
    constants, tensors = {}, {}
    for j in range(sub.TensorsLength()):
        tensor = sub.Tensors(j)
        info = _tensor_info(model, tensor, tfl)
        tensors[j] = {"name": info["name"], "type": info["type"], "shape": info["shape"]}
        if not _weight_bytes(info["storage"]):
            q = tensor.Quantization()
            if q is not None and 0 < q.ScaleLength() <= ACTIVATION_SCALES:        # an activation's (Section 11.17)
                tensors[j]["quantisation"] = {
                    "scale": [float(x) for x in q.ScaleAsNumpy()],
                    "zero_point": [int(x) for x in q.ZeroPointAsNumpy()] if q.ZeroPointLength() else [],
                    "dimension": int(q.QuantizedDimension())}
            continue
        constants[j] = {"name": info["name"], "shape": info["shape"], "type": info["type"],
                        "buffer": info["storage"]["buffer"],
                        "quantised": bool(info["quantisation"] and info["quantisation"]["scales"]),
                        "values": _small_values(view, model, tensor, info["type"])}
    return {"index": s, "ops": ops, "constants": constants, "tensors": tensors,
            "inputs": [int(t) for t in (sub.InputsAsNumpy() if sub.InputsLength() else [])],
            "outputs": [int(t) for t in (sub.OutputsAsNumpy() if sub.OutputsLength() else [])]}


def signature_subgraphs(model: Any) -> list[int]:
    return sorted({int(model.SignatureDefs(i).SubgraphIndex()) for i in range(model.SignatureDefsLength())})


def weights_of(view: memoryview, model: Any) -> list[dict[str, Any]]:
    """The drafter's weights: one row per buffer that holds bytes in the section and is a float or quantised
    tensor's, with where its bytes are, every tensor that reads it (subgraph, index, name, shape, type,
    quantisation, where its scales are) and how many operators read those tensors."""
    _, _, tfl = _schema()
    base = _address(np.frombuffer(view, dtype=np.uint8, count=1))
    rows: dict[int, dict[str, Any]] = {}
    for s in range(model.SubgraphsLength()):
        sub = model.Subgraphs(s)
        readers: dict[int, int] = defaultdict(int)
        for i in range(sub.OperatorsLength()):
            op = sub.Operators(i)
            for t in (op.InputsAsNumpy() if op.InputsLength() else []):
                if t >= 0:
                    readers[int(t)] += 1
        for j in range(sub.TensorsLength()):
            tensor = sub.Tensors(j)
            info = _tensor_info(model, tensor, tfl)
            storage = info["storage"]
            if not _weight_bytes(storage):
                continue
            quantised = info["quantisation"] is not None and info["quantisation"]["scales"] > 0
            if not quantised and info["type"] not in FLOATS:
                continue                                          # integer constants: not weights
            entry = {"subgraph": s, "index": j, "name": info["name"], "shape": info["shape"], "type": info["type"],
                     "quantisation": info["quantisation"], "readers": readers.get(j, 0)}
            if quantised:
                q = tensor.Quantization()
                entry["scale_position"] = _address(q.ScaleAsNumpy()) - base
                entry["scales"] = int(q.ScaleLength())
                zeros = q.ZeroPointAsNumpy() if q.ZeroPointLength() else np.zeros(0, dtype=np.int64)
                entry["zero_points_zero"] = bool(np.all(np.asarray(zeros) == 0))
            b = storage["buffer"]
            if b not in rows:
                if "inline" in storage:
                    position = _address(model.Buffers(b).DataAsNumpy()) - base
                    size = int(storage["inline"])
                else:
                    position, size = int(storage["offset"]), int(storage["size"])
                rows[b] = {"buffer": b, "name": info["name"], "short": _short(info["name"]), "shape": info["shape"],
                           "type": info["type"], "quantisation": info["quantisation"], "quantised": quantised,
                           "position": position, "bytes": size, "tensors": [], "readers": 0}
            rows[b]["tensors"].append(entry)
            rows[b]["readers"] += entry["readers"]
    out = sorted(rows.values(), key=lambda r: r["position"])
    for row in out:
        row["argument"] = any(_is_argument(t["name"]) for t in row["tensors"])
    return out


# ---------------------------------------------------------------------------------------------
# The integer codec and quantisation
# ---------------------------------------------------------------------------------------------

def decode_integers(raw: np.ndarray, kind: str, count: int) -> np.ndarray:
    """The integers of a quantised tensor's bytes: int8, uint8, int16 as they are; int4 two per byte, the first in
    the low four bits, sign-extended."""
    raw = np.asarray(raw, dtype=np.uint8)
    if kind == "INT8":
        return raw.view(np.int8)[:count].astype(np.int16)
    if kind == "UINT8":
        return raw[:count].astype(np.int16)
    if kind == "INT16":
        return raw.view(np.int16)[:count].astype(np.int32)
    if kind == "INT4":
        values = np.empty(2 * raw.size, dtype=np.int8)
        values[0::2] = (raw & 0x0F).astype(np.int8)
        values[1::2] = (raw >> 4).astype(np.int8)
        return np.where(values > 7, values - 16, values).astype(np.int8)[:count]
    raise ValueError(f"no integer codec for {kind}")


def encode_integers(values: np.ndarray, kind: str, size: int) -> bytes:
    """The inverse of ``decode_integers`` into ``size`` bytes (an odd count of int4 values leaves the last high
    four bits zero)."""
    values = np.asarray(values)
    if kind == "INT8":
        out = values.astype(np.int8).view(np.uint8)
    elif kind == "UINT8":
        out = values.astype(np.uint8)
    elif kind == "INT16":
        out = values.astype(np.int16).view(np.uint8)
    elif kind == "INT4":
        nibbles = (values.astype(np.int16) & 0x0F).astype(np.uint8)
        if nibbles.size % 2:
            nibbles = np.append(nibbles, np.uint8(0))
        out = nibbles[0::2] | (nibbles[1::2] << 4)
    else:
        raise ValueError(f"no integer codec for {kind}")
    data = out.tobytes()
    if len(data) != size:
        raise ValueError(f"{kind}: {len(data)} bytes encoded where the file has {size}")
    return data


def _per_channel(values: np.ndarray, dimension: int) -> np.ndarray:
    """``values`` with the quantised dimension first and every other one flattened behind it."""
    return np.moveaxis(values, dimension, 0).reshape(values.shape[dimension], -1)


def quantise(values: np.ndarray, kind: str, dimension: int, rule: str = "maxabs"
             ) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric quantisation per channel along ``dimension``: (integers in the tensor's order, float32 scales).
    ``maxabs``: a channel's scale is its largest |value| over qmax and its integers lie in [-qmax, qmax]; a channel
    of zeros gets the scale 1. ``mse``: the integers may use the type's whole range [-qmax - 1, qmax], and the
    scale is the one of MSE_FACTORS times the max-abs scale that leaves the least squared error (the first of
    equals; the factor 1 is max-abs itself, so the error is never above max-abs's)."""
    if rule not in RULES:
        raise ValueError(f"no quantisation rule {rule!r}; one of {', '.join(RULES)}")
    qmax = QMAX[kind]
    low = -qmax - 1 if rule == "mse" else -qmax
    factors = MSE_FACTORS if rule == "mse" else (1.0,)
    values = np.asarray(values, dtype=np.float64)
    channels = _per_channel(values, dimension)
    base = np.abs(channels).max(axis=1) / qmax
    base = np.where(base > 0, base, 1.0)
    count, width = channels.shape
    scales = np.empty(count, dtype=np.float32)
    integers = np.empty(channels.shape, dtype=np.int32)
    step = max(1, (1 << 22) // max(width, 1))                   # about 4M values at a time
    for start in range(0, count, step):
        block = channels[start:start + step]
        best_error = best_scale = best_integers = None
        for factor in factors:
            scale = (base[start:start + step] * factor).astype(np.float32)      # what the file will hold
            wide = scale.astype(np.float64)[:, None]
            q = np.clip(np.rint(block / wide), low, qmax)
            error = np.square(q * wide - block).sum(axis=1)
            if best_error is None:
                best_error, best_scale, best_integers = error, scale, q
                continue
            better = error < best_error
            best_error = np.where(better, error, best_error)
            best_scale = np.where(better, scale, best_scale)
            best_integers[better] = q[better]
        scales[start:start + step] = best_scale
        integers[start:start + step] = best_integers
    moved = integers.reshape(np.moveaxis(values, dimension, 0).shape)
    return np.moveaxis(moved, 0, dimension).reshape(-1), scales


def _scale_shape(shape: Sequence[int], dimension: int, count: int) -> list[int]:
    return [count if i == dimension else 1 for i in range(len(shape))]


def _dequantised(view: memoryview, w: dict[str, Any], tensor: dict[str, Any] | None = None) -> np.ndarray:
    """A weight's values (float64) through one of its tensors' scales (the first's by default)."""
    tensor = tensor or w["tensors"][0]
    shape = tensor["shape"]
    count = int(np.prod(shape)) if shape else 1
    raw = np.frombuffer(view, dtype=np.uint8, count=w["bytes"], offset=w["position"])
    if not w["quantised"]:
        if w["type"] == "FLOAT32":
            return raw.view(np.float32)[:count].reshape(shape).astype(np.float64)
        if w["type"] == "FLOAT16":
            return raw.view(np.float16)[:count].reshape(shape).astype(np.float64)
        if w["type"] == "BFLOAT16":
            return (raw.view(np.uint16)[:count].astype(np.uint32) << 16).view(np.float32).reshape(shape).astype(
                np.float64)
        raise ValueError(f"{w['short']}: no reader for {w['type']}")
    q = tensor["quantisation"]
    if q["details"] != "NONE" or not tensor.get("zero_points_zero", True):
        raise ValueError(f"{w['short']}: only symmetric per-tensor or per-channel quantisation is read")
    scales = np.frombuffer(view, dtype=np.float32, count=tensor["scales"], offset=tensor["scale_position"])
    integers = decode_integers(raw, w["type"], count).astype(np.float64).reshape(shape)
    if scales.size == 1:
        return integers * float(scales[0])
    return integers * scales.astype(np.float64).reshape(_scale_shape(shape, q["dimension"], scales.size))


# ---------------------------------------------------------------------------------------------
# Roles from the graph
# ---------------------------------------------------------------------------------------------

def _links(graph: dict[str, Any]) -> tuple[dict[int, int], dict[int, list[int]]]:
    producer, consumers = {}, defaultdict(list)
    for i, op in enumerate(graph["ops"]):
        for t in op["outputs"]:
            producer[t] = i
        for t in op["inputs"]:
            if t >= 0:
                consumers[t].append(i)
    return producer, consumers


def _variable_inputs(graph: dict[str, Any], op: dict[str, Any]) -> list[int]:
    return [t for t in op["inputs"] if t >= 0 and t not in graph["constants"]]


def _names_matrix(c: dict[str, Any]) -> bool:
    return (c["quantised"] or c["type"] in FLOATS) and len([d for d in c["shape"] if d > 1]) >= 2


def buffer_roles(graphs: Sequence[dict[str, Any]],
                 patterns: Sequence[tuple[tuple[str, ...], str]] = ROLES) -> tuple[dict[int, str], list[str]]:
    """The role of every buffer that holds a named matrix: the role most of its tensors' names give (the first
    origin that a pattern matches; ties to the first seen), and the buffers whose names disagree."""
    votes: dict[int, list[str]] = defaultdict(list)
    names: dict[int, str] = {}
    for graph in graphs:
        for _, c in sorted(graph["constants"].items()):
            if not _names_matrix(c):
                continue                                          # shapes, indices and vectors name no matrix
            role = role_of(c["name"], patterns)
            if role is not None:
                votes[c["buffer"]].append(role)
                names.setdefault(c["buffer"], c["name"])
    out, disagreeing = {}, []
    for buffer, roles in votes.items():
        out[buffer] = max(dict.fromkeys(roles), key=roles.count)
        if len(set(roles)) > 1:
            disagreeing.append(f"{_short(names[buffer])}: {', '.join(sorted(set(roles)))} (read as {out[buffer]})")
    return out, disagreeing


def _matrix_operators(graph: dict[str, Any], roles: dict[int, str],
                      bodies: dict[int, dict[str, Any]] | None = None) -> dict[int, tuple[str, int, int]]:
    """The operators that apply a named matrix: {operator: (role, the constant in this graph, its buffer)}. An
    operator that only dequantises, reshapes or transposes a named matrix hands its role on to the operators that
    read its output; a composite whose decomposition holds a named matrix as a constant of its own applies it (the
    constant is then -1 here)."""
    carried: dict[int, tuple[str, int]] = {}
    for t, c in graph["constants"].items():
        if c["buffer"] in roles and _names_matrix(c):
            carried[t] = (roles[c["buffer"]], t)
    out: dict[int, tuple[str, int, int]] = {}
    for i, op in enumerate(graph["ops"]):
        held = [carried[t] for t in op["inputs"] if t in carried]
        if not held:
            continue
        rest = [t for t in _variable_inputs(graph, op) if t not in carried]
        if op["kind"] in WEIGHT_TRANSFORMS and not rest:
            for t in op["outputs"]:
                carried[t] = held[0]
            continue
        role, constant = held[0]
        if role == "embedding" and op["kind"] in ("EMBEDDING_LOOKUP", "GATHER"):
            role = "embedding_lookup"
        out[i] = (role, constant, graph["constants"][constant]["buffer"])
    for i, op in enumerate(graph["ops"]):
        body = (bodies or {}).get(op["body"]) if op["body"] is not None else None
        if i in out or body is None:
            continue
        for _, c in sorted(body["constants"].items()):
            if c["buffer"] in roles and _names_matrix(c):
                out[i] = (roles[c["buffer"]], -1, c["buffer"])
                break
    return out


def _nearest(graph: dict[str, Any], start: int, matrices: dict[int, Any], forward: bool,
             links: tuple[dict[int, int], dict[int, list[int]]]) -> int | None:
    """The matrix operator nearest to operator ``start`` downstream (``forward``) or upstream, by the number of
    operators between them, never walking through another matrix; ties go upstream to the latest and downstream to
    the earliest in execution order."""
    producer, consumers = links
    seen, frontier = {start}, [start]
    while frontier:
        found, following = [], []
        for i in frontier:
            op = graph["ops"][i]
            if forward:
                nxt = [c for t in op["outputs"] for c in consumers.get(t, [])]
            else:
                nxt = [producer[t] for t in _variable_inputs(graph, op) if t in producer]
            for j in nxt:
                if j in seen:
                    continue
                seen.add(j)
                (found if j in matrices else following).append(j)
        if found:
            return min(found) if forward else max(found)
        frontier = following
    return None


def _through_transforms(graph: dict[str, Any], op_index: int, tensor: int, links: Any) -> tuple[int, int]:
    """The operator that uses a constant, past operators that only reshape, cast or dequantise it (each read by
    one operator), and the tensor it reads: (operator, tensor)."""
    _, consumers = links
    while True:
        op = graph["ops"][op_index]
        if op["kind"] not in WEIGHT_TRANSFORMS or _variable_inputs(graph, op) or len(op["outputs"]) != 1:
            return op_index, tensor
        readers = consumers.get(op["outputs"][0], [])
        if len(readers) != 1:
            return op_index, tensor
        op_index, tensor = readers[0], op["outputs"][0]


def _is_ones(constant: dict[str, Any] | None) -> bool:
    return bool(constant and constant.get("values") and all(v == 1.0 for v in constant["values"]))


def _reader_convention(graph: dict[str, Any], op: dict[str, Any], tensor: int,
                       bodies: dict[int, dict[str, Any]], links: Any) -> tuple[str, int | None]:
    """How a vector read by ``op`` is stored (``as is``, ``minus one`` or ``unknown``), and the product that applies
    it where that is a later operator of this graph."""
    _, consumers = links
    if op["composite"] is not None:
        body = bodies.get(op["body"])
        if body is None or tensor not in op["inputs"]:
            return "unknown", None
        position = op["inputs"].index(tensor)
        if position >= len(body["inputs"]):
            return "unknown", None
        inner = body["inputs"][position]
        _, inner_consumers = _links(body)
        readers = [body["ops"][c] for c in inner_consumers.get(inner, [])]
        if len(readers) == 1 and readers[0]["kind"] == "MUL":
            return "as is", None
        if len(readers) == 1 and readers[0]["kind"] == "ADD" and any(
                _is_ones(body["constants"].get(t)) for t in readers[0]["inputs"] if t != inner):
            return "minus one", None
        return "unknown", None
    if op["kind"] == "MUL":
        return "as is", None
    if op["kind"] == "ADD" and any(_is_ones(graph["constants"].get(t)) for t in op["inputs"] if t != tensor):
        nxt = [c for t in op["outputs"] for c in consumers.get(t, [])]
        if len(nxt) == 1 and graph["ops"][nxt[0]]["kind"] == "MUL":
            return "minus one", nxt[0]
    return "unknown", None


def _normalises(graph: dict[str, Any], op_index: int, tensor: int, bodies: dict[int, dict[str, Any]],
                links: Any) -> bool:
    """Whether the constant ``tensor`` read by operator ``op_index`` is a normalisation's scale."""
    op = graph["ops"][op_index]
    if op["composite"] is not None:
        return "rms_norm" in op["composite"] or "layer_norm" in op["composite"]
    convention, product = _reader_convention(graph, op, tensor, bodies, links)
    if convention == "unknown":
        return False
    mul = graph["ops"][product] if product is not None else op
    producer, _ = links
    frontier = [producer[t] for t in _variable_inputs(graph, mul) if t != tensor and t in producer]
    seen: set[int] = set()
    for _ in range(4):
        following = []
        for i in frontier:
            if i in seen:
                continue
            seen.add(i)
            o = graph["ops"][i]
            if o["kind"] in NORM_MARKERS or "rms" in (o["composite"] or ""):
                return True
            following += [producer[t] for t in _variable_inputs(graph, o) if t in producer]
        frontier = following
    return False


def _gate(graph: dict[str, Any], a: int, b: int, links: Any) -> int | None:
    """Of two gating matrices' operators, the one whose branch to the product of the two passes through the
    activation (or, failing that, is the longer); None if the graph does not say."""
    _, consumers = links

    def distances(start: int) -> dict[int, int]:
        out, frontier, d = {start: 0}, [start], 0
        while frontier:
            d += 1
            following = []
            for i in frontier:
                for t in graph["ops"][i]["outputs"]:
                    for c in consumers.get(t, []):
                        if c not in out:
                            out[c] = d
                            following.append(c)
            frontier = following
        return out

    da, db = distances(a), distances(b)
    joins = [i for i in da if i in db and i not in (a, b)]
    if not joins:
        return None
    join = min(joins, key=lambda i: (max(da[i], db[i]), i))

    def activated(own: dict[int, int], other: dict[int, int]) -> bool:
        return any(0 < own[i] < own[join] and i not in other and (
            graph["ops"][i]["kind"] in ACTIVATIONS or "gelu" in (graph["ops"][i]["composite"] or ""))
            for i in own)

    on_a, on_b = activated(da, db), activated(db, da)
    if on_a != on_b:
        return a if on_a else b
    if da[join] != db[join]:
        return a if da[join] > db[join] else b
    return None


def assign_roles(graph: dict[str, Any], bodies: dict[int, dict[str, Any]],
                 roles: dict[int, str] | None = None) -> dict[str, Any]:
    """Every weight's role in one graph (the module docstring), the matrices' roles by buffer (``buffer_roles``; by
    default from this graph's names): ``placed``, one row per (operator, constant) with its role, layer, source,
    kind and convention and why; ``unresolved``, the constants that could not be placed, with why;
    ``normalising``, every normalisation's constant and vector argument considered; ``scalars``, every scalar on
    the residual stream considered; ``layers``, the count of each per-layer role."""
    links = _links(graph)
    if roles is None:
        roles, _ = buffer_roles([graph, *bodies.values()])
    applied = _matrix_operators(graph, roles, bodies)
    by_role: dict[str, list[int]] = defaultdict(list)
    for i, (role, _, _) in sorted(applied.items()):
        by_role[role].append(i)
    matrices: dict[int, tuple[str, int | None]] = {}
    for role, indices in by_role.items():
        for rank, i in enumerate(indices):
            matrices[i] = (role, rank if role in PER_LAYER else None)
    placed: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    resolved: dict[int, str] = {}
    blocked: set[int] = set()
    pairs = [*zip(by_role.get("gating1", []), by_role.get("gating2", []), strict=False),
             *zip(by_role.get("gate", []), by_role.get("up", []), strict=False)]
    for a, b in pairs:
        gate = _gate(graph, a, b, links)
        layer = matrices[a][1]
        named = {matrices[a][0], matrices[b][0]}
        why = None
        if gate is None:
            why = f"the graph does not say which gating matrix of layer {layer} is the gate"
        elif named == {"gate", "up"} and matrices[gate][0] != "gate":
            why = f"layer {layer}: the activated branch is the matrix named up"
        if why:
            blocked |= {a, b}
            unresolved += [{"tensor": applied[i][1], "buffer": applied[i][2], "op": i, "why": why} for i in (a, b)]
            continue
        resolved[gate] = "gate"
        resolved[b if gate == a else a] = "up"
    for i, (role, layer) in sorted(matrices.items()):
        if i in blocked:
            continue
        role = resolved.get(i, role)
        if role in ("gating1", "gating2"):                       # a gating matrix without its pair
            unresolved.append({"tensor": applied[i][1], "buffer": applied[i][2], "op": i,
                               "why": f"{role} of layer {layer} has no pair"})
            continue
        placed.append({"tensor": applied[i][1], "buffer": applied[i][2], "op": i, "role": role, "layer": layer,
                       "source": _source(role, layer), "kind": "matrix", "convention": "as is", "why": "name"})
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    normalising: list[dict[str, Any]] = []
    scalars: list[dict[str, Any]] = []
    named = {applied[i][1] for i in applied}
    for i, op in enumerate(graph["ops"]):
        if i in matrices:
            continue
        for t in op["inputs"]:
            c = graph["constants"].get(t)
            if c is None or t in named or c["quantised"] or c["type"] not in FLOATS:
                continue
            size = int(np.prod(c["shape"])) if c["shape"] else 1
            argument = _is_argument(c["name"])
            user, read = _through_transforms(graph, i, t, links)
            if (argument and size == 1) or _is_skip_scale(c["name"]):
                values = c.get("values")
                scalars.append({"tensor": t, "buffer": c["buffer"], "op": i, "user": user, "size": size,
                                "uniform": size == 1 or (values is not None and len(set(values)) == 1)})
                continue
            if not argument and (size == 1 or not _normalises(graph, user, read, bodies, links)):
                continue
            down = _nearest(graph, i, matrices, True, links)
            role, layer = matrices[down] if down is not None else ("end", None)
            side = (("attention", layer) if role in ATTENTION_IN else ("mlp", layer) if role in MLP_IN
                    else ("output", None) if role in OUTPUT_SIDE else (role, layer))
            if role == "end":                                     # a key norm whose attention was pruned away
                up = _nearest(graph, i, matrices, False, links)
                if up is not None and matrices[up][0] in ATTENTION_IN:
                    side = ("o", matrices[up][1])
            convention, _ = _reader_convention(graph, graph["ops"][user], read, bodies, links)
            member = {"tensor": t, "buffer": c["buffer"], "op": i, "size": size, "convention": convention}
            groups[side].append(member)
            normalising.append(member)
    last = len(by_role.get("down", [])) - 1
    for side, members in sorted(groups.items(), key=lambda kv: min(m["op"] for m in kv[1])):
        members.sort(key=lambda m: m["op"])
        kind, layer = side
        expected: list[tuple[str, int | None]] = []
        if kind == "attention" and layer == 0:
            expected = [("input_layernorm", 0)]
        elif kind == "attention":
            expected = [("post_feedforward_layernorm", layer - 1), ("input_layernorm", layer)]
        elif kind == "mlp":
            expected = [("post_attention_layernorm", layer), ("pre_feedforward_layernorm", layer)]
        elif kind == "output" and last >= 0:
            expected = [("post_feedforward_layernorm", last), ("norm", None)]
        elif kind == "o":                                          # the query (key, value) norms, by their matrix
            for m in members:
                up = _nearest(graph, m["op"], matrices, False, links)
                upstream = matrices[up] if up is not None else ("start", None)
                if upstream[0] in ATTENTION_IN and upstream[1] == layer:
                    expected.append((f"{upstream[0]}_norm", layer))
            if len(set(expected)) != len(expected):
                expected = []
        why = f"before {kind}{'' if layer is None else layer}"
        if not expected or len(members) != len(expected):
            unresolved += [{"tensor": m["tensor"], "buffer": m["buffer"], "op": m["op"], "why": f"{why}: "
                            f"{len(members)} vectors where {len(expected)} are expected"} for m in members]
            continue
        for m, (role, at) in zip(members, expected, strict=True):
            placed.append({"tensor": m["tensor"], "buffer": m["buffer"], "op": m["op"], "role": role, "layer": at,
                           "source": _source(role, at), "kind": "vector", "convention": m["convention"],
                           "why": why})
    # A scalar on the residual stream is Transformers' layer_scalar of layer L where it multiplies what the next
    # layer's input norm (or, after the last layer, the final norm) reads: a product whose result is read by more
    # than a sum, with the next layer's query (or the output side) as the nearest matrix downstream.
    _, consumers = links
    taken: set[int] = set()
    for m in sorted(scalars, key=lambda m: m["op"]):
        user = graph["ops"][m["user"]]
        up = _nearest(graph, m["user"], matrices, False, links)
        down = _nearest(graph, m["user"], matrices, True, links)
        above = matrices[up] if up is not None else ("start", None)
        below = matrices[down] if down is not None else ("end", None)
        m["where"] = (f"after {above[0]}{'' if above[1] is None else above[1]}, before "
                      f"{below[0]}{'' if below[1] is None else below[1]}")
        readers = [graph["ops"][c]["kind"] for t in user["outputs"] for c in consumers.get(t, [])]
        layer = None
        if below[0] in ATTENTION_IN and below[1] is not None and below[1] >= 1:
            layer = below[1] - 1
        elif below[0] in OUTPUT_SIDE and last >= 0:
            layer = last
        why = None
        if not m["uniform"]:
            why = "its elements are not all equal: not one scalar"
        elif user["kind"] != "MUL":
            why = f"it is read by {user['kind']}, not by a product"
        elif layer is None or layer in taken:
            why = "not where Transformers multiplies a layer's output by its layer_scalar"
        elif readers and all(kind == "ADD" for kind in readers):
            why = "its product is read only by a sum: it scales one side of a residual sum, not the layer's output"
        if why:
            unresolved.append({"tensor": m["tensor"], "buffer": m["buffer"], "op": m["op"],
                               "why": f"a scalar on the residual stream ({m['where']}): {why}"})
            continue
        taken.add(layer)
        placed.append({"tensor": m["tensor"], "buffer": m["buffer"], "op": m["op"], "role": "layer_scalar",
                       "layer": layer, "source": _source("layer_scalar", layer), "kind": "scalar",
                       "convention": "as is", "why": m["where"]})
    layers = {role: len(indices) for role, indices in by_role.items() if role in PER_LAYER}
    return {"subgraph": graph["index"], "placed": placed, "unresolved": unresolved, "normalising": normalising,
            "scalars": scalars, "layers": layers}


# ---------------------------------------------------------------------------------------------
# The mapping and its evidence
# ---------------------------------------------------------------------------------------------

def _relative(x: np.ndarray, a: np.ndarray) -> float:
    norm = float(np.linalg.norm(a))
    if norm > 0:
        return float(np.linalg.norm(x - a)) / norm
    return 0.0 if not np.any(x) else math.inf


def _fits(x: np.ndarray, a: np.ndarray) -> dict[str, float]:
    """The error left after the best scale per row, per column, and both (alternating)."""
    if x.ndim != 2:
        return {}
    rows = (x * a).sum(1) / np.maximum((a * a).sum(1), 1e-300)
    cols = (x * a).sum(0) / np.maximum((a * a).sum(0), 1e-300)
    out = {"after_row_scales": _relative(x, rows[:, None] * a), "after_column_scales": _relative(x, a * cols[None, :])}
    r, c = np.ones(a.shape[0]), np.ones(a.shape[1])
    for _ in range(10):
        b = a * c[None, :]
        r = (x * b).sum(1) / np.maximum((b * b).sum(1), 1e-300)
        b = r[:, None] * a
        c = (x * b).sum(0) / np.maximum((b * b).sum(0), 1e-300)
    out["after_both"] = _relative(x, r[:, None] * a * c[None, :])
    return out


def _spectrum(x: np.ndarray, k: int = 8) -> list[float]:
    if x.ndim != 2:
        return []
    small = x if x.shape[0] <= x.shape[1] else x.T
    eig = np.linalg.eigvalsh(small @ small.T)[::-1][:k]
    return [float(e) for e in np.sqrt(np.clip(eig, 0, None))]


def _layout(file_shape: Sequence[int], source_shape: Sequence[int], reader: str | None) -> str | None:
    file_shape, source_shape = list(file_shape), list(source_shape)
    if int(np.prod(file_shape or [1])) != int(np.prod(source_shape or [1])):
        return None
    if len(source_shape) == 2 and len(file_shape) == 2:
        if source_shape[0] == source_shape[1]:
            return "as is" if file_shape == source_shape and reader == "FULLY_CONNECTED" else None
        if file_shape == source_shape:
            return "as is"
        if file_shape == source_shape[::-1]:
            return "transposed"
        return None
    if len([d for d in file_shape if d != 1]) <= 1 and len([d for d in source_shape if d != 1]) <= 1:
        return "as is"                                            # vectors and scalars: only their length matters
    return "as is" if file_shape == source_shape else None


def transformed(values: np.ndarray, layout: str, convention: str, shape: Sequence[int]) -> np.ndarray:
    """A source tensor as the file holds it (a vector or scalar takes the file's shape; a matrix must have it; a
    ``broadcast`` scalar fills it)."""
    out = np.asarray(values, dtype=np.float64)
    if layout == "broadcast":
        if out.size != 1:
            raise ValueError(f"a source of {out.size} elements is not one scalar to broadcast")
        return np.full(list(shape), float(out.reshape(-1)[0])) + CONVENTIONS[convention]
    if layout == "transposed":
        out = out.T
    if list(out.shape) != list(shape):
        if len([d for d in out.shape if d != 1]) > 1 or len([d for d in shape if d != 1]) > 1 or (
                out.size != int(np.prod(shape or [1]))):
            raise ValueError(f"a source of shape {list(out.shape)} ({layout}) where the file has {list(shape)}")
        out = out.reshape(list(shape))
    return out + CONVENTIONS[convention]


def _as_source(values: np.ndarray, layout: str, convention: str) -> np.ndarray:
    """A weight of the file as Transformers holds it: the inverse of ``transformed`` (a vector comes back flat, a
    ``broadcast`` constant as its one value)."""
    out = np.asarray(values, dtype=np.float64) - CONVENTIONS[convention]
    if layout == "broadcast":
        flat = out.reshape(-1)
        if not np.all(flat == flat[0]):
            raise ValueError("a constant placed as one broadcast scalar holds different values")
        return flat[:1].copy()
    if layout == "transposed":
        return np.ascontiguousarray(out.T)
    if len([d for d in out.shape if d != 1]) <= 1:
        return out.reshape(-1).copy()
    return out.copy()


def _halves(x: np.ndarray, a: np.ndarray) -> list[dict[str, Any]]:
    """The input projection by half of its input, in Transformers' layout [width, 2 H]: the columns that read the
    last token's embedding, then those that read the previous activations (the order of Transformers' candidate
    generator and of LiteRT-LM's drafting loop). A convention that scales one half of the drafter's input would
    show as different size ratios of the two halves."""
    half = a.shape[1] // 2
    out = []
    for name, columns in (("the token's embedding", slice(0, half)), ("the activations", slice(half, 2 * half))):
        p, r = x[:, columns], a[:, columns]
        norms = float(np.linalg.norm(p)), float(np.linalg.norm(r))
        out.append({"half": name, "norm_ratio": norms[0] / norms[1] if norms[1] > 0 else math.inf,
                    "cosine": float((p * r).sum() / max(norms[0] * norms[1], 1e-300))})
    return out


def mapping_for(weights: Sequence[dict[str, Any]], assignments: Sequence[dict[str, Any]],
                graphs: dict[int, dict[str, Any]], reference: dict[str, np.ndarray]) -> dict[str, Any]:
    """The mapping per buffer from the roles found in every analysed graph (the union of each buffer's sources), what
    a patch must write, and what could not be placed and why."""
    by_buffer = {w["buffer"]: w for w in weights}
    found: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    problems: list[dict[str, Any]] = []
    required = {w["buffer"] for w in weights if w["quantised"] or w["argument"]}
    per_graph: dict[int, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for result in assignments:
        graph = graphs[result["subgraph"]]
        for m in [*result["normalising"], *result["scalars"]]:
            required.add(m["buffer"])
        for p in result["placed"]:
            buffer = p["buffer"]
            if buffer not in by_buffer:
                continue
            row = found[buffer].setdefault(p["source"], {**p, "reader": graph["ops"][p["op"]]["kind"],
                                                         "subgraphs": set()})
            row["subgraphs"].add(result["subgraph"])
            per_graph[buffer][result["subgraph"]].add(p["source"])
        for u in result["unresolved"]:
            w = by_buffer.get(u["buffer"])
            problems.append({"buffer": u["buffer"], "short": w["short"] if w else str(u["buffer"]), "why": u["why"],
                             "subgraph": result["subgraph"]})
    mapping = []
    written_to: dict[str, list[int]] = defaultdict(list)
    unread = {u["buffer"] for result in assignments for u in result["unresolved"]}
    for buffer, sources in sorted(found.items(), key=lambda kv: by_buffer[kv[0]]["position"]):
        w = by_buffer[buffer]
        if buffer in unread:                                      # one of its readers was not understood
            problems.append({"buffer": buffer, "short": w["short"], "why": "placed by one operator that reads it "
                             f"({', '.join(sources)}) and unresolved at another: not written"})
            continue
        sets = list(per_graph[buffer].values())
        if any(not (a <= b or b <= a) for a in sets for b in sets):   # a subgraph that reads less is fine
            problems.append({"buffer": buffer, "short": w["short"], "why": "the subgraphs give it different roles: "
                             + "; ".join(f"{g}: {', '.join(sorted(x))}" for g, x in per_graph[buffer].items())})
            continue
        rows = []
        for source, p in sources.items():
            why = None
            if source not in reference:
                why = f"{source} is not among the drafter's weights"
            else:
                layout = _layout(w["shape"], reference[source].shape, p["reader"])
                if p["kind"] == "scalar" and reference[source].size == 1:
                    layout = "broadcast" if int(np.prod(w["shape"] or [1])) > 1 else "as is"
                if layout is None:
                    why = f"{source} has shape {list(reference[source].shape)}, the file {w['shape']}"
                elif p["convention"] == "unknown":
                    why = f"{source}: the graph does not say how it is stored"
            if why:
                problems.append({"buffer": buffer, "short": w["short"], "why": why})
                continue
            rows.append({"source": source, "role": p["role"], "layer": p["layer"], "kind": p["kind"],
                         "convention": p["convention"], "layout": layout, "why": p["why"],
                         "subgraphs": sorted(p["subgraphs"])})
            written_to[source].append(buffer)
        if rows and len(rows) == len(sources):
            mapping.append({"buffer": buffer, "name": w["name"], "short": w["short"], "position": w["position"],
                            "shape": w["shape"], "type": w["type"], "shared": len(rows) > 1, "sources": rows})
    several = {s: b for s, b in written_to.items() if len(b) > 1}
    return {"mapping": mapping, "required": sorted(required), "problems": problems,
            "sources_in_several_buffers": several}


def evidence_for(view: memoryview, weights: Sequence[dict[str, Any]], mapping: Sequence[dict[str, Any]],
                 reference: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """The values of every placed weight against A1's tensor of its role (module docstring)."""
    by_buffer = {w["buffer"]: w for w in weights}
    out = []
    for m in mapping:
        w = by_buffer[m["buffer"]]
        try:
            x = _dequantised(view, w)
        except ValueError as error:
            out.append({"short": m["short"], "problem": str(error)})
            continue
        for s in m["sources"]:
            a = transformed(reference[s["source"]], s["layout"], s["convention"], w["shape"])
            row: dict[str, Any] = {"buffer": m["buffer"], "short": m["short"], "shape": w["shape"],
                                   "type": w["type"],
                                   "source": s["source"], "kind": s["kind"], "convention": s["convention"],
                                   "layout": s["layout"], "relative_error": _relative(x, a),
                                   "cosine": float((x * a).sum() / max(float(np.linalg.norm(x) * np.linalg.norm(a)),
                                                                       1e-300))}
            if s["kind"] == "matrix":
                row.update(_fits(x.reshape(a.shape), a))
                if w["quantised"] and w["type"] in QMAX:
                    dimension = w["tensors"][0]["quantisation"]["dimension"]
                    integers, scales = quantise(a, w["type"], dimension)
                    back = integers.reshape(a.shape) * scales.astype(np.float64).reshape(
                        _scale_shape(a.shape, dimension, scales.size))
                    row["quantising_the_reference"] = _relative(back, a)
                row["spectrum_ratio"] = [float(p / r) if r > 0 else math.inf
                                         for p, r in zip(_spectrum(x), _spectrum(a), strict=False)]
                if s.get("role") == "pre_projection" and reference[s["source"]].ndim == 2:
                    row["halves"] = _halves(_as_source(x.reshape(a.shape), s["layout"], s["convention"]),
                                            reference[s["source"]])
            else:
                plain = transformed(reference[s["source"]], s["layout"], "as is", w["shape"])
                row["by_convention"] = {c: _relative(x, plain + shift) for c, shift in CONVENTIONS.items()}
                if s["kind"] == "scalar":
                    row["file_value"] = float(x.reshape(-1)[0])
                    row["source_value"] = float(a.reshape(-1)[0])
                    row["where"] = s["why"]
            out.append(row)
    return out


def _described(view: memoryview, w: dict[str, Any]) -> dict[str, Any]:
    """A weight for the report: its shape, type and readers, its values if it has at most 8, else their range and
    whether they are all equal."""
    row: dict[str, Any] = {"buffer": w["buffer"], "short": w["short"], "shape": w["shape"], "type": w["type"],
                           "readers": w["readers"]}
    try:
        x = _dequantised(view, w).reshape(-1)
    except ValueError as error:
        row["problem"] = str(error)
        return row
    if x.size <= 8:
        row["values"] = [float(v) for v in x]
    else:
        row.update(min=float(x.min()), max=float(x.max()), mean=float(x.mean()), all_equal=bool(np.all(x == x[0])))
    return row


def _reference(directory: Path) -> dict[str, np.ndarray]:
    reference = {k: v.astype(np.float64) for k, v in read_safetensors(directory).items()}
    if "model.embed_tokens.weight" not in reference and "lm_head.weight" in reference:
        reference["model.embed_tokens.weight"] = reference["lm_head.weight"]   # tied: saved once
    return reference


def relate(model: Path, assistant: Path, patterns: Sequence[tuple[tuple[str, ...], str]] = ROLES) -> dict[str, Any]:
    reference = _reference(assistant)
    with drafter_section(model) as (section, view, tfl_model):
        weights = weights_of(view, tfl_model)
        graphs = {s: read_graph(view, tfl_model, s) for s in range(tfl_model.SubgraphsLength())}
        analysed = signature_subgraphs(tfl_model) or [0]
        roles, disagreeing = buffer_roles([graphs[s] for s in analysed]
                                          + [g for s, g in graphs.items() if s not in analysed], patterns)
        assignments = [assign_roles(graphs[s], graphs, roles) for s in analysed]
        result = mapping_for(weights, assignments, graphs, reference)
        evidence = evidence_for(view, weights, result["mapping"], reference)
        placed = {m["buffer"] for m in result["mapping"]}
        constants = [_described(view, w) for w in weights
                     if w["buffer"] not in result["required"] and w["buffer"] not in placed]
        scalars = [_described(view, w) for w in weights
                   if any(m["buffer"] == w["buffer"] for a in assignments for m in a["scalars"])]
    by_buffer = {w["buffer"]: w for w in weights}
    return {"what": "the LiteRT drafter's weights and their roles (docs/e1.md, Sections 11.13, 11.14)",
            "model": str(model),
            "assistant": str(assistant), "section": section["index"], "section_sha256": section["sha256"],
            "subgraphs": analysed, "layers": [a["layers"] for a in assignments], "weights": len(weights),
            "required": result["required"], "mapped": len(result["mapping"]),
            "unplaced": [{"short": by_buffer[b]["short"], "type": by_buffer[b]["type"], "shape": by_buffer[b]["shape"]}
                         for b in result["required"] if b not in placed],
            "constants": constants, "residual_scalars": scalars,
            "reference_scalars": {k: [float(x) for x in v.reshape(-1)[:4]] for k, v in sorted(reference.items())
                                  if k.endswith("layer_scalar")},
            "shared": [{"short": m["short"], "sources": [s["source"] for s in m["sources"]]}
                       for m in result["mapping"] if m["shared"]],
            "sources_in_several_buffers": result["sources_in_several_buffers"], "names_disagreeing": disagreeing,
            "problems": result["problems"],
            "evidence": evidence, "mapping": result["mapping"]}


def mapping_file(result: dict[str, Any]) -> dict[str, Any]:
    """What ``patch`` reads: the file it is for, the buffers it must write, the mapping."""
    return {"what": "relate's mapping (docs/e1.md, Sections 11.13, 11.14)", "version": MAPPING_VERSION,
            "model": result["model"], "section_sha256": result["section_sha256"], "required": result["required"],
            "mapping": result["mapping"]}


def _values_text(row: dict[str, Any]) -> str:
    if "problem" in row:
        return row["problem"]
    if "values" in row:
        return ", ".join(f"{v:.6g}" for v in row["values"])
    if row["all_equal"]:
        return f"all {row['min']:.6g}"
    return f"{row['min']:.4g} .. {row['max']:.4g}, mean {row['mean']:.4g}"


def render_relate(result: dict[str, Any]) -> str:
    lines = ["# The LiteRT drafter's weights and their roles (docs/e1.md, Section 11.13)", "",
             f"`{result['model']}` (section {result['section']}, subgraphs {result['subgraphs']}) against "
             f"`{result['assistant']}`: {result['weights']} weights (buffers with bytes in the section), "
             f"{len(result['required'])} that a patch must write, {result['mapped']} placed. Roles are read from "
             "the graph; the values beside them are evidence (*computed* from the files).", "",
             f"- Per-layer matrices found in each analysed subgraph, by role: {result['layers']}.",
             "- To be written but not placed: " + (", ".join(f"{u['short']} ({u['type']} {u['shape']})"
                                                             for u in result["unplaced"]) or "none") + ".",
             "- The drafter's layer scalars (buffers of the checkpoint): " + ("; ".join(
                 f"{k.replace('model.layers.', 'layer ').replace('.layer_scalar', '')}: "
                 + ", ".join(f"{x:.6g}" for x in v) for k, v in result["reference_scalars"].items()) or "none") + ".",
             "- Shared buffers (several sources in one buffer): " + ("; ".join(
                 f"{s['short']}: {', '.join(s['sources'])}" for s in result["shared"]) or "none") + ".",
             "- Matrices whose tensors' names give different roles: " + ("; ".join(result["names_disagreeing"])
                                                                             or "none") + ".",
             "- Sources written into several buffers: " + ("; ".join(
                 f"{s} ({len(b)})" for s, b in result["sources_in_several_buffers"].items()) or "none") + "."]
    if result["problems"]:
        lines += ["", "| not placed | why |", "|---|---|"]
        lines += [f"| {p['short']} | {p['why']} |" for p in result["problems"]]
    lines += ["", "| weight | shape | type | source | layout | relative error | cosine | after row scales | after "
              "column scales | after both | quantising A1 (max-abs) | singular values / A1's |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in result["evidence"]:
        if e.get("kind") != "matrix":
            continue
        spectrum = ", ".join(f"{x:.2f}" for x in e.get("spectrum_ratio", [])[:4])
        lines.append(f"| {e['short']} | {e['shape']} | {e['type']} | {e['source']} | {e['layout']} | "
                     f"{e['relative_error']:.3f} | {e['cosine']:.3f} | {e.get('after_row_scales', math.nan):.3f} | "
                     f"{e.get('after_column_scales', math.nan):.3f} | {e.get('after_both', math.nan):.3f} | "
                     f"{e.get('quantising_the_reference', math.nan):.3f} | {spectrum} |")
    for e in result["evidence"]:
        if e.get("halves"):
            lines += ["", f"{e['short']} by half of its input (the file's columns against A1's): " + "; ".join(
                f"{h['half']}: {h['norm_ratio']:.3f} of A1's size, cosine {h['cosine']:.3f}" for h in e["halves"])
                + ". (A convention that scales one half of the drafter's input would give the halves different "
                "sizes.)"]
    lines += ["", "| vector or scalar | shape | source | stored (graph) | relative error as is / minus one / plus one |",
              "|---|---|---|---|---|"]
    for e in result["evidence"]:
        if e.get("kind") not in ("vector", "scalar"):
            continue
        c = e["by_convention"]
        lines.append(f"| {e['short']} | {e['shape']} | {e['source']} | {e['convention']} | "
                     f"{c['as is']:.3g} / {c['minus one']:.3g} / {c['plus one']:.3g} |")
    lines += [f"\n{e['short']}: {e['problem']}" for e in result["evidence"] if "problem" in e]
    lines += ["", "| scalar on the residual stream | shape | readers | the file's value | placed as | the drafter's "
              "value | where |", "|---|---|---|---|---|---|---|"]
    placed = {e["buffer"]: e for e in result["evidence"] if e.get("kind") == "scalar"}
    refused = {p["buffer"]: p["why"] for p in result["problems"]}
    for row in result["residual_scalars"]:
        e = placed.get(row["buffer"])
        lines.append(f"| {row['short']} | {row['shape']} | {row['readers']} | {_values_text(row)} | "
                     f"{e['source'] if e else 'not placed'} | {format(e['source_value'], '.6g') if e else '--'} | "
                     f"{e['where'] if e else refused.get(row['buffer'], '--')} |")
    if not result["residual_scalars"]:
        lines.append("| none | | | | | | |")
    lines += ["", "| constant of the graph, left as it is | shape | type | readers | values |", "|---|---|---|---|---|"]
    lines += [f"| {row['short']} | {row['shape']} | {row['type']} | {row['readers']} | {_values_text(row)} |"
              for row in result["constants"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The file's own drafter: read out, and written again as the same function in other numbers (Section 11.15)
# ---------------------------------------------------------------------------------------------

def extract(view: memoryview, weights: Sequence[dict[str, Any]], mapping: Sequence[dict[str, Any]]
            ) -> dict[str, np.ndarray]:
    """The file's own drafter under Transformers' names and in Transformers' layout: every mapped weight,
    dequantised and taken back through its layout and convention (``_as_source``). A shared buffer gives each of
    its sources its values; a source that several buffers hold must have the same values in all of them."""
    by_buffer = {w["buffer"]: w for w in weights}
    out: dict[str, np.ndarray] = {}
    for m in mapping:
        w = by_buffer.get(m["buffer"])
        if w is None or ("position" in m and w["position"] != m["position"]):
            raise ValueError(f"{m['short']}: the mapping is not this file's (buffer {m['buffer']})")
        x = _dequantised(view, w)
        for s in m["sources"]:
            value = _as_source(x, s["layout"], s["convention"])
            if s["source"] in out and not np.array_equal(out[s["source"]], value):
                raise ValueError(f"{s['source']} is held by several buffers whose values differ")
            out[s["source"]] = value
    return out


def _layers_of(state: dict[str, np.ndarray]) -> list[int]:
    return sorted({int(k.split(".")[2]) for k in state if k.startswith("model.layers.")})


def _meets_stream(key: str) -> str | None:
    for kind, names in (("rows", STREAM_ROWS), ("columns", STREAM_COLUMNS), ("vector", STREAM_VECTORS),
                        ("off", OFF_STREAM)):
        if key.endswith(names):
            return kind
    return None


def symmetric(state: dict[str, np.ndarray], kinds: Sequence[str], seed: int = 0
              ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The same drafter in other numbers: ``state`` (Transformers' names and layout) after the exact symmetries
    named in ``kinds``, and what was done. Every one of them leaves the drafter's function unchanged, in
    Transformers' ``Gemma4AssistantForCausalLM`` (tested against its own forward pass) and in any graph that
    computes the same function with the weights in the roles the mapping gives them.

    - ``stream``: one permutation of the residual stream's dimensions. The rows of what writes to the stream (the
      input projection, every output and down projection), the columns of what reads it (every query, gate and
      up projection, the output projection, the token table, the centroids) and every normalisation's weight on
      it move together; an RMS norm does not care about the order of its dimensions. A weight whose place on the
      stream is not known stops it.
    - ``units``: per layer, one permutation of the feed-forward units (the rows of the gate and up projections,
      the columns of the down projection).
    - ``scale``: uniform scalings that cancel. Per layer L, with c = ``SCALES[L % 4]``: the stream that enters
      the layer times c (the input projection for L = 0, else layer L - 1's scalar), both post-norms times c and
      the layer's scalar over c (its input norms do not see a scale, and its output is what it was); the input
      norm times ``INPUT_SCALE`` (only the query reads it, and the query's norm removes a scale); the
      pre-feed-forward norm times ``MLP_SCALE`` and the gate and up projections over it; and the final norm
      times ``OUTPUT_SCALE`` with the token table, the output projection and the centroids over it. Every factor
      on a norm's input is above 1, so the norms' epsilon weighs less than before, never more. A uniform factor
      moves a quantised matrix's scales and none of its integers.

    What each one tests when the result is written into the file and drafts as before: ``stream`` and ``units``
    that every matrix lies as the mapping says and that per-channel scales are written along the right
    dimension; ``scale`` that every vector is what the mapping calls it and is stored as the mapping says (a
    weight stored minus one, or a pre-feed-forward norm taken for a post-attention norm, does not survive it),
    that the layer scalars are the layers' scalars, and that the engine reads the scales that were written."""
    unknown = sorted(set(kinds) - set(SYMMETRIES))
    if unknown:
        raise ValueError(f"no symmetry called {', '.join(unknown)} (there are: {', '.join(SYMMETRIES)})")
    out = {k: np.array(v, dtype=np.float64) for k, v in state.items()}
    layers = _layers_of(out)
    rng = np.random.default_rng(seed)
    done: dict[str, Any] = {"seed": seed}

    def need(key: str) -> str:
        if key not in out:
            raise ValueError(f"the symmetry needs {key}, which the drafter's weights do not hold")
        return key

    if "stream" in kinds:
        width = out[need("pre_projection.weight")].shape[0]
        order = rng.permutation(width)
        moved = 0
        for key, value in out.items():
            kind = _meets_stream(key)
            if kind is None:
                raise ValueError(f"{key}: where it meets the residual stream is not known; the stream is not "
                                 "permuted")
            if kind == "off":
                continue
            axis = {"rows": 0, "columns": 1, "vector": 0}[kind]
            if kind == "vector":
                value = value.reshape(-1)
            if value.ndim <= axis or value.shape[axis] != width:
                raise ValueError(f"{key} has shape {list(value.shape)}: its {kind} are not the stream's {width}")
            out[key] = np.take(value, order, axis=axis)
            moved += 1
        done["stream"] = {"width": int(width), "weights_moved": moved}
    if "units" in kinds:
        done["units"] = {}
        for layer in layers:
            gate, up, down = (need(f"model.layers.{layer}.mlp.{n}_proj.weight") for n in ("gate", "up", "down"))
            order = rng.permutation(out[gate].shape[0])
            out[gate], out[up], out[down] = out[gate][order], out[up][order], out[down][:, order]
            done["units"][str(layer)] = int(order.size)
    if "scale" in kinds:
        done["scale"] = {"stream": {}, "input_norm": INPUT_SCALE, "pre_feedforward_norm": MLP_SCALE,
                         "final_norm": OUTPUT_SCALE}
        for layer in layers:
            c = SCALES[layer % len(SCALES)]
            key = need("pre_projection.weight" if layer == layers[0] else f"model.layers.{layer - 1}.layer_scalar")
            out[key] = out[key] * c
            for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
                key = need(f"model.layers.{layer}.{name}.weight")
                out[key] = out[key] * c
            key = need(f"model.layers.{layer}.layer_scalar")
            out[key] = out[key] / c
            key = need(f"model.layers.{layer}.input_layernorm.weight")
            out[key] = out[key] * INPUT_SCALE
            key = need(f"model.layers.{layer}.pre_feedforward_layernorm.weight")
            out[key] = out[key] * MLP_SCALE
            for name in ("gate", "up"):
                key = need(f"model.layers.{layer}.mlp.{name}_proj.weight")
                out[key] = out[key] / MLP_SCALE
            done["scale"]["stream"][str(layer)] = c
        key = need("model.norm.weight")
        out[key] = out[key] * OUTPUT_SCALE
        readers = [k for k in out if k.endswith(OUTPUT_READERS)]
        if not any(k.endswith(TABLE_KEYS) for k in readers):
            raise ValueError("the symmetry needs the token table, which the drafter's weights do not hold")
        for key in readers:
            out[key] = out[key] / OUTPUT_SCALE
    return out, done


def with_noise(state: dict[str, np.ndarray], keys: Sequence[str], relative: float, seed: int = 0
               ) -> dict[str, np.ndarray]:
    """``state`` with seeded Gaussian noise added to the tensors named in ``keys`` (in sorted order), each of
    ``relative`` times the tensor's own Frobenius norm: a perturbation of the size of a quantisation error, where
    a rounding error is not Gaussian."""
    if relative < 0:
        raise ValueError("the noise's relative size cannot be negative")
    out = dict(state)
    rng = np.random.default_rng(seed)
    for key in sorted(set(keys)):
        value = np.asarray(state[key], dtype=np.float64)
        noise = rng.standard_normal(value.shape)
        size = float(np.linalg.norm(noise))
        out[key] = value + noise * (relative * float(np.linalg.norm(value)) / size if size > 0 else 0.0)
    return out


# ---------------------------------------------------------------------------------------------
# codec
# ---------------------------------------------------------------------------------------------

def codec(model: Path) -> dict[str, Any]:
    rows = []
    with drafter_section(model) as (section, view, tfl_model):
        for w in weights_of(view, tfl_model):
            if not w["quantised"] or w["type"] not in QMAX:
                continue
            raw = np.frombuffer(view, dtype=np.uint8, count=w["bytes"], offset=w["position"])
            first = w["tensors"][0]
            count = int(np.prod(first["shape"])) if first["shape"] else 1
            integers = decode_integers(raw, w["type"], count)
            again = encode_integers(integers, w["type"], w["bytes"])
            scales = [np.frombuffer(view, dtype=np.float32, count=t["scales"], offset=t["scale_position"])
                      for t in w["tensors"]]
            dimension = first["quantisation"]["dimension"] if first["scales"] > 1 else 0
            per_channel = _per_channel(integers.reshape(first["shape"]).astype(np.int32), dimension)
            if first["scales"] == 1:
                per_channel = per_channel.reshape(1, -1)
            reach = np.abs(per_channel).max(axis=1)
            rows.append({"short": w["short"], "shape": w["shape"], "type": w["type"], "tensors": len(w["tensors"]),
                         "bytes_back": again == raw.tobytes(),
                         "same_scales": all(np.array_equal(scales[0], s) for s in scales[1:]),
                         "same_shapes": all(t["shape"] == first["shape"] for t in w["tensors"]),
                         "zero_points_zero": all(t.get("zero_points_zero", True) for t in w["tensors"]),
                         "channels": int(per_channel.shape[0]), "scales": int(scales[0].size),
                         "channels_reaching_qmax": float((reach == QMAX[w["type"]]).mean()),
                         "channels_at_minus_qmax_minus_one": float(
                             (per_channel.min(axis=1) == -QMAX[w["type"]] - 1).mean()),
                         "channels_at_both_ends": float(((per_channel.min(axis=1) == -QMAX[w["type"]] - 1)
                                                         & (per_channel.max(axis=1) == QMAX[w["type"]])).mean()),
                         "values_at_lowest": float((per_channel == -QMAX[w["type"]] - 1).mean()),
                         "values_at_highest": float((per_channel == QMAX[w["type"]]).mean()),
                         "scale_range": [float(scales[0].min()), float(scales[0].max())]})
    return {"what": "the codec's null test on the drafter's quantised weights (docs/e1.md, Section 11.13)",
            "model": str(model), "section": section["index"], "tensors": rows,
            "all_bytes_back": all(r["bytes_back"] for r in rows)}


def render_codec(result: dict[str, Any]) -> str:
    lines = ["# The codec's null test (docs/e1.md, Section 11.13)", "",
             f"`{result['model']}`, section {result['section']}: every quantised weight decoded and encoded again. "
             f"All bytes back: **{'yes' if result['all_bytes_back'] else 'NO'}**.", "",
             "| weight | shape | type | tensors | bytes back | same scales | zero points 0 | channels at qmax | "
             "channels at -qmax - 1 | channels at both ends | values at -qmax - 1 | values at qmax | scales |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in result["tensors"]:
        lines.append(f"| {r['short']} | {r['shape']} | {r['type']} | {r['tensors']} | "
                     f"{'yes' if r['bytes_back'] else 'NO'} | {'yes' if r['same_scales'] else 'NO'} | "
                     f"{'yes' if r['zero_points_zero'] else 'no'} | {r['channels_reaching_qmax']:.3f} | "
                     f"{r['channels_at_minus_qmax_minus_one']:.3f} | {r['channels_at_both_ends']:.3f} | "
                     f"{r['values_at_lowest']:.4f} | {r['values_at_highest']:.4f} | {r['scale_range'][0]:.3g} .. "
                     f"{r['scale_range'][1]:.3g} |")
    lines += ["", "\"Channels at qmax\": the largest |integer| of the channel is qmax, which is what max-abs scales "
              "give. A channel that holds -qmax - 1 uses the type's whole range; channels that hold both ends, and "
              "the share of all values that sit on an end, say how much the file's scales clip. `patch` writes 8-bit "
              "weights by max-abs and 4-bit weights by its `--int4` rule."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# patch
# ---------------------------------------------------------------------------------------------

def _header_sha256(path: Path, index: int) -> tuple[int, int, str] | None:
    """Where the ``sha256`` item of section ``index`` keeps its value in the file: (start, length, value)."""
    core, peek, _ = _schema()
    from litert_lm_builder import litertlm_header_schema_py_generated as schema

    with open(path, "rb") as handle:
        handle.seek(core.HEADER_END_LOCATION_BYTE_OFFSET)
        end = struct.unpack("<Q", handle.read(8))[0]
        handle.seek(core.HEADER_BEGIN_BYTE_OFFSET)
        data = handle.read(end - core.HEADER_BEGIN_BYTE_OFFSET)
    meta = peek.read_litertlm_header(str(path), io.StringIO())
    section = meta.SectionMetadata().Objects(index)
    for j in range(section.ItemsLength()):
        item = section.Items(j)
        if item.Key() is None or item.Key().decode() != "sha256" or item.ValueType() != schema.VData.StringValue:
            continue
        table = item.Value()
        value = schema.StringValue()
        value.Init(table.Bytes, table.Pos)
        o = value._tab.Offset(4)
        start = value._tab.Vector(o)
        length = value._tab.VectorLen(o)
        text = bytes(table.Bytes[start:start + length]).decode()
        if bytes(data[start:start + length]).decode() != text:                    # pragma: no cover
            raise ValueError("the header's sha256 item is not where it was read")
        return core.HEADER_BEGIN_BYTE_OFFSET + start, length, text
    return None


def _sha256_of(path: Path, begin: int, end: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        handle.seek(begin)
        remaining = end - begin
        while remaining > 0:
            block = handle.read(min(1 << 24, remaining))
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _encoded(w: dict[str, Any], values: np.ndarray, rule: str = "maxabs"
             ) -> tuple[bytes, bytes | None, np.ndarray]:
    """A weight's new bytes and scales (None for a float weight) and what they decode to; ``rule`` is the
    quantisation rule of a per-channel weight (``quantise``)."""
    if not w["quantised"]:
        if w["type"] != "FLOAT32":
            raise ValueError(f"{w['short']}: only float32 constants are written as floats")
        data = np.asarray(values, dtype=np.float32).reshape(-1).tobytes()
        if len(data) != w["bytes"]:
            raise ValueError(f"{w['short']}: {len(data)} bytes to write where the file has {w['bytes']}")
        return data, None, np.frombuffer(data, dtype=np.float32).astype(np.float64).reshape(values.shape)
    if w["type"] not in QMAX:
        raise ValueError(f"{w['short']}: no encoder for {w['type']}")
    first = w["tensors"][0]
    dimension = first["quantisation"]["dimension"]
    for t in w["tensors"]:
        if (t["shape"] != first["shape"] or t["quantisation"]["dimension"] != dimension
                or t["scales"] != first["scales"] or not t.get("zero_points_zero", True)
                or t["quantisation"]["details"] != "NONE"):
            raise ValueError(f"{w['short']}: its tensors are not quantised alike (shape, dimension, scales, zero "
                             "points): not written")
    if first["scales"] == 1:
        qmax = QMAX[w["type"]]
        scale = np.float32(float(np.abs(values).max()) / qmax or 1.0)
        integers = np.clip(np.rint(values / np.float64(scale)), -qmax, qmax).reshape(-1).astype(np.int32)
        scales = np.array([scale], dtype=np.float32)
        decoded = integers.reshape(values.shape).astype(np.float64) * np.float64(scale)
    else:
        integers, scales = quantise(values, w["type"], dimension, rule)
        if scales.size != first["scales"]:
            raise ValueError(f"{w['short']}: {scales.size} scales where the file has {first['scales']}")
        decoded = integers.reshape(values.shape).astype(np.float64) * scales.astype(np.float64).reshape(
            _scale_shape(values.shape, dimension, scales.size))
    return encode_integers(integers, w["type"], w["bytes"]), scales.tobytes(), decoded


def _plan(weights: Sequence[dict[str, Any]], mapping: dict[str, Any], reference: dict[str, np.ndarray],
          shared: str, int4: str = "maxabs", control: bool = False
          ) -> tuple[list[tuple[int, bytes]], list[dict[str, Any]]]:
    """What a patch writes (position in the section, bytes) and its report rows. ``int4`` is the rule of the 4-bit
    weights (8-bit ones are max-abs, the file's own rule). ``control`` shifts the output table by one token (row i
    takes row i - 1's values), so that every draft is the token after the drafter's choice: a drafter with the
    same weights' statistics whose drafts are wrong."""
    by_buffer = {w["buffer"]: w for w in weights}
    plan = {m["buffer"]: m for m in mapping["mapping"]}
    required = set(mapping["required"]) | {w["buffer"] for w in weights if w["quantised"] or w["argument"]}
    missing = [by_buffer[b]["short"] for b in sorted(required) if b in by_buffer and b not in plan]
    if missing:
        raise ValueError(f"the mapping leaves {len(missing)} of the {len(required)} weights a patch must write out: "
                         + ", ".join(missing[:8]))
    writes, rows = [], []
    for buffer, m in plan.items():
        w = by_buffer.get(buffer)
        if w is None or w["position"] != m["position"]:
            raise ValueError(f"{m['short']}: the mapping is not this file's (buffer {buffer})")
        candidates = []
        for s in m["sources"]:
            if s["source"] not in reference:
                raise ValueError(f"{s['source']} is not among the drafter's weights")
            candidates.append(transformed(reference[s["source"]], s["layout"], s["convention"], w["shape"]))
        values = np.mean(candidates, axis=0) if len(candidates) > 1 else candidates[0]
        spread = max(_relative(c, values) for c in candidates)
        if spread > 0 and shared == "refuse":
            raise ValueError(f"{m['short']} is one buffer for {len(candidates)} sources that differ (largest "
                             f"relative difference from their mean {spread:.3g}): --shared mean writes their mean")
        shifted = control and any(s.get("role") in TABLES for s in m["sources"])
        if shifted:
            values = np.roll(values, 1, axis=int(np.argmax(values.shape)))
        rule = int4 if w["type"] == "INT4" else "maxabs"
        data, scale_bytes, decoded = _encoded(w, values, rule)
        writes.append((w["position"], data))
        if scale_bytes is not None:
            writes += [(t["scale_position"], scale_bytes) for t in w["tensors"]]
        row = {"short": m["short"], "sources": [s["source"] for s in m["sources"]], "type": w["type"],
               "convention": m["sources"][0]["convention"], "layout": m["sources"][0]["layout"],
               "tensors": len(w["tensors"]), "rule": rule if w["quantised"] else None,
               "quantisation_error": _relative(decoded, values), "shifted": shifted,
               "shared_spread": spread if len(candidates) > 1 else None}
        if w["quantised"] and rule != "maxabs" and w["tensors"][0]["scales"] > 1:
            row["maxabs_error"] = _relative(_encoded(w, values, "maxabs")[2], values)
        rows.append(row)
    if control and not any(r["shifted"] for r in rows):
        raise ValueError("the control shifts the output table, and the mapping places none")
    return writes, rows


def _null_plan(view: memoryview, weights: Sequence[dict[str, Any]]) -> list[tuple[int, bytes]]:
    writes = []
    for w in weights:
        raw = np.frombuffer(view, dtype=np.uint8, count=w["bytes"], offset=w["position"])
        if w["quantised"] and w["type"] in QMAX:
            count = int(np.prod(w["tensors"][0]["shape"])) if w["tensors"][0]["shape"] else 1
            writes.append((w["position"], encode_integers(decode_integers(raw, w["type"], count), w["type"],
                                                          w["bytes"])))
            writes += [(t["scale_position"], bytes(view[t["scale_position"]:t["scale_position"] + 4 * t["scales"]]))
                       for t in w["tensors"]]
        else:
            writes.append((w["position"], raw.tobytes()))
    return writes


def patch(model: Path, out: Path, weights: Path | None, mapping: dict[str, Any] | None,
          null: bool = False, shared: str = "refuse", int4: str = "mse", control: bool = False,
          own: bool = False, symmetry: Sequence[str] = (), noise: float = 0.0, seed: int = 0,
          given_ranges: dict[str, Any] | None = None) -> dict[str, Any]:
    """The module docstring's ``patch``. ``own`` writes the file's own drafter (``extract``) instead of
    ``weights``'; ``symmetry`` writes the drafter after ``symmetric``'s exact symmetries; ``noise`` adds
    ``with_noise`` to its 4-bit weights before they are quantised; ``given_ranges`` (``ranges.json``'s form) also
    writes the activations' scales and zero points (``_range_writes``, Section 11.17)."""
    if given_ranges is not None and null:
        raise ValueError("the null patch writes the file's own bytes: it takes no --ranges")
    if own and (weights is not None or null or control):
        raise ValueError("--own writes the file's own drafter: it goes with neither --weights, --null nor --control")
    if null and (symmetry or noise):
        raise ValueError("the null patch writes the file's own bytes: it takes neither --symmetry nor --noise")
    if not null and ((weights is None and not own) or mapping is None):
        raise ValueError("a patch needs --mapping with --weights or --own, or --null")
    if not null and mapping.get("version") != MAPPING_VERSION:
        raise ValueError(f"the mapping is of version {mapping.get('version')}, not {MAPPING_VERSION}: run relate "
                         "again")
    size = Path(model).stat().st_size
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 1.1 * size:
        raise ValueError(f"{out.parent} has not the {1.1 * size / 2**30:.1f} GiB free that a copy of {model} needs")
    reference = None if null or own else _reference(weights)
    how: dict[str, Any] = {}
    with drafter_section(model) as (section, view, tfl_model):
        if not null and mapping.get("section_sha256") != section["sha256"]:
            raise ValueError("the mapping was made for another file (its drafter section's SHA-256 differs)")
        found = weights_of(view, tfl_model)
        if own:
            reference = extract(view, found, mapping["mapping"])
        if symmetry:
            reference, how = symmetric(reference, symmetry, seed)
        if noise:
            kinds = {w["buffer"]: w["type"] for w in found}
            four_bit = [x["source"] for m in mapping["mapping"] if kinds.get(m["buffer"]) == "INT4"
                        for x in m["sources"]]
            reference = with_noise(reference, four_bit, noise, seed)
        writes, rows = ((_null_plan(view, found), []) if null
                        else _plan(found, mapping, reference, shared, int4, control))
        range_rows: list[dict[str, Any]] = []
        if given_ranges is not None:
            extra, range_rows = _range_writes(view, tfl_model, mapping, given_ranges)
            taken = sorted((p, p + len(d)) for p, d in writes)
            for position, data in extra:
                end = position + len(data)
                if any(a < end and position < b for a, b in taken):                 # pragma: no cover
                    raise ValueError("an activation's quantisation lies inside a weight's written bytes")
            writes = [*writes, *extra]
    tmp = out.with_name(out.name + ".tmp")
    shutil.copyfile(model, tmp)
    with open(tmp, "r+b") as handle:
        for position, data in writes:
            handle.seek(section["begin"] + position)
            handle.write(data)
    stamp = _header_sha256(model, section["index"])
    hashed = None
    if stamp is not None and stamp[2] == section["sha256"]:
        hashed = _sha256_of(tmp, section["begin"], section["end"])
        with open(tmp, "r+b") as handle:
            handle.seek(stamp[0])
            handle.write(hashed.encode())
    tmp.replace(out)
    result = _verify(model, out, section, writes, stamp, hashed, rows, null)
    result["activation_ranges"] = range_rows
    result.update(int4=None if null else int4, control=control, own=own, symmetry=how or None,
                  noise=float(noise) or None, seed=seed if symmetry or noise else None,
                  weights_from=None if null else "the file's own drafter" if own else str(weights))
    if not null:
        with drafter_section(out) as (_, view, tfl_model):          # every tensor of a written weight, decoded
            again = {w["buffer"]: w for w in weights_of(view, tfl_model)}
            for m in mapping["mapping"]:
                w = again[m["buffer"]]
                first = _dequantised(view, w)
                for t in w["tensors"][1:]:
                    if not np.array_equal(_dequantised(view, w, t), first):          # pragma: no cover
                        raise ValueError(f"{m['short']}: its tensors decode differently after the patch")
    return result


def _differing(left: bytes, right: bytes) -> int:
    if len(left) != len(right):
        raise ValueError("the copy is not as long as the original")
    return int(np.count_nonzero(np.frombuffer(left, dtype=np.uint8) != np.frombuffer(right, dtype=np.uint8)))


def _verify(model: Path, out: Path, section: dict[str, Any], writes: Sequence[tuple[int, bytes]],
            stamp: tuple[int, int, str] | None, hashed: str | None, rows: list[dict[str, Any]],
            null: bool) -> dict[str, Any]:
    """Every byte of the copy outside the written ranges is the original's; the written ranges hold what was
    written."""
    ranges = sorted((section["begin"] + p, section["begin"] + p + len(d)) for p, d in writes)
    if stamp is not None and hashed is not None:
        ranges = sorted([*ranges, (stamp[0], stamp[0] + stamp[1])])
    changed, outside = 0, 0
    total = Path(model).stat().st_size
    if Path(out).stat().st_size != total:
        raise ValueError("the copy is not as long as the original")
    with open(model, "rb") as a, open(out, "rb") as b:
        position = 0
        for start, end in [*ranges, (total, total)]:
            start = max(start, position)
            while position < start:
                n = min(1 << 24, start - position)
                left, right = a.read(n), b.read(n)
                if left != right:
                    outside += _differing(left, right)
                position += n
            if end > position:
                left, right = a.read(end - position), b.read(end - position)
                changed += _differing(left, right)
                position = end
    with open(out, "rb") as handle:
        for p, data in writes:
            handle.seek(section["begin"] + p)
            if handle.read(len(data)) != data:                    # pragma: no cover
                raise ValueError("a written range does not hold what was written")
    if outside:
        raise ValueError(f"{outside} bytes outside the written ranges changed: the copy is not the original's")
    if null and changed:
        raise ValueError(f"the null patch changed {changed} bytes: the codec does not give the file back")
    return {"what": "a drafter's weights written into a copy of the file in place (docs/e1.md, Section 11.13)",
            "model": str(model), "out": str(out), "null": null, "ranges": len(ranges),
            "bytes_changed_inside": changed, "bytes_changed_outside": outside,
            "identical": changed == 0 and outside == 0,
            "sha256_item": None if stamp is None else {"was": stamp[2], "now": hashed or stamp[2],
                                                        "was_the_sections": hashed is not None},
            "weights": rows}


def render_patch(result: dict[str, Any]) -> str:
    lines = ["# A drafter written into a copy of the LiteRT-LM file (docs/e1.md, Sections 11.13, 11.14)", "",
             f"`{result['out']}` from `{result['model']}`"
             + (" (the null patch: the file's own integers and scales back)" if result["null"]
                else f", the weights of `{result.get('weights_from')}`") + ": "
             f"{result['ranges']} ranges written, {result['bytes_changed_inside']:,} bytes changed in them, "
             f"{result['bytes_changed_outside']} outside them; identical to the original: "
             f"{'yes' if result['identical'] else 'no'}."]
    if result.get("control"):
        lines.append("- **The control**: the output table is shifted by one token, so every draft is the token "
                     "after the drafter's choice. It is never a drafter to use.")
    if result.get("own"):
        lines.append("- **The file's own drafter**, read out by the mapping and written again by this route "
                     "(docs/e1.md, Section 11.15).")
    how = result.get("symmetry")
    if how:
        parts = []
        if "stream" in how:
            parts.append(f"the residual stream's {how['stream']['width']} dimensions permuted "
                         f"({how['stream']['weights_moved']} weights moved)")
        if "units" in how:
            parts.append("the feed-forward units permuted in layers " + ", ".join(how["units"]))
        if "scale" in how:
            c = how["scale"]
            parts.append("scalings that cancel (the stream into layer L times "
                         + ", ".join(f"{v:g}" for v in c["stream"].values())
                         + f"; input norms times {c['input_norm']:g}; pre-feed-forward norms times "
                         f"{c['pre_feedforward_norm']:g}; the final norm times {c['final_norm']:g})")
        lines.append(f"- **The same function in other numbers** (seed {how['seed']}): " + "; ".join(parts) + ".")
    if result.get("noise"):
        lines.append(f"- **Noise**: Gaussian, {result['noise']:g} of each 4-bit weight's size, added before "
                     f"quantisation (seed {result['seed']}). It is never a drafter to use.")
    if result.get("activation_ranges"):
        lines.append("- **Activations' scales and zero points written** (Section 11.17), the file's range -> the "
                     "new one: " + "; ".join(
                         f"{r['module']} {r['side']} [{r['old'][0]:.3g}, {r['old'][1]:.3g}] -> "
                         f"[{r['new'][0]:.3g}, {r['new'][1]:.3g}]" for r in result["activation_ranges"]) + ".")
    if result.get("own") and result["weights"]:
        worst = max(result["weights"], key=lambda r: r["quantisation_error"])
        lines.append(f"- Largest quantisation error against what was to be written: {worst['short']} "
                     f"{worst['quantisation_error']:.2e}.")
    if result.get("int4"):
        lines.append(f"- 4-bit weights by the rule `{result['int4']}`; 8-bit weights by max-abs, the file's own rule.")
    s = result["sha256_item"]
    if s is None:
        lines.append("- The drafter section has no `sha256` item.")
    else:
        lines.append(f"- The drafter section's `sha256` item: {s['was'][:16]}... -> {s['now'][:16]}..."
                     + ("" if s["was_the_sections"] else " (it was not the section's hash: left as it was)"))
    spread = [r for r in result["weights"] if r["shared_spread"]]
    if spread:
        lines.append("- Shared buffers written with the mean of their sources (largest relative difference of a "
                     "source from it): " + "; ".join(f"{r['short']} {r['shared_spread']:.3g}" for r in spread) + ".")
    if result["weights"]:
        lines += ["", "| weight | from | stored | layout | type | tensors | rule | quantisation error | with max-abs |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in result["weights"]:
            other = f"{r['maxabs_error']:.4f}" if "maxabs_error" in r else "--"
            lines.append(f"| {r['short']} | {', '.join(r['sources'])} | {r['convention']} | {r['layout']} | "
                         f"{r['type']} | {r['tensors']} | {r.get('rule') or '--'} | {r['quantisation_error']:.4f} | "
                         f"{other} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The file's own drafter as a directory that Transformers loads (the route read backwards; Section 11.15)
# ---------------------------------------------------------------------------------------------

def read_safetensors_raw(path: Path) -> tuple[dict[str, Any], dict[str, tuple[str, list[int], bytes]]]:
    """A safetensors file as it is: its metadata, and per tensor its dtype, its shape and its bytes."""
    data = Path(path).read_bytes()
    length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + length])
    base = 8 + length
    metadata = header.pop("__metadata__", None) or {}
    return metadata, {name: (meta["dtype"], list(meta["shape"]),
                             data[base + meta["data_offsets"][0]:base + meta["data_offsets"][1]])
                      for name, meta in header.items()}


def write_safetensors(path: Path, tensors: dict[str, tuple[str, Sequence[int], bytes]],
                      metadata: dict[str, str] | None = None) -> None:
    """A safetensors file: an 8-byte little-endian header length, the JSON header padded with spaces to a multiple
    of 8 bytes, then every tensor's bytes one after the other in the header's order, with no gap."""
    header: dict[str, Any] = {"__metadata__": dict(metadata)} if metadata else {}
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for _, _, raw in tensors.values():
            handle.write(raw)


def replace_tensors(tensors: dict[str, tuple[str, list[int], bytes]], state: dict[str, np.ndarray]
                    ) -> tuple[dict[str, tuple[str, list[int], bytes]], list[str], list[dict[str, Any]]]:
    """A template's tensors (``read_safetensors_raw``) with every tensor of ``state`` written over its namesake as
    float32 in the template's shape (a matrix must have it; a vector or scalar only its length); the names
    replaced, and what was kept. The token table is tied in Transformers and saved under either of ``TABLE_KEYS``:
    it replaces each of them that the template holds. A tensor of ``state`` that the template lacks is an error."""
    state = dict(state)
    if set(TABLE_KEYS) & set(state) and set(TABLE_KEYS) & set(tensors):
        table = next(state[k] for k in TABLE_KEYS if k in state)
        for key in TABLE_KEYS:
            state.pop(key, None)
            if key in tensors:
                state[key] = table
    missing = sorted(k for k in state if k not in tensors)
    if missing:
        raise ValueError("the template does not hold " + ", ".join(missing[:6]))
    out, replaced, kept = dict(tensors), [], []
    for name, (dtype, shape, _) in tensors.items():
        if name not in state:
            kept.append({"name": name, "dtype": dtype, "shape": shape})
            continue
        value = np.asarray(state[name])
        if value.size != int(np.prod(shape or [1])) or (value.ndim == 2 and list(value.shape) != list(shape)):
            raise ValueError(f"{name}: the file holds shape {list(value.shape)}, the template {shape}")
        out[name] = ("F32", shape, np.ascontiguousarray(value.reshape(shape), dtype="<f4").tobytes())
        replaced.append(name)
    return out, replaced, kept


def _placed(weights: Sequence[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Where a section holds its weights: each one's buffer, place, size, type and shape, in order."""
    return [(w["buffer"], w["position"], w["bytes"], w["type"], tuple(w["shape"])) for w in weights]


def as_transformers(model: Path, mapping: dict[str, Any], template: Path, out: Path,
                    original: Path | None = None, symmetry: Sequence[str] = (), seed: int = 0) -> dict[str, Any]:
    """The route read backwards: the file's own drafter (``extract``) as a directory that Transformers loads.
    ``template`` is a drafter's directory (A1's): its files are copied, and in its one safetensors file every
    tensor the mapping places is replaced by the file's values (float32, in the template's shape; the token table
    under each of its tied names the template holds). Everything else is the template's and is listed: the LiteRT
    drafter has no centroid layer and no token ordering (11.7), so the directory's clustered choice is not the
    LiteRT drafter's; its best token over the whole vocabulary is. ``extracted.json`` in the directory says so
    (``e1_count`` reads it).

    With ``original``, ``model`` is a copy that ``patch`` wrote of that file: the mapping must be the original's,
    and the copy's drafter section must hold the same weights at the same places (a patch writes in place). The
    directory is then the drafter as the copy holds it, its weights after the route's quantisation (Section
    11.16), and the report gives every replaced tensor's relative difference from the template's own. With
    ``symmetry`` the drafter is written after ``symmetric``'s exact symmetries: the same function in other numbers,
    as the copy ``sym`` holds it."""
    if mapping.get("version") != MAPPING_VERSION:
        raise ValueError(f"the mapping is of version {mapping.get('version')}, not {MAPPING_VERSION}: run relate "
                         "again")
    files = sorted(Path(template).glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"{template} holds {len(files)} safetensors files; the template must hold one")
    expected = None
    if original is not None:
        with drafter_section(original) as (first, first_view, first_model):
            if mapping.get("section_sha256") != first["sha256"]:
                raise ValueError("the mapping was not made for the original (its drafter section's SHA-256 differs)")
            expected = (int(first["size"]), _placed(weights_of(first_view, first_model)))
    with drafter_section(model) as (section, view, tfl_model):
        found = weights_of(view, tfl_model)
        if expected is None and mapping.get("section_sha256") != section["sha256"]:
            raise ValueError("the mapping was made for another file (its drafter section's SHA-256 differs)")
        if expected is not None and (int(section["size"]), _placed(found)) != expected:
            raise ValueError("the file is not a copy that patch wrote of the original: its drafter section holds "
                             "other weights or holds them elsewhere")
        state = extract(view, found, mapping["mapping"])
    how: dict[str, Any] = {}
    if symmetry:
        state, how = symmetric(state, symmetry, seed)
    metadata, tensors = read_safetensors_raw(files[0])
    own = _reference(template)
    against = {name: _relative(value.reshape(-1), own[name].reshape(-1))
               for name, value in sorted(state.items()) if name in own and own[name].size == value.size}
    tensors, replaced, kept = replace_tensors(tensors, state)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(template).iterdir()):
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copyfile(path, out / path.name)
    write_safetensors(out / files[0].name, tensors, metadata)
    result = {"what": "the LiteRT file's own drafter as a Transformers directory (docs/e1.md, Section 11.15)",
              "model": str(model), "section_sha256": section["sha256"], "template": str(template),
              "out": str(out), "replaced": replaced, "kept_from_template": kept,
              "copy_of": None if original is None else str(original), "against_template": against,
              "symmetry": how or None,
              "head": "whole vocabulary", "layer_scalars": {k: float(v.reshape(-1)[0]) for k, v in
                                                            sorted(state.items()) if k.endswith("layer_scalar")}}
    (out / "extracted.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def render_extract(result: dict[str, Any]) -> str:
    kept = result["kept_from_template"]
    against = sorted(result.get("against_template", {}).items(), key=lambda item: -item[1])
    if result.get("copy_of"):
        return "\n".join([
            "# A copy's drafter as a Transformers directory (docs/e1.md, Section 11.16)", "",
            f"`{result['out']}` from `{result['model']}`, a copy of `{result['copy_of']}`, on the template "
            f"`{result['template']}`: {len(result['replaced'])} tensors are the copy's (dequantised, float32), "
            f"{len(kept)} are the template's.", "",
            "- Its tensors against the template's own (what the route's quantisation changed; relative, largest "
            "first): " + "; ".join(f"{name} {value:.4f}" for name, value in against[:14]) + ".",
            f"- Of {len(against)} tensors, {sum(v > 0.05 for _, v in against)} differ by more than 0.05 and "
            f"{sum(v > 0.25 for _, v in against)} by more than 0.25.",
            "- Its layer scalars: " + ", ".join(f"{v:.6g}" for v in result["layer_scalars"].values()) + ".",
            "- Kept from the template: " + ("; ".join(f"{k['name']} {k['shape']}" for k in kept) or "none")
            + ". The LiteRT graph has no centroid layer: its best token over the whole vocabulary is what is "
            "counted."])
    return "\n".join([
        "# The LiteRT file's own drafter as a Transformers directory (docs/e1.md, Section 11.15)", "",
        f"`{result['out']}` from `{result['model']}`, on the template `{result['template']}`: "
        f"{len(result['replaced'])} tensors are the file's (dequantised, float32), {len(kept)} are the template's.",
        "", "- Kept from the template (the LiteRT drafter does not have them): " + ("; ".join(
            f"{k['name']} {k['shape']}" for k in kept) or "none") + ".",
        "- Its layer scalars: " + ", ".join(f"{v:.6g}" for v in result["layer_scalars"].values()) + ".",
        *(["- Written after the symmetries " + ", ".join(k for k in SYMMETRIES if k in result["symmetry"])
           + f" (seed {result['symmetry']['seed']}): the same function in other numbers."]
          if result.get("symmetry") else []),
        "- Its clustered choice uses the template's centroid layer and is not the LiteRT drafter's; its best token "
        "over the whole vocabulary is what the LiteRT graph drafts."])


# ---------------------------------------------------------------------------------------------
# How the graph applies each quantised matrix (Section 11.16)
# ---------------------------------------------------------------------------------------------

# LiteRT's XNNPACK delegate runs these operators, when a quantised filter meets a float input, with the input
# quantised to 8 bits for the call ("dynamically quantized": tflite/delegates/xnnpack/xnnpack_delegate.cc).
DYNAMIC_KINDS = ("FULLY_CONNECTED", "BATCH_MATMUL", "CONV_2D")


def _applications(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Every application of a quantised matrix in ``graph``: the matrix's constant tensor, the operators that only
    pass it on (``WEIGHT_TRANSFORMS``, no other variable input), the operator that applies it and the tensor of the
    matrix that operator reads."""
    _, consumers = _links(graph)
    out = []
    for t, c in sorted(graph["constants"].items()):
        if not (c["quantised"] and _names_matrix(c)):
            continue
        frontier: list[tuple[int, tuple[str, ...]]] = [(t, ())]
        seen: set[tuple[int, int]] = set()
        while frontier:
            tensor, through = frontier.pop(0)
            for i in consumers.get(tensor, []):
                if (i, tensor) in seen:
                    continue
                seen.add((i, tensor))
                op = graph["ops"][i]
                others = [x for x in _variable_inputs(graph, op) if x != tensor]
                if op["kind"] in WEIGHT_TRANSFORMS and not others:
                    frontier += [(x, (*through, op["kind"])) for x in op["outputs"]]
                    continue
                out.append({"tensor": t, "constant": c, "through": list(through), "op": i, "matrix": tensor,
                            "others": others})
    return out


def readers_of(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """For every quantised matrix of ``graph`` (``read_graph``): the operators that only pass it on
    (``WEIGHT_TRANSFORMS``), the operator that applies it, and the types of that operator's other inputs.
    ``dynamic`` is true where the matrix reaches one of ``DYNAMIC_KINDS`` still quantised (no DEQUANTIZE on the
    way) and that operator has a float input: there the engine quantises the input to 8 bits."""
    types = {t: info["type"] for t, info in graph.get("tensors", {}).items()}
    rows = []
    for a in _applications(graph):
        c, op = a["constant"], graph["ops"][a["op"]]
        kinds = [types.get(x, "?") for x in a["others"]]
        rows.append({"subgraph": graph["index"], "name": c["name"], "type": c["type"], "shape": c["shape"],
                     "through": a["through"], "applied_by": op["kind"], "inputs": kinds,
                     "dynamic": ("DEQUANTIZE" not in a["through"] and op["kind"] in DYNAMIC_KINDS
                                 and any(k in FLOATS for k in kinds))})
    return rows


def readers(model: Path) -> dict[str, Any]:
    """The drafter section's quantised matrices and how each is applied (``readers_of``, every subgraph: a
    composite's decomposition is one), and what each signature's graph takes in: every input's name, type and
    shape and the kinds of the operators that read it."""
    with drafter_section(model) as (section, view, tfl_model):
        graphs = {s: read_graph(view, tfl_model, s) for s in range(tfl_model.SubgraphsLength())}
        signatures = signature_subgraphs(tfl_model)
    matrices = [row for s in sorted(graphs) for row in readers_of(graphs[s])]
    inputs = []
    for s in signatures:
        graph = graphs[s]
        _, consumers = _links(graph)
        for t in graph["inputs"]:
            info = graph["tensors"].get(t, {})
            inputs.append({"subgraph": s, "name": info.get("name", "?"), "type": info.get("type", "?"),
                           "shape": info.get("shape", []),
                           "read_by": sorted({graph["ops"][i]["kind"] for i in consumers.get(t, [])})})
    kinds: dict[str, int] = defaultdict(int)
    for s in signatures:
        for op in graphs[s]["ops"]:
            kinds[op["kind"]] += 1
    return {"what": "how the drafter's graph applies each quantised matrix (docs/e1.md, Section 11.16)",
            "model": str(model), "section": section["index"], "signatures": signatures, "matrices": matrices,
            "inputs": inputs, "operators": dict(sorted(kinds.items()))}


def render_readers(result: dict[str, Any]) -> str:
    matrices = result["matrices"]
    dynamic = sum(m["dynamic"] for m in matrices)
    lines = ["# How the drafter's graph applies each quantised matrix (docs/e1.md, Section 11.16)", "",
             f"`{result['model']}`, section {result['section']}. {len(matrices)} applications of a quantised matrix; "
             f"in {dynamic} the matrix reaches a fully-connected, batch-matmul or convolution operator still "
             "quantised and beside a float input. LiteRT's XNNPACK delegate runs those with the input quantised to "
             "8 bits for the call, one range per vector (*reported* by its source; the installed runtime was not "
             "inspected).", "",
             "| matrix | type | shape | passed on by | applied by | its other inputs | 8-bit input |", "|---|---|---|---|---|---|---|"]
    for m in matrices:
        lines.append(f"| {_short(m['name'])} | {m['type']} | {m['shape']} | {', '.join(m['through']) or '--'} | "
                     f"{m['applied_by']} | {', '.join(m['inputs']) or '--'} | {'yes' if m['dynamic'] else 'no'} |")
    lines += ["", "| the graph's input | type | shape | read by |", "|---|---|---|---|"]
    for x in result["inputs"]:
        lines.append(f"| {x['name']} | {x['type']} | {x['shape']} | {', '.join(x['read_by']) or '--'} |")
    lines += ["", "Operators of the signatures' graphs: " + ", ".join(f"{k} {v}" for k, v in
                                                                    result["operators"].items()) + "."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The drafter's activations as the graph quantises them (Section 11.17)
# ---------------------------------------------------------------------------------------------

def module_of(source: str) -> str:
    """The module of Transformers' drafter that applies a matrix: its key without ``.weight``; the token table,
    tied, as the output layer ``lm_head``."""
    if source in TABLE_KEYS:
        return "lm_head"
    if not source.endswith(".weight"):
        raise ValueError(f"{source} is not a matrix's key")
    return source[: -len(".weight")]


def _params(graph: dict[str, Any], t: int) -> dict[str, Any]:
    info = graph["tensors"].get(t, {})
    q = info.get("quantisation")
    out = {"tensor": t, "name": info.get("name", "?"), "type": info.get("type", "?")}
    if q:
        out.update(scale=q["scale"], zero_point=q["zero_point"] or [0] * len(q["scale"]), dimension=q["dimension"])
    return out


def _same_params(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (a["type"], a.get("scale"), a.get("zero_point")) == (b["type"], b.get("scale"), b.get("zero_point"))


def _side(graph: dict[str, Any], t: int, producer: dict[int, int], consumers: dict[int, list[int]],
          backward: bool) -> dict[str, Any]:
    """One side of an application: the tensor ``t`` the operator reads (``backward``) or writes, how it is stored,
    and the chain of tensors that hold the same numbers (through ``SHAPE_ONLY`` operators: back to the operator
    that made the input, or on to every operator that reads the output). ``ends`` are the kinds of the operators
    at the chain's far end (``graph input`` where an input comes from outside); ``static`` is true for an 8-bit
    tensor with one scale; ``consistent`` is true if every tensor of the chain has the same type, scale and zero
    point."""
    first = _params(graph, t)
    chain, ends = [first], []
    frontier = [t]
    while frontier:
        tensor = frontier.pop(0)
        if backward:
            i = producer.get(tensor)
            if i is None:
                ends.append("graph input" if tensor in graph.get("inputs", []) else "constant or nothing")
                continue
            op = graph["ops"][i]
            inputs = _variable_inputs(graph, op)
            if op["kind"] in SHAPE_ONLY and len(inputs) == 1:
                chain.insert(0, _params(graph, inputs[0]))
                frontier.append(inputs[0])
            else:
                ends.append(op["kind"])
        else:
            readers = consumers.get(tensor, [])
            if not readers:
                ends.append("graph output" if tensor in graph.get("outputs", []) else "nothing")
            for i in readers:
                op = graph["ops"][i]
                if op["kind"] in SHAPE_ONLY:
                    for x in op["outputs"]:
                        chain.append(_params(graph, x))
                        frontier.append(x)
                else:
                    ends.append(op["kind"])
    static = first["type"] == "INT8" and len(first.get("scale") or []) == 1
    return {**first, "chain": [c["tensor"] for c in chain], "ends": sorted(set(ends)),
            "static": static, "consistent": all(_same_params(first, c) for c in chain)}


def quantisation_points(graph: dict[str, Any], sources: dict[int, str]) -> list[dict[str, Any]]:
    """Every application of a mapped matrix in ``graph`` (``sources``: a matrix's buffer -> its Transformers key,
    from the mapping) with its activation input and output (``_side``). An application with other than one
    variable input besides the matrix is kept and marked, never guessed at."""
    producer, consumers = _links(graph)
    points = []
    for a in _applications(graph):
        source = sources.get(a["constant"]["buffer"])
        if source is None:
            continue
        op = graph["ops"][a["op"]]
        row = {"subgraph": graph["index"], "op": a["op"], "kind": op["kind"], "source": source,
               "module": module_of(source), "matrix": a["constant"]["name"], "through": a["through"]}
        if len(a["others"]) != 1 or len(op["outputs"]) != 1:
            row["problem"] = (f"{op['kind']} has {len(a['others'])} variable inputs besides the matrix and "
                              f"{len(op['outputs'])} outputs")
            points.append(row)
            continue
        row["input"] = _side(graph, a["others"][0], producer, consumers, backward=True)
        row["output"] = _side(graph, op["outputs"][0], producer, consumers, backward=False)
        points.append(row)
    return points


def representable(scale: float, zero_point: int) -> tuple[float, float]:
    """The values an 8-bit activation of this scale and zero point can hold."""
    return scale * (ACTIVATION_QMIN - zero_point), scale * (ACTIVATION_QMAX - zero_point)


def _module_sides(points: Sequence[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Per module, each side as e1_static reads it: ``{"scale", "zero_point", "low", "high"}`` for a static 8-bit
    side, ``{"dynamic": true}`` for a float input that a quantised matrix reads (the engine quantises it per vector,
    e1_count.qd8), null for a float output; and the problems that keep a module from being simulated or written."""
    modules: dict[str, dict[str, Any]] = {}
    problems = []
    for point in points:
        if "problem" in point:
            problems.append(f"{point['module']}: {point['problem']}")
            continue
        entry: dict[str, Any] = {}
        for side in ("input", "output"):
            x = point[side]
            if x["static"]:
                if not x["consistent"]:
                    problems.append(f"{point['module']} {side}: its chain of tensors does not share one quantisation")
                low, high = representable(x["scale"][0], x["zero_point"][0])
                entry[side] = {"scale": x["scale"][0], "zero_point": x["zero_point"][0], "low": low, "high": high,
                               "tensors": x["chain"], "subgraph": point["subgraph"]}
            elif x["type"] in FLOATS:
                entry[side] = {"dynamic": True} if side == "input" else None
            else:
                problems.append(f"{point['module']} {side}: a {x['type']} activation with "
                                f"{len(x.get('scale') or [])} scales (not simulated)")
                entry[side] = {"unsupported": x["type"]}
        if point["module"] in modules and modules[point["module"]] != entry:
            problems.append(f"{point['module']}: applied in more than one place with other quantisations")
        modules[point["module"]] = entry
    return modules, problems


def ranges(model: Path, mapping: dict[str, Any]) -> dict[str, Any]:
    """How the drafter's graph quantises its activations: every application of a mapped matrix, every subgraph,
    with its input and output (``quantisation_points``), per module of Transformers' drafter (``_module_sides``,
    what ``e1_static`` and ``patch --ranges`` read), and the graph's inputs as they are stored."""
    if mapping.get("version") != MAPPING_VERSION:
        raise ValueError(f"the mapping is of version {mapping.get('version')}, not {MAPPING_VERSION}: run relate "
                         "again")
    sources = {m["buffer"]: x["source"] for m in mapping["mapping"] for x in m["sources"] if x["kind"] == "matrix"}
    with drafter_section(model) as (section, view, tfl_model):
        if mapping.get("section_sha256") != section["sha256"]:
            raise ValueError("the mapping was made for another file (its drafter section's SHA-256 differs)")
        graphs = {s: read_graph(view, tfl_model, s) for s in range(tfl_model.SubgraphsLength())}
        signatures = signature_subgraphs(tfl_model)
    points = [p for s in sorted(graphs) for p in quantisation_points(graphs[s], sources)]
    modules, problems = _module_sides(points)
    inputs = [{"subgraph": s, **_params(graphs[s], t)} for s in signatures for t in graphs[s]["inputs"]]
    return {"version": 1, "what": "how the drafter's graph quantises its activations (docs/e1.md, Section 11.17)",
            "model": str(model), "section": section["index"], "section_sha256": section["sha256"],
            "signatures": signatures, "points": points, "modules": modules, "inputs": inputs, "problems": problems}


def _range_text(side: dict[str, Any] | None) -> str:
    if side is None:
        return "float"
    if side.get("dynamic"):
        return "float, 8 bits per vector in the engine"
    if "unsupported" in side:
        return f"{side['unsupported']} (not read)"
    return f"[{side['low']:.4g}, {side['high']:.4g}] (scale {side['scale']:.4g}, zero point {side['zero_point']})"


def render_ranges(result: dict[str, Any]) -> str:
    modules = result["modules"]
    static = sum(1 for m in modules.values() for side in m.values() if side and "scale" in side)
    lines = ["# How the drafter's graph quantises its activations (docs/e1.md, Section 11.17)", "",
             f"`{result['model']}`, section {result['section']}: {len(result['points'])} applications of a mapped "
             f"matrix, {len(modules)} modules of Transformers' drafter, {static} sides held in 8 bits with one "
             "scale and zero point fixed in the file (static: the engine uses these numbers for every input).", "",
             "| module | input | output | input made by | output read by |", "|---|---|---|---|---|"]
    by_module = {p["module"]: p for p in result["points"] if "problem" not in p}
    for name, m in modules.items():
        point = by_module.get(name, {})
        made = ", ".join(point.get("input", {}).get("ends", [])) or "--"
        read = ", ".join(point.get("output", {}).get("ends", [])) or "--"
        lines.append(f"| {name} | {_range_text(m.get('input'))} | {_range_text(m.get('output'))} | {made} | {read} |")
    lines += ["", "| the graph's input | type | scale | zero point |", "|---|---|---|---|"]
    for x in result["inputs"]:
        scale = ", ".join(f"{v:.4g}" for v in x.get("scale", [])) or "--"
        zero = ", ".join(str(v) for v in x.get("zero_point", [])) or "--"
        lines.append(f"| {x['name']} | {x['type']} | {scale} | {zero} |")
    lines += ["", "Problems: " + ("; ".join(result["problems"]) if result["problems"] else "none") + "."]
    return "\n".join(lines)


def activation_positions(view: memoryview, model: Any) -> dict[tuple[int, int], dict[str, Any]]:
    """Where every activation tensor's quantisation is stored in the section: per (subgraph, tensor) the byte
    positions of its scales (float32) and zero points (int64) and how many of each."""
    _, _, tfl = _schema()
    base = _address(np.frombuffer(view, dtype=np.uint8, count=1))
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for s in range(model.SubgraphsLength()):
        sub = model.Subgraphs(s)
        for j in range(sub.TensorsLength()):
            tensor = sub.Tensors(j)
            if _weight_bytes(_storage(model, tensor)):
                continue
            q = tensor.Quantization()
            if q is None or not 0 < q.ScaleLength() <= ACTIVATION_SCALES:
                continue
            row = {"scale_position": _address(q.ScaleAsNumpy()) - base, "scales": int(q.ScaleLength()),
                   "zero_points": int(q.ZeroPointLength())}
            if q.ZeroPointLength():
                row["zero_point_position"] = _address(q.ZeroPointAsNumpy()) - base
            out[(s, j)] = row
    return out


def calibrated(low: float, high: float) -> tuple[float, int]:
    """The scale and zero point of an 8-bit activation over [low, high] by TFLite's rule for post-training
    quantisation: the range made to hold 0, 255 steps across it, the zero point the integer nearest to where 0
    falls, inside [-128, 127]."""
    low, high = min(float(low), 0.0), max(float(high), 0.0)
    if high - low <= 0:
        return 1.0, 0
    scale = (high - low) / (ACTIVATION_QMAX - ACTIVATION_QMIN)
    zero = int(np.clip(np.rint(ACTIVATION_QMIN - low / scale), ACTIVATION_QMIN, ACTIVATION_QMAX))
    return float(np.float32(scale)), zero


def _range_writes(view: memoryview, model: Any, mapping: dict[str, Any], given: dict[str, Any]
                  ) -> tuple[list[tuple[int, bytes]], list[dict[str, Any]]]:
    """The writes that give the activations of the modules in ``given`` (``ranges.json``'s form; e1_static writes
    one for a drafter's own activations) their scale and zero point, in every tensor of each side's chain. A side
    is written only where the file holds it static and consistent, as one float32 scale and one int64 zero point;
    anything else refuses."""
    sources = {m["buffer"]: x["source"] for m in mapping["mapping"] for x in m["sources"] if x["kind"] == "matrix"}
    graphs = {s: read_graph(view, model, s) for s in range(model.SubgraphsLength())}
    points = [p for s in sorted(graphs) for p in quantisation_points(graphs[s], sources)]
    modules, problems = _module_sides(points)
    positions = activation_positions(view, model)
    unknown = sorted(set(given["modules"]) - set(modules))
    if unknown:
        raise ValueError("the ranges name modules the file does not apply: " + ", ".join(unknown[:5]))
    writes, rows = [], []
    for name, sides in given["modules"].items():
        for side, new in sides.items():
            if not new or "scale" not in new:
                continue
            have = modules[name].get(side)
            if not have or "scale" not in have:
                raise ValueError(f"{name} {side}: the file does not hold it as a static 8-bit activation")
            if any(name in x and side in x for x in problems):
                raise ValueError(f"{name} {side}: " + "; ".join(x for x in problems if name in x))
            scale, zero = float(new["scale"]), int(new["zero_point"])
            if not (scale > 0 and math.isfinite(scale) and ACTIVATION_QMIN <= zero <= ACTIVATION_QMAX):
                raise ValueError(f"{name} {side}: scale {scale} and zero point {zero} are not an 8-bit quantisation")
            for t in have["tensors"]:
                where = positions.get((have["subgraph"], t))
                if where is None or where["scales"] != 1 or where["zero_points"] not in (0, 1):
                    raise ValueError(f"{name} {side}: tensor {t} does not store one scale and one zero point")
                writes.append((where["scale_position"], np.asarray([scale], dtype="<f4").tobytes()))
                if where["zero_points"] == 1:
                    writes.append((where["zero_point_position"], np.asarray([zero], dtype="<i8").tobytes()))
                elif zero != 0:
                    raise ValueError(f"{name} {side}: tensor {t} stores no zero point, and the new one is {zero}")
            rows.append({"module": name, "side": side, "tensors": len(have["tensors"]),
                         "old": [have["low"], have["high"]], "old_scale": have["scale"],
                         "old_zero_point": have["zero_point"], "new": list(representable(scale, zero)),
                         "new_scale": scale, "new_zero_point": zero})
    return writes, rows


# ---------------------------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------------------------

def _section_bytes(path: Path, section: dict[str, Any]) -> bytes:
    with open(path, "rb") as handle:
        handle.seek(section["begin"])
        return handle.read(section["size"])


def _metadata(path: Path, section: dict[str, Any]) -> Any:
    from litert_lm_builder.runtime.proto import llm_metadata_pb2

    message = llm_metadata_pb2.LlmMetadata()
    message.ParseFromString(_section_bytes(path, section))
    return message


def compare(a: Path, b: Path) -> dict[str, Any]:
    left, right = section_table(a), section_table(b)
    rows = []
    for i in range(max(len(left["sections"]), len(right["sections"]))):
        x = left["sections"][i] if i < len(left["sections"]) else None
        y = right["sections"][i] if i < len(right["sections"]) else None
        row: dict[str, Any] = {"index": i, "data_type": (x or y)["data_type"], "model_type": (x or y)["model_type"],
                               "same_bytes": bool(x and y and x["sha256"] == y["sha256"])}
        if x and y:
            items_x = {it["key"]: it["value"] for it in x["items"]}
            items_y = {it["key"]: it["value"] for it in y["items"]}
            row["items_only_in_a"] = sorted(set(items_x) - set(items_y))
            row["items_only_in_b"] = sorted(set(items_y) - set(items_x))
            row["items_differing"] = sorted(k for k in set(items_x) & set(items_y) if items_x[k] != items_y[k])
            if x["data_type"] == "LlmMetadataProto" and not row["same_bytes"]:
                try:
                    mx, my = _metadata(a, x), _metadata(b, y)
                    row["metadata_equal_as_messages"] = mx == my
                    names = {f.name for f, _ in mx.ListFields()} | {f.name for f, _ in my.ListFields()}
                    row["metadata_fields_differing"] = sorted(n for n in names if getattr(mx, n) != getattr(my, n))
                    row["metadata_serialised_again_is_a"] = mx.SerializeToString() == _section_bytes(a, x)
                except Exception as error:                        # noqa: BLE001 - reported, not raised
                    row["metadata_error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
    return {"what": "two LiteRT-LM files side by side (docs/e1.md, Section 11.13)", "a": str(a), "b": str(b),
            "versions": [left["version"], right["version"]], "bytes": [left["bytes"], right["bytes"]],
            "sections": rows}


def render_compare(result: dict[str, Any]) -> str:
    lines = ["# Two LiteRT-LM files side by side (docs/e1.md, Section 11.13)", "",
             f"a: `{result['a']}` ({result['bytes'][0]:,} bytes, version {'.'.join(map(str, result['versions'][0]))});"
             f" b: `{result['b']}` ({result['bytes'][1]:,} bytes, version {'.'.join(map(str, result['versions'][1]))})"
             ".", "", "| section | data type | model type | same bytes | items only in a | items only in b | items "
             "differing | metadata |", "|---|---|---|---|---|---|---|---|"]
    for r in result["sections"]:
        meta = ""
        if "metadata_equal_as_messages" in r:
            meta = ("equal as messages" if r["metadata_equal_as_messages"] else
                    "differs in " + ", ".join(r["metadata_fields_differing"]))
            meta += ("; a's serialised again is a's bytes" if r["metadata_serialised_again_is_a"]
                     else "; a's serialised again is not a's bytes")
        elif "metadata_error" in r:
            meta = r["metadata_error"]
        lines.append(f"| {r['index']} | {r['data_type']} | {r['model_type'] or '--'} | "
                     f"{'yes' if r['same_bytes'] else 'NO'} | {', '.join(r.get('items_only_in_a', [])) or '--'} | "
                     f"{', '.join(r.get('items_only_in_b', [])) or '--'} | "
                     f"{', '.join(r.get('items_differing', [])) or '--'} | {meta or '--'} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The engine test's reading (docs/e1.md, Section 11.14)
# ---------------------------------------------------------------------------------------------

def _rate_ratio(tokens: Any, seconds: Any, base_tokens: Any, base_seconds: Any) -> Any:
    return (tokens / seconds) / (base_tokens / base_seconds)


def _ratio_of_rate_ratios(*c: Any) -> Any:
    return _rate_ratio(*c[:4]) / _rate_ratio(*c[4:])


def _engine_run(directory: Path) -> dict[str, Any]:
    """One run of ``e1_litert.py``: per mode and prompt, the text, the decoded tokens and the decode seconds."""
    modes: dict[str, dict[str, dict[str, Any]]] = {}
    with open(directory / "samples.jsonl", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            modes.setdefault(r["mode"], {})[r["id"]] = {
                "text": r["text"], "tokens": float(r["decode_tokens"]),
                "seconds": r["decode_tokens"] / r["decode_tokens_per_second"]}
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    return {"modes": modes, "failed": summary.get("failed", {}), "environment": summary.get("environment", {}),
            "sha256": summary.get("model", {}).get("sha256")}


def _verdict(low: float, high: float, above: str, below: str) -> str:
    if low > 1.0:
        return above
    if high < 1.0:
        return below
    return "not resolved (the interval holds 1)"


S1_BAND = (0.90, 1.10)             # S1 of Section 11.15: where s(the same function) / s(Google's file) must lie


V3_FLOOR = 1.10                     # V3 of Section 11.17: a copy drafts in the engine if its tokens per round lie above


def read_engine(runs: dict[str, Path], reference: str = "google", control: str = "control",
                compare_pairs: Sequence[tuple[str, str]] = (("a2", "a1"), ("a2-cal", "a1-cal")),
                resamples: int = 10_000, seed: int = 0, same: Sequence[str] = ("sym",),
                drafting: Sequence[str] = ("a1-cal", "a2-cal")) -> dict[str, Any]:
    """The engine test's rules E1 to E4 (docs/e1.md, Section 11.14) over runs of ``e1_litert.py`` with the modes
    ``off`` and ``on``, one per file (``reference``: Google's file; ``control``: the copy whose drafts are wrong;
    the other tags: copies that hold a drafter). Every rate is the runtime's decode rate, summed over the prompts
    that every run holds; intervals are 95% paired bootstraps over prompts.

    - ``s`` of a file is its decode rate with speculative decoding ``on`` over its own ``off`` (the two modes run
      back to back on each prompt, so a drift between runs cancels).
    - E1 (exactness): ``on`` gives ``off``'s text, per file; and a copy's ``off`` gives the reference's ``off`` text
      (the patch touches the drafter only).
    - E2 (the patched bytes are what the engine runs): s(control) / s(reference) lies clearly below 1; if it does
      not, E3 and E4 are not read.
    - E3 (the reading): s(a2) / s(a1), clearly above 1, clearly below, or not resolved; the same for every pair of
      ``compare_pairs`` whose two runs exist (the calibrated copies of Section 11.17: a2-cal over a1-cal).
    - E4 (described): tokens per round of a file, s(file) / s(control), which holds if a round costs the same
      whatever it accepts and the control accepts nothing; and s(copy) / s(reference).
    - S1 (Section 11.15; the tags in ``same`` and those that begin with one of them and a hyphen, ``sym`` and
      ``sym-units``: copies that hold the reference's own drafter written again by the route as the same function
      in other numbers): s(copy) / s(reference). The interval inside ``S1_BAND``: the
      route keeps the drafter. The interval below the band: it does not. Otherwise: not resolved.
    - V3 (Section 11.17; the tags in ``drafting``, the calibrated copies): the copy's tokens per round (E4's
      description) lie above ``V3_FLOOR``: it drafts in the engine; at or below 1.0 (its interval's top): it drafts
      nothing; otherwise not resolved."""
    from chat_vpa.e0_report import paired_bootstrap

    loaded = {tag: _engine_run(Path(path)) for tag, path in runs.items()}
    if reference not in loaded:
        raise ValueError(f"the reading needs the run of the reference file ({reference})")
    usable = {tag: run for tag, run in loaded.items() if "off" in run["modes"] and "on" in run["modes"]}
    out: dict[str, Any] = {"what": "the engine test's reading (docs/e1.md, Section 11.14)",
                           "runs": {tag: str(path) for tag, path in runs.items()},
                           "environment": loaded[reference]["environment"],
                           "without_on": {tag: run["failed"].get("on", "no samples of mode on")
                                          for tag, run in loaded.items() if tag not in usable},
                           "files": {}, "ratios": [], "tokens_per_round": {}}
    if reference not in usable:
        raise ValueError(f"the reference's run has no mode on: {out['without_on'][reference]}")
    ids = [i for i in usable[reference]["modes"]["off"]
           if all(i in run["modes"]["off"] and i in run["modes"]["on"] for run in usable.values())]
    if not ids:
        raise ValueError("the runs share no prompt")
    out["prompts"] = len(ids)

    def columns(tag: str) -> list[list[float]]:
        on, off = usable[tag]["modes"]["on"], usable[tag]["modes"]["off"]
        return [[on[i]["tokens"] for i in ids], [on[i]["seconds"] for i in ids],
                [off[i]["tokens"] for i in ids], [off[i]["seconds"] for i in ids]]

    def interval(columns_: list[list[float]], statistic: Any) -> dict[str, float]:
        point, low, high = paired_bootstrap(columns_, statistic, resamples, seed)
        return {"point": float(point), "low": float(low), "high": float(high)}

    base_off = usable[reference]["modes"]["off"]
    for tag, run in usable.items():
        on, off = run["modes"]["on"], run["modes"]["off"]
        c = columns(tag)
        out["files"][tag] = {
            "sha256": run["sha256"], "off_tokens_per_second": sum(c[2]) / sum(c[3]),
            "on_tokens_per_second": sum(c[0]) / sum(c[1]), "s": interval(c, _rate_ratio),
            "on_same_text_as_off": sum(on[i]["text"] == off[i]["text"] for i in ids),
            "off_same_text_as_reference": sum(off[i]["text"] == base_off[i]["text"] for i in ids)}

    def ratio(a: str, b: str, above: str, below: str, rule: str) -> None:
        if a in usable and b in usable:
            ci = interval(columns(a) + columns(b), _ratio_of_rate_ratios)
            out["ratios"].append({"rule": rule, "numerator": a, "denominator": b, "ratio": ci,
                                  "reading": _verdict(ci["low"], ci["high"], above, below)})

    ratio(control, reference, "the control is NOT slower than Google's file: the patched bytes are not shown to "
          "be what the engine runs", "the control is clearly slower: the engine runs the patched bytes", "E2")
    for a, b in compare_pairs:
        ratio(a, b, f"{a}'s copy pays over {b}'s clearly", f"{a}'s copy costs against {b}'s clearly", "E3")
    for tag in usable:
        if any(tag == x or tag.startswith(x + "-") for x in same) and tag not in (reference, control):
            ci = interval(columns(tag) + columns(reference), _ratio_of_rate_ratios)
            if ci["low"] >= S1_BAND[0] and ci["high"] <= S1_BAND[1]:
                reading = (f"inside [{S1_BAND[0]:.2f}, {S1_BAND[1]:.2f}]: the route keeps Google's drafter (what "
                           "it reads and writes, the engine runs as the same function)")
            elif ci["high"] < S1_BAND[0]:
                reading = (f"below {S1_BAND[0]:.2f}: the route does NOT keep Google's drafter: a role, a layout, a "
                           "convention or a scale is not what the mapping says")
            else:
                reading = f"not resolved (the interval is not inside [{S1_BAND[0]:.2f}, {S1_BAND[1]:.2f}])"
            out["ratios"].append({"rule": "S1", "numerator": tag, "denominator": reference, "ratio": ci,
                                  "reading": reading})
        elif tag not in (reference, control):
            ratio(tag, reference, f"{tag}'s copy is clearly faster than Google's drafter",
                  f"{tag}'s copy is clearly slower than Google's drafter", "E4")
    if control in usable:
        for tag in usable:
            if tag != control:
                out["tokens_per_round"][tag] = interval(columns(tag) + columns(control), _ratio_of_rate_ratios)
    out["v3"] = {}
    for tag in drafting:
        tau = out["tokens_per_round"].get(tag)
        if tau is None:
            continue
        out["v3"][tag] = {"tokens_per_round": tau, "reading": (
            f"above {V3_FLOOR:.2f}: {tag} drafts in the engine" if tau["low"] > V3_FLOOR
            else f"at or below 1: {tag} drafts nothing that the engine accepts" if tau["high"] <= 1.0
            else f"not resolved (the interval is not above {V3_FLOOR:.2f})")}
    e2 = next((x for x in out["ratios"] if x["rule"] == "E2"), None)
    out["e2"] = ("not checked: no run of the control" if e2 is None
                 else "holds" if e2["ratio"]["high"] < 1.0 else "does not hold")
    exact = {tag: f["on_same_text_as_off"] == len(ids) for tag, f in out["files"].items()}
    same_target = {tag: f["off_same_text_as_reference"] == len(ids) for tag, f in out["files"].items()}
    out["e1"] = {"on_exact": exact, "off_is_the_references": same_target,
                 "reading": ("exact in every file, and every copy's target is the reference's"
                             if all(exact.values()) and all(same_target.values()) else
                             "NOT exact everywhere: " + ", ".join(
                                 f"{tag} ({f['on_same_text_as_off']} of {len(ids)} on = off, "
                                 f"{f['off_same_text_as_reference']} of {len(ids)} off = the reference's)"
                                 for tag, f in out["files"].items()
                                 if not (exact[tag] and same_target[tag])))}
    return out


def render_engine(r: dict[str, Any]) -> str:
    env = r.get("environment", {})
    where = (f"{env.get('runtime', 'LiteRT-LM')}, {env.get('backend', '?')}"
             + (f", {env['cpu_threads']} threads" if env.get("cpu_threads") else ""))
    lines = ["# The engine test: a drafter's copy in LiteRT-LM (docs/e1.md, Section 11.14)", "",
             f"{where}; {r['prompts']} prompts that every run holds. Rates are the runtime's decode rates (*measured*)"
             "; s is a file's rate with speculative decoding on over its own off; intervals are 95% paired "
             "bootstraps over prompts.", "",
             "| file | off tok/s | on tok/s | s = on / off | on = off's text | off = Google's off text | tokens per "
             "round (s / the control's s; *computed*) |", "|---|---|---|---|---|---|---|"]
    for tag, f in r["files"].items():
        s = f["s"]
        tau = r["tokens_per_round"].get(tag)
        if tau is not None:
            rounds = f"{tau['point']:.2f} [{tau['low']:.2f}, {tau['high']:.2f}]"
        else:
            rounds = "1 (assumed)" if r["tokens_per_round"] else "--"
        lines.append(f"| {tag} | {f['off_tokens_per_second']:.1f} | {f['on_tokens_per_second']:.1f} | "
                     f"{s['point']:.3f} [{s['low']:.3f}, {s['high']:.3f}] | {f['on_same_text_as_off']} of "
                     f"{r['prompts']} | {f['off_same_text_as_reference']} of {r['prompts']} | {rounds} |")
    for tag, why in r["without_on"].items():
        lines.append(f"\n{tag}: speculative decoding could not start ({why}); it is in no ratio.")
    lines += ["", f"- E1 (exactness): {r['e1']['reading']}."]
    for x in r["ratios"]:
        c = x["ratio"]
        lines.append(f"- {x['rule']}: s({x['numerator']}) / s({x['denominator']}) = {c['point']:.3f} "
                     f"[{c['low']:.3f}, {c['high']:.3f}]: {x['reading']}.")
    for tag, x in r.get("v3", {}).items():
        t = x["tokens_per_round"]
        lines.append(f"- V3: tokens per round of {tag} = {t['point']:.2f} [{t['low']:.2f}, {t['high']:.2f}]: "
                     f"{x['reading']}.")
    if r["e2"] != "holds":
        lines.append(f"- E2 {r['e2']}" + (": by the rule, E3 and E4 are not read." if r["e2"] == "does not hold"
                                           else "; E3 and E4 stand without it.")
                     + (" Nor is V3." if r["e2"] == "does not hold" and r.get("v3") else ""))
    lines += ["", "Tokens per round hold if a round costs the same whatever it accepts and the control accepts "
              "nothing; they are described, not read by a rule, but for V3 (Section 11.17)."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E1 Step 1, P3's route (a): a drafter in Google's LiteRT-LM file",
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("relate")
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--assistant", type=Path, required=True, help="A1's directory (its safetensors)")
    r.add_argument("--roles", type=Path, default=None,
                   help="a JSON list of [[segments...], role] that replaces ROLES (names other than Google's)")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("codec")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("patch")
    w.add_argument("--model", type=Path, required=True)
    w.add_argument("--weights", type=Path, default=None, help="the drafter's directory (its safetensors)")
    w.add_argument("--mapping", type=Path, default=None, help="relate's mapping.json")
    w.add_argument("--shared", choices=("refuse", "mean"), default="refuse",
                   help="a shared buffer whose sources differ: refuse, or write their mean")
    w.add_argument("--int4", choices=RULES, default="mse",
                   help="the rule of the 4-bit weights: the least squared error over [-8, 7], or max-abs over [-7, 7]")
    w.add_argument("--control", action="store_true",
                   help="shift the output table by one token: a drafter whose drafts are wrong (the engine's control)")
    w.add_argument("--null", action="store_true", help="write the file's own integers and scales back")
    w.add_argument("--own", action="store_true",
                   help="write the file's own drafter, read out by the mapping (Section 11.15), instead of --weights'")
    w.add_argument("--symmetry", nargs="+", choices=SYMMETRIES, default=[],
                   help="write the drafter after these exact symmetries: the same function in other numbers")
    w.add_argument("--noise", type=float, default=0.0,
                   help="Gaussian noise of this relative size on every 4-bit weight, before quantisation")
    w.add_argument("--seed", type=int, default=0, help="of --symmetry's permutations and of --noise")
    w.add_argument("--ranges", type=Path, default=None,
                   help="a ranges.json (ranges, or e1_static calibrate): write these activations' scales and zero "
                        "points too (Section 11.17)")
    w.add_argument("--out", type=Path, required=True, help="the new .litertlm file (its report beside it)")
    x = sub.add_parser("extract")
    x.add_argument("--model", type=Path, required=True)
    x.add_argument("--mapping", type=Path, required=True, help="relate's mapping.json")
    x.add_argument("--template", type=Path, required=True, help="A1's directory: its config, and what the file lacks")
    x.add_argument("--original", type=Path, default=None,
                   help="--model is a copy that patch wrote of this file (the mapping is this file's)")
    x.add_argument("--symmetry", nargs="+", choices=SYMMETRIES, default=[],
                   help="write the drafter after these exact symmetries (as patch --own --symmetry does)")
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--out", type=Path, required=True, help="the new drafter directory (its report in it)")
    y = sub.add_parser("readers")
    y.add_argument("--model", type=Path, required=True)
    y.add_argument("--out", type=Path, required=True)
    z = sub.add_parser("ranges")
    z.add_argument("--model", type=Path, required=True)
    z.add_argument("--mapping", type=Path, required=True, help="relate's mapping.json")
    z.add_argument("--out", type=Path, required=True, help="ranges.json and ranges.md go here")
    e = sub.add_parser("read-engine")
    e.add_argument("--run", action="append", required=True, metavar="TAG=DIR",
                   help="a run of e1_litert.py with the modes off and on (google=..., a1=..., a2=..., control=...)")
    e.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("compare")
    k.add_argument("--a", type=Path, required=True)
    k.add_argument("--b", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    from chat_vpa.e1_common import write_json

    try:
        if args.command == "relate":
            patterns = ROLES
            if args.roles is not None:
                patterns = tuple((tuple(seg), role) for seg, role in json.loads(args.roles.read_text("utf-8")))
                unknown = sorted({role for _, role in patterns} - set(SOURCES) - {"gating1", "gating2"})
                if unknown:
                    raise ValueError(f"--roles names roles that do not exist: {', '.join(unknown)}")
            result, name = relate(args.model, args.assistant, patterns), "relate"
            args.out.mkdir(parents=True, exist_ok=True)
            write_json(args.out / "mapping.json", mapping_file(result))
            text = render_relate(result)
        elif args.command == "codec":
            result, name = codec(args.model), "codec"
            text = render_codec(result)
        elif args.command == "patch":
            mapping = json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else None
            given = json.loads(args.ranges.read_text(encoding="utf-8")) if args.ranges else None
            result = patch(args.model, args.out, args.weights, mapping, args.null, args.shared, args.int4,
                           args.control, args.own, args.symmetry, args.noise, args.seed, given)
            name, text = "patch", render_patch(result)
            args.out = args.out.parent
        elif args.command == "extract":
            mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
            result = as_transformers(args.model, mapping, args.template, args.out, args.original, args.symmetry,
                                     args.seed)
            name, text = "extract", render_extract(result)
        elif args.command == "readers":
            result, name = readers(args.model), "readers"
            text = render_readers(result)
        elif args.command == "ranges":
            mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
            result, name = ranges(args.model, mapping), "ranges"
            text = render_ranges(result)
        elif args.command == "read-engine":
            runs = dict(item.split("=", 1) for item in args.run)
            result, name = read_engine({tag: Path(path) for tag, path in runs.items()}), "engine"
            text = render_engine(result)
        else:
            result, name = compare(args.a, args.b), "compare"
            text = render_compare(result)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / f"{name}.json", result)
    (args.out / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
