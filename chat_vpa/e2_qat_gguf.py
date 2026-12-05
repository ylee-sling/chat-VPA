# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_gguf.py -- a GGUF file's weights in Transformers: the mirror of E2 Track 2's deployed target and drafters
(``docs/e2_qat.md``, Sections 3 and 5).

**The mirror** is the released Transformers model whose every weight is replaced by the dequantised tensor that
llama.cpp reads from the deployed file, so that a count or a training step in PyTorch sees the target that the
engine runs (Q3). A Transformers name reaches its GGUF name as llama.cpp's converter at ``b13002`` maps it:
``language_model.`` dropped, ``.weight`` added to ``layer_scalar`` and ``per_dim_scale``, then gguf-py's
``TensorNameMap`` of the file's architecture (``conversion/base.py``'s ``filter_tensors`` and ``map_tensor_name``).
Every mapped tensor is copied in chunks of rows (a 4-bit per-layer table of E2B is 9.4 GB in float32), with its
cosine and largest difference against the value it replaces. A mirror is refused if a weight of the file finds no
parameter or a two-dimensional parameter of the model finds no tensor (``rope_freqs``, which the converter
generates, is the one tensor without a parameter; the drafter's centroid layer, which the converter drops and
llama.cpp does not read, keeps its own values).

``engine_types`` gives, for each ``nn.Linear`` of a mirror, the GGML type of its weight in the file, which
``e2_qat_quant.engine_inputs`` turns into the CPU backend's activation rule. A tied output layer takes the token
table's type.

    python -m chat_vpa.e2_qat_gguf inventory FILE.gguf          # the tensors' types and sizes, as JSON
    python -m chat_vpa.e2_qat_gguf drafter --hf DIR --gguf FILE --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

__all__ = ["ROWS_PER_CHUNK", "architecture", "engine_types", "gguf_name", "inventory", "mirror_drafter",
           "mirror_weights", "read_tensor", "row_chunks"]

ROWS_PER_CHUNK = 8_192
GENERATED = ("rope_freqs.weight",)          # tensors the converter generates; no parameter holds them
NOT_CONVERTED = ("masked_embedding",)       # parameters the converter drops (Gemma4AssistantModel.filter_tensors)


def _gguf() -> Any:
    try:
        import gguf
    except ImportError as error:                                  # pragma: no cover - the server's setup installs it
        raise SystemExit("gguf-py is missing: bash scripts/ncp/e2_qat_stage0.sh setup installs it from llama.cpp's "
                         "pinned checkout (runs/assets/llama.cpp/src/gguf-py)") from error
    return gguf


def reader(path: str | Path) -> Any:
    return _gguf().GGUFReader(str(path))


def _field(read: Any, key: str) -> Any:
    field = read.fields.get(key)
    return None if field is None else field.contents()


def architecture(read: Any) -> tuple[Any, int]:
    """The file's architecture (gguf-py's ``MODEL_ARCH``) and block count."""
    gguf = _gguf()
    name = _field(read, "general.architecture")
    by_name = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}
    if name not in by_name:
        raise ValueError(f"unknown architecture {name!r}")
    blocks = _field(read, f"{name}.block_count")
    if blocks is None:
        raise ValueError(f"the file has no {name}.block_count")
    return by_name[name], int(blocks)


def inventory(path: str | Path) -> dict[str, Any]:
    """What a GGUF file holds: its architecture, every tensor's type, shape (GGML order) and bytes, and the totals
    per type."""
    read = reader(path)
    arch = _field(read, "general.architecture")
    tensors, types = [], {}
    for t in read.tensors:
        kind = t.tensor_type.name
        tensors.append({"name": t.name, "type": kind, "shape": [int(x) for x in t.shape], "bytes": int(t.n_bytes)})
        entry = types.setdefault(kind, {"tensors": 0, "bytes": 0, "elements": 0})
        entry["tensors"] += 1
        entry["bytes"] += int(t.n_bytes)
        entry["elements"] += int(t.n_elements)
    keys = ("general.architecture", "general.name", "general.file_type", "general.quantization_version",
            f"{arch}.block_count", f"{arch}.context_length", f"{arch}.attention.sliding_window",
            f"{arch}.embedding_length", f"{arch}.attention.shared_kv_layers", "tokenizer.ggml.model")
    meta = {k: _jsonable(_field(read, k)) for k in keys if k in read.fields}
    return {"path": str(path), "bytes": Path(path).stat().st_size, "metadata": meta, "types": types,
            "tensors": tensors}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def gguf_name(hf_name: str, tensor_map: Any) -> str | None:
    """The GGUF name llama.cpp's converter gives a Transformers parameter or buffer (module docstring)."""
    name = hf_name.replace("language_model.", "")
    if name.endswith("per_dim_scale") or name.endswith("layer_scalar"):
        name += ".weight"
    return tensor_map.get_name(name, try_suffixes=(".weight", ".bias"))


def row_chunks(tensor: Any, rows: int = ROWS_PER_CHUNK) -> Iterator[tuple[int, Tensor]]:
    """A GGUF tensor dequantised to float32, ``rows`` rows at a time: (first row, ``[n, ne0]``). Rows are the
    file's: a tensor of GGML shape (ne0, ne1, ...) has ne1 * ... rows of ne0 values, which is the row layout of
    the Transformers weight it holds (``[out, in]`` for a matrix, ``[vocab, dim]`` for a table)."""
    gguf = _gguf()
    kind = tensor.tensor_type
    data = np.asarray(tensor.data)
    width = int(tensor.shape[0])
    flat = data.reshape(-1, data.shape[-1]) if data.ndim > 1 else data.reshape(1, -1)
    total = int(tensor.n_elements) // width
    if flat.shape[0] != total:                                 # one record per row is what the reader gives
        flat = flat.reshape(total, -1)
    for start in range(0, total, rows):
        part = flat[start:start + rows]
        if kind == gguf.GGMLQuantizationType.F32:
            values = np.asarray(part, dtype=np.float32)
        elif kind == gguf.GGMLQuantizationType.F16:
            values = np.asarray(part, dtype=np.float16).astype(np.float32)
        else:
            values = gguf.quants.dequantize(np.ascontiguousarray(part), kind)
        yield start, torch.from_numpy(np.array(values, dtype=np.float32, copy=True).reshape(-1, width))


def read_tensor(tensor: Any) -> Tensor:
    """A whole GGUF tensor in float32, in the row layout of ``row_chunks`` (``[rows, ne0]``, or ``[ne0]``)."""
    parts = [values for _, values in row_chunks(tensor)]
    out = torch.cat(parts) if len(parts) > 1 else parts[0]
    return out.reshape(-1) if len(tensor.shape) == 1 else out


def _named_tensors(model: nn.Module) -> Iterator[tuple[str, Tensor, bool]]:
    seen: set[int] = set()
    for name, p in model.named_parameters():
        seen.add(id(p))
        yield name, p, True
    for name, b in model.named_buffers():
        if id(b) not in seen:
            yield name, b, False


@torch.no_grad()
def mirror_weights(model: nn.Module, path: str | Path, rows: int = ROWS_PER_CHUNK) -> dict[str, Any]:
    """Every parameter (and persistent buffer) of ``model`` that the converter writes to ``path`` replaced by the
    file's dequantised tensor, in place, on the parameter's device and in its dtype. Returns the report: per
    tensor its GGUF name and type, the cosine and the largest absolute difference against the value replaced
    (float64 sums), and the lists of what found no counterpart. Raises if the mapping is incomplete (module
    docstring)."""
    gguf = _gguf()
    read = reader(path)
    arch, blocks = architecture(read)
    tensor_map = gguf.get_tensor_name_map(arch, blocks)
    tensors = {t.name: t for t in read.tensors}
    mapped, unmapped, used = [], [], set()
    for name, value, is_parameter in _named_tensors(model):
        if any(part in name for part in NOT_CONVERTED):
            continue
        target = gguf_name(name, tensor_map)
        if target is None or target not in tensors:
            if is_parameter and value.dim() >= 1:
                unmapped.append(name)
            continue
        tensor = tensors[target]
        if int(tensor.n_elements) != value.numel():
            raise ValueError(f"{name} has {value.numel()} values, {target} has {int(tensor.n_elements)}")
        width = int(tensor.shape[0])
        if value.shape[-1] != width and value.numel() != width:
            raise ValueError(f"{name} {tuple(value.shape)} does not have the rows of {target} (ne0 = {width})")
        view = value.data.view(-1, width)
        dot = norm_a = norm_b = 0.0
        largest = 0.0
        for start, chunk in row_chunks(tensor, rows):
            before = view[start:start + chunk.shape[0]].double()
            after = chunk.to(device=value.device, dtype=torch.float64)
            dot += float((before * after).sum())
            norm_a += float((before * before).sum())
            norm_b += float((after * after).sum())
            largest = max(largest, float((after - before).abs().max()))
            view[start:start + chunk.shape[0]].copy_(chunk.to(device=value.device, dtype=value.dtype))
        cosine = dot / math.sqrt(norm_a * norm_b) if norm_a > 0 and norm_b > 0 else None
        mapped.append({"name": name, "gguf": target, "type": tensor.tensor_type.name,
                       "shape": list(value.shape), "cosine": cosine, "max_abs_diff": largest})
        used.add(target)
    unused = sorted(set(tensors) - used - set(GENERATED))
    report = {"file": str(path), "architecture": gguf.MODEL_ARCH_NAMES[arch], "blocks": blocks, "mapped": mapped,
              "unmapped_parameters": unmapped, "unused_tensors": unused,
              "types": sorted({row["type"] for row in mapped})}
    problems = [f"parameter without a tensor: {n}" for n in unmapped if "embed_vision" not in n]
    problems += [f"tensor without a parameter: {n}" for n in unused]
    if problems:
        raise ValueError(f"{path} does not mirror the model completely:\n  " + "\n  ".join(problems))
    return report


def engine_types(model: nn.Module, report: dict[str, Any]) -> dict[str, str]:
    """For each ``nn.Linear`` of a mirror whose weight came from the file: the GGML type of that weight (a tied
    output layer: its table's)."""
    parameters = dict(model.named_parameters())         # a tied weight appears under its first name only
    by_id = {id(parameters[row["name"]]): row["type"] for row in report["mapped"] if row["name"] in parameters}
    return {name: by_id[id(module.weight)] for name, module in model.named_modules()
            if isinstance(module, nn.Linear) and id(module.weight) in by_id}


def mirror_drafter(hf_dir: str | Path, path: str | Path, out: str | Path) -> dict[str, Any]:
    """A drafter's Transformers directory (``Gemma4AssistantForCausalLM``) with the weights of its GGUF file
    (e.g. T5's: the token table in Q4_0, the rest in float16), written to ``out`` in float32 for the counts; the
    centroid layer is the original's. Returns ``mirror_weights``' report, also written as ``mirror.json``."""
    from transformers import Gemma4AssistantForCausalLM

    drafter = Gemma4AssistantForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32).eval()
    report = mirror_weights(drafter, path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    drafter.save_pretrained(out)
    report["engine_types"] = engine_types(drafter, report)
    (out / "mirror.json").write_text(json.dumps(report, indent=2))
    return report


@torch.no_grad()
def compare_checkpoint(path: str | Path, checkpoint_files: list[Path], rows: int = ROWS_PER_CHUNK) -> dict[str, Any]:
    """Whether a GGUF file's Q4_0 tensors are Q4_0 of a float checkpoint (safetensors): for every Q4_0 tensor, the
    checkpoint's tensor that the converter maps to it, quantised by ``quantize_row_q4_0_ref``'s rule
    (``e2_qat_quant.q4_0_quantize``), against the file's blocks: the share of blocks whose scale and 32 codes are
    the file's, and the cosine of the two dequantised tensors. Used on Google's QAT file and its
    ``-qat-q4_0-unquantized`` checkpoint (described, not a gate)."""
    from safetensors import safe_open

    from chat_vpa.e2_qat_quant import q4_0_dequantize, q4_0_quantize

    gguf = _gguf()
    read = reader(path)
    arch, blocks = architecture(read)
    tensor_map = gguf.get_tensor_name_map(arch, blocks)
    tensors = {t.name: t for t in read.tensors}
    sources: dict[str, tuple[Path, str]] = {}
    for file in checkpoint_files:
        with safe_open(str(file), "pt") as handle:
            for key in handle.keys():                       # noqa: SIM118 - safe_open has no __iter__
                name = gguf_name(key, tensor_map)
                if name is not None and name in tensors:
                    sources[name] = (Path(file), key)
    rows_out, missing = [], []
    totals = {"blocks": 0, "equal": 0}
    for name, tensor in tensors.items():
        if tensor.tensor_type.name != "Q4_0":
            continue
        if name not in sources:
            missing.append(name)
            continue
        file, key = sources[name]
        with safe_open(str(file), "pt") as handle:
            weight = handle.get_tensor(key)
        width = int(tensor.shape[0])
        weight = weight.reshape(-1, width)
        equal = count = 0
        dot = norm_a = norm_b = 0.0
        for start, values in row_chunks(tensor, rows):
            reference = q4_0_dequantize(*q4_0_quantize(weight[start:start + values.shape[0]].float()))
            same = (reference.view(-1, 32) == values.view(-1, 32)).all(dim=-1)
            equal += int(same.sum())
            count += same.numel()
            a, b = reference.double(), values.double()
            dot += float((a * b).sum())
            norm_a += float((a * a).sum())
            norm_b += float((b * b).sum())
        rows_out.append({"gguf": name, "checkpoint": key, "blocks": count, "equal_blocks": equal,
                         "cosine": dot / math.sqrt(norm_a * norm_b) if norm_a > 0 and norm_b > 0 else None})
        totals["blocks"] += count
        totals["equal"] += equal
    return {"file": str(path), "checkpoint": [str(f) for f in checkpoint_files], "tensors": rows_out,
            "missing": missing, "equal_share": totals["equal"] / totals["blocks"] if totals["blocks"] else None,
            "blocks": totals["blocks"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GGUF files for E2 Track 2", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inventory", help="a file's tensors, types and sizes as JSON")
    s.add_argument("path", type=Path)
    s = sub.add_parser("drafter", help="a drafter's Transformers directory with its GGUF file's weights")
    s.add_argument("--hf", type=Path, required=True)
    s.add_argument("--gguf", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "inventory":
        info = inventory(args.path)
        info.pop("tensors")
        print(json.dumps(info, indent=2))
    else:
        report = mirror_drafter(args.hf, args.gguf, args.out)
        worst = min((r["cosine"] for r in report["mapped"] if r["cosine"] is not None), default=None)
        print(f"{args.out}: {len(report['mapped'])} tensors from {args.gguf.name} ({', '.join(report['types'])}); "
              f"lowest cosine against the original: {worst}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
