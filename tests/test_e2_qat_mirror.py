# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""GGUF files read into Transformers (chat_vpa/e2_qat_gguf.py; docs/e2_qat.md, Section 4.4). The readers are
checked on files written with gguf-py's own writer and quantisers; the mirror of a Gemma 4 model is checked against
the model itself through llama.cpp's converter, which these tests run only where E2 Track 2's setup has placed it
(runs/assets/llama.cpp, or the directory E2_QAT_LLAMA names)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

gguf = pytest.importorskip("gguf")

from chat_vpa.e2_qat_gguf import (  # noqa: E402 - after the skip
    compare_checkpoint,
    engine_types,
    gguf_name,
    inventory,
    mirror_drafter,
    mirror_weights,
    read_tensor,
    reader,
    row_chunks,
)

Q = gguf.GGMLQuantizationType


def llama_dir() -> Path | None:
    """E2 Track 2's llama.cpp (its source and backend.json), if set up."""
    for candidate in (os.environ.get("E2_QAT_LLAMA"), Path(__file__).resolve().parents[1] / "runs/assets/llama.cpp"):
        if candidate and (Path(candidate) / "src/convert_hf_to_gguf.py").exists() \
                and (Path(candidate) / "backend.json").exists():
            return Path(candidate)
    return None


def write_gguf(path: Path, tensors: dict[str, tuple[np.ndarray, object]], arch: str = "gemma4",
               blocks: int = 1) -> Path:
    """A GGUF file of float32 arrays, each stored as the given type by gguf-py's quantisers."""
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_block_count(blocks)
    for name, (data, kind) in tensors.items():
        if kind == Q.F32:
            writer.add_tensor(name, data.astype(np.float32))
        elif kind == Q.F16:
            writer.add_tensor(name, data.astype(np.float16))
        else:
            writer.add_tensor(name, gguf.quants.quantize(data.astype(np.float32), kind), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_row_chunks_dequantise_as_gguf_py(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal((5, 64)).astype(np.float32) for name in ("a", "b", "c", "d")}
    kinds = {"a": Q.F32, "b": Q.F16, "c": Q.Q8_0, "d": Q.Q4_0}
    path = write_gguf(tmp_path / "x.gguf", {f"t.{n}": (data[n], kinds[n]) for n in data})
    tensors = {t.name: t for t in reader(path).tensors}
    for n, kind in kinds.items():
        tensor = tensors[f"t.{n}"]
        expected = data[n] if kind == Q.F32 else data[n].astype(np.float16).astype(np.float32) if kind == Q.F16 \
            else gguf.quants.dequantize(gguf.quants.quantize(data[n], kind), kind)
        whole = read_tensor(tensor)
        np.testing.assert_array_equal(whole.numpy(), expected)
        parts = list(row_chunks(tensor, rows=2))
        assert [start for start, _ in parts] == [0, 2, 4]
        np.testing.assert_array_equal(torch.cat([p for _, p in parts]).numpy(), expected)
    info = inventory(path)
    assert info["metadata"]["general.architecture"] == "gemma4"
    assert {k: v["tensors"] for k, v in info["types"].items()} == {"F32": 1, "F16": 1, "Q8_0": 1, "Q4_0": 1}


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(64, 32, bias=False)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _Language(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(10, 64)
        self.layers = nn.ModuleList([_Layer()])


class _Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _Language()


class _Model(nn.Module):
    """Gemma 4's names for a token table and one query projection, with a tied output layer."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _Inner()
        self.lm_head = nn.Linear(64, 10, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight


def test_names_follow_the_converter() -> None:
    names = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}
    tensor_map = gguf.get_tensor_name_map(names["gemma4"], 2)
    assert gguf_name("model.language_model.layers.1.self_attn.q_proj.weight", tensor_map) == "blk.1.attn_q.weight"
    assert gguf_name("model.language_model.embed_tokens.weight", tensor_map) == "token_embd.weight"
    assert gguf_name("model.language_model.layers.0.layer_scalar", tensor_map) == "blk.0.layer_output_scale.weight"
    assert gguf_name("model.vision_tower.encoder.layers.0.mlp.fc1.weight", tensor_map) is None


def test_mirror_weights_copies_the_file_and_refuses_an_incomplete_mapping(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    table = rng.standard_normal((10, 64)).astype(np.float32)
    query = rng.standard_normal((32, 64)).astype(np.float32)
    path = write_gguf(tmp_path / "m.gguf", {"token_embd.weight": (table, Q.Q8_0),
                                            "blk.0.attn_q.weight": (query, Q.Q4_0)})
    model = _Model()
    report = mirror_weights(model, path)
    np.testing.assert_array_equal(model.model.language_model.layers[0].self_attn.q_proj.weight.detach().numpy(),
                                  gguf.quants.dequantize(gguf.quants.quantize(query, Q.Q4_0), Q.Q4_0))
    np.testing.assert_array_equal(model.lm_head.weight.detach().numpy(),
                                  gguf.quants.dequantize(gguf.quants.quantize(table, Q.Q8_0), Q.Q8_0))
    assert {r["gguf"]: r["type"] for r in report["mapped"]} == {"token_embd.weight": "Q8_0",
                                                                 "blk.0.attn_q.weight": "Q4_0"}
    assert all(r["cosine"] is not None and abs(r["cosine"]) < 0.5 for r in report["mapped"])   # random before
    assert engine_types(model, report) == {"model.language_model.layers.0.self_attn.q_proj": "Q4_0", "lm_head": "Q8_0"}
    extra = write_gguf(tmp_path / "extra.gguf", {"token_embd.weight": (table, Q.F32),
                                                 "blk.0.attn_q.weight": (query, Q.F32),
                                                 "blk.0.attn_k.weight": (query, Q.F32)})
    with pytest.raises(ValueError, match="tensor without a parameter: blk.0.attn_k.weight"):
        mirror_weights(_Model(), extra)
    short = write_gguf(tmp_path / "short.gguf", {"token_embd.weight": (table, Q.F32)})
    with pytest.raises(ValueError, match="parameter without a tensor"):
        mirror_weights(_Model(), short)


def test_compare_checkpoint_finds_q4_0_of_the_float_weights(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    rng = np.random.default_rng(2)
    query = rng.standard_normal((32, 64)).astype(np.float32)
    path = write_gguf(tmp_path / "q.gguf", {"blk.0.attn_q.weight": (query, Q.Q4_0),
                                            "token_embd.weight": (rng.standard_normal((10, 64)), Q.F32)})
    key = "model.language_model.layers.0.self_attn.q_proj.weight"
    save_file({key: torch.from_numpy(query)}, str(tmp_path / "same.safetensors"))
    same = compare_checkpoint(path, [tmp_path / "same.safetensors"])
    assert same["equal_share"] == 1.0 and same["blocks"] == 64 and same["missing"] == []
    other = query.copy()
    other[:, :32] *= 1.5                                        # every block of the first half changes
    save_file({key: torch.from_numpy(other)}, str(tmp_path / "other.safetensors"))
    assert compare_checkpoint(path, [tmp_path / "other.safetensors"])["equal_share"] == 0.5


@pytest.mark.skipif(llama_dir() is None, reason="llama.cpp is not set up (bash scripts/ncp/e2_qat_stage0.sh setup)")
def test_the_mirror_of_a_converted_model_is_the_model(tmp_path: Path) -> None:
    """build_tiny's target and drafter through llama.cpp's converter (F32 and F16 files): the mirror of a model
    with other weights gives the original's logits, and the drafter's mirror holds its weights in float16."""
    from transformers import Gemma4AssistantForCausalLM, Gemma4ForConditionalGeneration

    from chat_vpa.e2_qat_stage0 import build_tiny

    llama = llama_dir()
    tiny = build_tiny(tmp_path / "tiny")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    converter = llama / "src" / "convert_hf_to_gguf.py"
    for source, kind, out in ((tiny["target"], "f32", "target.gguf"), (tiny["qat"], "f16", "drafter.gguf")):
        subprocess.run([sys.executable, str(converter), source, "--outtype", kind, "--outfile", str(tmp_path / out)],
                       check=True, capture_output=True, env=env)
    original = Gemma4ForConditionalGeneration.from_pretrained(tiny["target"], dtype=torch.float32).eval()
    other = Gemma4ForConditionalGeneration.from_pretrained(tiny["target"], dtype=torch.float32).eval()
    with torch.no_grad():
        for p in other.parameters():
            p.add_(torch.randn_like(p))
    report = mirror_weights(other, tmp_path / "target.gguf")
    assert report["unused_tensors"] == [] and report["unmapped_parameters"] == []
    ids = torch.tensor([[2, 5, 280, 290, 300, 6, 9]])
    with torch.no_grad():
        np.testing.assert_allclose(other(input_ids=ids).logits.numpy(), original(input_ids=ids).logits.numpy(),
                                   rtol=0, atol=0)
    mirrored = mirror_drafter(tiny["qat"], tmp_path / "drafter.gguf", tmp_path / "drafter-mirror")
    assert set(mirrored["types"]) <= {"F16", "F32"}
    source = Gemma4AssistantForCausalLM.from_pretrained(tiny["qat"], dtype=torch.float32)
    loaded = Gemma4AssistantForCausalLM.from_pretrained(str(tmp_path / "drafter-mirror"), dtype=torch.float32)
    weight = source.pre_projection.weight.detach()
    assert torch.equal(loaded.pre_projection.weight.detach(), weight.half().float())
    types = json.loads((tmp_path / "drafter-mirror" / "mirror.json").read_text())["engine_types"]
    assert types["pre_projection"] == "F16"
