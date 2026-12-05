# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""
e2_qat_stage0.py -- E2 Track 2's Stage 0 (``docs/e2_qat.md``, Section 4): before anything is trained, whether
llama.cpp at ``b13002`` (``e339c7d``) can carry the track. Nothing here trains; every rule is the registration's.

    python -m chat_vpa.e2_qat_stage0 models  --assets runs/assets --llama runs/assets/llama.cpp --out RUN/models.json
    python -m chat_vpa.e2_qat_stage0 prompts --assets runs/assets --models RUN/models.json --out RUN/prompts.jsonl
    python -m chat_vpa.e2_qat_stage0 run     --device gpu --backend runs/assets/llama.cpp/backend.json --run RUN
    python -m chat_vpa.e2_qat_stage0 run     --device cpu --backend ... --run RUN --threads 4
    python -m chat_vpa.e2_qat_stage0 mirror  --run RUN
    python -m chat_vpa.e2_qat_stage0 read    --run RUN            # RUN/stage0.json, RUN/stage0.md
    python -m chat_vpa.e2_qat_stage0 show    --run RUN
    python -m chat_vpa.e2_qat_stage0 tiny    --out DIR            # the dry run's stand-ins (no download)

**The files** (``models``). Targets: ``qat``, Google's ``gemma-4-E2B_q4_0-it.gguf`` from
``google/gemma-4-E2B-it-qat-q4_0-gguf`` as it is (T2); ``bf16``, ``google/gemma-4-E2B-it`` converted by the
pinned converter; ``q4km``, that file through ``llama-quantize ... Q4_K_M`` (the stock cell). Drafters, each in two
precisions: Google's QAT assistant (``google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant``) and its float one
(``google/gemma-4-E2B-it-assistant``, E1's A1), converted to ``F16`` and from there to T5's precision (the token
table in Q4_0, the rest in F16: ``llama-quantize --token-embedding-type q4_0 ... F16``). Every repository is
looked up on the Hub first (its commit and files recorded); the QAT checkpoint's own float weights are compared
with Google's Q4_0 file block by block (``e2_qat_gguf.compare_checkpoint``; described).

**The prompts** (``prompts``): the development pair of T6, the first 32 prompts of IFEval (file order) and of
IFEval-Ko (``allganize/IFEval-Ko``, row order), each as one user turn in the target's chat template, thinking off
(E1's ``chat_ids``). Subsets by position within a language: ``dev`` all 64; ``half`` the first 16 of each;
``cpu`` every fourth from the first (8 + 8); ``synth`` the first 8 of each; ``cpu-synth`` the first 4 of the CPU's.
The sealed sets are not read.

**The cells** (``plan``, Section 4.2 of the registration) run one server each, in the order listed, each skipped
once done; ``plain-2`` serves its prompts in reverse order (the reference's reproducibility). ``mirror`` counts the
matched and the float drafter on the mirror of the ``qat`` file along the engine's own responses (``e2_qat_gguf``;
E1's ``choice_hits`` with llama.cpp's sliding window, its choice over the whole vocabulary and the CPU backend's
activation rules; ``engine_walk``: the server's accounting). ``read`` applies K0-1 to K0-4 and the Q3 reading
(Section 4.3) and writes what the author pastes back.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = ["CELLS", "Cell", "build_tiny", "cell_summary", "exactness", "llama_visibility", "plan", "read_stage0",
           "render"]

LLAMA_TAG = "b13002"
LLAMA_COMMIT = "e339c7d31d5c8eeba9d874277289071a4600c6f3"
REPOS = {
    "qat_gguf": "google/gemma-4-E2B-it-qat-q4_0-gguf",
    "qat_assistant": "google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant",
    "qat_unquantized": "google/gemma-4-E2B-it-qat-q4_0-unquantized",
    "float_target": "google/gemma-4-E2B-it",
    "float_assistant": "google/gemma-4-E2B-it-assistant",
    "ifeval_ko": "allganize/IFEval-Ko",
}
QAT_GGUF_FILE = "gemma-4-E2B_q4_0-it.gguf"
LENGTHS = (1, 2, 3, 4)
PER_LANGUAGE = 32
N_PREDICT = 512
SYNTH_PREDICT = 256
# The registered rules (docs/e2_qat.md, Section 4.3).
K02_SPEED, K02_RATIO = 1.5, 1.15          # 1.5x needs at most 1.15 times the matched drafter's tokens per cycle
K04_LOW, K04_HIGH = 0.95, 1.05            # the mirror's accepted drafts per cycle over the engine's
Q3_BIG, Q3_SMALL = 0.85, 0.95             # the float drafter's accepted drafts per cycle over the matched one's
GATE_G = 4                                # the G at which K0-4 and the Q3 reading are read
DRIFT = 0.03                              # plain-2 over plain-1 on the GPU outside 1 +- DRIFT: K0-2 not read there
RESAMPLES, SEED = 10_000, 0


# ---------------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    """One server of the plan: where it runs, what it loads, which prompts, and what it is for."""

    name: str
    device: str                               # "gpu" or "cpu"
    target: str                               # "qat", "bf16" or "q4km"
    drafter: str | None                       # "qat-t5", "float-t5", "qat-f16", "float-f16" or None
    g: int
    synth: str | None                         # None, "accept" or "reject"
    prompts: str                              # "dev", "half", "cpu", "synth" or "cpu-synth"
    n_predict: int
    role: str


def plan(n_predict: int = N_PREDICT, synth_predict: int = SYNTH_PREDICT) -> list[Cell]:
    """Stage 0's cells in their registered order (docs/e2_qat.md, Section 4.2)."""
    c: list[Cell] = [Cell("gpu/plain-1", "gpu", "qat", None, 0, None, "dev", n_predict, "plain")]
    c += [Cell(f"gpu/qat-t5-g{g}", "gpu", "qat", "qat-t5", g, None, "dev", n_predict, "matched") for g in LENGTHS]
    c += [Cell(f"gpu/float-t5-g{g}", "gpu", "qat", "float-t5", g, None, "dev", n_predict, "float") for g in LENGTHS]
    c += [Cell(f"gpu/{d}-g{GATE_G}", "gpu", "qat", d, GATE_G, None, "half", n_predict, "precision")
          for d in ("qat-f16", "float-f16")]
    c += [Cell("gpu/bf16-plain", "gpu", "bf16", None, 0, None, "half", n_predict, "float-target")]
    c += [Cell(f"gpu/bf16-{d}-g{GATE_G}", "gpu", "bf16", d, GATE_G, None, "half", n_predict, "float-target")
          for d in ("qat-f16", "float-f16")]
    c += [Cell("gpu/q4km-plain", "gpu", "q4km", None, 0, None, "half", n_predict, "stock")]
    c += [Cell(f"gpu/q4km-{d}-g{GATE_G}", "gpu", "q4km", d, GATE_G, None, "half", n_predict, "stock")
          for d in ("qat-f16", "float-f16")]
    c += [Cell(f"gpu/synth-{s}-g{g}", "gpu", "qat", "qat-t5", g, s, "synth", synth_predict, "synth")
          for g in LENGTHS for s in ("accept", "reject")]
    c += [Cell("gpu/plain-2", "gpu", "qat", None, 0, None, "dev", n_predict, "drift")]
    c += [Cell("cpu/plain-1", "cpu", "qat", None, 0, None, "cpu", n_predict, "plain")]
    c += [Cell(f"cpu/qat-t5-g{g}", "cpu", "qat", "qat-t5", g, None, "cpu", n_predict, "matched") for g in LENGTHS]
    c += [Cell(f"cpu/synth-{s}-g{g}", "cpu", "qat", "qat-t5", g, s, "cpu-synth", synth_predict, "synth")
          for g in (2, 4) for s in ("accept", "reject")]
    return c


CELLS = plan()


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------

def _write_json(path: Path, value: Any) -> None:
    from chat_vpa.e1_common import write_json

    write_json(path, value)


def _run(cmd: Sequence[str], log: Path, env: Mapping[str, str] | None = None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
        handle.flush()
        result = subprocess.run([str(c) for c in cmd], stdout=handle, stderr=subprocess.STDOUT, check=False,
                                env={**os.environ, **(env or {})})
    if result.returncode != 0:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(f"{cmd[0]} exited with {result.returncode}:\n{tail}")


def read_prompt_file(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _subsets(index: int, per_language: int) -> list[str]:
    """The prompt subsets of the prompt at ``index`` (0-based) within its language (module docstring)."""
    sets = ["dev"]
    if index < per_language // 2:
        sets.append("half")
    if index % 4 == 0:
        sets.append("cpu")
        if index < 16:
            sets.append("cpu-synth")
    if index < 8:
        sets.append("synth")
    return sets


# ---------------------------------------------------------------------------------------------
# The dry run's stand-ins
# ---------------------------------------------------------------------------------------------

TINY_VOCAB = 320
TINY_NOISE = 1.0                          # the float stand-in's noise, in the table's standard deviations
TINY_TEMPLATE = ("{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}"
                 "<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
TINY_PROMPTS = {
    "en": ["Count to five.", "Name three colours.", "Say hello twice.", "Write one short line about rain.",
           "List the days of a week.", "Spell the word cat.", "What is two plus two?", "Repeat the word go."],
    # Korean stand-ins, as escapes (the repository holds no Korean characters): eight short requests.
    "ko": [
        "\ub2e4\uc12f\uae4c\uc9c0 \uc138\uc5b4 \uc8fc\uc138\uc694.",
        "\uc0c9 \uc774\ub984 \uc138 \uac1c\ub97c \ub9d0\ud574 \uc8fc\uc138\uc694.",
        "\uc548\ub155\ud558\uc138\uc694\ub97c \ub450 \ubc88 \ub9d0\ud574 \uc8fc\uc138\uc694.",
        "\ube44\uc5d0 \ub300\ud55c \uc9e7\uc740 \ubb38\uc7a5\uc744 \ud558\ub098 \uc368 \uc8fc\uc138\uc694.",
        "\uc77c\uc8fc\uc77c\uc758 \uc694\uc77c\uc744 \ub098\uc5f4\ud574 \uc8fc\uc138\uc694.",
        "\uace0\uc591\uc774\ub97c \uc601\uc5b4\ub85c \uc4f0\uc138\uc694.",
        "\uc774 \ub354\ud558\uae30 \uc774\ub294 \ubb34\uc5c7\uc778\uac00\uc694?",
        "\uac00\uc790\ub77c\ub294 \ub9d0\uc744 \ubc18\ubcf5\ud558\uc138\uc694.",
    ],
}


def _tiny_tokenizer() -> Any:
    """A byte-fallback BPE tokenizer in the layout llama.cpp's converter reads for Gemma 4 (``LlamaHfVocab``):
    specials, the 256 byte tokens, single characters, one merge."""
    import tokenizers
    import transformers

    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<start_of_turn>", "<end_of_turn>"]
    vocab = {t: i for i, t in enumerate(specials)}
    vocab["\u2581"] = len(vocab)
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!:;'()-":
        if len(vocab) >= TINY_VOCAB - 1:
            break
        vocab[ch] = len(vocab)
    vocab["\u2581t"] = len(vocab)
    model = tokenizers.models.BPE(vocab=vocab, merges=[("\u2581", "t")], byte_fallback=True, unk_token="<unk>")
    tok = tokenizers.Tokenizer(model)
    tok.normalizer = tokenizers.normalizers.Replace(" ", "\u2581")
    tok.decoder = tokenizers.decoders.Sequence([tokenizers.decoders.Replace("\u2581", " "),
                                                 tokenizers.decoders.ByteFallback(), tokenizers.decoders.Fuse()])
    tok.add_special_tokens([tokenizers.AddedToken(t, special=True, normalized=False) for t in specials])
    hf = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>",
                                              pad_token="<pad>", unk_token="<unk>", mask_token="<mask>")
    hf.chat_template = TINY_TEMPLATE
    return hf


def build_tiny(out: Path, seed: int = 0, noise: float = TINY_NOISE) -> dict[str, str]:
    """The dry run's stand-ins (no download): a 7-block Gemma 4 target with E2B's features in the layout llama.cpp
    supports (sliding and full blocks, KV sharing in the upper 3 with the last KV-storing block full and the one
    before it sliding, double-wide shared MLPs, per-layer embeddings, the logit soft cap; a window longer than any
    sequence here), and two drafters of Google's shape. ``qat`` copies its input token at every depth: its layers
    add nothing (every ``o_proj`` and ``down_proj`` is zero), its input projection reads only the token's
    embedding, and its table is the target's table under the same projection, so its best token is almost always
    the one it was given, and it is accepted wherever the target repeats itself. ``float`` is the same drafter
    with Gaussian noise of ``noise`` times the table's standard deviation added to its table, so that some of its
    drafts are other tokens and it is accepted less often. Both are drafters of the stand-in only: their numbers
    say nothing about Gemma 4."""
    import torch
    import transformers

    out = Path(out)
    tokenizer = _tiny_tokenizer()
    torch.manual_seed(seed)
    text = dict(vocab_size=TINY_VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=7,
                num_attention_heads=4, num_key_value_heads=1, head_dim=16, global_head_dim=32, sliding_window=512,
                layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                             "sliding_attention", "sliding_attention", "full_attention"],
                final_logit_softcapping=30.0, vocab_size_per_layer_input=TINY_VOCAB, hidden_size_per_layer_input=32,
                num_kv_shared_layers=3, use_double_wide_mlp=True, max_position_embeddings=2048,
                bos_token_id=2, eos_token_id=1, pad_token_id=0)
    config = transformers.Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    target = transformers.Gemma4ForConditionalGeneration(config)
    with torch.no_grad():
        for _, p in target.named_parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.08)
    target.save_pretrained(out / "target")
    tokenizer.save_pretrained(out / "target")
    drafter_text = transformers.Gemma4TextConfig(
        vocab_size=TINY_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, global_head_dim=32, sliding_window=512,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=None, vocab_size_per_layer_input=0, hidden_size_per_layer_input=0,
        num_kv_shared_layers=4, use_double_wide_mlp=False, max_position_embeddings=2048)
    drafter_config = transformers.Gemma4AssistantConfig(text_config=drafter_text, backbone_hidden_size=64)
    torch.manual_seed(seed + 1)
    copy = transformers.Gemma4AssistantForCausalLM(drafter_config)
    with torch.no_grad():
        projection = torch.randn(32, 64) / 8.0
        copy.pre_projection.weight.zero_()
        copy.pre_projection.weight[:, :64] = projection
        for layer in copy.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        table = target.get_input_embeddings().weight.detach()
        copy.model.embed_tokens.weight.copy_(table @ projection.t())
    copy.save_pretrained(out / "drafter-qat")
    tokenizer.save_pretrained(out / "drafter-qat")
    noisy = transformers.Gemma4AssistantForCausalLM(drafter_config)
    noisy.load_state_dict(copy.state_dict())
    with torch.no_grad():
        generator = torch.Generator().manual_seed(seed + 2)
        weight = noisy.model.embed_tokens.weight
        weight.add_(torch.randn(weight.shape, generator=generator) * float(weight.std()) * noise)
    noisy.save_pretrained(out / "drafter-float")
    tokenizer.save_pretrained(out / "drafter-float")
    return {"target": str(out / "target"), "qat": str(out / "drafter-qat"), "float": str(out / "drafter-float")}


# ---------------------------------------------------------------------------------------------
# models: the files
# ---------------------------------------------------------------------------------------------

def _hub_info(repo_id: str, repo_type: str = "model") -> dict[str, Any]:
    """The repository as the Hub has it now, looked up as spelt and then in lower case: its canonical id, commit
    and files (size, and the sha256 of every file the Hub stores as LFS)."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    errors = []
    for spelling in dict.fromkeys([repo_id, repo_id.lower()]):
        try:
            info = api.repo_info(spelling, repo_type=repo_type, files_metadata=True)
        except Exception as error:                               # noqa: BLE001 - reported; the caller decides
            errors.append(f"{spelling}: {type(error).__name__}: {str(error)[:300]}")
            continue
        files = {}
        for s in info.siblings or []:
            lfs = getattr(s, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            files[s.rfilename] = {"size": getattr(s, "size", None), "sha256": sha}
        return {"asked": repo_id, "repo": getattr(info, "id", None) or spelling, "found": True, "sha": info.sha,
                "gated": getattr(info, "gated", None), "private": getattr(info, "private", None), "files": files}
    return {"asked": repo_id, "repo": repo_id, "found": False, "errors": errors}


def _marker(target: Path, allow_patterns: Sequence[str] | None) -> Path:
    """The marker of a finished download: ``.complete`` for a whole repository or named files (E1's marker), and
    one that names the patterns of a partial snapshot, so that a later download of more files is not skipped."""
    if not allow_patterns:
        return target / ".complete"
    import hashlib

    return target / (".complete-" + hashlib.sha256("\n".join(sorted(allow_patterns)).encode()).hexdigest()[:12])


def _download(hub: Mapping[str, Any], target: Path, filenames: Sequence[str] | None = None,
              allow_patterns: Sequence[str] | None = None, repo_type: str = "model") -> str:
    """A repository (or some of its files) at the commit ``_hub_info`` found, into ``target``, unless ``target``
    already holds a finished download (a ``.complete`` marker: E1's download of the same repository, or an earlier
    run's), which is used as it is and checked against the Hub by ``_verify``. Returns what happened."""
    from huggingface_hub import hf_hub_download, snapshot_download

    marker = _marker(target, allow_patterns)
    if marker.exists():
        return "present (" + marker.read_text().strip() + ")"
    token = os.environ.get("HF_TOKEN") or None
    target.mkdir(parents=True, exist_ok=True)
    if filenames:
        for name in filenames:
            hf_hub_download(hub["repo"], name, local_dir=target, token=token, repo_type=repo_type,
                            revision=hub["sha"])
    else:
        snapshot_download(hub["repo"], local_dir=target, token=token, repo_type=repo_type, revision=hub["sha"],
                          allow_patterns=list(allow_patterns) if allow_patterns else None)
    marker.write_text(f"{hub['repo']} {hub['sha']}\n")
    return f"downloaded {hub['repo']} at {hub['sha']}"


def _verify(target: Path, hub: Mapping[str, Any], names: Sequence[str] | None = None) -> dict[str, Any]:
    """Every LFS file of the repository that ``target`` holds (or only ``names``), its sha256 against the Hub's
    at the commit looked up: the exact check of a checkpoint (a file that differs is reported, not replaced)."""
    from chat_vpa.e1_common import file_sha256

    out: dict[str, Any] = {}
    for name, meta in sorted(hub.get("files", {}).items()):
        if not meta.get("sha256") or (names is not None and name not in names):
            continue
        path = target / name
        if not path.exists():
            continue
        local = file_sha256(path)
        out[name] = {"bytes": path.stat().st_size, "sha256": local, "hub": meta["sha256"],
                     "same": local == meta["sha256"]}
    return out


def _pick_gguf(files: Mapping[str, Any]) -> str:
    """Google's Q4_0 file in the QAT GGUF repository: the registered name, else the one Q4_0 GGUF that is not a
    projector."""
    if QAT_GGUF_FILE in files:
        return QAT_GGUF_FILE
    found = [f for f in files if f.lower().endswith(".gguf") and "q4_0" in f.lower() and "mmproj" not in f.lower()]
    if len(found) != 1:
        raise SystemExit(f"{REPOS['qat_gguf']} has no {QAT_GGUF_FILE} and not exactly one other Q4_0 GGUF "
                         f"(files: {', '.join(sorted(files))})")
    return found[0]


def _convert(converter: Path, hf_dir: Path, outtype: str, dest: Path, log: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_name(dest.name + ".tmp")
    _run([sys.executable, converter, hf_dir, "--outtype", outtype, "--outfile", tmp], log)
    os.replace(tmp, dest)


def _quantize(binary_dir: Path, src: Path, dest: Path, kind: str, log: Path, extra: Sequence[str] = (),
              threads: int = 4) -> None:
    if dest.exists():
        return
    tmp = dest.with_name(dest.name + ".tmp")
    env = {"LD_LIBRARY_PATH": str(binary_dir)}
    _run([binary_dir / "llama-quantize", *extra, src, tmp, kind, str(threads)], log, env)
    os.replace(tmp, dest)


def models(args: argparse.Namespace) -> dict[str, Any]:
    """The files of Stage 0 (module docstring), where each came from, their checks and inventories, as
    ``models.json``. Nothing is downloaded over a finished download; a conversion that exists is kept."""
    from chat_vpa.e2_qat_gguf import compare_checkpoint, inventory

    llama = Path(args.llama)
    converter = llama / "src" / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise SystemExit(f"{converter} is missing: run 'bash scripts/ncp/e2_qat_stage0.sh setup' first")
    quantize_dir = Path(json.loads((llama / "backend.json").read_text())["cpu"]["dir"])
    work = Path(args.assets) / "e2-qat"
    gguf_dir = work / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    log = work / "conversions.log"
    out: dict[str, Any] = {"llama_cpp": {"tag": LLAMA_TAG, "commit": LLAMA_COMMIT}, "repos": {}, "downloads": {},
                           "verified": {}, "targets": {}, "drafters": {}, "inventory": {}, "dry_run": bool(args.tiny)}
    if args.tiny:
        if not (work / "tiny" / "target").exists():
            build_tiny(work / "tiny")
        hf_target = work / "tiny" / "target"
        hf_drafters = {"qat": work / "tiny" / "drafter-qat", "float": work / "tiny" / "drafter-float"}
        f32 = gguf_dir / "tiny-target-F32.gguf"
        _convert(converter, hf_target, "f32", f32, log)
        _quantize(quantize_dir, f32, gguf_dir / "tiny-target-Q4_0.gguf", "Q4_0", log)
        _convert(converter, hf_target, "bf16", gguf_dir / "tiny-target-BF16.gguf", log)
        _quantize(quantize_dir, f32, gguf_dir / "tiny-target-Q4_K_M.gguf", "Q4_K_M", log)
        out["targets"] = {"qat": str(gguf_dir / "tiny-target-Q4_0.gguf"),
                          "bf16": str(gguf_dir / "tiny-target-BF16.gguf"),
                          "q4km": str(gguf_dir / "tiny-target-Q4_K_M.gguf")}
        prefix = "tiny-"
    else:
        assets = Path(args.assets)
        required = ("qat_gguf", "qat_assistant", "float_target", "float_assistant")
        for key, repo in REPOS.items():
            out["repos"][key] = _hub_info(repo, "dataset" if key == "ifeval_ko" else "model")
            hub = out["repos"][key]
            print(f"  {repo}: " + (f"found as {hub['repo']} at {hub['sha'][:12]}" if hub["found"] else "NOT FOUND"),
                  file=sys.stderr, flush=True)
        missing = [REPOS[k] for k in required if not out["repos"][k]["found"]]
        if missing:
            _write_json(Path(args.out), out)
            raise SystemExit("not found on the Hub: " + ", ".join(missing) + " (models.json has the errors; if the "
                             "Hub asks for a login or a licence, accept it on the repository's page and set HF_TOKEN)")
        qat_file = _pick_gguf(out["repos"]["qat_gguf"]["files"])
        models_dir = assets / "models"
        hf_target = models_dir / "gemma-4-E2B-it"
        hf_drafters = {"qat": models_dir / "gemma-4-E2B-it-qat-q4_0-unquantized-assistant",
                       "float": models_dir / "gemma-4-E2B-it-assistant"}
        qat_gguf_dir = models_dir / "gemma-4-E2B-it-qat-q4_0-gguf"
        unquantized = models_dir / "gemma-4-E2B-it-qat-q4_0-unquantized"
        plan_downloads = [("float_target", hf_target, None, None),
                          ("float_assistant", hf_drafters["float"], None, None),
                          ("qat_assistant", hf_drafters["qat"], None, None),
                          ("qat_gguf", qat_gguf_dir, [qat_file], None)]
        hub_u = out["repos"]["qat_unquantized"]
        if hub_u["found"]:
            weights = [f for f in hub_u["files"] if f.endswith(".safetensors")]
            need = sum(int(hub_u["files"][f]["size"] or 0) for f in weights)
            free = shutil.disk_usage(assets).free
            if args.qat_weights and free - need < 30 * 2**30:
                out["qat_weights_skipped"] = (f"{need / 2**30:.1f} GiB of float QAT weights would leave "
                                              f"{(free - need) / 2**30:.1f} GiB free (less than 30)")
            patterns = ["*.json", "*.jinja"] + (["*.safetensors"] if args.qat_weights and
                                                "qat_weights_skipped" not in out else [])
            plan_downloads.append(("qat_unquantized", unquantized, None, patterns))
        for key, target, filenames, patterns in plan_downloads:
            hub = out["repos"][key]
            out["downloads"][key] = {"dir": str(target), "how": _download(hub, target, filenames, patterns)}
            out["verified"][key] = _verify(target, hub, filenames)
            differs = [n for n, v in out["verified"][key].items() if not v["same"]]
            print(f"  {target.name}: {out['downloads'][key]['how']}; "
                  + (f"DIFFERS from the Hub's current commit: {', '.join(differs)}" if differs else
                     f"{len(out['verified'][key])} LFS files identical to the Hub's"), file=sys.stderr, flush=True)
        bf16 = gguf_dir / "gemma-4-E2B-it-BF16.gguf"
        _convert(converter, hf_target, "bf16", bf16, log)
        _quantize(quantize_dir, bf16, gguf_dir / "gemma-4-E2B-it-Q4_K_M.gguf", "Q4_K_M", log, threads=args.threads)
        out["targets"] = {"qat": str(qat_gguf_dir / qat_file), "bf16": str(bf16),
                          "q4km": str(gguf_dir / "gemma-4-E2B-it-Q4_K_M.gguf")}
        prefix = ""
        weights_local = sorted(unquantized.glob("*.safetensors"))
        if weights_local and "qat_weights_skipped" not in out:
            print("  comparing Google's Q4_0 file with Q4_0 of its float QAT checkpoint", file=sys.stderr, flush=True)
            out["qat_file_against_its_checkpoint"] = compare_checkpoint(out["targets"]["qat"], weights_local)
    for label, hf_dir in hf_drafters.items():
        f16 = gguf_dir / f"{prefix}assistant-{label}-F16.gguf"
        t5 = gguf_dir / f"{prefix}assistant-{label}-T5.gguf"
        _convert(converter, hf_dir, "f16", f16, log)
        _quantize(quantize_dir, f16, t5, "F16", log, extra=["--token-embedding-type", "q4_0"])
        out["drafters"][f"{label}-f16"] = {"gguf": str(f16), "hf": str(hf_dir)}
        out["drafters"][f"{label}-t5"] = {"gguf": str(t5), "hf": str(hf_dir)}
    out["hf_target"] = str(hf_target)
    for label, path in {**out["targets"], **{k: v["gguf"] for k, v in out["drafters"].items()}}.items():
        info = inventory(path)
        info.pop("tensors")
        out["inventory"][label] = info
    _write_json(Path(args.out), out)
    return out


# ---------------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------------

def prompts(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The development pair as Stage 0's prompt file (module docstring)."""
    import transformers

    from chat_vpa.e1_common import chat_ids, file_sha256

    model_info = json.loads(Path(args.models).read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_info["hf_target"])
    sources: dict[str, Any] = {}
    if model_info.get("dry_run"):
        texts = {lang: [(f"tiny-{lang}/{i}", t) for i, t in enumerate(rows)] for lang, rows in TINY_PROMPTS.items()}
        per_language = len(TINY_PROMPTS["en"])
    else:
        per_language = args.count
        ifeval = Path(args.assets) / "ifeval" / "instruction_following_eval" / "data" / "input_data.jsonl"
        if not ifeval.exists():
            raise SystemExit(f"{ifeval} is missing (E1's setup downloads IFEval: bash scripts/ncp/e1_setup.sh assets)")
        english = []
        with open(ifeval, encoding="utf-8") as handle:
            for line in handle:
                if line.strip() and len(english) < per_language:
                    row = json.loads(line)
                    english.append((f"ifeval/{row['key']}", row["prompt"]))
        ko_dir = Path(args.assets) / "data" / "ifeval_ko"
        hub = model_info.get("repos", {}).get("ifeval_ko") or _hub_info(REPOS["ifeval_ko"], "dataset")
        if not hub.get("found"):
            raise SystemExit(f"{REPOS['ifeval_ko']} is not found on the Hub: {hub.get('errors')}")
        sources["ifeval_ko_download"] = _download(hub, ko_dir, allow_patterns=["data/*.parquet", "README.md"],
                                                  repo_type="dataset")
        sources["ifeval_ko_verified"] = _verify(ko_dir, hub)
        import pyarrow.parquet as pq

        korean = []
        for path in sorted(ko_dir.glob("data/*.parquet")):
            for row in pq.read_table(path, columns=["key", "prompt"]).to_pylist():
                if len(korean) < per_language:
                    korean.append((f"ifeval-ko/{row['key']}", row["prompt"]))
        if len(english) < per_language or len(korean) < per_language:
            raise SystemExit(f"only {len(english)} English and {len(korean)} Korean prompts found")
        texts = {"en": english, "ko": korean}
        sources.update({"ifeval": file_sha256(ifeval),
                        "ifeval_ko": {p.name: file_sha256(p) for p in sorted(ko_dir.glob("data/*.parquet"))}})
    rows = []
    for lang, items in texts.items():
        for index, (prompt_id, text) in enumerate(items):
            rows.append({"id": prompt_id, "lang": lang, "index": index, "prompt": text,
                         "ids": chat_ids(tokenizer, text), "sets": _subsets(index, per_language)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_json(out.with_suffix(".meta.json"), {"per_language": per_language, "sources": sources,
                                               "sha256": file_sha256(out), "tokenizer": model_info["hf_target"]})
    return rows


# ---------------------------------------------------------------------------------------------
# run: the cells of one device
# ---------------------------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    from chat_vpa.e2_qat_engine import ServerConfig, run_cell

    run_dir = Path(args.run)
    model_info = json.loads((run_dir / "models.json").read_text())
    backend = json.loads(Path(args.backend).read_text())
    rows = read_prompt_file(run_dir / "prompts.jsonl")
    side = backend.get(args.device)
    if not side:
        raise SystemExit(f"{args.backend} names no {args.device} binary")
    env = tuple(sorted((side.get("env") or {}).items()))
    cells = [c for c in plan(args.n_predict, args.synth_predict) if c.device == args.device]
    if args.only:
        cells = [c for c in cells if any(part in c.name for part in args.only)]
    for cell in cells:
        out = run_dir / "cells" / cell.name
        if (out / ".done").exists():
            print(f"  {cell.name}: done", file=sys.stderr)
            continue
        drafter = model_info["drafters"][cell.drafter]["gguf"] if cell.drafter else None
        config = ServerConfig(binary_dir=side["dir"], target=model_info["targets"][cell.target], drafter=drafter,
                              g=cell.g, synth=cell.synth, gpu=bool(side.get("gpu")),
                              threads=args.threads if args.device == "cpu" else None, context=args.context, env=env)
        subset = [p for p in rows if cell.prompts in p["sets"]]
        if cell.role == "drift":                 # another request history: is the reference reproducible?
            subset = subset[::-1]
        print(f"  {cell.name}: {len(subset)} prompts x {cell.n_predict} tokens", file=sys.stderr, flush=True)
        if (out / "failed.json").exists():
            (out / "failed.json").unlink()
        started = time.time()
        try:
            run_cell(cell.name, config, subset, cell.n_predict, out)
        except Exception as error:                               # noqa: BLE001 - a failed cell is recorded, not fatal
            out.mkdir(parents=True, exist_ok=True)
            _write_json(out / "failed.json", {"cell": cell.name, "error": f"{type(error).__name__}: {error}"[-4000:],
                                              "time": time.strftime("%F %T")})
            print(f"  {cell.name}: FAILED ({type(error).__name__}); see {out / 'failed.json'}", file=sys.stderr)
            continue
        print(f"  {cell.name}: done in {time.time() - started:.0f} s", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# mirror: K0-4's counts
# ---------------------------------------------------------------------------------------------

@contextlib.contextmanager
def llama_visibility() -> Iterator[None]:
    """E1's counts with llama.cpp's sliding window for the drafter's query at q: a key at j is seen if j < q and,
    in a sliding layer, q - j < W (``llama_hparams::is_masked_swa``, LLAMA_SWA_TYPE_STANDARD), i.e. the W - 1 keys
    before q, where Transformers' first cycle hands it W + 1 (``e1_train.visibility``)."""
    import torch

    from chat_vpa import e1_train

    original = e1_train.visibility

    def visibility(positions: torch.Tensor, keys: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
        j = torch.arange(keys, device=positions.device)
        q = positions[..., None]
        full = j < q
        sliding = full & (q - j < window)
        return full[:, None], sliding[:, None]

    e1_train.visibility = visibility
    try:
        yield
    finally:
        e1_train.visibility = original


@contextlib.contextmanager
def output_inputs(rule: str | None) -> Iterator[None]:
    """The drafter's output layer takes its input as the engine hands it to the table's type. E1's ``choice_hits``
    computes that layer as a product with the table (``drafter_choices``), not by calling the module, so the hooks
    of ``engine_inputs`` do not reach it; this wraps ``drafter_choices`` for the duration."""
    from chat_vpa import e1_train
    from chat_vpa.e2_qat_quant import quantize_input

    original = e1_train.drafter_choices

    def choices(drafter: Any, hidden: Any, targets: Any, chunk: int, clusters: Any = None) -> Any:
        return original(drafter, quantize_input(hidden, rule), targets, chunk, clusters)

    e1_train.drafter_choices = choices
    try:
        yield
    finally:
        e1_train.drafter_choices = original


def engine_walk(hits: Sequence[Sequence[bool]], g: int, budget: int, stopped: bool) -> tuple[int, int]:
    """Verification steps and accepted drafts of llama.cpp's server along one response, from the drafter's hits
    (``hits[i][k]``: the draft at depth k + 1 from the i-th drafted position is the response's token; E1's
    ``choice_hits``). A cycle that starts with ``n_gen`` tokens generated drafts min(G, ``budget`` - ``n_gen`` - 1)
    tokens (``server_slot::get_n_draft_max``); with none to draft it is a plain step, which adds one token and is
    no verification step. A response that a stop token ended may accept that token as a draft, its bonus token
    dropped (``process_token``); the counter keeps the drafts accepted after it, which the response does not show
    (at most G - 1 per response, not counted here). E1's ``tokens_per_cycle`` drafts G tokens to the end instead."""
    positions = len(hits)
    i = steps = accepted = 0
    while i < positions:
        draft = min(g, budget - (1 + i) - 1)
        if draft <= 0:
            i += 1
            continue
        a = 0
        while (a < draft and a < len(hits[i]) and hits[i][a]
               and (i + a + 1 < positions or (stopped and i + a + 1 <= positions))):
            a += 1
        steps += 1
        accepted += a
        i += a + 1
    return steps, accepted


def count_mirror(target: Any, drafter_dir: Path, examples: Sequence[dict[str, Any]], budget: int,
                 stopped: Sequence[bool], device: Any, batch_size: int, pad_id: int,
                 target_types: Mapping[str, str] | None, drafter_types: Mapping[str, str] | None,
                 realiser: Path | None = None) -> dict[str, Any]:
    """One drafter along the examples' responses on the mirror (module docstring): its hits at depths 1 .. 4 with
    the accepted prefix's keys and llama.cpp's sliding window, its choice the best token over the whole vocabulary
    (what llama.cpp drafts), then for each G E1's (cycles, tokens) and the engine's (steps, accepted drafts). With
    ``target_types`` and ``drafter_types`` every matrix of either takes its input as the CPU backend hands it to
    the type of its weight (and the drafter's output layer that of its table); without them, the weights alone.
    With ``realiser`` (a directory with E1's ``realiser.pt``) the drafter is a one-pass realiser's: its slots, all
    drafted by one call, take the depths' place (Stage 1's one-pass arm)."""
    import gc

    import torch
    from transformers import Gemma4AssistantForCausalLM

    from chat_vpa.e1_count import _is_out_of_memory
    from chat_vpa.e1_train import choice_hits, cluster_map, load_realiser, tokens_per_cycle
    from chat_vpa.e2_qat_quant import activation_rule, engine_inputs

    drafter = Gemma4AssistantForCausalLM.from_pretrained(str(drafter_dir), dtype=torch.float32).to(device).eval()
    module = load_realiser(Path(realiser), drafter).eval() if realiser is not None else None
    depths = module.slots if module is not None else max(LENGTHS)
    clusters = cluster_map(drafter)
    rule = activation_rule(drafter_types["lm_head"]) if drafter_types and "lm_head" in drafter_types else None
    size = batch_size
    while True:
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(llama_visibility())
                stack.enter_context(output_inputs(rule))
                seen_target = stack.enter_context(engine_inputs(target, target_types)) if target_types else {}
                seen_drafter = stack.enter_context(engine_inputs(drafter, drafter_types)) if drafter_types else {}
                _, hits, sums = choice_hits(target, drafter, module, depths, examples, size, pad_id, device,
                                            1_024, clusters)
                inputs = {"target": dict(seen_target), "drafter": dict(seen_drafter), "output": rule}
            break
        except Exception as error:                              # noqa: BLE001 - only out-of-memory is retried
            if not _is_out_of_memory(error) or size == 1:
                raise
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        size = max(1, size // 2)
    del drafter, module
    gc.collect()
    per_prompt = []
    for example, h, stop in zip(examples, hits, stopped, strict=True):
        per_prompt.append({"id": example["id"],
                           "e1": {str(g): list(tokens_per_cycle(h, g)) for g in LENGTHS},
                           "walk": {str(g): list(engine_walk(h, g, budget, stop)) for g in LENGTHS}})
    return {"per_prompt": per_prompt, "batch_size": size, "inputs": inputs,
            "hit_rate": [sums["overall"][k] / sums["n"][k] if sums["n"][k] else None for k in range(depths)]}


def mirror(args: argparse.Namespace) -> dict[str, Any]:
    """K0-4's counts (module docstring): the mirror of the ``qat`` file and both T5 drafters mirrored from their
    files, each counted along the outputs of its engine cell at G = 4, with the CPU backend's activations
    (registered) and with the weights alone (described)."""
    import torch

    from chat_vpa.device import resolve_device
    from chat_vpa.e1_common import environment, load_target
    from chat_vpa.e1_train import prepare
    from chat_vpa.e2_qat_engine import read_records
    from chat_vpa.e2_qat_gguf import engine_types, mirror_drafter, mirror_weights

    run_dir = Path(args.run)
    model_info = json.loads((run_dir / "models.json").read_text())
    rows = {p["id"]: p for p in read_prompt_file(run_dir / "prompts.jsonl")}
    device = resolve_device(args.device)
    target, tokenizer = load_target(model_info["hf_target"], "fp32", torch.device("cpu"))
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    report = mirror_weights(target, model_info["targets"]["qat"])
    target = target.to(device)
    target_types = engine_types(target, report)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out: dict[str, Any] = {"target": {k: v for k, v in report.items() if k != "mapped"},
                           "target_tensors": len(report["mapped"]),
                           "target_lowest_cosine": min((r["cosine"] for r in report["mapped"]
                                                        if r["cosine"] is not None), default=None),
                           "target_types": sorted(set(target_types.values())),
                           "environment": environment(device, "fp32"), "counts": {}}
    for side, label in (("gpu", "qat-t5"), ("gpu", "float-t5"), ("cpu", "qat-t5")):
        cell = run_dir / "cells" / side / f"{label}-g{GATE_G}"
        if not (cell / ".done").exists():
            out["counts"][f"{side}/{label}"] = {"not_run": f"{cell.relative_to(run_dir)} is not done"}
            continue
        drafter_dir = run_dir / "mirror" / "drafters" / label
        if not (drafter_dir / "mirror.json").exists():
            mirror_drafter(model_info["drafters"][label]["hf"], model_info["drafters"][label]["gguf"], drafter_dir)
        drafter_types = json.loads((drafter_dir / "mirror.json").read_text())["engine_types"]
        budget = json.loads((cell / "cell.json").read_text())["n_predict"]
        records = list(read_records(cell))
        examples, dropped = prepare([{"id": r["id"], "prompt_ids": rows[r["id"]]["ids"], "response_ids": r["tokens"],
                                      "stop_id": None} for r in records])
        kept = {e["id"] for e in examples}
        stopped = [r.get("stop_type") == "eos" for r in records if r["id"] in kept]
        entry: dict[str, Any] = {"cell": str(cell.relative_to(run_dir)), "budget": budget, "prompts": len(examples),
                                 "dropped": dropped, "drafter_types": sorted(set(drafter_types.values()))}
        modes = [("engine", (target_types, drafter_types))]
        if (side, label) == ("gpu", "qat-t5"):                   # described for one drafter: what the inputs do
            modes.append(("weights", (None, None)))
        for mode, types in modes:
            entry[mode] = count_mirror(target, drafter_dir, examples, budget, stopped, device, args.batch_size,
                                       pad_id, *types)
        out["counts"][f"{side}/{label}"] = entry
        walks = entry["engine"]["per_prompt"]
        print(f"  mirror {side}/{label}: accepted drafts per step " + ", ".join(
            f"G={g} {sum(w['walk'][str(g)][1] for w in walks) / max(1, sum(w['walk'][str(g)][0] for w in walks)):.3f}"
            for g in LENGTHS), file=sys.stderr, flush=True)
    _write_json(run_dir / "mirror.json", out)
    return out


# ---------------------------------------------------------------------------------------------
# read: the rules
# ---------------------------------------------------------------------------------------------

def _bootstrap(vectors: Sequence[Sequence[float]], statistic: Any) -> dict[str, float]:
    from chat_vpa.e0_report import paired_bootstrap

    point, low, high = paired_bootstrap(vectors, statistic, RESAMPLES, SEED)
    return {"point": point, "low": low, "high": high}


def _ratio_of_rates(a: Any, b: Any, c: Any, d: Any) -> Any:
    return (a / b) / (c / d)


def _ratio_of_accepts(a: Any, b: Any, c: Any, d: Any) -> Any:
    """(a / b) over (c / d): accepted drafts per cycle of one over another's."""
    return (a / b) / (c / d)


def cell_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A cell's totals: tokens after the first and their milliseconds (the rate is a ratio of sums), accepted
    drafts and verification steps (tokens per cycle = 1 + accepted / steps, llama.cpp's mean length), the
    drafter's time and calls, the stops; and the same per language."""

    def totals(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        tokens = sum(max(int(r["predicted_n"]) - 1, 0) for r in rows)
        ms = sum(float(r["predicted_ms"]) for r in rows)
        accepted = sum(int(r["draft_accepted"]) for r in rows)
        steps = sum(int(r["verify_steps"]) for r in rows)
        drafter_ms = sum(float(r.get("drafter_ms") or 0.0) for r in rows)
        drafter_tokens = sum(int(r.get("drafter_tokens") or 0) for r in rows)
        stops: dict[str, int] = {}
        for r in rows:
            stops[str(r.get("stop_type"))] = stops.get(str(r.get("stop_type")), 0) + 1
        return {"prompts": len(rows), "tokens": tokens, "ms": ms,
                "rate": tokens / ms * 1000.0 if ms > 0 else None,
                "accepted": accepted, "steps": steps, "drafted": sum(int(r["draft_n"]) for r in rows),
                "tokens_per_cycle": 1.0 + accepted / steps if steps else None,
                "drafter_ms": drafter_ms, "drafter_tokens": drafter_tokens,
                "drafter_share": drafter_ms / ms if ms > 0 and drafter_tokens else None,
                "drafter_ms_per_call": drafter_ms / drafter_tokens if drafter_tokens else None,
                "mean_length": sum(int(r["predicted_n"]) for r in rows) / len(rows) if rows else None,
                "stops": stops}

    out = totals(records)
    out["by_language"] = {lang: totals([r for r in records if r.get("lang") == lang])
                          for lang in sorted({str(r.get("lang")) for r in records})}
    return out


def exactness(cell: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Token identity of a cell's outputs with the plain run's, prompt by prompt (the stop token included): how
    many prompts are identical and, for the others, where the two first part."""
    ref = {r["id"]: r["tokens"] for r in reference}
    partings = []
    compared = identical = 0
    for r in cell:
        if r["id"] not in ref:
            continue
        compared += 1
        a, b = r["tokens"], ref[r["id"]]
        if a == b:
            identical += 1
            continue
        at = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
        partings.append({"id": r["id"], "at": at, "cell_length": len(a), "plain_length": len(b)})
    return {"prompts": compared, "identical": identical, "partings": partings}


def _paired(cell: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]
            ) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    ref = {r["id"]: r for r in reference}
    pairs = [(r, ref[r["id"]]) for r in cell if r["id"] in ref]
    return [a for a, _ in pairs], [b for _, b in pairs]


def speedup(cell: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]) -> dict[str, float] | None:
    """The cell's rate over the plain run's on the same prompts (ratios of sums), with the paired bootstrap."""
    a, b = _paired(cell, reference)
    if not a:
        return None
    return _bootstrap([[max(int(r["predicted_n"]) - 1, 0) for r in a], [float(r["predicted_ms"]) for r in a],
                       [max(int(r["predicted_n"]) - 1, 0) for r in b], [float(r["predicted_ms"]) for r in b]],
                      _ratio_of_rates)


def _records(run_dir: Path, name: str) -> list[dict[str, Any]] | None:
    from chat_vpa.e2_qat_engine import read_records

    path = run_dir / "cells" / name
    return list(read_records(path)) if (path / ".done").exists() else None


def _state(run_dir: Path, name: str) -> str:
    path = run_dir / "cells" / name
    if (path / ".done").exists():
        return "done"
    if (path / "failed.json").exists():
        return "failed: " + json.loads((path / "failed.json").read_text())["error"].splitlines()[0][:160]
    return "not run"


def read_stage0(run_dir: Path) -> dict[str, Any]:
    """Stage 0 read by its rules (docs/e2_qat.md, Section 4.3)."""
    run_dir = Path(run_dir)
    model_info = json.loads((run_dir / "models.json").read_text()) if (run_dir / "models.json").exists() else {}
    cells: dict[str, Any] = {}
    for cell in CELLS:
        records = _records(run_dir, cell.name)
        entry: dict[str, Any] = {**asdict(cell), "state": _state(run_dir, cell.name)}
        if records is not None:
            entry["summary"] = cell_summary(records)
        cells[cell.name] = entry
    out: dict[str, Any] = {"cells": cells, "devices": {}, "models": model_info.get("inventory"),
                           "repos": {k: {x: v.get(x) for x in ("repo", "found", "sha")}
                                     for k, v in model_info.get("repos", {}).items()},
                           "dry_run": model_info.get("dry_run", False),
                           "qat_file_against_its_checkpoint": _checkpoint_line(model_info)}
    for device in ("gpu", "cpu"):
        plain = _records(run_dir, f"{device}/plain-1")
        d: dict[str, Any] = {"plain": None, "matched": {}, "k01": None, "k02": None, "k03": None}
        if plain is not None:
            s = cell_summary(plain)
            d["plain"] = {"rate": s["rate"], "ms_per_token": s["ms"] / s["tokens"] if s["tokens"] else None,
                          "prompts": s["prompts"], "mean_length": s["mean_length"]}
        matched_states = []
        for g in LENGTHS:
            name = f"{device}/qat-t5-g{g}"
            records = _records(run_dir, name)
            matched_states.append(cells[name]["state"])
            if records is None or plain is None:
                continue
            s = cell_summary(records)
            speed = speedup(records, plain)
            tau = s["tokens_per_cycle"]
            row: dict[str, Any] = {"tokens_per_cycle": tau, "speedup": speed, "drafter_share": s["drafter_share"]}
            if tau and speed and speed["point"]:
                cost = tau / speed["point"]
                ms_plain = d["plain"]["ms_per_token"]
                call = (s["drafter_ms_per_call"] / ms_plain) if s["drafter_ms_per_call"] and ms_plain else None
                row.update({"cycle_cost": cost, "bar_15": K02_SPEED * cost, "bar_20": 2.0 * cost,
                            "k02_ratio": K02_SPEED / speed["point"], "ratio_20": 2.0 / speed["point"],
                            "drafter_call_cost": call,
                            "one_pass_cost": cost - (g - 1) * call if call is not None else None})
                if row["one_pass_cost"] is not None:
                    row["one_pass_bar_15"] = K02_SPEED * row["one_pass_cost"]
            row["exact"] = exactness(records, plain)
            row["by_language"] = {lang: {"tokens_per_cycle": v["tokens_per_cycle"]}
                                  for lang, v in s["by_language"].items()}
            d["matched"][str(g)] = row
        ran = [g for g in LENGTHS if str(g) in d["matched"] and cells[f"{device}/qat-t5-g{g}"]["summary"]["drafted"]]
        d["k01"] = {"holds": len(ran) == len(LENGTHS), "states": matched_states,
                    "reading": ("draft-mtp runs Google's matched drafter on the Q4_0 file at every G"
                                if len(ran) == len(LENGTHS) else
                                "draft-mtp did not run at every G: " + "; ".join(
                                    f"G={g}: {st}" for g, st in zip(LENGTHS, matched_states, strict=True)))}
        ratios = {g: r["k02_ratio"] for g, r in d["matched"].items() if "k02_ratio" in r}
        drift = None
        if device == "gpu":
            second = _records(run_dir, "gpu/plain-2")
            if second is not None and plain is not None:
                drift = speedup(second, plain)
        d["drift"] = drift
        drifted = drift is not None and abs(drift["point"] - 1.0) > DRIFT
        if ratios and not drifted:
            best = min(ratios, key=lambda g: ratios[g])
            d["k02"] = {"holds": ratios[best] <= K02_RATIO, "best_g": int(best), "ratio": ratios[best],
                        "ratios": ratios}
        elif ratios:
            d["k02"] = {"holds": None, "reading": f"not read: plain-2 over plain-1 is {drift['point']:.3f}, outside "
                                                  f"1 +- {DRIFT}", "ratios": ratios}
        # Exactness of every drafter cell against the plain run of its own target on its prompts (described);
        # K0-3 reads the deployed configuration: Google's Q4_0 file with the matched drafter at T5, G = 1 .. 4.
        references = {"qat": f"{device}/plain-1", "q4km": f"{device}/q4km-plain", "bf16": f"{device}/bf16-plain"}
        checks = {}
        for name, c in cells.items():
            if c["device"] != device or not c["drafter"] or c["synth"] or "summary" not in c:
                continue
            reference = _records(run_dir, references[c["target"]])
            if reference is not None:
                checks[name] = {"against": references[c["target"]],
                                **exactness(_records(run_dir, name) or [], reference)}
        d["exactness"] = checks
        registered = [checks[f"{device}/qat-t5-g{g}"] for g in LENGTHS if f"{device}/qat-t5-g{g}" in checks]
        if registered:
            d["k03"] = {"holds": (len(registered) == len(LENGTHS)
                                  and all(x["identical"] == x["prompts"] for x in registered)),
                        "cells": len(registered), "identical_prompts": sum(x["identical"] for x in registered),
                        "prompts": sum(x["prompts"] for x in registered)}
        if device == "gpu" and plain is not None and _records(run_dir, "gpu/plain-2") is not None:
            d["plain_repeat_exact"] = exactness(_records(run_dir, "gpu/plain-2") or [], plain)
        d["synthetic"] = _synthetic(run_dir, device, plain, d["matched"])
        out["devices"][device] = d
    out["q3"] = _q3(run_dir)
    out["k04"] = _k04(run_dir)
    out["gates"] = _gates(out)
    return out


def _checkpoint_line(model_info: Mapping[str, Any]) -> dict[str, Any] | None:
    check = model_info.get("qat_file_against_its_checkpoint")
    if not check:
        return None
    worst = min((t["cosine"] for t in check["tensors"] if t["cosine"] is not None), default=None)
    return {"equal_share": check["equal_share"], "blocks": check["blocks"], "lowest_cosine": worst,
            "tensors": len(check["tensors"]), "missing": len(check["missing"])}


def _synthetic(run_dir: Path, device: str, plain: Sequence[Mapping[str, Any]] | None,
               matched: Mapping[str, Any]) -> dict[str, Any]:
    """Each synthetic cell's cycle cost (tokens per cycle over speed-up) beside the real one's at the same G."""
    out: dict[str, Any] = {}
    if plain is None:
        return out
    for g in LENGTHS:
        for mode in ("accept", "reject"):
            records = _records(run_dir, f"{device}/synth-{mode}-g{g}")
            if records is None:
                continue
            s = cell_summary(records)
            speed = speedup(records, plain)
            if not speed or not s["tokens_per_cycle"]:
                continue
            cost = s["tokens_per_cycle"] / speed["point"]
            real = matched.get(str(g), {}).get("cycle_cost")
            out[f"{mode}-g{g}"] = {"tokens_per_cycle": s["tokens_per_cycle"], "speedup": speed["point"],
                                   "cycle_cost": cost, "against_real": cost / real if real else None}
    return out


def _accept_vectors(records: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
    return [float(r["draft_accepted"]) for r in records], [float(r["verify_steps"]) for r in records]


def _kappa(run_dir: Path, later: str, earlier: str) -> dict[str, Any] | None:
    """Accepted drafts per cycle of cell ``later`` over cell ``earlier`` on their common prompts, with the paired
    bootstrap, and per language (points)."""
    a, b = _records(run_dir, later), _records(run_dir, earlier)
    if a is None or b is None:
        return None
    a, b = _paired(a, b)
    if not a:
        return None
    acc_a, steps_a = _accept_vectors(a)
    acc_b, steps_b = _accept_vectors(b)
    if sum(acc_b) == 0:
        return {"point": None, "reading": f"{earlier} accepts nothing"}
    out = _bootstrap([acc_a, steps_a, acc_b, steps_b], _ratio_of_accepts)
    by_language = {}
    for lang in sorted({str(r.get("lang")) for r in a}):
        x = [i for i, r in enumerate(a) if r.get("lang") == lang]
        sa, ta = sum(acc_a[i] for i in x), sum(steps_a[i] for i in x)
        sb, tb = sum(acc_b[i] for i in x), sum(steps_b[i] for i in x)
        by_language[lang] = (sa / ta) / (sb / tb) if ta and tb and sb else None
    return {**out, "by_language": by_language, "prompts": len(a)}


def _q3(run_dir: Path) -> dict[str, Any]:
    """The size of Q3 (Section 4.3): on the L4 and the Q4_0 file, the float drafter's accepted drafts per cycle
    over the matched one's at T5's precision, read at G = GATE_G; the rest described."""
    out: dict[str, Any] = {"by_g": {}}
    for g in LENGTHS:
        out["by_g"][str(g)] = _kappa(run_dir, f"gpu/float-t5-g{g}", f"gpu/qat-t5-g{g}")
    registered = out["by_g"].get(str(GATE_G))
    if registered and registered.get("point") is not None:
        k = registered["point"]
        out["reading"] = ("big" if k <= Q3_BIG else "small" if k >= Q3_SMALL else "between")
        out["kappa"] = k
    else:
        out["reading"] = "not read"
    out["f16"] = _kappa(run_dir, f"gpu/float-f16-g{GATE_G}", f"gpu/qat-f16-g{GATE_G}")
    out["float_target"] = _kappa(run_dir, f"gpu/bf16-qat-f16-g{GATE_G}", f"gpu/bf16-float-f16-g{GATE_G}")
    out["q4km"] = _kappa(run_dir, f"gpu/q4km-float-f16-g{GATE_G}", f"gpu/q4km-qat-f16-g{GATE_G}")
    taus = {}
    for name in (f"gpu/qat-f16-g{GATE_G}", f"gpu/float-f16-g{GATE_G}", f"gpu/bf16-qat-f16-g{GATE_G}",
                 f"gpu/bf16-float-f16-g{GATE_G}", f"gpu/q4km-qat-f16-g{GATE_G}", f"gpu/q4km-float-f16-g{GATE_G}"):
        records = _records(run_dir, name)
        if records is not None:
            taus[name] = cell_summary(records)["tokens_per_cycle"]
    out["tokens_per_cycle"] = taus
    return out


def _k04(run_dir: Path) -> dict[str, Any]:
    """K0-4: along the same responses, the mirror's accepted drafts per verification step (``engine_walk``) over
    the engine's counters (``draft_n_accepted`` over ``spec_decode_num_drafts_total``), with the paired bootstrap
    over prompts. Registered: both T5 drafters on the L4 at G = GATE_G with the engine's activations, each inside
    [K04_LOW, K04_HIGH] on the point value. Described: the other G (on the prompts whose response at that G is the
    G = GATE_G cell's, along which the mirror counted), the CPU, the weights alone, and E1's tokens per cycle."""
    path = run_dir / "mirror.json"
    if not path.exists():
        return {"holds": None, "reading": "not read: the mirror has not run", "by_drafter": {}}
    counts = json.loads(path.read_text())["counts"]
    out: dict[str, Any] = {"by_drafter": {}}
    verdicts = []
    for key, entry in counts.items():
        side, label = key.split("/")
        if "engine" not in entry:
            out["by_drafter"][key] = {"reading": entry.get("not_run", "not counted")}
            if side == "gpu":
                verdicts.append(None)
            continue
        counted_on = {r["id"]: r["tokens"] for r in _records(run_dir, f"{side}/{label}-g{GATE_G}") or []}
        rows: dict[str, Any] = {}
        for g in LENGTHS:
            records = _records(run_dir, f"{side}/{label}-g{g}")
            if records is None:
                continue
            by_id = {r["id"]: r for r in records if counted_on.get(r["id"]) == r["tokens"]}
            for mode in ("engine", "weights"):
                if mode not in entry:
                    continue
                walks = [w for w in entry[mode]["per_prompt"] if w["id"] in by_id]
                if not walks:
                    continue
                steps_m = [float(w["walk"][str(g)][0]) for w in walks]
                acc_m = [float(w["walk"][str(g)][1]) for w in walks]
                cycles_e1 = sum(w["e1"][str(g)][0] for w in walks)
                tokens_e1 = sum(w["e1"][str(g)][1] for w in walks)
                acc_e = [float(by_id[w["id"]]["draft_accepted"]) for w in walks]
                steps_e = [float(by_id[w["id"]]["verify_steps"]) for w in walks]
                cell: dict[str, Any] = {
                    "prompts": len(walks),
                    "engine": sum(acc_e) / sum(steps_e) if sum(steps_e) else None,
                    "mirror": sum(acc_m) / sum(steps_m) if sum(steps_m) else None,
                    "mirror_e1_tokens_per_cycle": tokens_e1 / cycles_e1 if cycles_e1 else None,
                    "steps": [sum(steps_m), sum(steps_e)]}
                if sum(acc_e) > 0 and sum(steps_m) > 0:
                    cell["parity"] = _bootstrap([acc_m, steps_m, acc_e, steps_e], _ratio_of_accepts)
                rows.setdefault(str(g), {})[mode] = cell
        out["by_drafter"][key] = rows
        if side == "gpu":
            registered = rows.get(str(GATE_G), {}).get("engine", {}).get("parity")
            verdicts.append(None if registered is None else K04_LOW <= registered["point"] <= K04_HIGH)
    if not verdicts or any(v is None for v in verdicts):
        out["holds"] = None
        out["reading"] = "not read: a drafter of the L4 was not counted, or its engine accepted nothing"
    else:
        out["holds"] = all(verdicts)
    return out


def _gates(result: Mapping[str, Any]) -> dict[str, Any]:
    devices = result["devices"]

    def any_device(key: str) -> bool | None:
        values = [devices[d][key]["holds"] for d in devices if devices[d].get(key)]
        if any(v is True for v in values):
            return True
        if values and all(v is False for v in values):
            return False
        return None

    gates = {"K0-1": any_device("k01"), "K0-2": any_device("k02"), "K0-3": any_device("k03"),
             "K0-4": result["k04"]["holds"], "Q3": result["q3"]["reading"]}
    if gates["K0-1"] is False:
        verdict = "stop: llama.cpp's draft-mtp does not run Google's matched drafter on either device (K0-1)"
    elif gates["K0-2"] is False:
        verdict = ("stop: on neither device does 1.5x lie within 1.15 times the matched drafter's tokens per cycle "
                   "(K0-2); the author decides what follows")
    elif gates["K0-4"] is False:
        verdict = "stop: the mirror is not the engine (K0-4); Stage 1 would train on the wrong target"
    elif None in (gates["K0-1"], gates["K0-2"], gates["K0-3"], gates["K0-4"]):
        verdict = "incomplete: a gate could not be read (see its line)"
    else:
        verdict = ("go: Stage 1's registration may be drafted" if gates["K0-3"] else
                   "go, but no device configuration is token-identical (K0-3): every speed-up is labelled not lossless")
    gates["verdict"] = verdict
    return gates


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------

def _f(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{digits}f}"


def _interval(x: Mapping[str, Any] | None, digits: int = 3) -> str:
    if not x or x.get("point") is None:
        return "--"
    return f"{_f(x['point'], digits)} [{_f(x.get('low'), digits)}, {_f(x.get('high'), digits)}]"


def render(result: Mapping[str, Any], run_dir: Path) -> str:
    """Stage 0 as markdown: what the author pastes back. Every number is *measured* by the run named, *counted*
    on the mirror, or *predicted* by the cost model of Section 4.3 (the one-pass cost), and says which."""
    gates = result["gates"]
    dry = " (DRY RUN on tiny stand-ins: no number here is about Gemma 4)" if result.get("dry_run") else ""
    lines = [f"# E2 Track 2, Stage 0 (docs/e2_qat.md, Section 4){dry}", "",
             f"Run: `{run_dir}`; llama.cpp {LLAMA_TAG} (`{LLAMA_COMMIT[:7]}`).", "",
             "## Gates", "",
             "| gate | holds | |", "|---|---|---|"]
    names = {"K0-1": "draft-mtp runs the matched drafter (some device)",
             "K0-2": "1.5x within 1.15 x the matched drafter's tokens per cycle (some device, G <= 4)",
             "K0-3": "the matched drafter at T5, G = 1 .. 4: token-identical to the plain run on every prompt "
                     "(some device)",
             "K0-4": f"mirror / engine accepted drafts per verification step in [{K04_LOW}, {K04_HIGH}] (both T5 "
                     f"drafters, L4, G = {GATE_G})",
             "Q3": f"float / matched accepted drafts per cycle at G = {GATE_G}: big <= {Q3_BIG}, small >= {Q3_SMALL}"}
    for key, text in names.items():
        value = gates[key]
        shown = {True: "yes", False: "**no**", None: "not read"}.get(value, str(value))
        lines.append(f"| {key} | {shown} | {text} |")
    lines += ["", f"**Stage 0 says:** {gates['verdict']}", ""]
    for device, d in result["devices"].items():
        label = "L4" if device == "gpu" else "server CPU"
        lines += [f"## {label} ({device})", ""]
        if d["plain"]:
            lines.append(f"Plain decoding of the Q4_0 file: {_f(d['plain']['rate'], 1)} tok/s, "
                         f"{_f(d['plain']['ms_per_token'], 2)} ms per token (*measured*, "
                         f"{d['plain']['prompts']} prompts, "
                         f"mean {_f(d['plain']['mean_length'], 0)} tokens).")
        if d.get("drift"):
            lines.append(f"Drift check, plain-2 over plain-1: {_interval(d['drift'])}.")
        others = {name: c["summary"]["rate"] for name, c in result["cells"].items()
                  if c["device"] == device and not c["drafter"] and "summary" in c and "plain-" not in name}
        if others:
            lines.append("Other targets, plain (half of the prompts): " + ", ".join(
                f"{name.split('/')[1]} {_f(rate, 1)} tok/s" for name, rate in others.items()) + ".")
        lines += ["", "Google's matched drafter (QAT assistant at T5's precision) on Google's Q4_0 file. Measured: "
                  "tokens per cycle (engine counters), speed-up over plain (paired bootstrap), drafter time share; "
                  "derived: cycle cost c = tokens per cycle / speed-up (plain steps), the bars 1.5 c and 2.0 c, "
                  "K0-2's ratio 1.5 / speed-up; *predicted*: a drafter call's cost in plain steps and the one-pass "
                  "cycle c - (G - 1) x call (one call that costs one sequential call).", "",
                  "| G | tokens/cycle | speed-up | exact | drafter share | c | bar 1.5x | bar 2.0x | K0-2 ratio | "
                  "call | one-pass c (pred.) | one-pass bar 1.5x |", "|" + "---|" * 12]
        for g, r in d["matched"].items():
            ex = r["exact"]
            lines.append(f"| {g} | {_f(r['tokens_per_cycle'])} | {_interval(r['speedup'])} | {ex['identical']}/"
                         f"{ex['prompts']} | {_f(r.get('drafter_share'))} | {_f(r.get('cycle_cost'))} | "
                         f"{_f(r.get('bar_15'))} | {_f(r.get('bar_20'))} | {_f(r.get('k02_ratio'))} | "
                         f"{_f(r.get('drafter_call_cost'))} | {_f(r.get('one_pass_cost'))} | "
                         f"{_f(r.get('one_pass_bar_15'))} |")
        k = d.get("k02")
        if k:
            lines.append("")
            lines.append(f"K0-2: best G = {k['best_g']}, ratio {_f(k['ratio'])} (holds if <= {K02_RATIO})"
                         if k.get("holds") is not None else f"K0-2: {k.get('reading')}")
        if d.get("k03"):
            k3 = d["k03"]
            lines.append(f"K0-3: {k3['identical_prompts']}/{k3['prompts']} prompt-runs identical over {k3['cells']} "
                         f"cells ({'exact' if k3['holds'] else 'not exact'}).")
            for name, x in d["exactness"].items():
                if x["partings"]:
                    first = ", ".join(f"{p['id']}@{p['at']}" for p in x["partings"][:4])
                    lines.append(f"- {name}: {x['prompts'] - x['identical']} parted ({first}"
                                 f"{', ...' if len(x['partings']) > 4 else ''})")
        if d.get("plain_repeat_exact"):
            x = d["plain_repeat_exact"]
            lines.append(f"Plain-2 (the prompts in reverse order) against plain-1: {x['identical']}/{x['prompts']} "
                         "identical" + ("." if x["identical"] == x["prompts"] else
                                        ": the reference depends on the server's history, so a parting of K0-3 on "
                                        "this device is not attributed to drafting alone."))
        if d.get("synthetic"):
            lines += ["", "Synthetic acceptance (every draft accepted, or none; output not valid): cycle cost beside "
                      "the real one at the same G.", "", "| cell | tokens/cycle | speed-up | c | c / real c |",
                      "|---|---|---|---|---|"]
            for key, s in d["synthetic"].items():
                lines.append(f"| {key} | {_f(s['tokens_per_cycle'])} | {_f(s['speedup'])} | {_f(s['cycle_cost'])} | "
                             f"{_f(s['against_real'])} |")
        lines.append("")
    q3 = result["q3"]
    lines += ["## Q3: the float drafter on the deployed Q4_0 file", "",
              f"Accepted drafts per cycle of Google's float assistant over its QAT assistant, both at T5's precision, "
              f"on the L4 (*measured*, paired bootstrap over prompts). Reading at G = {GATE_G}: **{q3['reading']}**.",
              "", "| G | float / matched | English | Korean |", "|---|---|---|---|"]
    for g, x in q3["by_g"].items():
        if x:
            by = x.get("by_language", {})
            lines.append(f"| {g} | {_interval(x)} | {_f(by.get('en'))} | {_f(by.get('ko'))} |")
    lines += ["", "Described: at F16 (half the prompts) "
              f"{_interval(q3.get('f16'))}; on the stock Q4_K_M file {_interval(q3.get('q4km'))}; on the BF16 file "
              f"the matched one over the float one {_interval(q3.get('float_target'))}. Tokens per cycle at G = "
              f"{GATE_G}: " + ", ".join(f"{k.split('/')[1]} {_f(v)}"
                                         for k, v in q3.get("tokens_per_cycle", {}).items()),
              ""]
    k4 = result["k04"]
    lines += ["## K0-4: the mirror against the engine", "",
              "Accepted drafts per verification step along the same responses: the engine's counters (*measured*) "
              "and the mirror's (*counted*: Transformers in float32 with the file's weights, the drafter's choice "
              "over the whole vocabulary, the accepted prefix's keys, llama.cpp's sliding window and draft length "
              "near the budget; *engine inputs*: every matrix's input as the CPU backend hands it to its type, "
              "registered; *weights*: none, described). Parity: the mirror's over the engine's (paired bootstrap).",
              "", "| drafter | G | prompts | engine | mirror (engine inputs) | parity | mirror (weights) | parity |",
              "|---|---|---|---|---|---|---|---|"]
    for key, rows in k4.get("by_drafter", {}).items():
        if "reading" in rows:
            lines.append(f"| {key} | -- | -- | {rows['reading']} | | | | |")
            continue
        for g, modes in rows.items():
            e, w = modes.get("engine", {}), modes.get("weights", {})
            lines.append(f"| {key} | {g} | {e.get('prompts', '--')} | {_f(e.get('engine'))} | {_f(e.get('mirror'))} | "
                         f"{_interval(e.get('parity'))} | {_f(w.get('mirror'))} | {_interval(w.get('parity'))} |")
    if k4.get("reading"):
        lines.append(f"\n{k4['reading']}")
    check = result.get("qat_file_against_its_checkpoint")
    lines += ["", "## Files", ""]
    if check:
        lines.append(f"Google's Q4_0 file against Q4_0 of its float QAT checkpoint: {check['equal_share']:.4f} of "
                     f"{check['blocks']} blocks identical, lowest cosine {_f(check['lowest_cosine'], 6)} "
                     f"({check['tensors']} tensors, {check['missing']} without a checkpoint tensor; described).")
    for key, repo in (result.get("repos") or {}).items():
        lines.append(f"- {key}: `{repo.get('repo')}` {'found' if repo.get('found') else 'NOT FOUND'}"
                     + (f" at `{str(repo.get('sha'))[:12]}`" if repo.get("sha") else ""))
    for label, info in (result.get("models") or {}).items():
        kinds = ", ".join(f"{k} {v['tensors']}" for k, v in sorted(info["types"].items()))
        lines.append(f"- `{label}`: {info['bytes'] / 2**20:.0f} MiB ({kinds})")
    lines += ["", "## Cells", "", "| cell | state | prompts | tokens/cycle | rate (tok/s) |", "|---|---|---|---|---|"]
    for name, c in result["cells"].items():
        s = c.get("summary") or {}
        lines.append(f"| {name} | {c['state']} | {s.get('prompts', '--')} | {_f(s.get('tokens_per_cycle'))} | "
                     f"{_f(s.get('rate'), 1)} |")
    return "\n".join(lines)


def show(run_dir: Path) -> str:
    report = Path(run_dir) / "stage0.md"
    if report.exists():
        return report.read_text()
    lines = [f"{run_dir}: stage0.md is not written yet; where the cells stand:"]
    for cell in CELLS:
        lines.append(f"  {cell.name}: {_state(Path(run_dir), cell.name)}")
    lines.append(f"  mirror: {'done' if (Path(run_dir) / 'mirror.json').exists() else 'not run'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 Track 2, Stage 0", epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("models", help="look up, download and convert the files; models.json")
    s.add_argument("--assets", type=Path, required=True)
    s.add_argument("--llama", type=Path, required=True, help="runs/assets/llama.cpp (src/, backend.json)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tiny", action="store_true", help="the dry run's stand-ins instead of the Hub's files")
    s.add_argument("--qat-weights", type=int, default=1, help="1: download the QAT checkpoint's float weights "
                                                               "(10.2 GB) and compare Google's file with them")
    s.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("prompts", help="the development pair as Stage 0's prompt file")
    s.add_argument("--assets", type=Path, required=True)
    s.add_argument("--models", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--count", type=int, default=PER_LANGUAGE)
    s = sub.add_parser("run", help="the cells of one device")
    s.add_argument("--device", choices=["gpu", "cpu"], required=True)
    s.add_argument("--backend", type=Path, required=True, help="runs/assets/llama.cpp/backend.json")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--context", type=int, default=4_096)
    s.add_argument("--n-predict", type=int, default=N_PREDICT)
    s.add_argument("--synth-predict", type=int, default=SYNTH_PREDICT)
    s.add_argument("--only", nargs="*", default=None, help="only the cells whose name contains one of these")
    s = sub.add_parser("mirror", help="K0-4's counts on the mirror")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--device", default="auto")
    s.add_argument("--batch-size", type=int, default=4)
    s = sub.add_parser("read", help="the rules; stage0.json and stage0.md")
    s.add_argument("--run", type=Path, required=True)
    s = sub.add_parser("show", help="stage0.md, or where the cells stand")
    s.add_argument("--run", type=Path, required=True)
    s = sub.add_parser("tiny", help="the dry run's stand-ins")
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "models":
        models(args)
    elif args.cmd == "prompts":
        rows = prompts(args)
        print(f"{args.out}: {len(rows)} prompts", file=sys.stderr)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "mirror":
        mirror(args)
    elif args.cmd == "read":
        result = read_stage0(args.run)
        _write_json(args.run / "stage0.json", result)
        text = render(result, args.run)
        (args.run / "stage0.md").write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "show":
        print(show(args.run))
    elif args.cmd == "tiny":
        print(json.dumps(build_tiny(args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
