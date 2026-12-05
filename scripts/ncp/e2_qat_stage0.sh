#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e2_qat_stage0.sh -- E2 Track 2's Stage 0 (docs/e2_qat.md, Section 4; T1 to T9 confirmed by the author on 5 December
# 2026): llama.cpp b13002 (e339c7d) on the L4 and on the CPU, with Google's Q4_0 file and its two assistants, before
# anything is trained. About 2 hours (predicted), plus the downloads and conversions the first time (about 30 min).
#
#   bash scripts/ncp/e2_qat_stage0.sh          start in tmux (session e2-qat) and return
#   bash scripts/ncp/e2_qat_stage0.sh run      the same in the foreground
#   bash scripts/ncp/e2_qat_stage0.sh show     the reading (what the author pastes back), or where the run stands
#   bash scripts/ncp/e2_qat_stage0.sh setup    only the first part (llama.cpp and gguf-py)
#   bash scripts/ncp/e2_qat_stage0.sh dry      in the foreground: setup (the one-time CUDA build included), then the
#                                              whole pipeline on tiny stand-ins (runs/e2-qat-dry; no model download):
#                                              the L4's cells with the GPU build, the CPU's with the CPU build, the
#                                              mirror on the CPU; it checks the code and the builds, and measures nothing
#
# Its parts (PARTS), in this order, each skipped once done (a cell that stops is run again whole):
#   setup    llama.cpp at b13002 under ASSETS/llama.cpp: the source (its converter), the release's CPU build, and a
#            GPU build (T8): compiled from the source with CUDA if nvcc is found (PATH, CUDA_HOME/bin or
#            /usr/local/cuda/bin; Unix Makefiles, sm_89 only, flash-attention kernels off, the CPU code for this
#            machine; about 10 minutes, once, log in ASSETS/llama.cpp/build-cuda.log), else the release's Vulkan
#            build on the NVIDIA driver; it stops if there is neither (GPU_BACKEND=none runs without the L4). Then
#            gguf-py from that source added to text-VPA's .venv with --no-deps (it pins nothing): with pip, or with
#            uv where the .venv has no pip
#   models   the Hub's repositories looked up (canonical id, commit, files), the downloads (E1's are reused as they
#            are), every LFS file's sha256 against the Hub's, the conversions (the float target to BF16 and Q4_K_M,
#            each assistant to F16 and T5), Google's Q4_0 file against its float QAT checkpoint (QAT_WEIGHTS=1,
#            10.2 GB more; skipped if it would leave less than 30 GiB free), the inventories: RUN/models.json
#   prompts  the development pair (T6): the first 32 prompts of IFEval and of IFEval-Ko, in the chat template
#   gpu      the L4's cells (docs/e2_qat.md, Section 4.2); about 70 min
#   cpu      the CPU's cells with THREADS threads; about 35 min
#   mirror   K0-4's counts on the mirror of Google's file (PyTorch, float32, on the L4); about 15 min
#   read     the gates K0-1 to K0-4 and the size of Q3: RUN/stage0.md
#
# Variables (defaults in brackets): RUN [runs/e2-qat/stage0]   ASSETS [runs/assets]   LLAMA [ASSETS/llama.cpp]
# PARTS ["setup models prompts gpu cpu mirror read"]   THREADS [4]   QAT_WEIGHTS [1]   GPU_BACKEND [auto: cuda if nvcc
# is found, else vulkan; or cuda, vulkan, none]   CUDA_HOME [/usr/local/cuda]   N_PREDICT [512]   SYNTH_PREDICT [256]
# SESSION [e2-qat]   HF_TOKEN, if the Hub asks for one. For the dry run: DRY [runs/e2-qat-dry]. Never shuts the
# server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="RUN ASSETS LLAMA PARTS THREADS QAT_WEIGHTS GPU_BACKEND CUDA_HOME N_PREDICT SYNTH_PREDICT SESSION NVIDIA_ICD"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
SESSION="${SESSION:-e2-qat}"
TAG="b13002"
COMMIT="e339c7d31d5c8eeba9d874277289071a4600c6f3"
RELEASES="https://github.com/ggml-org/llama.cpp/releases/download/$TAG"
NVIDIA_ICD="${NVIDIA_ICD:-/etc/vulkan/icd.d/nvidia_icd.json}"
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/e2-qat-dry}")"
  RUN="$DRY/stage0"
fi
RUN="$(runs_dir "${RUN:-runs/e2-qat/stage0}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
LLAMA="$(runs_dir "${LLAMA:-$ASSETS/llama.cpp}")"
PARTS="${PARTS:-setup models prompts gpu cpu mirror read}"
THREADS="${THREADS:-4}"
QAT_WEIGHTS="${QAT_WEIGHTS:-1}"
GPU_BACKEND="${GPU_BACKEND:-auto}"
N_PREDICT="${N_PREDICT:-512}"
SYNTH_PREDICT="${SYNTH_PREDICT:-256}"
IFEVAL_INPUT="$ASSETS/ifeval/instruction_following_eval/data/input_data.jsonl"
STAGE0=(-m chat_vpa.e2_qat_stage0)

online() {
  # Downloads only: the Hub's caches stay under runs/assets, pip keeps no cache.
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="$ASSETS/hub-cache" HF_XET_CACHE="$ASSETS/hub-cache/xet"
  export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_NO_CACHE=1
}

# fetch_release <dir> <asset>: one of the release's archives, extracted into LLAMA/<dir> (its top folder dropped).
fetch_release() {
  local dir="$1" asset="$2"
  if [[ -x "$LLAMA/$dir/llama-server" ]]; then
    return 0
  fi
  mkdir -p "$LLAMA/dl"
  if [[ ! -f "$LLAMA/dl/$asset" ]]; then
    log "downloading $asset"
    curl -fsSL --retry 3 -o "$LLAMA/dl/$asset.part" "$RELEASES/$asset" || { rm -f "$LLAMA/dl/$asset.part"; return 1; }
    mv "$LLAMA/dl/$asset.part" "$LLAMA/dl/$asset"
  fi
  rm -rf "$LLAMA/$dir.part"
  mkdir -p "$LLAMA/$dir.part"
  tar -xzf "$LLAMA/dl/$asset" -C "$LLAMA/$dir.part" --strip-components 1 || return 1
  rm -rf "${LLAMA:?}/$dir"
  mv "$LLAMA/$dir.part" "$LLAMA/$dir"
}

# version_of <dir>: the commit a build reports (llama-server --version).
version_of() {
  LD_LIBRARY_PATH="$1" "$1/llama-server" --version 2>&1 | sed -n 's/^version: //p' | head -n 1
}

# find_nvcc: the CUDA compiler, on PATH, under CUDA_HOME or under /usr/local/cuda (printed; nothing if none).
find_nvcc() {
  local candidate
  for candidate in "$(command -v nvcc || true)" "${CUDA_HOME:+$CUDA_HOME/bin/nvcc}" /usr/local/cuda/bin/nvcc; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

# cuda_build: llama.cpp compiled from the pinned source with CUDA for the L4 alone (sm_89, device code only), with
# Unix Makefiles (no ninja), the flash-attention kernels left out (every cell runs with -fa off; with them out, the
# build is much shorter and no context can choose them) and the CPU code compiled for this machine. It reports the
# release's version (build 13002, commit e339c7d31). GPU_DIR is set to its directory.
cuda_build() {
  local nvcc build="$LLAMA/build-cuda" blog="$LLAMA/build-cuda.log" tool started
  nvcc="$(find_nvcc)" || { log "no nvcc (PATH, CUDA_HOME/bin, /usr/local/cuda/bin)"; return 1; }
  for tool in cmake make g++; do
    command -v "$tool" >/dev/null || { log "nvcc is at $nvcc, but $tool is missing"; return 1; }
  done
  if [[ ! -x "$build/bin/llama-server" || ! -x "$build/bin/llama-quantize" ]]; then
    log "compiling llama.cpp $TAG with CUDA $("$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p') ($nvcc) for sm_89," \
      "$(nproc) jobs; about 10 minutes, once (log: $blog)"
    started=$SECONDS
    if ! PATH="$(dirname "$nvcc"):$PATH" CUDACXX="$nvcc" cmake -S "$LLAMA/src" -B "$build" -G "Unix Makefiles" \
          -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES=89-real \
          -DGGML_CUDA_FA=OFF -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
          -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_NUMBER="${TAG#b}" -DLLAMA_BUILD_COMMIT="${COMMIT:0:9}" \
          > "$blog" 2>&1 \
        || ! PATH="$(dirname "$nvcc"):$PATH" cmake --build "$build" --parallel "$(nproc)" \
          --target llama-server llama-quantize >> "$blog" 2>&1; then
      log "the CUDA build failed; the last lines of $blog:"
      tail -n 25 "$blog"
      return 1
    fi
    log "the CUDA build took $(( (SECONDS - started + 30) / 60 )) min"
  fi
  if ! LD_LIBRARY_PATH="$build/bin" "$build/bin/llama-server" --list-devices 2>&1 | grep -q "CUDA0"; then
    log "the CUDA build lists no CUDA device:"
    LD_LIBRARY_PATH="$build/bin" "$build/bin/llama-server" --list-devices 2>&1 | tail -n 8
    return 1
  fi
  GPU_DIR="$build/bin"
}

# vulkan_release: the release's Vulkan build, accepted only if it sees the L4 through the NVIDIA driver.
vulkan_release() {
  if [[ ! -f "$NVIDIA_ICD" ]]; then
    log "no NVIDIA Vulkan driver file at $NVIDIA_ICD"
    return 1
  fi
  if ! fetch_release vulkan "llama-$TAG-bin-ubuntu-vulkan-x64.tar.gz"; then
    log "the Vulkan build did not download"
    return 1
  fi
  local devices
  devices="$(VK_DRIVER_FILES="$NVIDIA_ICD" VK_ICD_FILENAMES="$NVIDIA_ICD" LD_LIBRARY_PATH="$LLAMA/vulkan" \
    "$LLAMA/vulkan/llama-server" --list-devices 2>&1 || true)"
  if ! grep -qi "nvidia" <<< "$devices"; then
    log "the Vulkan build sees no NVIDIA device:"
    tail -n 8 <<< "$devices"
    return 1
  fi
  GPU_DIR="$LLAMA/vulkan"
}

# venv_install <what...>: packages into text-VPA's .venv without their dependencies. That .venv was made by uv and has
# no pip on the server: pip where there is one, else uv (on PATH or in ~/.local/bin).
venv_install() {
  local uv
  if "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip install -q --no-deps "$@" || die "pip could not install $*"
    return 0
  fi
  uv="$(command -v uv || true)"
  if [[ -z "$uv" && -x "$HOME/.local/bin/uv" ]]; then uv="$HOME/.local/bin/uv"; fi
  [[ -n "$uv" ]] || die "$PY has no pip and uv is not found (PATH, ~/.local/bin): $* cannot be installed"
  log "  with $uv (the .venv has no pip)"
  "$uv" pip install -q --python "$PY" --no-deps "$@" || die "uv could not install $*"
}

# install_gguf: gguf-py from the pinned source into text-VPA's .venv, without its dependencies (T8), then any of its
# pure-Python dependencies that is missing (requests was, on the server, on 5 December 2026); numpy must be there.
install_gguf() {
  local want have module package missing=()
  want="$(sed -n 's/^version = "\(.*\)"/\1/p' "$LLAMA/src/gguf-py/pyproject.toml" | head -n 1)"
  have="$("$PY" -c 'import importlib.metadata as m; print(m.version("gguf"))' 2>/dev/null || true)"
  if [[ "$have" != "$want" ]]; then
    log "adding gguf $want (llama.cpp's gguf-py at $TAG, --no-deps: it pins nothing)" \
      "to $("$PY" -c 'import sys; print(sys.prefix)')"
    venv_install "$LLAMA/src/gguf-py"
  fi
  for module in requests:requests yaml:pyyaml tqdm:tqdm; do
    package="${module#*:}"
    "$PY" -c "import ${module%%:*}" 2>/dev/null || missing+=("$package")
  done
  if (( ${#missing[@]} )); then
    log "adding gguf-py's missing dependencies to the .venv: ${missing[*]} (tell the author)"
    if [[ " ${missing[*]} " == *" requests "* ]]; then
      missing+=(urllib3 idna certifi charset-normalizer)     # requests' own, if they are missing too
    fi
    venv_install "${missing[@]}"
  fi
}

setup() {
  online
  mkdir -p "$LLAMA"
  log "free space under runs/: $(df -h --output=avail "$ROOT/runs" | tail -n 1 | tr -d ' ')" \
    "(Stage 0 needs about 35 GB the first time, 25 without QAT_WEIGHTS)"
  if [[ ! -d "$LLAMA/src/.git" ]]; then
    log "llama.cpp $TAG: a shallow clone of the tag"
    rm -rf "$LLAMA/src"
    git -c advice.detachedHead=false clone -q --depth 1 --branch "$TAG" \
      https://github.com/ggml-org/llama.cpp.git "$LLAMA/src" \
      || die "could not clone llama.cpp $TAG"
  fi
  local head
  head="$(git -C "$LLAMA/src" rev-parse HEAD)"
  [[ "$head" == "$COMMIT" ]] || die "$LLAMA/src is at $head, not $COMMIT ($TAG)"
  fetch_release cpu "llama-$TAG-bin-ubuntu-x64.tar.gz" || die "the CPU build did not download"
  [[ "$(version_of "$LLAMA/cpu")" == *"commit ${COMMIT:0:9}"* ]] \
    || die "the CPU build reports '$(version_of "$LLAMA/cpu")', not commit ${COMMIT:0:9}"
  local gpu="none" gpu_dir=""
  GPU_DIR=""
  case "$GPU_BACKEND" in
    auto)   if find_nvcc >/dev/null; then
              if cuda_build; then gpu=cuda; fi              # nvcc is there: CUDA or nothing (no silent Vulkan)
            elif vulkan_release; then
              gpu=vulkan
            fi ;;
    cuda)   if cuda_build; then gpu=cuda; fi ;;
    vulkan) if vulkan_release; then gpu=vulkan; fi ;;
    none)   ;;
    *)      die "GPU_BACKEND must be auto, cuda, vulkan or none" ;;
  esac
  if [[ "$gpu" != none ]]; then
    gpu_dir="$GPU_DIR"
    # A build from the source reports the commit's first 7 digits unless told the release's (cuda_build tells it).
    [[ "$(version_of "$gpu_dir")" == *"commit ${COMMIT:0:7}"* ]] \
      || die "the $gpu build reports '$(version_of "$gpu_dir")', not commit ${COMMIT:0:9}"
    log "GPU: the $gpu build in $gpu_dir ($(version_of "$gpu_dir"))"
  elif [[ "$GPU_BACKEND" == none ]]; then
    log "GPU_BACKEND=none: no GPU build (the L4's cells, where K0-4 and Q3 are read, will not run)"
  else
    die "no GPU build (the lines above say why); Stage 0 reads K0-4 and Q3 on the L4. GPU_BACKEND=none runs without it"
  fi
  install_gguf
  "$PY" -c "import gguf, numpy, yaml, tqdm, requests, safetensors" \
    || die "gguf-py or one of its dependencies (numpy, pyyaml, tqdm, requests) or safetensors is missing in $PY"
  "$PY" "$LLAMA/src/convert_hf_to_gguf.py" --help >/dev/null || die "llama.cpp's converter does not start in $PY"
  "$PY" - "$LLAMA" "$gpu" "$gpu_dir" "$NVIDIA_ICD" <<'PYEOF' || die "could not write backend.json"
import hashlib, json, os, subprocess, sys
from pathlib import Path

llama, gpu, gpu_dir, icd = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]


def describe(directory, env):
    env = {**os.environ, **env, "LD_LIBRARY_PATH": str(directory)}

    def lines(*args):
        done = subprocess.run([str(Path(directory) / "llama-server"), *args], capture_output=True, text=True,
                              env=env, timeout=120)
        return [line.strip() for line in (done.stdout + done.stderr).splitlines() if line.strip()]

    version = [line for line in lines("--version") if line.startswith("version:")]
    return {"version": version[0].split(":", 1)[1].strip() if version else None,
            "devices": lines("--list-devices")[-6:]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


archives = {p.name: sha256(p) for p in sorted((llama / "dl").glob("*.tar.gz"))}
out = {"tag": "b13002", "commit": "e339c7d31d5c8eeba9d874277289071a4600c6f3", "archives": archives,
       "cpu": {"dir": str(llama / "cpu"), "gpu": False, "backend": "cpu", "env": {}, **describe(llama / "cpu", {})}}
if gpu != "none":
    env = {"VK_DRIVER_FILES": icd, "VK_ICD_FILENAMES": icd, "GGML_VK_VISIBLE_DEVICES": "0"} if gpu == "vulkan" else {}
    out["gpu"] = {"dir": gpu_dir, "gpu": True, "backend": gpu, "env": env, **describe(gpu_dir, env)}
(llama / "backend.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: (v if k in ("tag", "commit") else {"backend": v.get("backend"), "version": v.get("version"),
                                                             "devices": v.get("devices")}) for k, v in out.items()
                  if k != "archives"}, indent=2))
PYEOF
  log "llama.cpp ready under $LLAMA"
}

models() {
  if [[ -f "$RUN/models.json" ]] \
      && "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('inventory') else 1)" "$RUN/models.json"; then
    log "models: done ($RUN/models.json)"
    return 0
  fi
  ( online; "$PY" "${STAGE0[@]}" models --assets "$ASSETS" --llama "$LLAMA" --out "$RUN/models.json" \
      --qat-weights "$QAT_WEIGHTS" --threads "$THREADS" )
}

prompts() {
  if [[ -f "$RUN/prompts.jsonl" ]]; then
    log "prompts: done ($RUN/prompts.jsonl)"
    return 0
  fi
  if [[ ! -f "$IFEVAL_INPUT" ]]; then
    log "IFEval: a sparse checkout of google-research (as E1's setup makes it)"
    rm -rf "$ASSETS/ifeval"
    git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-research/google-research.git \
      "$ASSETS/ifeval" || die "could not fetch IFEval"
    git -C "$ASSETS/ifeval" sparse-checkout set instruction_following_eval || die "could not fetch IFEval"
  fi
  ( online; "$PY" "${STAGE0[@]}" prompts --assets "$ASSETS" --models "$RUN/models.json" --out "$RUN/prompts.jsonl" )
}

has_gpu() {
  "$PY" -c "import json, sys; sys.exit(0 if 'gpu' in json.load(open('$1')) else 1)"
}

cells() {
  local device="$1" backend="$2"; shift 2
  if [[ "$device" == gpu ]] && ! has_gpu "$backend"; then
    log "gpu: no GPU build in $backend (setup says why); the L4's cells are not run"
    return 0
  fi
  [[ "$device" != gpu ]] || check_gpu_free
  "$PY" "${STAGE0[@]}" run --device "$device" --backend "$backend" --run "$RUN" --threads "$THREADS" \
    --n-predict "$N_PREDICT" --synth-predict "$SYNTH_PREDICT" "$@"
}

mirror() {
  if [[ -f "$RUN/mirror.json" ]]; then
    log "mirror: done ($RUN/mirror.json)"
    return 0
  fi
  check_gpu_free
  "$PY" "${STAGE0[@]}" mirror --run "$RUN"
}

run_all() {
  mkdir -p "$RUN"
  check_python
  log "E2 Track 2, Stage 0: $RUN (parts: $PARTS)"
  local part
  for part in $PARTS; do
    log "== $part"
    case "$part" in
      setup)   setup ;;
      models)  models ;;
      prompts) prompts ;;
      gpu)     cells gpu "$LLAMA/backend.json" || log "gpu: stopped (the cells that finished are kept)" ;;
      cpu)     cells cpu "$LLAMA/backend.json" || log "cpu: stopped (the cells that finished are kept)" ;;
      mirror)  mirror || log "mirror: stopped (K0-4 is not read)" ;;
      read)    "$PY" "${STAGE0[@]}" read --run "$RUN" > /dev/null ;;
      *)       die "unknown part '$part'" ;;
    esac
  done
  log "Stage 0 finished: bash scripts/ncp/e2_qat_stage0.sh show"
}

# dry: the whole pipeline on tiny stand-ins (chat_vpa.e2_qat_stage0.build_tiny), with the CPU build standing in for
# the GPU build too, short responses, the mirror on the CPU. It needs setup's source and CPU build (it runs setup
# without a GPU build if they are missing).
dry() {
  check_python
  setup                                       # idempotent: what is in place is checked, not fetched or built again
  rm -rf "$DRY"
  mkdir -p "$RUN"
  "$PY" - "$LLAMA/backend.json" "$RUN/backend.json" <<'PYEOF'
import json, sys
backend = json.load(open(sys.argv[1]))
cpu = backend["cpu"]
gpu = backend.get("gpu") or {**cpu, "stands_in": "the CPU build in place of a GPU build (dry run, GPU_BACKEND=none)"}
json.dump({"cpu": cpu, "gpu": gpu}, open(sys.argv[2], "w"), indent=2)
print(f"dry run: the L4's cells with the {gpu['backend']} build, the CPU's with the cpu build")
PYEOF
  "$PY" "${STAGE0[@]}" models --tiny --assets "$DRY/assets" --llama "$LLAMA" --out "$RUN/models.json"
  "$PY" "${STAGE0[@]}" prompts --assets "$DRY/assets" --models "$RUN/models.json" --out "$RUN/prompts.jsonl"
  THREADS=2 N_PREDICT=96 SYNTH_PREDICT=48 cells gpu "$RUN/backend.json" --context 1024
  THREADS=2 N_PREDICT=96 SYNTH_PREDICT=48 cells cpu "$RUN/backend.json" --context 1024
  "$PY" "${STAGE0[@]}" mirror --run "$RUN" --device cpu
  "$PY" "${STAGE0[@]}" read --run "$RUN" > /dev/null
  "$PY" - "$RUN" <<'PYEOF'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
result = json.loads((run / "stage0.json").read_text())
failed = [name for name, cell in result["cells"].items() if cell["state"] != "done"]
gates = result["gates"]
print(f"dry run: {len(result['cells']) - len(failed)} of {len(result['cells'])} cells done; gates read: "
      + ", ".join(f"{k} {v}" for k, v in gates.items() if k != "verdict"))
if failed:
    sys.exit("dry run: cells not done: " + ", ".join(failed))
PYEOF
  log "dry run finished: $RUN/stage0.md (stand-ins: no number in it is about Gemma 4)"
}

show() {
  "$PY" "${STAGE0[@]}" show --run "$RUN"
  if [[ ! -f "$RUN/stage0.md" && -f "$RUN/stage0.log" ]]; then
    echo
    echo "last lines of $RUN/stage0.log:"
    tail -n 15 "$RUN/stage0.log"
  fi
}

case "$ACTION" in
  launch) check_gpu_free
          start_tmux "$SESSION" "$RUN/stage0.log" "bash scripts/ncp/e2_qat_stage0.sh run" ;;
  run)    run_all; show ;;
  setup)  check_python; setup ;;
  show)   show ;;
  dry)    dry ;;
  *)      die "usage: e2_qat_stage0.sh [launch|run|show|setup|dry]" ;;
esac
