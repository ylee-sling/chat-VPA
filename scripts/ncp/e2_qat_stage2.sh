#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e2_qat_stage2.sh -- E2 Track 2's Stage 2 (docs/e2_qat.md, Section 6; Stage 1 read and T4 closed on 6 December
# 2026). Arm B: a custom target (Google's QAT checkpoint after a LoRA SFT on Korean office tasks and replayed
# rollouts, merged, Q4_0 at the stock file's types), its format gate, its own rollouts, Stage 1's sequential arm
# continued on them against its mirror, the export, the cells on the L4 and the counts. Arm A: Stage 1's sequential
# arm on the sealed sets (No Robots, KITE, KoMT-Bench), once. Then the reading and the bundle for the author's
# machines (P1). About 8.5 hours on the L4 (predicted): the SFT 1 h, its merge and quantisation about half an hour,
# the format cells 10 minutes, the rollouts 1.5 h, the arm 2.5 h, Arm B's cells about 1 h, the counts half an hour,
# Arm A's cells about 1 h. No CPU cells (Stage 2's T3: the deployment targets are GPUs).
#
#   bash scripts/ncp/e2_qat_stage2.sh          start in tmux (session e2-qat2) and return
#   bash scripts/ncp/e2_qat_stage2.sh run      the same in the foreground
#   bash scripts/ncp/e2_qat_stage2.sh show     the reading and the bundle's commands (what the author pastes back),
#                                              or where the run stands
#   bash scripts/ncp/e2_qat_stage2.sh dry      in the foreground, on the CPU: the whole pipeline on tiny stand-ins
#                                              (runs/e2-qat-dry/stage2, on Stage 1's dry run, which it runs first if
#                                              it is missing; no download, no GPU; a few minutes): it checks the code,
#                                              and measures nothing
#
# Its parts (PARTS), in this order, each skipped once done (a part that stops keeps what it finished):
#   check     llama.cpp's GPU build (Stage 0's setup), Stage 0's and Stage 1's files, the base checkpoint, gguf-py,
#             and MIN_FREE_GB of free disk while the target is not yet written
#   prompts   Arm B's measurement prompts (64 office tasks, Stage 0's 64 development prompts) and the rollouts'
#   sft       the SFT data (office tasks and Stage 1's replayed rollouts), a timing run, the SFT for SFT_HOURS
#   merge     the adapter merged into a copy of the base checkpoint
#   quantize  the merged checkpoint converted and quantised at the stock file's types; B0 (a failure ends Arm B)
#   fmt       how much of the fine-tune reaches the custom file (described), plain decoding of the stock and the
#             custom file, then F (a failure ends Arm B before its rollouts)
#   rollouts  the custom file's own greedy rollouts for ROLLOUT_HOURS (fewer than MIN_TRAIN end Arm B)
#   train     Stage 2's arm: Stage 1's seq continued on them, a timing run of TIMING_STEPS, then ARM_HOURS
#   export    the arm to llama.cpp's F16 and T5 files, mirrored back, the trained forward pass checked against them
#   bcells    Arm B's cells on the L4: plain, Google's QAT and float assistants and the arm at G = 1 .. 4, plain again
#   count     the four drafters counted on the custom file's mirror (float32, on the L4)
#   sealed    Arm A: the sealed sets downloaded and opened, their prompt file, the cells on the L4
#   read      the readings: RUN/stage2.md
#   bundle    RUN/bundle: the files, the benchmark and the commands for macOS (Metal) and a PC (CUDA, Vulkan)
#
# Variables (defaults in brackets): RUN [runs/e2-qat/stage2]   STAGE0 [runs/e2-qat/stage0]   STAGE1 [runs/e2-qat/stage1]
# ASSETS [runs/assets]   LLAMA [ASSETS/llama.cpp]   PARTS [all of the above]   OFFICE_SFT [6000]   REPLAY [6000]
# SFT_HOURS [1]   SFT_TIMING [20]   MICRO_TOKENS [8192]   ROLLOUT_HOURS [1.5]   MIN_TRAIN [3000]   PARALLEL [32]
# SLOT_CONTEXT [3072]   N_PREDICT_ROLLOUT [1024]   ARM_HOURS [2.5]   TIMING_STEPS [30]   MAX_EPOCHS [4]
# MIN_FREE_GB [30]   SESSION [e2-qat2]   HF_TOKEN, if the Hub asks for one. For the dry run: DRY [runs/e2-qat-dry].
# Never shuts the server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="RUN STAGE0 STAGE1 ASSETS LLAMA PARTS OFFICE_SFT REPLAY SFT_HOURS SFT_TIMING MICRO_TOKENS ROLLOUT_HOURS \
MIN_TRAIN PARALLEL SLOT_CONTEXT N_PREDICT_ROLLOUT ARM_HOURS TIMING_STEPS MAX_EPOCHS MIN_FREE_GB SESSION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
SESSION="${SESSION:-e2-qat2}"
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/e2-qat-dry}")"
  RUN="$DRY/stage2"
  STAGE0="$DRY/stage0-for-stage1"
  STAGE1="$DRY/stage1"
fi
RUN="$(runs_dir "${RUN:-runs/e2-qat/stage2}")"
STAGE0="$(runs_dir "${STAGE0:-runs/e2-qat/stage0}")"
STAGE1="$(runs_dir "${STAGE1:-runs/e2-qat/stage1}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
LLAMA="$(runs_dir "${LLAMA:-$ASSETS/llama.cpp}")"
# The sealed sets' downloads. The dry run's stand-ins go to a directory of its own: its first version wrote them
# into the real one, beside E2's No Robots and in place of KITE and KoMT-Bench (docs/e2_qat.md, 6.11).
SEALED_ASSETS="$ASSETS"
if [[ "$ACTION" == dry ]]; then
  SEALED_ASSETS="$DRY/assets"
fi
PARTS="${PARTS:-check prompts sft merge quantize fmt rollouts train export bcells count sealed read bundle}"
OFFICE_SFT="${OFFICE_SFT:-6000}"
REPLAY="${REPLAY:-6000}"
SFT_HOURS="${SFT_HOURS:-1}"
SFT_TIMING="${SFT_TIMING:-20}"
MICRO_TOKENS="${MICRO_TOKENS:-8192}"
ROLLOUT_HOURS="${ROLLOUT_HOURS:-1.5}"
MIN_TRAIN="${MIN_TRAIN:-3000}"
PARALLEL="${PARALLEL:-32}"
SLOT_CONTEXT="${SLOT_CONTEXT:-3072}"
N_PREDICT_ROLLOUT="${N_PREDICT_ROLLOUT:-1024}"
ARM_HOURS="${ARM_HOURS:-2.5}"
TIMING_STEPS="${TIMING_STEPS:-30}"
MAX_EPOCHS="${MAX_EPOCHS:-4}"
MIN_FREE_GB="${MIN_FREE_GB:-30}"
BACKEND="$LLAMA/backend.json"
CUSTOM="$RUN/target/custom-Q4_0.gguf"
STAGE2=(-m chat_vpa.e2_qat_stage2)
TARGET=(-m chat_vpa.e2_qat_target)
ARM_B=1                          # 0 once a gate of Arm B (B0, F, the rollouts' minimum) has ended it

online() {
  # Downloads only: the Hub's caches stay under runs/assets.
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="$ASSETS/hub-cache" HF_XET_CACHE="$ASSETS/hub-cache/xet"
}

stage1_files() {
  local file
  for file in "$STAGE0/models.json" "$STAGE0/prompts.jsonl" "$STAGE1/stage1.json" "$STAGE1/prompts/train.jsonl" \
              "$STAGE1/prompts/heldout.jsonl" "$STAGE1/export/seq/seq-T5.gguf" "$STAGE1/export/seq/mirror/mirror.json" \
              "$STAGE1/train/seq/final/training.json"; do
    [[ -f "$file" ]] || die "$file is missing: Stage 1 has not finished (bash scripts/ncp/e2_qat_stage1.sh)"
  done
  compgen -G "$STAGE1/rollouts/train/chunk-*.jsonl" > /dev/null || die "Stage 1's rollouts are missing under $STAGE1/rollouts"
}

check() {
  [[ -f "$BACKEND" ]] || die "$BACKEND is missing: bash scripts/ncp/e2_qat_stage0.sh setup"
  "$PY" -c "import json, sys; sys.exit(0 if 'gpu' in json.load(open('$BACKEND')) else 1)" \
    || die "no GPU build in $BACKEND (Stage 0's setup builds it with CUDA 13.0's nvcc, /usr/local/cuda/bin)"
  "$PY" -c "import gguf, pyarrow, safetensors" \
    || die "gguf-py, pyarrow or safetensors is missing in $PY (Stage 0's setup adds gguf-py with uv)"
  stage1_files
  local base
  base="$("$PY" "${STAGE2[@]}" base --stage0 "$STAGE0")" || die "the base checkpoint is missing"
  log "base checkpoint: $base"
  # The merge and the conversion need MIN_FREE_GB; once the custom file is written, the rest needs about 8 GB.
  local free need="$MIN_FREE_GB"
  [[ -f "$CUSTOM" ]] && need=8
  free="$(df -BG --output=avail "$RUN" | tail -n 1 | tr -dc '0-9')"
  [[ "${free:-0}" -ge "$need" ]] || die "${free} GB free under $RUN; the parts left need about $need GB"
  log "free disk: ${free} GB (the parts left need about $need GB)"
}

prompts() {
  if [[ -f "$RUN/prompts/b.meta.json" ]]; then
    log "prompts: done ($RUN/prompts)"
    return 0
  fi
  "$PY" "${STAGE2[@]}" prompts --stage0 "$STAGE0" --stage1 "$STAGE1" --out "$RUN/prompts" "$@"
}

# The parts below are called as `part || ...` (arm_b), where bash ignores set -e inside a function: every command
# that can fail returns its status explicitly.

# sft [data options...]: the data, the timing run, the run (each resumes from its last.pt).
sft() {
  local base dir="$RUN/target/sft"
  if [[ -f "$dir/training.json" ]]; then
    log "sft: done ($dir/adapter.pt)"
    return 0
  fi
  base="$("$PY" "${STAGE2[@]}" base --stage0 "$STAGE0")" || return $?
  if [[ ! -f "$RUN/target/sft-data/data.json" ]]; then
    "$PY" "${TARGET[@]}" data --base "$base" --stage1 "$STAGE1" --out "$RUN/target/sft-data" --office "$OFFICE_SFT" \
      --replay "$REPLAY" "$@" || return $?
  fi
  check_gpu_free
  if [[ ! -f "$dir/timing/timing.json" ]]; then
    "$PY" "${TARGET[@]}" train --base "$base" --data "$RUN/target/sft-data" --run "$dir/timing" --timing "$SFT_TIMING" \
      --micro-tokens "$MICRO_TOKENS" ${SFT_EXTRA[@]+"${SFT_EXTRA[@]}"} || return $?
  fi
  "$PY" "${TARGET[@]}" train --base "$base" --data "$RUN/target/sft-data" --run "$dir" --timing-from "$dir/timing" \
    --hours "$SFT_HOURS" --micro-tokens "$MICRO_TOKENS" ${SFT_EXTRA[@]+"${SFT_EXTRA[@]}"} || return $?
  [[ -f "$dir/training.json" ]] || { log "the SFT stopped before its last step (run again to resume it)"; return 1; }
}

merge() {
  if [[ -f "$RUN/target/merged/merge.json" ]]; then
    log "merge: done"
    return 0
  fi
  local base
  base="$("$PY" "${STAGE2[@]}" base --stage0 "$STAGE0")" || return $?
  "$PY" "${TARGET[@]}" merge --base "$base" --run "$RUN/target/sft" --out "$RUN/target/merged"
}

# quantize [options...]: the custom file at the stock file's types (a custom file already written is kept, and a
# tensor that llama-quantize left in BF16 where the stock file holds F16 is cast in place); status 3 if B0 does not
# hold.
quantize() {
  if [[ ! -f "$RUN/target/custom-Q4_0-quantize.json" ]]; then
    local stock
    stock="$("$PY" -c "import json; print(json.load(open('$STAGE0/models.json'))['targets']['qat'])")" || return $?
    "$PY" "${TARGET[@]}" quantize --merged "$RUN/target/merged" --like "$stock" --llama "$LLAMA" --out "$CUSTOM" "$@" \
      || return $?
  fi
  "$PY" - "$RUN/target/custom-Q4_0-quantize.json" <<'PYEOF'
import json, sys
q = json.load(open(sys.argv[1]))
holds = q["types"]["same"] and q["blocks"]["equal_share"] == 1.0
print(f"B0: types as the stock file's {q['types']['same']}, Q4_0 blocks of the merged checkpoint "
      f"{q['blocks']['equal_share']}: {'holds' if holds else 'DOES NOT HOLD'}")
sys.exit(0 if holds else 3)
PYEOF
}

# cells <f|b|a> [options...]
cells() {
  local plan="$1"; shift
  check_gpu_free
  "$PY" "${STAGE2[@]}" cells --run "$RUN" --stage0 "$STAGE0" --stage1 "$STAGE1" --plan "$plan" --backend "$BACKEND" "$@"
}

# fmt [cell options...]: how much of the fine-tune reaches the custom file (CPU; described: a failure is logged and F
# goes on), plan f, then F; status 3 if F does not hold.
fmt() {
  if [[ ! -f "$RUN/target/survival.json" ]]; then
    local base stock
    base="$("$PY" "${STAGE2[@]}" base --stage0 "$STAGE0")" || return $?
    stock="$("$PY" -c "import json; print(json.load(open('$STAGE0/models.json'))['targets']['qat'])")" || return $?
    "$PY" "${TARGET[@]}" survival --base "$base" --run "$RUN/target/sft" --custom "$CUSTOM" --stock "$stock" \
      --out "$RUN/target/survival.json" || log "survival: failed (described only; F goes on)"
  fi
  cells f "$@" || return $?
  "$PY" "${STAGE2[@]}" fmt --run "$RUN" --stage0 "$STAGE0" ${FMT_EXTRA[@]+"${FMT_EXTRA[@]}"}
}

rollouts() {
  if [[ -f "$RUN/rollouts/gate.json" ]]; then
    "$PY" -c "import json, sys; g = json.load(open('$RUN/rollouts/gate.json')); print(f\"rollouts: done, {g['written']} training rollouts\"); sys.exit(0 if g['holds'] else 3)" \
      || return 3
    return 0
  fi
  check_gpu_free
  "$PY" -m chat_vpa.e2_qat_rollouts write --prompts "$RUN/prompts/rollouts" --models "$STAGE0/models.json" \
    --target "$CUSTOM" --backend "$BACKEND" --device gpu --out "$RUN/rollouts" "$@"
}

# train [train options...]: Stage 2's arm, from Stage 1's sequential arm (each run resumes from its last.pt).
train() {
  local dir="$RUN/train/seq2"
  if [[ -f "$dir/final/training.json" ]]; then
    log "train: done ($dir/final)"
    return 0
  fi
  check_gpu_free
  local common=(--arm seq --stage0 "$STAGE0" --rollouts "$RUN/rollouts" --init "$STAGE1/train/seq/final"
                --init-mirror "$STAGE1/export/seq/mirror" --target-gguf "$CUSTOM")
  if [[ ! -f "$dir/timing/timing.json" ]]; then
    "$PY" -m chat_vpa.e2_qat_train "${common[@]}" --run "$dir/timing" --timing "$TIMING_STEPS" "$@" || return $?
  fi
  "$PY" -m chat_vpa.e2_qat_train "${common[@]}" --run "$dir" --timing-from "$dir/timing" --hours "$ARM_HOURS" \
    --max-epochs "$MAX_EPOCHS" "$@" || return $?
  [[ -f "$dir/final/training.json" ]] || { log "the arm stopped before its last step (run again to resume it)"; return 1; }
}

export_arm() {
  if [[ -f "$RUN/export/seq2/export.json" ]]; then
    log "export: done"
    return 0
  fi
  "$PY" "${STAGE2[@]}" export --run "$RUN" --llama "$LLAMA"
}

count_mirror() {
  if [[ -f "$RUN/count.json" ]]; then
    log "count: done ($RUN/count.json)"
    return 0
  fi
  check_gpu_free
  "$PY" "${STAGE2[@]}" count --run "$RUN" --stage0 "$STAGE0" --stage1 "$STAGE1" "$@"
}

# sealed [cell options...]: the sealed sets, their prompt file (written once), plan a.
sealed() {
  if [[ ! -f "$RUN/sealed/sources.json" ]]; then
    ( online; "$PY" "${STAGE2[@]}" sources --assets "$SEALED_ASSETS" --out "$RUN/sealed/sources.json" \
        ${SOURCES_EXTRA[@]+"${SOURCES_EXTRA[@]}"} ) || return $?
  fi
  "$PY" "${STAGE2[@]}" sealed --run "$RUN" --stage0 "$STAGE0" --stage1 "$STAGE1" --sources "$RUN/sealed/sources.json" \
    || return $?
  cells a "$@"
}

read_all() {
  "$PY" "${STAGE2[@]}" read --run "$RUN" --stage0 "$STAGE0" --stage1 "$STAGE1" > /dev/null
}

make_bundle() {
  "$PY" "${STAGE2[@]}" bundle --run "$RUN" --stage0 "$STAGE0" --stage1 "$STAGE1"
}

# arm_b <part> <command...>: a part of Arm B, skipped once Arm B has ended. Status 3 (a gate that does not hold) ends
# Arm B, and so does a failure (it is logged; a later run resumes where it stopped); Arm A and the reading go on.
arm_b() {
  local part="$1"; shift
  if [[ "$ARM_B" != 1 ]]; then
    log "$part: skipped (Arm B has ended)"
    return 0
  fi
  local status=0
  "$@" || status=$?
  case "$status" in
    0) ;;
    3) ARM_B=0
       log "STOP: $part ended Arm B (its gate does not hold); Arm A and the reading go on" ;;
    *) ARM_B=0
       FAILED="$FAILED $part"
       log "FAILED: $part (status $status) ended Arm B; Arm A and the reading go on (run again to resume)" ;;
  esac
  return 0
}

SFT_EXTRA=()
FMT_EXTRA=()
SOURCES_EXTRA=()
FAILED=""

run_all() {
  mkdir -p "$RUN"
  check_python
  log "E2 Track 2, Stage 2: $RUN (Stage 0: $STAGE0; Stage 1: $STAGE1; parts: $PARTS)"
  local part
  for part in $PARTS; do
    log "== $part"
    case "$part" in
      check)    check ;;
      prompts)  prompts ;;
      sft)      arm_b sft sft ;;
      merge)    arm_b merge merge ;;
      quantize) arm_b quantize quantize --threads 8 ;;
      fmt)      arm_b fmt fmt ;;
      rollouts) arm_b rollouts rollouts --hours "$ROLLOUT_HOURS" --parallel "$PARALLEL" \
                  --context "$((PARALLEL * SLOT_CONTEXT))" --n-predict "$N_PREDICT_ROLLOUT" --min-train "$MIN_TRAIN" ;;
      train)    arm_b train train ;;
      export)   arm_b export export_arm ;;
      bcells)   arm_b bcells cells b ;;
      count)    arm_b count count_mirror ;;
      sealed)   sealed || { FAILED="$FAILED sealed"; log "FAILED: sealed (the cells that finished are kept)"; } ;;
      read)     read_all ;;
      bundle)   make_bundle ;;
      *)        die "unknown part '$part'" ;;
    esac
  done
  if [[ -n "$FAILED" ]]; then
    log "Stage 2 ended with failed parts:$FAILED (their logs are above; bash scripts/ncp/e2_qat_stage2.sh run resumes)"
  else
    log "Stage 2 finished: bash scripts/ncp/e2_qat_stage2.sh show"
  fi
}

# dry: Stage 2 on tiny stand-ins, on the CPU, on top of Stage 1's dry run (run first if it is missing), with
# llama.cpp's CPU build standing in for the GPU build: a few SFT steps, the merge and the quantisation, every gate
# read but none stopping the dry run, short rollouts, a timing run and a few steps of the arm, its export, every
# cell with short responses, the counts, the sealed stand-ins (under DRY/assets, never the real assets: an earlier
# dry run's stand-ins found there are removed first), the reading and the bundle. It needs Stage 0's setup.
dry() {
  check_python
  [[ -f "$LLAMA/backend.json" ]] || die "$LLAMA/backend.json is missing: bash scripts/ncp/e2_qat_stage0.sh setup"
  if [[ ! -f "$STAGE1/stage1.json" || ! -f "$STAGE1/export/seq/export.json" ]]; then
    log "Stage 1's dry run first"
    DRY="$DRY" bash scripts/ncp/e2_qat_stage1.sh dry
  fi
  [[ "$SEALED_ASSETS" != "$ASSETS" ]] || die "the dry run's sealed stand-ins must not go under $ASSETS"
  rm -rf "$RUN" "$SEALED_ASSETS/e2/no_robots" "$SEALED_ASSETS/data/kite" "$SEALED_ASSETS/data/komt_bench"
  mkdir -p "$RUN"
  # What an earlier dry run left under the real assets (its stand-ins, by their exact content) goes first.
  "$PY" "${STAGE2[@]}" standins --assets "$ASSETS" --remove
  BACKEND="$STAGE0/backend.json"
  local cell=(--context 2048 --n-predict 40 --threads 2)     # the stand-in's byte-level tokens: long Korean prompts
  prompts --office-eval 14 --office-rollout 200 --held-out 16
  SFT_EXTRA=(--dtype fp32 --device cpu)
  OFFICE_SFT=140 REPLAY=100 SFT_TIMING=6 SFT_HOURS=0.01 MICRO_TOKENS=4096 \
    sft --held-office 14 --held-replay 8 > "$RUN/sft.log" 2>&1 || { tail -n 20 "$RUN/sft.log"; die "the SFT failed"; }
  grep -h "^LoRA\|^timing\|^saved" "$RUN/sft.log" || true
  merge
  quantize --threads 2
  FMT_EXTRA=(--no-gate)
  fmt "${cell[@]}"
  rollouts --hours 0.2 --parallel 4 --context 4096 --n-predict 48 --chunk 32 --threads 2 --min-train 30
  TIMING_STEPS=12 ARM_HOURS=0.01 MAX_EPOCHS=1 train --target-dtype fp32 --device cpu > "$RUN/train.log" 2>&1 \
    || { tail -n 20 "$RUN/train.log"; die "the arm failed"; }
  grep -h "^seq\|^saved" "$RUN/train.log" || true
  export_arm
  cells b "${cell[@]}"
  count_mirror --device cpu
  SOURCES_EXTRA=(--tiny)
  sealed "${cell[@]}"
  read_all
  make_bundle
  "$PY" - "$RUN" "$ASSETS" <<'PYEOF'
import json, sys
from pathlib import Path

from chat_vpa.e2_qat_stage2 import find_standins

run = Path(sys.argv[1])
result = json.loads((run / "stage2.json").read_text())
failed = [name for name, cell in result["cells"].items() if cell["state"] != "done"]
training = result["training"]["seq2"]
problems = failed + ([] if result["b0"]["holds"] else ["B0 does not hold"])
problems += [] if training.get("export_exact") else ["seq2: the export is not exact"]
problems += [] if training.get("start_exact") else ["seq2: step 0 is not Stage 1's export"]
problems += [f"count {k}: {v['not_run']}" for k, v in result["counts"].items() if "not_run" in v]
problems += [] if result["format"].get("holds") is not None else ["F was not read"]
problems += [] if (result["format"].get("survival") or {}).get("overall") else ["F: no survival summary"]
problems += [] if "identical" in (result["format"].get("template") or {}) else ["F: no template check"]
bundle = json.loads((run / "bundle" / "manifest.json").read_text())
problems += [f"bundle: {name} missing" for name in bundle["missing"]]
problems += [f"a stand-in under the real assets: {p}" for p in find_standins(Path(sys.argv[2]))]
print(f"dry run: {len(result['cells']) - len(failed)} of {len(result['cells'])} cells done; B0 {result['b0']['holds']}; "
      f"F {result['format']['holds']} (read, not gating); B3 {(result.get('b3') or {}).get('holds')}; "
      f"bundle {len(bundle['files'])} files; Arm B: {result['verdict']['arm_b']}")
if problems:
    sys.exit("dry run: " + "; ".join(problems))
PYEOF
  log "dry run finished: $RUN/stage2.md (stand-ins: no number in it is about Gemma 4)"
}

show() {
  "$PY" "${STAGE2[@]}" show --run "$RUN"
  if [[ ! -f "$RUN/stage2.md" && -f "$RUN/stage2.log" ]]; then
    echo
    echo "last lines of $RUN/stage2.log:"
    tail -n 15 "$RUN/stage2.log"
  fi
}

case "$ACTION" in
  launch) check_gpu_free
          start_tmux "$SESSION" "$RUN/stage2.log" "bash scripts/ncp/e2_qat_stage2.sh run" ;;
  run)    run_all; show ;;
  show)   show ;;
  dry)    dry ;;
  *)      die "usage: e2_qat_stage2.sh [launch|run|show|dry]" ;;
esac
