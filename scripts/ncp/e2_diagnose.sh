#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e2_diagnose.sh -- the diagnosis of E2's pilot (docs/e2.md, Section 11.7). Nothing is trained; about 15 minutes of
# the GPU (predicted); every part is skipped once done. Described, not read: nothing here is a gate, and the pilot's
# reading (P-STOP, Section 11.5) stands whatever it shows. The sealed test set is not read.
#
#   bash scripts/ncp/e2_diagnose.sh          D-1 in the foreground (files only, seconds), then D-2 and D-3 in tmux
#                                            (session e2-diag) and return
#   bash scripts/ncp/e2_diagnose.sh show     what the author pastes back
#   bash scripts/ncp/e2_diagnose.sh run      every part in the foreground
#
#   D-1 split   E2's float32 count along IFEval (runs/e2/count/dev-fp32) by IFEval's instruction groups and by the
#               anchor's place in the response, beside the measured arms of E1's T1 table on the same prompts
#   D-2 e1dev   E2 counted along E1's float32 development table (runs/e1-step1/measure/l4-fp32: 100 UltraChat
#               test prompts x 256 tokens, the continuations A1, A2, A3-0 and B1 were counted along), beside them
#   D-3 taps    each tapped layer mean-ablated, on the first LIMIT held-out rollouts and IFEval continuations; the
#               taps' RMS and their shares of the context projection's output
#
# Variables (defaults in brackets): OUT [runs/e2]   E1P [runs/e1-protocol]   E1S [runs/e1-step1]   ASSETS
# [runs/assets]   LIMIT [64]   SESSION [e2-diag]; for dry runs MODEL, DEV_PROMPTS and REQUIRE_GPU=0 (float32 on
# the CPU). Never shuts the server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="OUT E1P E1S ASSETS LIMIT SESSION MODEL DEV_PROMPTS"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
SESSION="${SESSION:-e2-diag}"
OUT="$(runs_dir "${OUT:-runs/e2}")"
E1P="$(runs_dir "${E1P:-runs/e1-protocol}")"
E1S="$(runs_dir "${E1S:-runs/e1-step1}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
MODEL="${MODEL:-$ASSETS/models/gemma-4-E2B-it}"
DEV_PROMPTS="${DEV_PROMPTS:-$ASSETS/prompts/dev.jsonl}"
LIMIT="${LIMIT:-64}"
DIAG="$OUT/diagnose"
LOG="$DIAG/diagnose.log"
T1="$E1P/t1-l4-fp32"
E1DEV="$E1S/measure/l4-fp32"

DEVICE=()
if [[ "$REQUIRE_GPU" != 1 ]]; then DEVICE=(--device cpu); fi

# step <directory> <command...>: run once; a failure ends the script.
step() {
  local dir="$1"; shift
  if [[ -f "$dir/.done" ]]; then log "done already: ${dir#"$ROOT"/}"; return 0; fi
  mkdir -p "$dir"
  log "start: ${dir#"$ROOT"/}"
  "$@" || die "failed: ${dir#"$ROOT"/} (the log says why; run the same command again to resume)"
  touch "$dir/.done"
  log "finished: ${dir#"$ROOT"/}"
}

# D-1: files only.
split_part() {
  [[ -f "$OUT/count/dev-fp32/count.json" ]] || die "E2's float32 count along IFEval is missing ($OUT/count/dev-fp32): Stage 1 did not finish"
  [[ -f "$E1P/prompts/input_data.jsonl" ]] || die "IFEval's input file is missing ($E1P/prompts/input_data.jsonl)"
  local table=()
  if [[ -f "$T1/samples.jsonl" ]]; then
    table=(--table "$T1")
  else
    log "note: E1's T1 table is missing ($T1): D-1 runs without E1's arms"
  fi
  step "$DIAG/split" "$PY" -m chat_vpa.e2_diagnose split --count "$OUT/count/dev-fp32/count.json" \
    --input "$E1P/prompts/input_data.jsonl" "${table[@]}" --out "$DIAG/split"
}

# D-2 and D-3: the target and the drafter on the GPU, float32.
gpu_parts() {
  check_python
  [[ -f "$OUT/train/last.pt" ]] || die "no trained drafter at $OUT/train"
  [[ -f "$MODEL/config.json" ]] || die "the target is missing ($MODEL)"
  if [[ -f "$E1DEV/samples.jsonl" && -f "$DEV_PROMPTS" ]]; then
    step "$DIAG/e1-dev" "$PY" -m chat_vpa.e2_count --model "$MODEL" --run "$OUT/train" --table "$E1DEV" \
      --prompts "$DEV_PROMPTS" --g 2 4 6 8 15 --label "E1's development continuations" --dtype fp32 \
      --out "$DIAG/e1-dev" "${DEVICE[@]}"
    step "$DIAG/e1-dev-read" "$PY" -m chat_vpa.e2_diagnose e1dev --count "$DIAG/e1-dev/count.json" \
      --out "$DIAG/e1-dev-read"
  else
    log "note: E1's float32 development table or its prompts are missing ($E1DEV, $DEV_PROMPTS): D-2 is not run"
  fi
  local ifeval=()
  if [[ -f "$T1/samples.jsonl" && -f "$E1P/prompts/ifeval.jsonl" ]]; then
    ifeval=(--table "$T1" --prompts "$E1P/prompts/ifeval.jsonl")
  else
    log "note: E1's T1 table is missing ($T1): D-3 runs on the held-out rollouts only"
  fi
  step "$DIAG/taps" "$PY" -m chat_vpa.e2_diagnose taps --model "$MODEL" --run "$OUT/train" \
    --rollouts "$OUT/rollouts/heldout" "${ifeval[@]}" --limit "$LIMIT" --dtype fp32 --out "$DIAG/taps" "${DEVICE[@]}"
  log "the diagnosis is finished: bash scripts/ncp/e2_diagnose.sh show"
}

show() {
  echo "E2 diagnosis, $(date '+%F %T %Z'), $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo 'no git'), ${DIAG#"$ROOT"/}"
  if command -v tmux > /dev/null && tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "STATE: still running in tmux session '$SESSION'; what exists so far is below"
  elif [[ -f "$DIAG/taps/.done" ]]; then
    echo "STATE: finished"
  else
    echo "STATE: not running and not finished (the last lines of the log are at the end)"
  fi
  local part
  for part in split/split.md e1-dev-read/e1dev.md e1-dev/count.md taps/taps.md; do
    echo
    if [[ -f "$DIAG/$part" ]]; then cat "$DIAG/$part"; else echo "== ${part%%/*}: not written"; fi
  done
  if [[ -f "$LOG" ]]; then
    echo; echo "== the last lines of ${LOG#"$ROOT"/}"; tail -n 8 "$LOG"
  fi
}

case "$ACTION" in
  launch)
    command -v tmux > /dev/null || die "tmux is not installed; use 'run' in the foreground"
    if tmux has-session -t "=$SESSION" 2>/dev/null; then die "tmux session '$SESSION' already exists (tmux attach -t '=$SESSION')"; fi
    check_gpu_free
    mkdir -p "$DIAG"
    split_part 2>&1 | tee -a "$LOG"
    start_tmux "$SESSION" "$LOG" "bash scripts/ncp/e2_diagnose.sh gpu"
    echo "  page:   bash scripts/ncp/e2_diagnose.sh show" ;;
  run)   mkdir -p "$DIAG"; split_part; gpu_parts ;;
  gpu)   mkdir -p "$DIAG"; gpu_parts ;;
  split) mkdir -p "$DIAG"; split_part ;;
  show)  show ;;
  *)     die "usage: e2_diagnose.sh [launch|run|gpu|split|show]" ;;
esac
