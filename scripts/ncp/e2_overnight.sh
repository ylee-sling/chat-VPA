#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e2_overnight.sh -- E2's first night on the L4 (docs/e2.md): the setup, Stage 0 (the fast gate) and, only if the
# gate is cleared, Stage 1 (rollouts, the pilot training, the counts and a decode table), bounded in time.
#
#   bash scripts/ncp/e2_overnight.sh          the setup in the foreground (a few minutes: downloads, prompts, the E2
#                                             tests), then Stage 0 and Stage 1 in tmux (session e2) and return
#   bash scripts/ncp/e2_overnight.sh show     the run's page (what the author pastes back), or where the run stands
#
#   bash scripts/ncp/e2_overnight.sh setup    the setup alone      bash scripts/ncp/e2_overnight.sh run     the stages, in
#   bash scripts/ncp/e2_overnight.sh stage0   Stage 0 alone        the foreground (after a setup)
#   bash scripts/ncp/e2_overnight.sh stage1   Stage 1 alone (refuses unless Stage 0 cleared the gate)
#
# The setup (needs the network for three small datasets; everything else is on the server already):
#   * the target, runs/assets/models/gemma-4-E2B-it (E1's download), and Google's drafter beside it (E1's bar in the
#     decode table; left out of the table if it is missing);
#   * the development set: IFEval's 541 prompts as E1's protocol run wrote them, with that run's float32 `ar`
#     responses as the continuations (runs/e1-protocol). If the table is missing, Stage 1 writes the development
#     continuations itself (bfloat16, batched) and says so;
#   * UltraChat-200K train_sft (E1's download; fetched by e1_setup.sh train-data if it is missing);
#   * databricks-dolly-15k, CodeAlpaca-20k and No Robots' test split into runs/assets/e2 (public, a few MB each).
#     A training source that cannot be fetched is left out of the mix and reported; without No Robots the sealed
#     test set is not written and the page says so. Neither stops the night;
#   * the prompts (chat_vpa.e2_data prompts): the training mix, the held-out set, the sealed test set;
#   * the E2 tests in this environment (about a minute, CPU). A failure stops here, before the GPU is used.
# Stage 0 (chat_vpa.e2_stage0; about 20 minutes): exit status 3 is a failed gate. The script then writes
#   runs/e2/KILLED with the failed gates, logs it, and ends without starting Stage 1. Launched again, it starts
#   clean: KILLED and the last page go, a Stage 0 that did not clear the gate is moved to
#   runs/e2/stage0-attempts/<time>/ and runs again whole, and the setup reuses the downloads and the prompts.
# Stage 1, each part skipped once done:
#   heldout   the held-out rollouts                      dev      the development continuations, only if E1's table
#   rollouts  the training rollouts, ROLLOUT_HOURS,               is missing
#             at least MIN_ROLLOUTS or the run stops     train    the pilot training, TRAIN_HOURS
#   count     tokens per cycle along the development continuations, float32 and bfloat16, with Stage 0's costs
#   decode    ar, Google's drafter at G = 2 and E2 at the count's best G and at B - 1, float32, the first
#             DECODE_PROMPTS development prompts x DECODE_TOKENS; skipped if the deadline is too near
#   report    runs/e2/report.md (chat_vpa.e2_report)
#
# Variables (defaults in brackets): OUT [runs/e2]   ASSETS [runs/assets]   E1P [runs/e1-protocol]
# ROLLOUT_HOURS [3.0]   TRAIN_HOURS [5.5]   DEADLINE_HOURS [11.5] (from Stage 0's start; the decode table needs
# DECODE_HOURS [1.0] of it)   TRAIN_PROMPTS [24000]   HELD_OUT [256]   MIN_ROLLOUTS [3000]   DECODE_PROMPTS [40]
# DECODE_TOKENS [512]   SKIP_TESTS [0]   SESSION [e2]
# For dry runs only: MODEL, GOOGLE, DEV_PROMPTS, DEV_TABLE, ULTRACHAT_DIR, E2_DATA (a directory that holds dolly/,
# code_alpaca/ and no_robots/) with E2_OFFLINE=1 (nothing is downloaded), TRAIN_SET (TrainConfig fields, for the drafter's
# shape), STAGE0_EXTRA, ROLLOUT_EXTRA, COUNT_G, DECODE_DTYPE; with REQUIRE_GPU=0 everything runs in float32 on the CPU.
# Never shuts the server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="OUT ASSETS E1P ROLLOUT_HOURS TRAIN_HOURS DEADLINE_HOURS DECODE_HOURS TRAIN_PROMPTS HELD_OUT MIN_ROLLOUTS DECODE_PROMPTS DECODE_TOKENS SKIP_TESTS SESSION MODEL GOOGLE DEV_PROMPTS DEV_TABLE ULTRACHAT_DIR E2_DATA TRAIN_SET STAGE0_EXTRA ROLLOUT_EXTRA COUNT_G DECODE_DTYPE E2_OFFLINE"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
SESSION="${SESSION:-e2}"
OUT="$(runs_dir "${OUT:-runs/e2}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
E1P="$(runs_dir "${E1P:-runs/e1-protocol}")"
ROLLOUT_HOURS="${ROLLOUT_HOURS:-3.0}"
TRAIN_HOURS="${TRAIN_HOURS:-5.5}"
DEADLINE_HOURS="${DEADLINE_HOURS:-11.5}"
DECODE_HOURS="${DECODE_HOURS:-1.0}"
TRAIN_PROMPTS="${TRAIN_PROMPTS:-24000}"
HELD_OUT="${HELD_OUT:-256}"
MIN_ROLLOUTS="${MIN_ROLLOUTS:-3000}"
DECODE_PROMPTS="${DECODE_PROMPTS:-40}"
DECODE_TOKENS="${DECODE_TOKENS:-512}"
SKIP_TESTS="${SKIP_TESTS:-0}"
MODEL="${MODEL:-$ASSETS/models/gemma-4-E2B-it}"
GOOGLE="${GOOGLE:-$ASSETS/models/gemma-4-E2B-it-assistant}"
DEV_PROMPTS="${DEV_PROMPTS:-$E1P/prompts/ifeval.jsonl}"
DEV_TABLE="${DEV_TABLE:-$E1P/t1-l4-fp32}"
ULTRACHAT_DIR="${ULTRACHAT_DIR:-$ASSETS/data/ultrachat_200k_train/data}"
E2_DATA="${E2_DATA:-$ASSETS/e2}"
TRAIN_SET="${TRAIN_SET:-}"
STAGE0_EXTRA="${STAGE0_EXTRA:-}"
ROLLOUT_EXTRA="${ROLLOUT_EXTRA:-}"
COUNT_G="${COUNT_G:-3 7 11 15}"
E2_OFFLINE="${E2_OFFLINE:-0}"
DECODE_DTYPE="${DECODE_DTYPE:-fp32}"
LOG="$OUT/overnight.log"
PROMPTS="$OUT/prompts"

DEVICE=()
TARGET_DTYPE=bf16
COUNT_DTYPES="fp32 bf16"
if [[ "$REQUIRE_GPU" != 1 ]]; then DEVICE=(--device cpu); TARGET_DTYPE=fp32; COUNT_DTYPES="fp32"; fi
SET=()
if [[ -n "$TRAIN_SET" ]]; then
  # shellcheck disable=SC2206
  SET=(--set $TRAIN_SET)
fi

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

hours_since_start() {
  local start now
  start="$(cat "$OUT/started" 2>/dev/null || date +%s)"
  now="$(date +%s)"
  awk -v s="$start" -v n="$now" 'BEGIN { printf "%.2f", (n - s) / 3600 }'
}

dev_source() {
  # The development continuations: E1's float32 table if it is there, else rollouts that Stage 1 writes.
  if [[ -f "$DEV_TABLE/samples.jsonl" && -f "$DEV_TABLE/summary.json" ]]; then
    echo "--table $DEV_TABLE --prompts $DEV_PROMPTS"
  else
    echo "--rollouts $OUT/rollouts/dev"
  fi
}

fetch() {
  # The three small public datasets, each on its own; one that fails is reported and left out.
  if [[ "$E2_OFFLINE" == 1 ]]; then log "E2_OFFLINE=1: nothing is downloaded"; return 0; fi
  if [[ -f "$E2_DATA/dolly/.complete" && -f "$E2_DATA/code_alpaca/.complete" && -f "$E2_DATA/no_robots/.complete" ]]; then
    return 0
  fi
  mkdir -p "$E2_DATA"
  ( export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="$ASSETS/hub-cache" HF_XET_CACHE="$ASSETS/hub-cache/xet"
    "$PY" - "$E2_DATA" <<'PYEOF'
import os, sys
from pathlib import Path
from huggingface_hub import snapshot_download

root, token = Path(sys.argv[1]), os.environ.get("HF_TOKEN") or None
wanted = {"dolly": ("databricks/databricks-dolly-15k", ["databricks-dolly-15k.jsonl"]),
          "code_alpaca": ("sahil2801/CodeAlpaca-20k", ["code_alpaca_20k.json"]),
          "no_robots": ("HuggingFaceH4/no_robots", ["data/test*.parquet"])}
for name, (repo, patterns) in wanted.items():
    target = root / name
    if (target / ".complete").exists():
        print(f"  {target}: complete, skipping", flush=True)
        continue
    try:
        snapshot_download(repo, repo_type="dataset", local_dir=target, token=token, allow_patterns=patterns)
        if not any(p.is_file() and p.stat().st_size > 0 for pattern in patterns for p in target.glob(pattern)):
            raise RuntimeError(f"none of {patterns} arrived")
        (target / ".complete").write_text(repo + "\n")
        print(f"  {target}: downloaded {repo}", flush=True)
    except Exception as error:  # noqa: BLE001 - reported; the night goes on without this source
        print(f"  NOT DOWNLOADED {repo}: {str(error)[:300]}", flush=True)
PYEOF
  ) || log "the dataset downloads did not all run (see above): the mix is built from what is there"
}

setup() {
  REQUIRE_GPU=0 check_python > /dev/null
  [[ -f "$MODEL/config.json" ]] || die "the target is missing: $MODEL (E1's download: bash scripts/ncp/e1_setup.sh assets)"
  mkdir -p "$OUT"
  [[ -f "$DEV_PROMPTS" ]] || die "the development prompts are missing: $DEV_PROMPTS (E1's protocol run wrote them: bash scripts/ncp/e1_protocol.sh; PARTS=prompts is enough)"
  if [[ ! -f "$DEV_TABLE/samples.jsonl" ]]; then
    log "note: E1's float32 table is missing ($DEV_TABLE): Stage 1 writes the development continuations itself (bfloat16, batched)"
  fi
  if ! compgen -G "$ULTRACHAT_DIR/train_sft-*.parquet" > /dev/null; then
    log "UltraChat's train_sft is missing: fetching it (bash scripts/ncp/e1_setup.sh train-data)"
    bash "$ROOT/scripts/ncp/e1_setup.sh" train-data || die "UltraChat's train_sft could not be fetched: the training mix needs it"
  fi
  fetch
  if [[ ! -f "$PROMPTS/manifest.json" ]]; then
    local sources=()
    [[ -f "$E2_DATA/dolly/databricks-dolly-15k.jsonl" ]] && sources+=(--dolly "$E2_DATA/dolly/databricks-dolly-15k.jsonl")
    [[ -f "$E2_DATA/code_alpaca/code_alpaca_20k.json" ]] && sources+=(--code-alpaca "$E2_DATA/code_alpaca/code_alpaca_20k.json")
    if compgen -G "$E2_DATA/no_robots/data/test*.parquet" > /dev/null; then
      sources+=(--no-robots "$E2_DATA"/no_robots/data/test*.parquet)
    fi
    "$PY" -m chat_vpa.e2_data prompts --ultrachat "$ULTRACHAT_DIR"/train_sft-*.parquet "${sources[@]}" \
      --dev "$DEV_PROMPTS" --count "$TRAIN_PROMPTS" --held-out "$HELD_OUT" --out "$PROMPTS"
  else
    log "the prompts are written already: ${PROMPTS#"$ROOT"/}"
  fi
  if [[ "$SKIP_TESTS" != 1 ]] && ! "$PY" -c "import pytest" 2>/dev/null; then
    log "note: pytest is missing in this environment: the E2 tests are not run here"
  elif [[ "$SKIP_TESTS" != 1 ]]; then
    log "the E2 tests in this environment (about a minute)"
    "$PY" -m pytest -q -p no:cacheprovider --basetemp "$TMPDIR/pytest-e2" "$ROOT"/tests/test_e2_*.py \
      || die "the E2 tests fail in this environment: nothing was started (SKIP_TESTS=1 to go on regardless)"
  fi
  log "setup finished"
}

clear_last() {
  # What a previous launch left that this one replaces: the kill marker and the page (derived; written again at the
  # end), and a Stage 0 that did not clear the gate (kept, not deleted, under stage0-attempts/).
  rm -f "$OUT/KILLED" "$OUT/report.md" "$OUT/report.json"
  if [[ -f "$OUT/stage0/stage0.json" && ! -f "$OUT/stage0/.done" ]]; then
    local kept
    kept="$OUT/stage0-attempts/$(date -r "$OUT/stage0/stage0.json" +%Y%m%d-%H%M%S)"
    mkdir -p "$kept"
    mv "$OUT/stage0/stage0.json" "$kept/"
    if [[ -f "$OUT/stage0/stage0.md" ]]; then mv "$OUT/stage0/stage0.md" "$kept/"; fi
    log "the last Stage 0 did not clear the gate: kept in ${kept#"$ROOT"/}, Stage 0 runs again"
  fi
}

stage0() {
  # "|| die" throughout: called as "stage0 || status=$?", bash ignores set -e inside this function.
  check_python || die "the Python environment check failed"
  check_gpu_free
  [[ -f "$PROMPTS/manifest.json" ]] || die "no prompts yet: bash scripts/ncp/e2_overnight.sh setup"
  [[ -f "$OUT/started" ]] || date +%s > "$OUT/started"
  clear_last
  if [[ -f "$OUT/stage0/.done" ]]; then log "done already: Stage 0 cleared the gate"; return 0; fi
  mkdir -p "$OUT/stage0"
  local dry=() status=0
  if [[ "$REQUIRE_GPU" != 1 ]]; then dry=(--dry-run --dtypes fp32); fi
  log "start: Stage 0, the gate"
  # shellcheck disable=SC2086
  "$PY" -m chat_vpa.e2_stage0 --model "$MODEL" --prompts "$DEV_PROMPTS" --out "$OUT/stage0" --g $COUNT_G \
    --train-hours "$TRAIN_HOURS" "${SET[@]}" "${dry[@]}" "${DEVICE[@]}" $STAGE0_EXTRA || status=$?
  if [[ "$status" == 3 ]]; then
    { echo "Stage 0 failed its gate ($(date '+%F %T %Z')); Stage 1 was not started."; grep -E "^- \*\*K0-[0-9]: FAIL" "$OUT/stage0/stage0.md" || true; } > "$OUT/KILLED"
    log "KILL-GATE: Stage 0 fails its gate; Stage 1 does not start. The reason:"
    cat "$OUT/KILLED"
    return 3
  fi
  [[ "$status" == 0 ]] || die "Stage 0 did not run to its end (status $status): an error, not a reading of the gate"
  touch "$OUT/stage0/.done"
  log "finished: Stage 0 clears the gate"
}

stage1() {
  check_python || die "the Python environment check failed"
  [[ -f "$OUT/stage0/.done" ]] || die "Stage 0 has not cleared the gate (bash scripts/ncp/e2_overnight.sh stage0): Stage 1 does not start"
  check_gpu_free
  local dev train_dev=() g best decode_arms
  dev="$(dev_source)"
  # shellcheck disable=SC2086
  step "$OUT/rollouts/heldout" "$PY" -m chat_vpa.e2_data rollouts --model "$MODEL" --prompts "$PROMPTS/heldout.jsonl" \
    --dtype "$TARGET_DTYPE" --out "$OUT/rollouts/heldout" "${DEVICE[@]}" $ROLLOUT_EXTRA
  if [[ "$dev" == --rollouts* ]]; then
    # shellcheck disable=SC2086
    step "$OUT/rollouts/dev" "$PY" -m chat_vpa.e2_data rollouts --model "$MODEL" --prompts "$DEV_PROMPTS" \
      --dtype "$TARGET_DTYPE" --out "$OUT/rollouts/dev" "${DEVICE[@]}" $ROLLOUT_EXTRA
    train_dev=(--dev-rollouts "$OUT/rollouts/dev")
  else
    train_dev=(--dev-table "$DEV_TABLE" --dev-prompts "$DEV_PROMPTS")
  fi
  # K1-1: at least MIN_ROLLOUTS training rollouts inside ROLLOUT_HOURS, or the run stops here (exit status 4).
  if [[ -f "$OUT/rollouts/train/.done" ]]; then
    log "done already: ${OUT#"$ROOT"/}/rollouts/train"
  else
    local wrote=0
    log "start: ${OUT#"$ROOT"/}/rollouts/train"
    # shellcheck disable=SC2086
    "$PY" -m chat_vpa.e2_data rollouts --model "$MODEL" --prompts "$PROMPTS/train.jsonl" --dtype "$TARGET_DTYPE" \
      --hours "$ROLLOUT_HOURS" --min-rollouts "$MIN_ROLLOUTS" --out "$OUT/rollouts/train" "${DEVICE[@]}" $ROLLOUT_EXTRA \
      || wrote=$?
    if [[ "$wrote" == 4 ]]; then
      echo "K1-1 failed ($(date '+%F %T %Z')): fewer than $MIN_ROLLOUTS training rollouts were written in $ROLLOUT_HOURS h; nothing was trained." > "$OUT/KILLED"
      log "KILL-GATE: K1-1, too few rollouts; the pilot is not trained"
      return 4
    fi
    [[ "$wrote" == 0 ]] || die "failed: ${OUT#"$ROOT"/}/rollouts/train (the log says why; run again to resume)"
    touch "$OUT/rollouts/train/.done"
    log "finished: ${OUT#"$ROOT"/}/rollouts/train"
  fi
  step "$OUT/train" "$PY" -m chat_vpa.e2_train --model "$MODEL" --rollouts "$OUT/rollouts/train" \
    --held-out "$OUT/rollouts/heldout" "${train_dev[@]}" --hours "$TRAIN_HOURS" --run "$OUT/train" \
    --dtype "$TARGET_DTYPE" "${SET[@]}" "${DEVICE[@]}"
  for g in $COUNT_DTYPES; do
    # shellcheck disable=SC2086
    step "$OUT/count/dev-$g" "$PY" -m chat_vpa.e2_count --model "$MODEL" --run "$OUT/train" $dev --g $COUNT_G \
      --stage0 "$OUT/stage0/stage0.json" --dtype "$g" --out "$OUT/count/dev-$g" "${DEVICE[@]}"
  done
  if awk -v e="$(hours_since_start)" -v d="$DEADLINE_HOURS" -v n="$DECODE_HOURS" 'BEGIN { exit !(e + n <= d) }'; then
    best="$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['summary']['best_g'])" "$OUT/count/dev-fp32/count.json")"
    decode_arms="ar"
    local others=() last
    last="$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['block_size'] - 1)" "$OUT/count/dev-fp32/count.json")"
    if [[ -f "$GOOGLE/config.json" ]]; then others=(--drafter "a1=$GOOGLE"); decode_arms+=" a1:2"; fi
    decode_arms+=" e2:$best"
    if [[ "$best" != "$last" ]]; then decode_arms+=" e2:$last"; fi
    # shellcheck disable=SC2086
    if "$PY" -m chat_vpa.e2_decode --model "$MODEL" --e2 "$OUT/train" "${others[@]}" --prompts "$DEV_PROMPTS" \
        --limit "$DECODE_PROMPTS" --max-new-tokens "$DECODE_TOKENS" --dtype "$DECODE_DTYPE" --arms $decode_arms \
        --out "$OUT/decode/dev-fp32" "${DEVICE[@]}"; then
      touch "$OUT/decode/dev-fp32/.done"
    else
      log "FAILED, going on: the decode table (the counts stand without it)"
    fi
  else
    log "the decode table is not run: $(hours_since_start) h of $DEADLINE_HOURS h are spent and it needs $DECODE_HOURS h"
  fi
  "$PY" -m chat_vpa.e2_report --out "$OUT" --write > /dev/null || log "FAILED: the report (bash scripts/ncp/e2_overnight.sh show prints what exists)"
  log "Stage 1 finished after $(hours_since_start) h: bash scripts/ncp/e2_overnight.sh show"
}

stages() {
  local status=0
  mkdir -p "$OUT"
  date +%s > "$OUT/started"                      # the deadline counts from this start
  stage0 || status=$?
  if [[ "$status" == 3 ]]; then
    "$PY" -m chat_vpa.e2_report --out "$OUT" --write > /dev/null || true
    log "the run ends here, cleanly: bash scripts/ncp/e2_overnight.sh show"
    return 0
  fi
  [[ "$status" == 0 ]] || exit "$status"
  status=0
  stage1 || status=$?
  if [[ "$status" == 4 ]]; then
    "$PY" -m chat_vpa.e2_report --out "$OUT" --write > /dev/null || true
    log "the run ends here, cleanly: bash scripts/ncp/e2_overnight.sh show"
    return 0
  fi
  return "$status"
}

show() {
  echo "E2 overnight run, $(date '+%F %T %Z'), $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo 'no git'), ${OUT#"$ROOT"/}"
  if command -v tmux > /dev/null && tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "STATE: still running in tmux session '$SESSION' ($(hours_since_start) h since Stage 0 began); the page below is what exists so far"
  elif [[ -f "$OUT/KILLED" ]]; then
    echo "STATE: stopped at a kill-gate"
  elif [[ -f "$OUT/report.md" && -f "$OUT/count/dev-fp32/.done" ]]; then
    echo "STATE: finished"
  else
    echo "STATE: not running and not finished (the last lines of the log are at the end)"
  fi
  echo
  "$PY" -m chat_vpa.e2_report --out "$OUT" || echo "no page yet"
  if [[ -f "$LOG" ]]; then
    echo; echo "== the last lines of ${LOG#"$ROOT"/}"; tail -n 12 "$LOG"
  fi
}

case "$ACTION" in
  launch)
    command -v tmux > /dev/null || die "tmux is not installed; use 'run' in the foreground"
    if tmux has-session -t "=$SESSION" 2>/dev/null; then die "tmux session '$SESSION' already exists (tmux attach -t '=$SESSION')"; fi
    check_gpu_free
    mkdir -p "$OUT"
    clear_last
    setup 2>&1 | tee -a "$LOG" || die "the setup failed (see above): nothing was started"
    start_tmux "$SESSION" "$LOG" "bash scripts/ncp/e2_overnight.sh run"
    echo "  page:   bash scripts/ncp/e2_overnight.sh show" ;;
  run)    stages ;;
  setup)  setup ;;
  stage0) stage0 ;;
  stage1) stage1 ;;
  show)   show ;;
  *)      die "usage: e2_overnight.sh [launch|run|setup|stage0|stage1|show]" ;;
esac
