#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e1_protocol.sh -- E1's protocol run on IFEval (docs/e1.md, Section 12; confirmed by the author on 30 November
# 2026): the four tables, then every arm scored by the seeded checker and the readings X1 to X5. About 27 hours of
# the L4 (predicted, at 400 new tokens per response); it needs the machine to itself, so it starts after B1.
#
#   bash scripts/ncp/e1_protocol.sh          start in tmux (session e1-protocol) and return
#   bash scripts/ncp/e1_protocol.sh run      the same in the foreground
#   bash scripts/ncp/e1_protocol.sh show     the readings (what the author pastes back), or where the run stands
#
# Its parts (PARTS), in the registered order, each skipped once done; a table that stops is run again whole:
#   prompts  IFEval's 541 prompts as E1's prompt files, and every tenth from the first (55) for the CPU (I1, I5)
#   t1       the L4, PyTorch, float32, 541 x 1,024: ar, a1:2, a2:4, a30:6 and the accepted-prefix arms a1:2:clean
#            and a2:4:clean (I7); about 12 h
#   t2       the L4, PyTorch, bfloat16, 541 x 1,024: ar, a1:2, a2:4, a30:6; about 9 h
#   t4       vLLM, bfloat16, 541 x 1,024, one engine per arm in its own process: off-1, A1 and A2 at G = 6, off-2;
#            about 3 h
#   t3       the CPU, PyTorch, float32, THREADS threads, 55 x 1,024: ar, a1:2, a2:2, a30:2; about 3 h; skipped,
#            and reported as not run, with less than CPU_FP32_GIB GiB of memory free
#   score    every arm of every table through the checker, seeded (I4, C9): runs/e1-protocol/<table>/ifeval
#   read     X1 to X5 over the tables (runs/e1-protocol/protocol.md)
# The drafters' G are the registration's (12.3). Before a table runs, each is checked against the best G of the
# development table it was fixed on; a difference stops the run (it is the author's to settle).
#
# Variables (defaults in brackets): OUT [runs/e1-protocol]   ASSETS [runs/assets]   STEP1 [runs/e1-step1]
# PARTS ["prompts t1 t2 t4 t3 score read"]   THREADS [4]   CPU_FP32_GIB [24]   MAX_NEW [1024]   VLLM_TIMEOUT [14400]
# (seconds per vLLM arm)   For dry runs only: LIMIT [] (the first LIMIT prompts of each table), EXPECT [541] (the
# prompts IFEval's file must hold; 0: any), EXTRA_DECODE [], CHECK_G [1].
# Never shuts the server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="OUT ASSETS STEP1 PARTS THREADS CPU_FP32_GIB MAX_NEW VLLM_TIMEOUT LIMIT EXPECT EXTRA_DECODE CHECK_G"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
OUT="$(runs_dir "${OUT:-runs/e1-protocol}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
STEP1="$(runs_dir "${STEP1:-runs/e1-step1}")"
PARTS="${PARTS:-prompts t1 t2 t4 t3 score read}"
THREADS="${THREADS:-4}"
CPU_FP32_GIB="${CPU_FP32_GIB:-24}"
MAX_NEW="${MAX_NEW:-1024}"
VLLM_TIMEOUT="${VLLM_TIMEOUT:-14400}"
LIMIT="${LIMIT:-}"
EXPECT="${EXPECT:-541}"
EXTRA_DECODE="${EXTRA_DECODE:-}"
CHECK_G="${CHECK_G:-1}"
IT_MODEL="$ASSETS/models/gemma-4-E2B-it"
DRAFTER="$ASSETS/models/gemma-4-E2B-it-assistant"
A2="$STEP1/a2/final"
A30="$STEP1/a3-0/final"
MEASURE="$STEP1/measure"
CHECKER="$ASSETS/ifeval"
IFEVAL_INPUT="$CHECKER/instruction_following_eval/data/input_data.jsonl"
IFEVAL_PY="$ASSETS/venvs/ifeval/bin/python"
NLTK_DIR="$ASSETS/nltk_data"
VLLM_PY="$ASSETS/venvs/vllm/bin/python"
PROMPTS="$OUT/prompts"
T1="$OUT/t1-l4-fp32"
T2="$OUT/t2-l4-bf16"
T3="$OUT/t3-cpu-fp32"
T4="$OUT/t4-vllm"

# step <directory> <soft|hard> <command...>: run once; a "soft" failure is logged and the script goes on.
step() {
  local dir="$1" mode="$2"; shift 2
  if [[ -f "$dir/.done" ]]; then log "done already: ${dir#"$ROOT"/}"; return 0; fi
  mkdir -p "$dir"
  log "start: ${dir#"$ROOT"/}"
  if "$@"; then
    touch "$dir/.done"
    log "finished: ${dir#"$ROOT"/}"
  elif [[ "$mode" == soft ]]; then
    log "FAILED, going on: ${dir#"$ROOT"/}"
  else
    die "failed: ${dir#"$ROOT"/}"
  fi
}

# foreign <command...>: vLLM, with a home of its own under runs/assets and its own CUDA allocator settings.
foreign() {
  mkdir -p "$ASSETS/home"
  env -u PYTORCH_CUDA_ALLOC_CONF HOME="$ASSETS/home" XDG_CACHE_HOME="$ASSETS/home/.cache" \
    XDG_CONFIG_HOME="$ASSETS/home/.config" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 "$@"
}

# registered <development table> <drafter> <G>: the registration's G is that table's best G (Section 12.3).
registered() {
  [[ "$CHECK_G" == 1 ]] || return 0
  local g
  g="$("$PY" -m chat_vpa.e1_readings best --table "$1" --drafter "$2")" \
    || die "the development table ${1#"$ROOT"/} gives no best G for $2"
  [[ "$g" == "$3" ]] || die "Section 12.3 runs $2 at G = $3, but its best G in ${1#"$ROOT"/} is $g: stop and ask the author"
}

memory_for_cpu_fp32() {
  local have
  have="$(awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo)"
  if (( have >= CPU_FP32_GIB )); then return 0; fi
  log "T3 not run: float32 on the CPU needs about $CPU_FP32_GIB GiB of free memory, $have GiB are available"
  return 1
}

DEVICE=()
LIMITS=()
if [[ "$REQUIRE_GPU" != 1 ]]; then DEVICE=(--device cpu); fi
if [[ -n "$LIMIT" ]]; then LIMITS=(--limit "$LIMIT"); fi
DRAFTERS=(--drafter "a1=$DRAFTER" --drafter "a2=$A2" --drafter "a30=$A30")

prompts_part() {
  [[ -f "$IFEVAL_INPUT" && -x "$IFEVAL_PY" && -d "$NLTK_DIR" ]] \
    || die "the IFEval checker is not set up under $ASSETS: bash scripts/ncp/e1_setup.sh"
  step "$PROMPTS" hard "$PY" -m chat_vpa.e1_ifeval prompts --input "$IFEVAL_INPUT" --out "$PROMPTS" --expect "$EXPECT"
}

table_t1() {
  registered "$MEASURE/l4-fp32" a1 2
  registered "$MEASURE/l4-fp32" a2 4
  registered "$MEASURE/l4-fp32-a30" a30 6
  # shellcheck disable=SC2086
  step "$T1" hard "$PY" -m chat_vpa.e1_decode --model "$IT_MODEL" "${DRAFTERS[@]}" --prompts "$PROMPTS/ifeval.jsonl" \
    "${LIMITS[@]}" --max-new-tokens "$MAX_NEW" --dtype fp32 --arms ar a1:2 a2:4 a30:6 a1:2:clean a2:4:clean \
    --out "$T1" "${DEVICE[@]}" $EXTRA_DECODE
}

table_t2() {
  registered "$MEASURE/l4-bf16-a30" a1 2
  registered "$MEASURE/l4-bf16-a30" a2 4
  registered "$MEASURE/l4-bf16-a30" a30 6
  local dtype=bf16
  if [[ "$REQUIRE_GPU" != 1 ]]; then dtype=fp32; fi
  # shellcheck disable=SC2086
  step "$T2" hard "$PY" -m chat_vpa.e1_decode --model "$IT_MODEL" "${DRAFTERS[@]}" --prompts "$PROMPTS/ifeval.jsonl" \
    "${LIMITS[@]}" --max-new-tokens "$MAX_NEW" --dtype "$dtype" --arms ar a1:2 a2:4 a30:6 --out "$T2" \
    "${DEVICE[@]}" $EXTRA_DECODE
}

# vllm_arm <arm> <tag> <drafter or "">: one engine, one process; the timeout keeps a hung engine from holding the GPU.
vllm_arm() {
  local arm="$1" tag="$2" drafter="$3" assistant=()
  if [[ -n "$drafter" ]]; then assistant=(--assistant "$drafter"); fi
  step "$T4/arms/$tag" soft foreign timeout --kill-after=60 "$VLLM_TIMEOUT" "$VLLM_PY" -m chat_vpa.e1_vllm run \
    --arm "$arm" --tag "$tag" --model "$IT_MODEL" "${assistant[@]}" --prompts "$PROMPTS/ifeval.jsonl" \
    "${LIMITS[@]}" --max-new-tokens "$MAX_NEW" --out "$T4"
}

table_t4() {
  if [[ "$REQUIRE_GPU" != 1 ]]; then log "T4 needs the GPU: skipped in a dry run"; return 0; fi
  [[ -x "$VLLM_PY" ]] || { log "T4 not run: vLLM is not set up ($VLLM_PY)"; return 0; }
  registered "$MEASURE/vllm" a1 6
  registered "$MEASURE/vllm" a2 6
  vllm_arm off off-1 ""
  vllm_arm mtp:6 a1-6 "$DRAFTER"
  vllm_arm mtp:6 a2-6 "$A2"
  vllm_arm off off-2 ""
  if [[ -f "$T4/arms/off-1/.done" ]]; then
    "$PY" -m chat_vpa.e1_vllm summarize --out "$T4" > /dev/null || log "FAILED, going on: the summary of T4"
  fi
}

table_t3() {
  memory_for_cpu_fp32 || return 0
  registered "$MEASURE/cpu-fp32" a1 2
  registered "$MEASURE/cpu-fp32" a2 2
  registered "$MEASURE/cpu-fp32-a30" a30 2
  # shellcheck disable=SC2086
  step "$T3" soft "$PY" -m chat_vpa.e1_decode --model "$IT_MODEL" "${DRAFTERS[@]}" \
    --prompts "$PROMPTS/ifeval-cpu.jsonl" "${LIMITS[@]}" --max-new-tokens "$MAX_NEW" --warmup 1 \
    --arms ar a1:2 a2:2 a30:2 --out "$T3" --device cpu --dtype fp32 --threads "$THREADS" $EXTRA_DECODE
}

score_part() {
  local table
  for table in "$T1" "$T2" "$T4" "$T3"; do
    if [[ ! -f "$table/summary.json" ]]; then log "no table to score: ${table#"$ROOT"/}"; continue; fi
    step "$table/ifeval" soft "$PY" -m chat_vpa.e1_ifeval score --table "$table" --model "$IT_MODEL" \
      --input "$PROMPTS/input_data.jsonl" --checker "$CHECKER" --python "$IFEVAL_PY" --nltk-data "$NLTK_DIR" \
      --home "$ASSETS/home"
  done
}

read_part() {
  local tables=() vllm=() table
  for table in "$T1" "$T2" "$T3"; do
    if [[ -f "$table/ifeval/scores.json" ]]; then tables+=("$table"); fi
  done
  if [[ -f "$T4/ifeval/scores.json" ]]; then vllm=(--vllm "$T4"); fi
  (( ${#tables[@]} + ${#vllm[@]} )) || die "no scored table to read"
  "$PY" -m chat_vpa.e1_ifeval read --tables "${tables[@]}" "${vllm[@]}" --model "$IT_MODEL" \
    --prompts "$PROMPTS/ifeval.jsonl" "${DEVICE[@]}" --beside "$(basename "$T1")=$MEASURE/l4-fp32-a30" \
    "$(basename "$T2")=$MEASURE/l4-bf16-a30" "$(basename "$T3")=$MEASURE/cpu-fp32-a30" "$(basename "$T4")=$MEASURE/vllm" \
    --out "$OUT" > /dev/null || die "the readings failed"
  log "read: ${OUT#"$ROOT"/}/protocol.md"
}

run_all() {
  check_python
  check_gpu_free
  [[ -f "$IT_MODEL/config.json" && -f "$DRAFTER/config.json" && -f "$A2/config.json" && -f "$A30/realiser.pt" ]] \
    || die "the target or a drafter is missing (A2: $A2, A3-0: $A30)"
  local part
  for part in $PARTS; do
    case "$part" in
      prompts) prompts_part ;;
      t1)      table_t1 ;;
      t2)      table_t2 ;;
      t4)      table_t4 ;;
      t3)      table_t3 ;;
      score)   score_part ;;
      read)    read_part ;;
      *)       die "unknown part: $part (prompts, t1, t2, t4, t3, score, read)" ;;
    esac
  done
  log "the protocol run finished: bash scripts/ncp/e1_protocol.sh show"
}

show() {
  if [[ -f "$OUT/protocol.md" ]]; then cat "$OUT/protocol.md"; return 0; fi
  local table tag
  for table in "$T1" "$T2" "$T3"; do
    if [[ -f "$table/.done" ]]; then echo "${table#"$ROOT"/}: done"
    elif [[ -f "$table/samples.jsonl" ]]; then
      echo "${table#"$ROOT"/}: running or stopped, $(wc -l < "$table/samples.jsonl") records written"
    else echo "${table#"$ROOT"/}: not started"; fi
  done
  for tag in off-1 a1-6 a2-6 off-2; do
    if [[ -f "$T4/arms/$tag/.done" ]]; then echo "${T4#"$ROOT"/} $tag: done"
    else echo "${T4#"$ROOT"/} $tag: not done"; fi
  done
}

case "$ACTION" in
  launch) start_tmux "e1-protocol" "$OUT/protocol.log" "bash scripts/ncp/e1_protocol.sh run" ;;
  run)    run_all; show ;;
  show)   show ;;
  *)      die "usage: e1_protocol.sh [launch|run|show]" ;;
esac
