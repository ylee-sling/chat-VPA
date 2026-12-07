#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e1_gap.sh -- the gap between the static simulation and the engine (docs/e1.md, Section 11.18; rules W1 to W4):
# does LiteRT-LM's drafter position (the query at q - 1, Transformers' at q) or its 8-bit cache explain why the
# calibrated copies accept about a tenth of Google's drafts in the engine while the simulation keeps two thirds?
# About an hour and a half of the L4 and as long again of the CPU (predicted); it needs the machine to itself.
#
#   bash scripts/ncp/e1_gap.sh          start in tmux (session e1-gap) and return
#   bash scripts/ncp/e1_gap.sh run      the same in the foreground
#   bash scripts/ncp/e1_gap.sh show     the reports (what the author pastes back), or where the run stands
#   bash scripts/ncp/e1_gap.sh reread   the engine runs counted again by the runtime's rollback (Section 11.20:
#                                       T = n + R + A - D) and W1 to W4 read over them (runs/e1-gap/read-rollback);
#                                       CPU, seconds; whether it replaces the registered reading is the author's call
#   bash scripts/ncp/e1_gap.sh show-reread
#
# Its parts (PARTS), in order, each skipped once done:
#   fold       A1's and A2's query projections turned by one position (chat_vpa/e1_gap.py fold): the copies' read-back
#              drafters (runs/e1-p3/a1-held, a2-held) for the counts, and A1 and A2 themselves for the copies; CPU
#   calibrate  the folded read-back drafters' own activation ranges at LiteRT-LM's convention with the engine's cache
#              (lt+kv), on the first CALIBRATION training rollouts; the L4
#   count      W2 and W3's counts along the float32 table's continuations at G = 2, 3 and 4 (19 counts); the L4
#   decide     W2 and W3 read (runs/e1-gap/count/decision.json): which folded copies are written
#   copies     the folded copies a1-fold and a2-fold (A1's and A2's folded weights, their own ranges at lt+kv) written
#              into copies of Google's file by route (a), only where W2 and W3 call for them; CPU, LiteRT-LM's
#              environment
#   engine     LiteRT-LM on Google's file, the control, a1-cal, a2-cal and the folded copies written: one engine per
#              prompt, the drafter's own counters read from the runtime's log (W1, W4); CPU, ENGINE_PROMPTS prompts
#   read       W1 to W4 over all of it (runs/e1-gap/read/reading.md)
#
# Variables (defaults in brackets): OUT [runs/e1-gap]   ASSETS [runs/assets]   STEP1 [runs/e1-step1]   P3 [runs/e1-p3]
# PARTS ["fold calibrate count decide copies engine read"]   CALIBRATION [200]   ENGINE_PROMPTS [50]   THREADS [4]
# MAX_NEW [256]   PER_ENGINE [1] (prompts per engine)   For dry runs only: EXTRA_COUNT [], EXTRA_CAL [].
# Never shuts the server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="OUT ASSETS STEP1 P3 PARTS CALIBRATION ENGINE_PROMPTS THREADS MAX_NEW PER_ENGINE EXTRA_COUNT EXTRA_CAL"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
OUT="$(runs_dir "${OUT:-runs/e1-gap}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
STEP1="$(runs_dir "${STEP1:-runs/e1-step1}")"
P3="$(runs_dir "${P3:-runs/e1-p3}")"
PARTS="${PARTS:-fold calibrate count decide copies engine read}"
CALIBRATION="${CALIBRATION:-200}"
ENGINE_PROMPTS="${ENGINE_PROMPTS:-50}"
THREADS="${THREADS:-4}"
MAX_NEW="${MAX_NEW:-256}"
PER_ENGINE="${PER_ENGINE:-1}"
EXTRA_COUNT="${EXTRA_COUNT:-}"
EXTRA_CAL="${EXTRA_CAL:-}"
IT_MODEL="$ASSETS/models/gemma-4-E2B-it"
DRAFTER="$ASSETS/models/gemma-4-E2B-it-assistant"
A2="$STEP1/a2/final"
PROMPTS="$ASSETS/prompts/dev.jsonl"
TABLE="$STEP1/measure/l4-fp32"
ROLLOUTS="$STEP1/rollouts/train"
OWN="$STEP1/static"
LITERT_PY="$ASSETS/venvs/litert/bin/python"
LITERT_MODEL="$ASSETS/litert/gemma-4-E2B-it.litertlm"
NAME="$(basename "$LITERT_MODEL")"
FILE_RANGES="$P3/route/ranges/ranges.json"
MAPPING="$P3/route/relate/mapping.json"
REFERENCE="$P3/engine/google-cpu/samples.jsonl"
SPEED="$P3/engine/read-cpu/engine.json"
DEVICE=()
if [[ "$REQUIRE_GPU" != 1 ]]; then DEVICE=(--device cpu); fi

# step <directory> <command...>: run once, its report in <directory>/stdout.md.
step() {
  local dir="$1"; shift
  if [[ -f "$dir/.done" ]]; then log "done already: ${dir#"$ROOT"/}"; return 0; fi
  mkdir -p "$dir"
  log "start: ${dir#"$ROOT"/}"
  if "$@" > "$dir/stdout.md" 2> "$dir/log"; then
    touch "$dir/.done"
    log "finished: ${dir#"$ROOT"/}"
  else
    tail -n 5 "$dir/log" >&2
    die "failed: ${dir#"$ROOT"/} ($dir/log)"
  fi
}

# foreign <command...>: LiteRT-LM's environment, with a home of its own under runs/assets.
foreign() {
  mkdir -p "$ASSETS/home"
  env -u PYTORCH_CUDA_ALLOC_CONF HOME="$ASSETS/home" XDG_CACHE_HOME="$ASSETS/home/.cache" \
    XDG_CONFIG_HOME="$ASSETS/home/.config" DO_NOT_TRACK=1 "$@"
}

needs() {
  local path
  for path in "$@"; do
    [[ -e "$path" ]] || die "missing: ${path#"$ROOT"/} (Sections 11.16 and 11.17 write it)"
  done
}

fold_part() {
  check_python
  needs "$P3/a1-held/extracted.json" "$P3/a2-held/extracted.json" "$DRAFTER/config.json" "$A2/config.json"
  step "$OUT/fold/a1-held" "$PY" -m chat_vpa.e1_gap fold --drafter "$P3/a1-held" --out "$OUT/fold/a1-held"
  step "$OUT/fold/a2-held" "$PY" -m chat_vpa.e1_gap fold --drafter "$P3/a2-held" --out "$OUT/fold/a2-held"
  step "$OUT/fold/a1" "$PY" -m chat_vpa.e1_gap fold --drafter "$DRAFTER" --out "$OUT/fold/a1"
  step "$OUT/fold/a2" "$PY" -m chat_vpa.e1_gap fold --drafter "$A2" --out "$OUT/fold/a2"
}

calibrate_part() {
  check_python
  check_gpu_free
  needs "$FILE_RANGES" "$ROLLOUTS/.done" "$OUT/fold/a1-held/.done" "$OUT/fold/a2-held/.done"
  # shellcheck disable=SC2086
  step "$OUT/calibrate" "$PY" -m chat_vpa.e1_gap calibrate --model "$IT_MODEL" --ranges "$FILE_RANGES" \
    --rollouts "$ROLLOUTS" --limit "$CALIBRATION" --convention lt+kv --drafter "a1-fold=$OUT/fold/a1-held" \
    --drafter "a2-fold=$OUT/fold/a2-held" --out "$OUT/calibrate" "${DEVICE[@]}" $EXTRA_CAL
}

count_part() {
  check_python
  check_gpu_free
  needs "$TABLE/summary.json" "$FILE_RANGES" "$P3/litert-drafter/extracted.json" "$OWN/a1-held/ranges.json" \
    "$OWN/a2-held/ranges.json" "$OUT/calibrate/.done"
  # shellcheck disable=SC2086
  step "$OUT/count" "$PY" -m chat_vpa.e1_gap count --model "$IT_MODEL" --table "$TABLE" --prompts "$PROMPTS" \
    --ranges "$FILE_RANGES" --litert "$P3/litert-drafter" --a1 "$P3/a1-held" --a2 "$P3/a2-held" \
    --a1-own "$OWN/a1-held/ranges.json" --a2-own "$OWN/a2-held/ranges.json" --a1-fold "$OUT/fold/a1-held" \
    --a2-fold "$OUT/fold/a2-held" --a1-fold-own "$OUT/calibrate/a1-fold/ranges.json" \
    --a2-fold-own "$OUT/calibrate/a2-fold/ranges.json" --lengths 2 3 4 --out "$OUT/count" "${DEVICE[@]}" $EXTRA_COUNT
}

decide_part() {
  needs "$OUT/count/.done"
  "$PY" -m chat_vpa.e1_gap read --count "$OUT/count" --out "$OUT/count" > /dev/null \
    || die "W2 and W3 could not be read ($OUT/count)"
  log "W2 and W3 read: $OUT/count/reading.md"
}

# written <drafter>: whether W2 and W3 call for that drafter's folded copy (decision.json's make_copies).
written() {
  "$PY" -I - "$OUT/count/decision.json" "$1" <<'PYEOF'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8"))["make_copies"].get(sys.argv[2]) else 1)
PYEOF
}

copies_part() {
  needs "$OUT/count/decision.json"
  local short
  for short in a1 a2; do
    if ! written "$short"; then
      log "W2 and W3 do not call for $short's folded copy: not written"
      continue
    fi
    [[ -x "$LITERT_PY" && -s "$LITERT_MODEL" ]] || die "LiteRT-LM is not set up ($LITERT_PY, $LITERT_MODEL)"
    needs "$MAPPING" "$OUT/fold/$short/.done" "$OUT/calibrate/$short-fold/ranges.json"
    step "$OUT/copies/$short-fold" foreign "$LITERT_PY" -m chat_vpa.e1_p3_route patch --model "$LITERT_MODEL" \
      --weights "$OUT/fold/$short" --mapping "$MAPPING" --shared mean --int4 mse \
      --ranges "$OUT/calibrate/$short-fold/ranges.json" --out "$OUT/copies/$short-fold/$NAME"
  done
}

# file_of <tag>: the .litertlm file an engine run of that tag reads.
file_of() {
  case "$1" in
    google)           echo "$LITERT_MODEL" ;;
    a1-fold|a2-fold)  echo "$OUT/copies/$1/$NAME" ;;
    *)                echo "$P3/$1/$NAME" ;;
  esac
}

engine_part() {
  [[ -x "$LITERT_PY" ]] || die "LiteRT-LM is not set up ($LITERT_PY)"
  check_gpu_free                                       # the machine to itself: no other job beside it
  needs "$REFERENCE"
  local tag file dir
  for tag in google control a1-cal a2-cal a1-fold a2-fold; do
    file="$(file_of "$tag")"
    if [[ ! -s "$file" ]]; then
      case "$tag" in
        a1-fold|a2-fold) log "no folded copy $tag: no engine run of it"; continue ;;
        *) die "missing: ${file#"$ROOT"/}" ;;
      esac
    fi
    dir="$OUT/engine/$tag"
    if [[ -f "$dir/.done" ]]; then log "done already: engine $tag"; continue; fi
    rm -rf "$dir"                                     # no cache or log of an earlier run of this name
    mkdir -p "$dir"
    log "start: engine $tag"
    if foreign "$LITERT_PY" -m chat_vpa.e1_gap engine --model "$file" --prompts "$PROMPTS" --limit "$ENGINE_PROMPTS" \
        --max-new-tokens "$MAX_NEW" --per-engine "$PER_ENGINE" --threads "$THREADS" --cache-dir "$dir/cache" \
        --reference "$REFERENCE" --out "$dir" > "$dir/stdout.md" 2> "$dir/log"; then
      rm -rf "$dir/cache"                             # compiled artifacts of this run only: not kept
      touch "$dir/.done"
      log "finished: engine $tag"
    else
      rm -rf "$dir/cache"
      tail -n 5 "$dir/log" >&2
      die "failed: engine $tag ($dir/log)"
    fi
  done
}

read_part() {
  needs "$OUT/count/.done"
  local runs=() tag speed=()
  for tag in google control a1-cal a2-cal a1-fold a2-fold; do
    if [[ -f "$OUT/engine/$tag/.done" ]]; then runs+=(--engine "$tag=$OUT/engine/$tag"); fi
  done
  if [[ -f "$SPEED" ]]; then speed=(--speed "$SPEED"); else log "no speed reading of 11.17 ($SPEED): W1 is not read"; fi
  "$PY" -m chat_vpa.e1_gap read --count "$OUT/count" "${speed[@]}" "${runs[@]}" --out "$OUT/read" > /dev/null \
    || die "W1 to W4 could not be read ($OUT/read)"
  log "W1 to W4 read: bash scripts/ncp/e1_gap.sh show"
}

# The engine runs counted again by the runtime's rollback (Section 11.20), and W1 to W4 read over them.
reread() {
  check_python
  needs "$OUT/count/.done"
  local runs=() tag speed=()
  for tag in google control a1-cal a2-cal a1-fold a2-fold; do
    [[ -f "$OUT/engine/$tag/.done" ]] || continue
    "$PY" -m chat_vpa.e1_gap recount --run "$OUT/engine/$tag" --out "$OUT/engine-rollback/$tag" > /dev/null \
      || die "the engine run $tag could not be counted again"
    runs+=(--engine "$tag=$OUT/engine-rollback/$tag")
  done
  [[ ${#runs[@]} -gt 0 ]] || die "no engine run to count again under $OUT/engine"
  if [[ -f "$SPEED" ]]; then speed=(--speed "$SPEED"); else log "no speed reading of 11.17 ($SPEED): W1 is not read"; fi
  "$PY" -m chat_vpa.e1_gap read --count "$OUT/count" "${speed[@]}" "${runs[@]}" --out "$OUT/read-rollback" \
    > /dev/null || die "W1 to W4 could not be read ($OUT/read-rollback)"
  log "counted again and read: bash scripts/ncp/e1_gap.sh show-reread"
}

show_reread() {
  local path tag
  for tag in google control a1-cal a2-cal a1-fold a2-fold; do
    path="$OUT/engine-rollback/$tag/engine.md"
    if [[ -f "$path" ]]; then echo "################ ${path#"$ROOT"/}"; cat "$path"; echo; fi
  done
  path="$OUT/read-rollback/reading.md"
  if [[ -f "$path" ]]; then echo "################ ${path#"$ROOT"/}"; cat "$path"
  else echo "${path#"$ROOT"/}: not written (bash scripts/ncp/e1_gap.sh reread)"; fi
}

run_all() {
  [[ -f "$IT_MODEL/config.json" && -f "$PROMPTS" ]] || die "the assets are missing under $ASSETS"
  mkdir -p "$OUT"
  local part
  for part in $PARTS; do
    case "$part" in
      fold)      fold_part ;;
      calibrate) calibrate_part ;;
      count)     count_part ;;
      decide)    decide_part ;;
      copies)    copies_part ;;
      engine)    engine_part ;;
      read)      read_part ;;
      *)         die "unknown part: $part (fold, calibrate, count, decide, copies, engine, read)" ;;
    esac
  done
  log "the diagnosis finished: bash scripts/ncp/e1_gap.sh show"
}

show() {
  local path tag
  for path in "$OUT/fold/a1-held/fold.md" "$OUT/fold/a2-held/fold.md" "$OUT/count/count.md" "$OUT/read/reading.md"; do
    if [[ -f "$path" ]]; then echo "################ ${path#"$ROOT"/}"; cat "$path"; echo
    else echo "${path#"$ROOT"/}: not written"; fi
  done
  for tag in a1 a2; do
    path="$OUT/copies/$tag-fold/patch.md"
    if [[ -f "$path" ]]; then echo "################ ${path#"$ROOT"/}"; tail -n 25 "$path"; echo; fi
  done
  for tag in google control a1-cal a2-cal a1-fold a2-fold; do
    path="$OUT/engine/$tag/engine.md"
    if [[ -f "$path" ]]; then echo "################ ${path#"$ROOT"/}"; cat "$path"; echo
    elif [[ -d "$OUT/engine/$tag" ]]; then echo "engine $tag: running or stopped ($(tail -n 1 "$OUT/engine/$tag/stdout.md" 2>/dev/null))"
    fi
  done
}

case "$ACTION" in
  launch)      start_tmux "e1-gap" "$OUT/gap.log" "bash scripts/ncp/e1_gap.sh run" ;;
  run)         run_all; show ;;
  show)        show ;;
  reread)      reread; show_reread ;;
  show-reread) show_reread ;;
  *)           die "usage: e1_gap.sh [launch|run|show|reread|show-reread]" ;;
esac
