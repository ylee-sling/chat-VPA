#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e1_queue.sh -- the author's schedule of 29 November 2026 (docs/e1.md, Section 11.14), one part after the other in
# one tmux session (one job at a time; the first part needs the machine to itself):
#
#   1. e1_p3.sh engine              LiteRT-LM on Google's file, A1's and A2's copies and the control; about 1 h
#   2. e1_step1.sh run-a3-measure   A3-0's float32 decode table on the L4 and its readings; about 2.2 h
#   3. e1_step1.sh run-a3-oracle    A3-oracle's training and the counts with the oracle gate; about 19 h
#
#   bash scripts/ncp/e1_queue.sh          start in a detached tmux session ("e1-queue") and return
#   bash scripts/ncp/e1_queue.sh show     the engine's reading, then every A3 run (what the author pastes back)
#
# The schedule of 30 November 2026 (Section 11.16) is two other parts, named in QUEUE for both commands:
#
#   QUEUE="held tables" bash scripts/ncp/e1_queue.sh          and the same with "show"
#
#   held     e1_p3.sh held (CPU, minutes), then e1_step1.sh run-count-held: A1 and A2 as their LiteRT copies hold
#            them and with 8-bit inputs, counted on the float target; about half an hour of the GPU
#   tables   e1_step1.sh run-a3-tables: A3-0 in bfloat16 on the L4 and in float32 on the CPU; about an hour each
#
# The schedule of 30 November 2026, 22:15 KST (Section 11.17): QUEUE="static b1"
#
#   static   e1_p3.sh ranges (CPU, seconds): the activation ranges of the drafter's graph; e1_step1.sh
#            run-count-static: each drafter's own ranges calibrated and every drafter counted with the file's ranges
#            and with its own (rules V1, V2; under an hour of the GPU); then, only if V1 and V2 call for them,
#            e1_p3.sh cal (A1's and A2's copies with their own ranges; CPU, minutes) and the engine on them (rule
#            V3; about an hour, the machine idle)
#   b1       e1_step1.sh run-b1: B1's timing, its guard (B1_MAX_HOURS, default 35), its run and its count; 20 to 35
#            hours of the L4
#
# The times are predicted. Run `bash scripts/ncp/e1_p3.sh route` first: the engine part skips a copy that the route
# has not written. Every part runs with its defaults and skips what it has finished; a part that fails does not
# stop the next one. QUEUE [engine measure oracle] names the parts to run and to show. Never `git pull` while it
# runs. Never shuts the server down.
set -euo pipefail
PASS_VARS="QUEUE B1_MAX_HOURS"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
QUEUE="${QUEUE:-engine measure oracle}"
LOG="$(runs_dir runs/e1-queue)/queue.log"

# static_part: Section 11.17's diagnosis, the engine only on copies that V1 and V2 called for.
static_part() {
  bash scripts/ncp/e1_p3.sh ranges || return 1
  bash scripts/ncp/e1_step1.sh run-count-static || return 1
  bash scripts/ncp/e1_p3.sh cal || return 1
  if [[ -s runs/e1-p3/a1-cal/gemma-4-E2B-it.litertlm && -s runs/e1-p3/a2-cal/gemma-4-E2B-it.litertlm ]]; then
    ENGINE_TAGS="a1-cal a2-cal" bash scripts/ncp/e1_p3.sh engine || return 1
  else
    log "no calibrated copies (V1 and V2 did not call for them): the engine is not run"
  fi
}

run() {
  local part
  for part in $QUEUE; do
    log "=== $part"
    case "$part" in
      engine)  bash scripts/ncp/e1_p3.sh engine || log "the engine test stopped with an error; continuing" ;;
      measure) bash scripts/ncp/e1_step1.sh run-a3-measure || log "a3-measure stopped with an error; continuing" ;;
      oracle)  bash scripts/ncp/e1_step1.sh run-a3-oracle || log "a3-oracle stopped with an error; continuing" ;;
      held)    { bash scripts/ncp/e1_p3.sh held && bash scripts/ncp/e1_step1.sh run-count-held; } \
                 || log "the count of the copies stopped with an error; continuing" ;;
      tables)  bash scripts/ncp/e1_step1.sh run-a3-tables || log "A3-0's tables stopped with an error; continuing" ;;
      static)  static_part || log "the static diagnosis stopped with an error; continuing" ;;
      b1)      bash scripts/ncp/e1_step1.sh run-b1 || log "B1 stopped (its time guard or an error); continuing" ;;
      *)       die "QUEUE holds '$part'; its parts are engine, measure, oracle, held, tables, static and b1" ;;
    esac
  done
  log "the queue finished: bash scripts/ncp/e1_queue.sh show"
}

show() {
  local part a3=0
  for part in $QUEUE; do
    case "$part" in
      engine)  echo "################ the engine test (bash scripts/ncp/e1_p3.sh show-engine)"
               bash scripts/ncp/e1_p3.sh show-engine 2>&1 || true; echo ;;
      held)    echo "################ the copies read back (bash scripts/ncp/e1_p3.sh show-held)"
               bash scripts/ncp/e1_p3.sh show-held 2>&1 || true; echo
               echo "################ their counts (bash scripts/ncp/e1_step1.sh show-held)"
               bash scripts/ncp/e1_step1.sh show-held 2>&1 || true; echo ;;
      static)  echo "################ the file's activation ranges (bash scripts/ncp/e1_p3.sh show-ranges)"
               bash scripts/ncp/e1_p3.sh show-ranges 2>&1 || true; echo
               echo "################ the static count (bash scripts/ncp/e1_step1.sh show-static)"
               bash scripts/ncp/e1_step1.sh show-static 2>&1 || true; echo
               if [[ -d runs/e1-p3/engine/a1-cal-cpu ]]; then
                 echo "################ the engine on the calibrated copies (bash scripts/ncp/e1_p3.sh show-engine)"
                 bash scripts/ncp/e1_p3.sh show-engine 2>&1 || true; echo
               fi ;;
      b1)      echo "################ B1 (bash scripts/ncp/e1_step1.sh show-b1)"
               bash scripts/ncp/e1_step1.sh show-b1 2>&1 || true; echo ;;
      measure|oracle|tables) a3=1 ;;
    esac
  done
  if [[ "$a3" == 1 ]]; then
    echo "################ A3 (bash scripts/ncp/e1_step1.sh show-a3)"
    bash scripts/ncp/e1_step1.sh show-a3 2>&1 || true
  fi
  if command -v tmux >/dev/null && tmux has-session -t "=e1-queue" 2>/dev/null; then
    echo "(tmux session 'e1-queue' is still running: tail -n 5 $LOG)"
  fi
}

case "${1:-launch}" in
  launch) start_tmux "e1-queue" "$LOG" "bash scripts/ncp/e1_queue.sh run" ;;
  run)    run ;;
  show)   show ;;
  *)      die "usage: e1_queue.sh [launch|run|show]" ;;
esac
