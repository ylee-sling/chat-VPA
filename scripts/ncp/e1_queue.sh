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
# The times are predicted. Run `bash scripts/ncp/e1_p3.sh route` first: the engine part skips a copy that the route
# has not written. Every part runs with its defaults and skips what it has finished; a part that fails does not
# stop the next one. QUEUE [engine measure oracle] names the parts to run. Never `git pull` while it runs. Never
# shuts the server down.
set -euo pipefail
PASS_VARS="QUEUE"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
QUEUE="${QUEUE:-engine measure oracle}"
LOG="$(runs_dir runs/e1-queue)/queue.log"

run() {
  local part
  for part in $QUEUE; do
    log "=== $part"
    case "$part" in
      engine)  bash scripts/ncp/e1_p3.sh engine || log "the engine test stopped with an error; continuing" ;;
      measure) bash scripts/ncp/e1_step1.sh run-a3-measure || log "a3-measure stopped with an error; continuing" ;;
      oracle)  bash scripts/ncp/e1_step1.sh run-a3-oracle || log "a3-oracle stopped with an error; continuing" ;;
      *)       die "QUEUE holds '$part'; its parts are engine, measure and oracle" ;;
    esac
  done
  log "the queue finished: bash scripts/ncp/e1_queue.sh show"
}

show() {
  echo "################ the engine test (bash scripts/ncp/e1_p3.sh show-engine)"
  bash scripts/ncp/e1_p3.sh show-engine 2>&1 || true
  echo
  echo "################ A3 (bash scripts/ncp/e1_step1.sh show-a3)"
  bash scripts/ncp/e1_step1.sh show-a3 2>&1 || true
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
