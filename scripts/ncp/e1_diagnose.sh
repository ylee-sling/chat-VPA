#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e1_diagnose.sh -- the diagnosis of route (a)'s engine test (docs/e1.md, Section 11.15; 30 November 2026): why A1's
# and A2's copies draft nothing that LiteRT-LM accepts. Three parts, one after the other:
#
#   1. e1_p3.sh selftest             in the foreground, CPU and disk, minutes: Google's own drafter read out by the
#                                    route's mapping and written back as the same function in other numbers
#                                    (OUT/sym) and with noise (OUT/noise), and as a Transformers directory
#   2. e1_p3.sh engine (sym, noise)  in tmux: LiteRT-LM on the two copies, CPU, about half an hour; the reading
#                                    with rule S1 beside Google's file and the control of 29 November
#   3. e1_step1.sh run-count-litert  in tmux, after it: A1, A2 and the LiteRT drafter in Transformers, counted on
#                                    the float target; minutes of the GPU
#
#   bash scripts/ncp/e1_diagnose.sh          part 1 here, then parts 2 and 3 in a detached tmux session
#                                            ("e1-diagnose"), and return
#   bash scripts/ncp/e1_diagnose.sh show     the self-test's reports, the engine's reading, the count (what the
#                                            author pastes back)
#
# The times are predicted. The machine must be idle (the engine's speeds; one GPU job at a time). Every part skips
# what it has finished; a part that fails does not stop the next one. DIAGNOSE [engine count] names the tmux parts.
# Never `git pull` while it runs. Never shuts the server down.
set -euo pipefail
PASS_VARS="DIAGNOSE"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DIAGNOSE="${DIAGNOSE:-engine count}"
LOG="$(runs_dir runs/e1-diagnose)/diagnose.log"

run() {
  local part
  for part in $DIAGNOSE; do
    log "=== $part"
    case "$part" in
      engine) ENGINE_TAGS="sym noise" bash scripts/ncp/e1_p3.sh engine \
                || log "the engine's runs stopped with an error; continuing" ;;
      count)  bash scripts/ncp/e1_step1.sh run-count-litert || log "the count stopped with an error; continuing" ;;
      *)      die "DIAGNOSE holds '$part'; its parts are engine and count" ;;
    esac
  done
  log "the diagnosis finished: bash scripts/ncp/e1_diagnose.sh show"
}

show() {
  echo "################ the self-test's files (bash scripts/ncp/e1_p3.sh show-selftest)"
  bash scripts/ncp/e1_p3.sh show-selftest 2>&1 || true
  echo
  echo "################ the engine's reading (the first report of bash scripts/ncp/e1_p3.sh show-engine)"
  local dir found=0
  for dir in "$ROOT"/runs/e1-p3/engine/read-*/; do
    if [[ -f "$dir/engine.md" ]]; then cat "$dir/engine.md"; echo; found=1; fi
  done
  if [[ "$found" == 0 ]]; then echo "engine: not read"; fi
  echo "################ the LiteRT drafter in Transformers (bash scripts/ncp/e1_step1.sh show-litert)"
  bash scripts/ncp/e1_step1.sh show-litert 2>&1 || true
  if command -v tmux >/dev/null && tmux has-session -t "=e1-diagnose" 2>/dev/null; then
    echo "(tmux session 'e1-diagnose' is still running: tail -n 5 $LOG)"
  fi
}

case "${1:-launch}" in
  launch) bash scripts/ncp/e1_p3.sh selftest
          start_tmux "e1-diagnose" "$LOG" "bash scripts/ncp/e1_diagnose.sh run" ;;
  run)    run ;;
  show)   show ;;
  *)      die "usage: e1_diagnose.sh [launch|run|show]" ;;
esac
