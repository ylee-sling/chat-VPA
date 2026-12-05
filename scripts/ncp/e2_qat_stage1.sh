#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e2_qat_stage1.sh -- E2 Track 2's Stage 1 (docs/e2_qat.md, Section 5; T1 to T9 of 5 December 2026, Stage 0 read the
# same day): the deployed target's own bilingual rollouts in llama.cpp, Google's float assistant trained against the
# mirror of Google's Q4_0 file at T5's precision as a sequential arm and as a one-pass arm, both exported, the cells
# on the L4 and the CPU, the counts on the mirror and the readings U1 to U5. About 10.5 hours (predicted): rollouts
# 2.5 h, each arm 3 h (plus a timing run of a few minutes), the cells about 1.5 h, the rest about half an hour.
#
#   bash scripts/ncp/e2_qat_stage1.sh          start in tmux (session e2-qat1) and return
#   bash scripts/ncp/e2_qat_stage1.sh run      the same in the foreground
#   bash scripts/ncp/e2_qat_stage1.sh show     the reading (what the author pastes back), or where the run stands
#   bash scripts/ncp/e2_qat_stage1.sh dry      in the foreground, on the CPU: the whole pipeline on tiny stand-ins
#                                              (runs/e2-qat-dry/stage1; no download, no GPU; about 2 minutes): it
#                                              checks the code, and measures nothing
#
# Its parts (PARTS), in this order, each skipped once done (a part that stops keeps what it finished):
#   check    llama.cpp's builds (Stage 0's setup), Stage 0's files and its verdict (go)
#   data     the five sources (T6): UltraChat-200K train_sft (E1's download), Dolly and CodeAlpaca (E2's downloads),
#            KoCommercial-Dataset and kullm-v2, each at the Hub's commit, hashed: RUN/data.json
#   prompts  the mix: 45% English, 45% Korean, 10% format directives; IFEval and IFEval-Ko left out: RUN/prompts
#   rollouts the target's own greedy rollouts on the L4 (llama.cpp, PARALLEL slots, up to 1,024 new tokens), the
#            held-out 256 first, for ROLLOUT_HOURS; it stops Stage 1 if fewer than 6,000 training rollouts are written
#   seq      the sequential arm: a timing run of TIMING_STEPS steps, then ARM_HOURS
#   onepass  the one-pass arm (4 slots): the same
#   export   both arms to llama.cpp's F16 and T5 files, mirrored back, the trained forward pass checked against them
#   gpu      the L4's cells: plain, Google's QAT and float assistants and the sequential arm at G = 1 .. 4, plain again
#   cpu      the CPU's cells (THREADS threads): plain, Google's QAT assistant and the sequential arm at G = 1 .. 4
#   count    the four drafters counted on the mirror (float32, on the L4)
#   read     the readings: RUN/stage1.md
#
# Variables (defaults in brackets): RUN [runs/e2-qat/stage1]   STAGE0 [runs/e2-qat/stage0]   ASSETS [runs/assets]
# LLAMA [ASSETS/llama.cpp]   PARTS [all of the above]   COUNT [60000] (prompts; the budget decides how many are rolled
# out)   HELD_OUT [256]   PARALLEL [32]   SLOT_CONTEXT [3072]   N_PREDICT_ROLLOUT [1024]   ROLLOUT_HOURS [2.5]
# MIN_TRAIN [6000]   ARM_HOURS [3]   TIMING_STEPS [30]   MAX_EPOCHS [4]   THREADS [4]   SESSION [e2-qat1]   HF_TOKEN,
# if the Hub asks for one. For the dry run: DRY [runs/e2-qat-dry]. Never shuts the server down. Do not git pull
# while it runs.
set -euo pipefail
PASS_VARS="RUN STAGE0 ASSETS LLAMA PARTS COUNT HELD_OUT PARALLEL SLOT_CONTEXT N_PREDICT_ROLLOUT ROLLOUT_HOURS MIN_TRAIN \
ARM_HOURS TIMING_STEPS MAX_EPOCHS THREADS SESSION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-launch}"
SESSION="${SESSION:-e2-qat1}"
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/e2-qat-dry}")"
  RUN="$DRY/stage1"
  STAGE0="$DRY/stage0-for-stage1"
fi
RUN="$(runs_dir "${RUN:-runs/e2-qat/stage1}")"
STAGE0="$(runs_dir "${STAGE0:-runs/e2-qat/stage0}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
LLAMA="$(runs_dir "${LLAMA:-$ASSETS/llama.cpp}")"
PARTS="${PARTS:-check data prompts rollouts seq onepass export gpu cpu count read}"
COUNT="${COUNT:-60000}"
HELD_OUT="${HELD_OUT:-256}"
PARALLEL="${PARALLEL:-32}"
SLOT_CONTEXT="${SLOT_CONTEXT:-3072}"
N_PREDICT_ROLLOUT="${N_PREDICT_ROLLOUT:-1024}"
ROLLOUT_HOURS="${ROLLOUT_HOURS:-2.5}"
MIN_TRAIN="${MIN_TRAIN:-6000}"
ARM_HOURS="${ARM_HOURS:-3}"
TIMING_STEPS="${TIMING_STEPS:-30}"
MAX_EPOCHS="${MAX_EPOCHS:-4}"
THREADS="${THREADS:-4}"
IFEVAL_INPUT="$ASSETS/ifeval/instruction_following_eval/data/input_data.jsonl"
STAGE1=(-m chat_vpa.e2_qat_stage1)

online() {
  # Downloads only: the Hub's caches stay under runs/assets.
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="$ASSETS/hub-cache" HF_XET_CACHE="$ASSETS/hub-cache/xet"
}

check() {
  [[ -f "$LLAMA/backend.json" ]] || die "$LLAMA/backend.json is missing: bash scripts/ncp/e2_qat_stage0.sh setup"
  "$PY" -c "import json, sys; sys.exit(0 if 'gpu' in json.load(open('$LLAMA/backend.json')) else 1)" \
    || die "no GPU build in $LLAMA/backend.json (Stage 0's setup says why)"
  local file
  for file in models.json prompts.jsonl stage0.json; do
    [[ -f "$STAGE0/$file" ]] || die "$STAGE0/$file is missing: Stage 0 has not been read (bash scripts/ncp/e2_qat_stage0.sh)"
  done
  "$PY" - "$STAGE0/stage0.json" <<'PYEOF' || die "Stage 0 does not say go"
import json, sys
gates = json.load(open(sys.argv[1]))["gates"]
print(f"Stage 0: {gates['verdict']} (K0-3 {gates['K0-3']}, Q3 {gates['Q3']})")
sys.exit(0 if gates["verdict"].startswith("go") else 1)
PYEOF
  "$PY" -c "import gguf, pyarrow" || die "gguf-py or pyarrow is missing in $PY (Stage 0's setup adds gguf-py)"
}

data() {
  if [[ -f "$RUN/data.json" ]]; then
    log "data: done ($RUN/data.json)"
    return 0
  fi
  ( online; "$PY" "${STAGE1[@]}" data --assets "$ASSETS" --out "$RUN/data.json" )
}

prompts() {
  if [[ -f "$RUN/prompts/manifest.json" ]]; then
    log "prompts: done ($RUN/prompts)"
    return 0
  fi
  [[ -f "$IFEVAL_INPUT" ]] || die "$IFEVAL_INPUT is missing (Stage 0's prompts step fetches IFEval)"
  compgen -G "$ASSETS/data/ifeval_ko/data/*.parquet" > /dev/null \
    || die "IFEval-Ko is missing under $ASSETS/data/ifeval_ko (Stage 0's prompts step downloads it)"
  "$PY" -m chat_vpa.e2_qat_data prompts --data "$RUN/data.json" --ifeval "$IFEVAL_INPUT" \
    --ifeval-ko "$ASSETS"/data/ifeval_ko/data/*.parquet --count "$COUNT" --held-out "$HELD_OUT" --out "$RUN/prompts"
}

rollouts() {
  if [[ -f "$RUN/rollouts/gate.json" ]]; then
    "$PY" -c "import json, sys; g = json.load(open('$RUN/rollouts/gate.json')); print(f\"rollouts: done, {g['written']} training rollouts\"); sys.exit(0 if g['holds'] else 3)" \
      || return 3
    return 0
  fi
  check_gpu_free
  "$PY" -m chat_vpa.e2_qat_rollouts write --prompts "$RUN/prompts" --models "$STAGE0/models.json" \
    --backend "$LLAMA/backend.json" --device gpu --out "$RUN/rollouts" --hours "$ROLLOUT_HOURS" \
    --parallel "$PARALLEL" --context "$((PARALLEL * SLOT_CONTEXT))" --n-predict "$N_PREDICT_ROLLOUT" \
    --min-train "$MIN_TRAIN"
}

# arm <seq|onepass> [train options...]: the timing run, then the run (each resumes from its last.pt).
arm() {
  local name="$1"; shift
  local dir="$RUN/train/$name"
  if [[ -f "$dir/final/training.json" ]]; then
    log "$name: done ($dir/final)"
    return 0
  fi
  check_gpu_free
  if [[ ! -f "$dir/timing/timing.json" ]]; then
    "$PY" -m chat_vpa.e2_qat_train --arm "$name" --stage0 "$STAGE0" --rollouts "$RUN/rollouts" \
      --run "$dir/timing" --start "$RUN/train/start" --timing "$TIMING_STEPS" "$@"
  fi
  "$PY" -m chat_vpa.e2_qat_train --arm "$name" --stage0 "$STAGE0" --rollouts "$RUN/rollouts" --run "$dir" \
    --start "$RUN/train/start" --timing-from "$dir/timing" --hours "$ARM_HOURS" --max-epochs "$MAX_EPOCHS" "$@"
}

export_arms() {
  local name
  for name in seq onepass; do
    if [[ -f "$RUN/export/$name/export.json" ]]; then
      log "export $name: done"
      continue
    fi
    "$PY" "${STAGE1[@]}" export --run "$RUN" --arm "$name" --llama "$LLAMA"
  done
}

cells() {
  local device="$1" backend="$2"; shift 2
  [[ "$device" != gpu ]] || check_gpu_free
  "$PY" "${STAGE1[@]}" cells --run "$RUN" --stage0 "$STAGE0" --device "$device" --backend "$backend" \
    --threads "$THREADS" "$@"
}

count_mirror() {
  if [[ -f "$RUN/count.json" ]]; then
    log "count: done ($RUN/count.json)"
    return 0
  fi
  check_gpu_free
  "$PY" "${STAGE1[@]}" count --run "$RUN" --stage0 "$STAGE0"
}

run_all() {
  mkdir -p "$RUN"
  check_python
  log "E2 Track 2, Stage 1: $RUN (Stage 0: $STAGE0; parts: $PARTS)"
  local part status
  for part in $PARTS; do
    log "== $part"
    case "$part" in
      check)    check ;;
      data)     data ;;
      prompts)  prompts ;;
      rollouts) status=0
                rollouts || status=$?
                if [[ "$status" == 3 ]]; then
                  log "STOP: fewer than $MIN_TRAIN training rollouts were written (T7); Stage 1 ends here"
                  return 0
                fi
                [[ "$status" == 0 ]] || die "the rollouts stopped (status $status); bash scripts/ncp/e2_qat_stage1.sh run resumes them" ;;
      seq)      arm seq ;;
      onepass)  arm onepass ;;
      export)   export_arms ;;
      gpu)      cells gpu "$LLAMA/backend.json" || log "gpu: stopped (the cells that finished are kept)" ;;
      cpu)      cells cpu "$LLAMA/backend.json" || log "cpu: stopped (the cells that finished are kept)" ;;
      count)    count_mirror || log "count: stopped" ;;
      read)     "$PY" "${STAGE1[@]}" read --run "$RUN" --stage0 "$STAGE0" > /dev/null ;;
      *)        die "unknown part '$part'" ;;
    esac
  done
  log "Stage 1 finished: bash scripts/ncp/e2_qat_stage1.sh show"
}

# dry: the whole pipeline on tiny stand-ins (e2_qat_stage0.build_tiny's target and assistants; five tiny sources), on
# the CPU, with llama.cpp's CPU build standing in for the GPU build: short rollouts, a timing run and a few steps of
# each arm, both exports, every cell with short responses, the counts, the reading. It needs Stage 0's setup.
dry() {
  check_python
  [[ -f "$LLAMA/backend.json" ]] || die "$LLAMA/backend.json is missing: bash scripts/ncp/e2_qat_stage0.sh setup"
  rm -rf "$RUN" "$STAGE0"
  mkdir -p "$RUN" "$STAGE0"
  "$PY" - "$LLAMA/backend.json" "$STAGE0/backend.json" <<'PYEOF'
import json, sys
cpu = json.load(open(sys.argv[1]))["cpu"]
json.dump({"cpu": cpu, "gpu": {**cpu, "stands_in": "the CPU build in place of the GPU build (dry run)"}},
          open(sys.argv[2], "w"), indent=2)
PYEOF
  "$PY" -m chat_vpa.e2_qat_stage0 models --tiny --assets "$DRY/assets" --llama "$LLAMA" --out "$STAGE0/models.json"
  "$PY" -m chat_vpa.e2_qat_stage0 prompts --assets "$DRY/assets" --models "$STAGE0/models.json" \
    --out "$STAGE0/prompts.jsonl"
  "$PY" "${STAGE1[@]}" tiny-sources --out "$RUN/sources"
  "$PY" -m chat_vpa.e2_qat_data prompts --data "$RUN/sources/data.json" --count 120 --held-out 16 --out "$RUN/prompts"
  "$PY" -m chat_vpa.e2_qat_rollouts write --prompts "$RUN/prompts" --models "$STAGE0/models.json" \
    --backend "$STAGE0/backend.json" --device gpu --out "$RUN/rollouts" --hours 0.2 --parallel 4 --context 1024 \
    --n-predict 48 --chunk 32 --threads 2 --min-train 50
  local name
  for name in seq onepass; do
    "$PY" -m chat_vpa.e2_qat_train --arm "$name" --stage0 "$STAGE0" --rollouts "$RUN/rollouts" \
      --run "$RUN/train/$name/timing" --start "$RUN/train/start" --timing 12 --target-dtype fp32 --device cpu \
      > "$RUN/train-$name-timing.log" 2>&1 || { tail -n 20 "$RUN/train-$name-timing.log"; die "the $name timing run failed"; }
    "$PY" -m chat_vpa.e2_qat_train --arm "$name" --stage0 "$STAGE0" --rollouts "$RUN/rollouts" --run "$RUN/train/$name" \
      --start "$RUN/train/start" --timing-from "$RUN/train/$name/timing" --hours 0.01 --max-epochs 1 \
      --target-dtype fp32 --device cpu > "$RUN/train-$name.log" 2>&1 \
      || { tail -n 20 "$RUN/train-$name.log"; die "the $name run failed"; }
    grep -h "^$name\|^saved" "$RUN/train-$name-timing.log" "$RUN/train-$name.log" || true
  done
  export_arms
  cells gpu "$STAGE0/backend.json" --context 512 --n-predict 40
  cells cpu "$STAGE0/backend.json" --context 512 --n-predict 40
  "$PY" "${STAGE1[@]}" count --run "$RUN" --stage0 "$STAGE0" --device cpu
  "$PY" "${STAGE1[@]}" read --run "$RUN" --stage0 "$STAGE0" > /dev/null
  "$PY" - "$RUN" <<'PYEOF'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
result = json.loads((run / "stage1.json").read_text())
failed = [name for name, cell in result["cells"].items() if cell["state"] != "done"]
training = result["training"]
problems = failed + [f"{arm}: export not exact" for arm in ("seq", "onepass") if not training[arm].get("export_exact")]
problems += [f"{arm}: step 0 is not T5's file" for arm in ("seq", "onepass") if not training[arm].get("start_exact")]
problems += [f"count {k}: {v['not_run']}" for k, v in result["counts"].items() if "not_run" in v]
print(f"dry run: {len(result['cells']) - len(failed)} of {len(result['cells'])} cells done; exports exact; "
      f"U1 {result['u1']['holds']}, U4 {result['u4'].get('holds')}; {result['verdict']['stage2']}")
if problems:
    sys.exit("dry run: " + "; ".join(problems))
PYEOF
  log "dry run finished: $RUN/stage1.md (stand-ins: no number in it is about Gemma 4)"
}

show() {
  "$PY" "${STAGE1[@]}" show --run "$RUN"
  if [[ ! -f "$RUN/stage1.md" && -f "$RUN/stage1.log" ]]; then
    echo
    echo "last lines of $RUN/stage1.log:"
    tail -n 15 "$RUN/stage1.log"
  fi
}

case "$ACTION" in
  launch) check_gpu_free
          start_tmux "$SESSION" "$RUN/stage1.log" "bash scripts/ncp/e2_qat_stage1.sh run" ;;
  run)    run_all; show ;;
  show)   show ;;
  dry)    dry ;;
  *)      die "usage: e2_qat_stage1.sh [launch|run|show|dry]" ;;
esac
