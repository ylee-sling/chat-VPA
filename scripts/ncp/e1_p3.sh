#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e1_p3.sh -- P3 of E1's Step 1 (docs/e1.md, Section 11.7): what LiteRT-LM's model file holds, and the null test of
# repacking it with the builder that ships with LiteRT-LM. CPU and disk only: no GPU, so it may run while a GPU job
# runs (it runs niced); minutes.
#
#   bash scripts/ncp/e1_p3.sh            inspect, then repack, in the foreground
#   bash scripts/ncp/e1_p3.sh inspect    the header, every section, every TFLite graph's signatures and weights, the
#                                        drafter's tensors (extracted to OUT/inspect/drafter.tflite) and which of
#                                        A1's weights each holds (chat_vpa/e1_p3.py inspect)
#   bash scripts/ncp/e1_p3.sh repack     the builder's unpack and pack, every section compared byte for byte
#                                        (chat_vpa/e1_p3.py repack); about 5 GB of disk while it runs, 2.4 GB after
#                                        (the repacked file, kept for the engine test of 11.7)
#   bash scripts/ncp/e1_p3.sh show       both reports; what the author pastes back
#   bash scripts/ncp/e1_p3.sh route      route (a) (docs/e1.md, Sections 11.13, 11.14; chat_vpa/e1_p3_route.py): relate
#                                        (each weight of the LiteRT drafter placed by its graph, the layer scalars
#                                        among them; the mapping), codec (the codec's null test), the null patch (the
#                                        file's own weights written back must give the file; that copy is deleted),
#                                        then A1's and A2's weights written into copies of Google's file (OUT/a1,
#                                        OUT/a2) and the control (OUT/control: A1 with its output table shifted by one
#                                        token, so that its drafts are wrong); 2.4 GB each. CPU and disk; minutes; it
#                                        stops where a step fails, and what failed is in its report. A route of an
#                                        earlier version (ROUTE_VERSION) is redone: its copies and the engine's runs
#                                        on them are deleted first
#   bash scripts/ncp/e1_p3.sh engine     LiteRT-LM on Google's file, the two copies and the control (ENGINE_TAGS;
#                                        chat_vpa/e1_litert.py, modes off and on, ENGINE_BACKENDS ["cpu"],
#                                        ENGINE_PROMPTS [50] x 256 tokens, each run with a cache of its own), then the
#                                        reading by the rules E1 to E4 of Section 11.14; about an hour. Its speeds
#                                        need a machine with nothing else running: it refuses to start beside a GPU job
#   bash scripts/ncp/e1_p3.sh show-route   the route's reports        bash scripts/ncp/e1_p3.sh show-engine  the engine's
#   bash scripts/ncp/e1_p3.sh selftest   the diagnosis of 30 November 2026 (docs/e1.md, Section 11.15), its files: relate
#                                        once more (the input projection by half of its input; the mapping must be the
#                                        route's), then Google's own drafter read out by the mapping and written back
#                                        by the route into two copies: OUT/sym (the same function in other numbers:
#                                        the stream and the feed-forward units permuted, scalings that cancel) and
#                                        OUT/noise (Gaussian noise of NOISE [0.19] of each 4-bit weight's size, the
#                                        largest error of the copies' 4-bit weights); and OUT/litert-drafter, the same
#                                        drafter as a directory that Transformers loads (for e1_step1.sh count-litert).
#                                        CPU and disk; minutes; 2.4 GB per copy. Then:
#                                        ENGINE_TAGS="sym noise" bash scripts/ncp/e1_p3.sh engine (rule S1), or
#                                        bash scripts/ncp/e1_diagnose.sh, which runs all of it in order
#   bash scripts/ncp/e1_p3.sh show-selftest   its reports
#   bash scripts/ncp/e1_p3.sh held       Section 11.16, its files (CPU, minutes): A1's and A2's copies read back
#                                        into Transformers directories (OUT/a1-held, OUT/a2-held: each drafter as
#                                        its copy holds it, every tensor against its float original), how the
#                                        drafter's graph applies each quantised matrix (OUT/route/readers), and
#                                        Google's drafter after the symmetries of `sym` (OUT/litert-sym);
#                                        show-held: the three reports. Then: bash scripts/ncp/e1_step1.sh count-held
#                                        SYMMETRY ["stream units scale"]: fewer of them write OUT/sym-<names> instead
#                                        (SYMMETRY=units: OUT/sym-units), to find which one a failed S1 is about;
#                                        then ENGINE_TAGS="sym-units" bash scripts/ncp/e1_p3.sh engine
#   bash scripts/ncp/e1_p3.sh ranges     Section 11.17 (CPU, seconds): how the drafter's graph quantises its
#                                        activations, per module of Transformers' drafter: the scale and zero point
#                                        that the file fixes for each matrix's input and output (OUT/route/ranges;
#                                        show-ranges). Then: bash scripts/ncp/e1_step1.sh count-static
#   bash scripts/ncp/e1_p3.sh cal        Section 11.17, only if rules V1 and V2 call for it
#                                        (runs/e1-step1/count/static/decision.json): A1's and A2's copies with the
#                                        activation ranges calibrated on their own activations written as well
#                                        (OUT/a1-cal, OUT/a2-cal; CPU, minutes; 2.4 GB each). Then:
#                                        ENGINE_TAGS="a1-cal a2-cal" bash scripts/ncp/e1_p3.sh engine (rule V3)
#
# Both run in LiteRT-LM's environment (runs/assets/venvs/litert), whose litert-lm 0.20.0 brings litert-lm-builder
# 0.20.0 with it: nothing is installed. Variables (defaults in brackets): OUT [runs/e1-p3]   ASSETS [runs/assets]
# A2 [runs/e1-step1/a2/final]   ENGINE_BACKENDS ["cpu"]   ENGINE_PROMPTS [50]   THREADS [4]   MAX_NEW [256]
# ENGINE_TAGS ["google a1 a2 control"]
# SHARED [mean]: a buffer that the file shares between weights whose values differ in the drafter (A2 trained them
# apart) gets their mean, and the report says by how much they differed; "refuse" stops there instead.
# INT4 [mse]: the rule of the copies' 4-bit weights, the least squared error over [-8, 7] (Google's 4-bit weights
# use that range and clip); "maxabs" writes max-abs copies beside the others (OUT/a1-maxabs, OUT/a2-maxabs), for
# ENGINE_TAGS="a1-maxabs a2-maxabs".
# ROUTE_ROLES: a JSON file of matrix names for relate if the file's are not Google's (chat_vpa/e1_p3_route.py)
# A part that has finished is skipped (its .done marker). Never shuts the server down.
set -euo pipefail
PASS_VARS="OUT ASSETS A2 ENGINE_BACKENDS ENGINE_PROMPTS ENGINE_TAGS THREADS MAX_NEW SHARED INT4 ROUTE_ROLES NOISE SYMMETRY STATIC DECISION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-all}"
OUT="$(runs_dir "${OUT:-runs/e1-p3}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
LITERT_PY="$ASSETS/venvs/litert/bin/python"
LITERT_MODEL="$ASSETS/litert/gemma-4-E2B-it.litertlm"
DRAFTER="$ASSETS/models/gemma-4-E2B-it-assistant"
A2="$(runs_dir "${A2:-runs/e1-step1/a2/final}")"
STATIC="$(runs_dir "${STATIC:-runs/e1-step1/static}")"          # e1_step1.sh count-static: the calibrated ranges
DECISION="$(runs_dir "${DECISION:-runs/e1-step1/count/static}")/decision.json"
ENGINE_BACKENDS="${ENGINE_BACKENDS:-cpu}"
ENGINE_PROMPTS="${ENGINE_PROMPTS:-50}"
THREADS="${THREADS:-4}"
MAX_NEW="${MAX_NEW:-256}"
SHARED="${SHARED:-mean}"
INT4="${INT4:-mse}"
ENGINE_TAGS="${ENGINE_TAGS:-google a1 a2 control}"
NOISE="${NOISE:-0.19}"
SYMMETRY="${SYMMETRY:-stream units scale}"
# The copy of all three symmetries is "sym"; a copy of fewer (to find which one a failed S1 is about) is named by them.
SYM_TAG="sym"
if [[ "$SYMMETRY" != "stream units scale" ]]; then SYM_TAG="sym-${SYMMETRY// /-}"; fi
PROMPTS="$ASSETS/prompts/dev.jsonl"
NAME="$(basename "$LITERT_MODEL")"
# What the route writes changes with its version: 2 places the layer scalars and has the 4-bit rule and the control.
ROUTE_VERSION=2
SUFFIX=""
if [[ "$INT4" != mse ]]; then SUFFIX="-$INT4"; fi

# A runtime of another environment, with a home of its own under runs/assets, at a lower priority than a GPU job.
foreign() {
  mkdir -p "$ASSETS/home"
  local quiet=(nice -n 10)
  if command -v ionice > /dev/null; then quiet+=(ionice -c 3); fi
  env -u PYTORCH_CUDA_ALLOC_CONF HOME="$ASSETS/home" XDG_CACHE_HOME="$ASSETS/home/.cache" \
    XDG_CONFIG_HOME="$ASSETS/home/.config" DO_NOT_TRACK=1 "${quiet[@]}" "$@"
}

ready() {
  [[ -x "$LITERT_PY" && -s "$LITERT_MODEL" ]] \
    || die "LiteRT-LM is not set up ($LITERT_PY, $LITERT_MODEL): bash scripts/ncp/e1_setup.sh"
  foreign "$LITERT_PY" -I -c "import litert_lm_builder, importlib.metadata as m; print('litert-lm-builder', m.version('litert-lm-builder'))" \
    || die "litert-lm-builder is missing from LiteRT-LM's environment"
}

part() {
  local name="$1"; shift
  if [[ -f "$OUT/$name/.done" ]]; then log "done already: $name"; return 0; fi
  mkdir -p "$OUT/$name"
  log "start: $name"
  foreign "$LITERT_PY" -m chat_vpa.e1_p3 "$name" "$@" --out "$OUT/$name" > "$OUT/$name/stdout.md" \
    || die "failed: $name ($OUT/$name/stdout.md)"
  touch "$OUT/$name/.done"
  log "finished: $name"
}

show() {
  local name
  for name in inspect repack; do
    if [[ -f "$OUT/$name/$name.md" ]]; then cat "$OUT/$name/$name.md"; echo; else echo "$name: not run"; fi
  done
}

# route_step <name> <command...>: run once in LiteRT-LM's environment, its report in OUT/route/<name>.stdout.md.
route_step() {
  local name="$1"; shift
  local marker="$OUT/route/$name.v$ROUTE_VERSION.done"
  if [[ -f "$marker" ]]; then log "done already: route $name"; return 0; fi
  mkdir -p "$OUT/route"
  log "start: route $name"
  if foreign "$LITERT_PY" -m chat_vpa.e1_p3_route "$@" > "$OUT/route/$name.stdout.md" 2> "$OUT/route/$name.log"; then
    touch "$marker"
    log "finished: route $name"
  else
    tail -n 5 "$OUT/route/$name.log" >&2
    die "failed: route $name ($OUT/route/$name.log)"
  fi
}

# copy <tag> <drafter directory> [--control]: a drafter written into a copy of Google's file, OUT/<tag>/.
copy() {
  local tag="$1" weights="$2"; shift 2
  local backend
  if [[ ! -f "$OUT/route/$tag.v$ROUTE_VERSION.done" ]]; then
    for backend in $ENGINE_BACKENDS; do                 # runs on an older copy of this name are not this copy's
      rm -rf "$OUT/engine/$tag-$backend" "$OUT/engine/read-$backend"
    done
  fi
  route_step "$tag" patch --model "$LITERT_MODEL" --weights "$weights" \
    --mapping "$OUT/route/relate/mapping.json" --shared "$SHARED" --int4 "$INT4" "$@" --out "$OUT/$tag/$NAME"
}

route() {
  ready
  [[ -f "$DRAFTER/config.json" ]] || die "A1 is missing: $DRAFTER"
  if [[ ! -f "$OUT/route/relate.v$ROUTE_VERSION.done" ]]; then
    # An earlier version's mapping and copies are not what this version writes: they go, with the runs on them.
    rm -f "$OUT/a1/$NAME" "$OUT/a2/$NAME" "$OUT/control/$NAME" "$OUT"/route/*.done
    rm -rf "$OUT/engine"
  fi
  local roles=()
  if [[ -n "${ROUTE_ROLES:-}" ]]; then roles=(--roles "$ROUTE_ROLES"); fi
  route_step relate relate --model "$LITERT_MODEL" --assistant "$DRAFTER" "${roles[@]}" --out "$OUT/route/relate"
  route_step codec codec --model "$LITERT_MODEL" --out "$OUT/route/codec"
  route_step null patch --model "$LITERT_MODEL" --null --out "$OUT/route/null/$NAME"
  rm -f "$OUT/route/null/$NAME"                       # it was the original byte for byte: nothing to keep
  copy "a1$SUFFIX" "$DRAFTER"
  if [[ -f "$A2/config.json" ]]; then
    copy "a2$SUFFIX" "$A2"
  else
    log "A2 is not trained ($A2): only A1's copy is written"
  fi
  if [[ -z "$SUFFIX" ]]; then copy control "$DRAFTER" --control; fi
  log "route (a) finished: bash scripts/ncp/e1_p3.sh show-route"
}

# own_copy <tag> <patch arguments...>: Google's own drafter, read out by the mapping, written into OUT/<tag>/.
own_copy() {
  local tag="$1"; shift
  local backend
  if [[ ! -f "$OUT/route/$tag.v$ROUTE_VERSION.done" ]]; then
    for backend in $ENGINE_BACKENDS; do                 # runs on an older copy of this name are not this copy's
      rm -rf "$OUT/engine/$tag-$backend" "$OUT/engine/read-$backend"
    done
  fi
  route_step "$tag" patch --model "$LITERT_MODEL" --mapping "$OUT/route/relate/mapping.json" --own \
    --shared refuse --int4 mse "$@" --out "$OUT/$tag/$NAME"
}

selftest() {
  ready
  [[ -f "$OUT/route/relate.v$ROUTE_VERSION.done" && -f "$OUT/route/relate/mapping.json" ]] \
    || die "the route has not run (bash scripts/ncp/e1_p3.sh route): the self-test uses its mapping"
  local roles=()
  if [[ -n "${ROUTE_ROLES:-}" ]]; then roles=(--roles "$ROUTE_ROLES"); fi
  route_step relate-again relate --model "$LITERT_MODEL" --assistant "$DRAFTER" "${roles[@]}" \
    --out "$OUT/route/relate-again"
  foreign "$LITERT_PY" -I - "$OUT/route/relate/mapping.json" "$OUT/route/relate-again/mapping.json" <<'PYEOF' \
    || die "relate gives another mapping than the route's copies were written with: bash scripts/ncp/e1_p3.sh route"
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
sys.exit(0 if (a["mapping"], a["required"], a["section_sha256"]) == (b["mapping"], b["required"], b["section_sha256"])
         else 1)
PYEOF
  # shellcheck disable=SC2086
  own_copy "$SYM_TAG" --symmetry $SYMMETRY
  own_copy noise --noise "$NOISE"
  route_step litert-drafter extract --model "$LITERT_MODEL" --mapping "$OUT/route/relate/mapping.json" \
    --template "$DRAFTER" --out "$OUT/litert-drafter"
  log "the self-test's files are written: bash scripts/ncp/e1_p3.sh show-selftest"
}

show_selftest() {
  local name report
  if [[ -f "$OUT/route/relate-again/relate.md" ]]; then
    grep -m 1 "by half of its input" "$OUT/route/relate-again/relate.md" || echo "relate: no input projection placed"
    echo
  else
    echo "relate (by half of the input): not run"
  fi
  for name in "$SYM_TAG" noise; do
    report="$OUT/$name/patch.md"
    if [[ -f "$report" && -f "$OUT/route/$name.v$ROUTE_VERSION.done" ]]; then
      # The table of every weight is long: its head, and the weights whose quantisation error is not 0.0000.
      sed -n '1,/^| weight /p' "$report"
      awk -F'|' '/^\| weight /{t=1; next} t && $9 + 0 > 0.00005' "$report" | head -n 60
      echo
    else
      echo "patch $name: not run"
    fi
  done
  if [[ -f "$OUT/litert-drafter/extract.md" ]]; then cat "$OUT/litert-drafter/extract.md"; echo
  else echo "extract: not run"; fi
}

# Section 11.16: the copies read back, and how the graph applies each matrix.
held() {
  ready
  [[ -f "$OUT/route/relate.v$ROUTE_VERSION.done" && -f "$OUT/route/relate/mapping.json" ]] \
    || die "the route has not run (bash scripts/ncp/e1_p3.sh route)"
  local tag
  for tag in a1 a2; do
    [[ -s "$OUT/$tag/$NAME" && -f "$OUT/route/$tag.v$ROUTE_VERSION.done" ]] \
      || die "$tag's copy is not written (bash scripts/ncp/e1_p3.sh route)"
  done
  route_step a1-held extract --model "$OUT/a1/$NAME" --original "$LITERT_MODEL" \
    --mapping "$OUT/route/relate/mapping.json" --template "$DRAFTER" --out "$OUT/a1-held"
  route_step a2-held extract --model "$OUT/a2/$NAME" --original "$LITERT_MODEL" \
    --mapping "$OUT/route/relate/mapping.json" --template "$A2" --out "$OUT/a2-held"
  route_step readers readers --model "$LITERT_MODEL" --out "$OUT/route/readers"
  # Google's drafter after the symmetries of the copy `sym`, as a directory: whether it counts as the original.
  route_step litert-sym extract --model "$LITERT_MODEL" --mapping "$OUT/route/relate/mapping.json" \
    --template "$DRAFTER" --symmetry stream units scale --out "$OUT/litert-sym"
  log "written: bash scripts/ncp/e1_p3.sh show-held"
}

show_held() {
  local file
  for file in "$OUT/route/readers/readers.md" "$OUT/a1-held/extract.md" "$OUT/a2-held/extract.md"; do
    if [[ -f "$file" ]]; then cat "$file"; echo; else echo "not written: $file"; fi
  done
}

# Section 11.17: the graph's own activation ranges, per module.
ranges_report() {
  ready
  [[ -f "$OUT/route/relate.v$ROUTE_VERSION.done" && -f "$OUT/route/relate/mapping.json" ]] \
    || die "the route has not run (bash scripts/ncp/e1_p3.sh route)"
  route_step ranges ranges --model "$LITERT_MODEL" --mapping "$OUT/route/relate/mapping.json" \
    --out "$OUT/route/ranges"
  log "written: bash scripts/ncp/e1_p3.sh show-ranges"
}

show_ranges() {
  if [[ -f "$OUT/route/ranges/ranges.md" ]]; then cat "$OUT/route/ranges/ranges.md"
  else echo "ranges: not run"; fi
}

# Section 11.17: the calibrated copies, if V1 and V2 call for them.
cal() {
  ready
  [[ -f "$DECISION" ]] || die "rules V1 and V2 have not been read ($DECISION): bash scripts/ncp/e1_step1.sh count-static"
  if ! foreign "$LITERT_PY" -I - "$DECISION" <<'PYEOF'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("make_copies") else 1)
PYEOF
  then
    log "V1 and V2 do not call for the calibrated copies ($DECISION): none written"
    return 0
  fi
  local tag
  for tag in a1-held a2-held; do
    [[ -f "$STATIC/$tag/ranges.json" ]] || die "$tag's own ranges are missing ($STATIC/$tag/ranges.json)"
  done
  copy a1-cal "$DRAFTER" --ranges "$STATIC/a1-held/ranges.json"
  copy a2-cal "$A2" --ranges "$STATIC/a2-held/ranges.json"
  log "written: ENGINE_TAGS=\"a1-cal a2-cal\" bash scripts/ncp/e1_p3.sh engine"
}

engine() {
  ready
  check_gpu_free                                       # the speeds need an otherwise idle machine
  local file tag backend threads vulkan icd dir runs
  for backend in $ENGINE_BACKENDS; do
    for tag in $ENGINE_TAGS; do
      case "$tag" in
        google) file="$LITERT_MODEL" ;;
        *)      file="$OUT/$tag/$NAME" ;;
      esac
      if [[ ! -s "$file" ]]; then log "no file for $tag ($file): skipped"; continue; fi
      threads=(); vulkan=()
      if [[ "$backend" == cpu ]]; then threads=(--threads "$THREADS"); fi
      if [[ "$backend" == gpu ]]; then
        for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json; do
          if [[ -f "$icd" ]]; then vulkan=(VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd"); break; fi
        done
      fi
      dir="$OUT/engine/$tag-$backend"
      if [[ -f "$dir/.done" ]]; then log "done already: engine $tag-$backend"; continue; fi
      rm -rf "$dir"                                     # no cache of an earlier run of this name
      mkdir -p "$dir/cache"
      log "start: engine $tag-$backend"
      env -u PYTORCH_CUDA_ALLOC_CONF HOME="$ASSETS/home" XDG_CACHE_HOME="$ASSETS/home/.cache" \
        XDG_CONFIG_HOME="$ASSETS/home/.config" DO_NOT_TRACK=1 "${vulkan[@]}" "$LITERT_PY" -m chat_vpa.e1_litert \
        --model "$file" --prompts "$PROMPTS" --limit "$ENGINE_PROMPTS" --max-new-tokens "$MAX_NEW" --modes off on \
        --backend "$backend" "${threads[@]}" --cache-dir "$dir/cache" --out "$dir" > "$dir/stdout.md" 2> "$dir/log" \
        || { log "FAILED, going on: engine $tag-$backend ($dir/log)"; rm -rf "$dir/cache"; continue; }
      rm -rf "$dir/cache"                               # compiled artifacts of this run only: not kept
      touch "$dir/.done"
      log "finished: engine $tag-$backend"
    done
    runs=()
    for dir in "$OUT"/engine/*-"$backend"/; do
      if [[ -f "$dir/.done" ]]; then
        tag="$(basename "$dir")"
        runs+=(--run "${tag%-"$backend"}=${dir%/}")
      fi
    done
    if [[ -f "$OUT/engine/google-$backend/.done" ]]; then
      foreign "$LITERT_PY" -m chat_vpa.e1_p3_route read-engine "${runs[@]}" --out "$OUT/engine/read-$backend" \
        > /dev/null 2> "$OUT/engine/read-$backend.log" \
        || log "the reading failed ($OUT/engine/read-$backend.log)"
    else
      log "no run of Google's file on $backend: nothing is read"
    fi
  done
  log "engine finished: bash scripts/ncp/e1_p3.sh show-engine"
}

show_route() {
  local name report
  for name in relate codec; do
    if [[ -f "$OUT/route/$name/$name.md" ]]; then cat "$OUT/route/$name/$name.md"; echo; else echo "$name: not run"; fi
  done
  for name in null "a1$SUFFIX" "a2$SUFFIX" control; do
    case "$name" in null) report="$OUT/route/null/patch.md" ;; *) report="$OUT/$name/patch.md" ;; esac
    if [[ -f "$report" && -f "$OUT/route/$name.v$ROUTE_VERSION.done" ]]; then
      cat "$report"; echo
    else
      echo "patch $name: not run (by this version of the route)"
    fi
  done
}

show_engine() {
  local dir found=0
  for dir in "$OUT"/engine/read-*/; do
    if [[ -f "$dir/engine.md" ]]; then cat "$dir/engine.md"; echo; found=1; fi
  done
  for dir in "$OUT"/engine/*/; do
    [[ -f "$dir/stdout.md" ]] || continue
    found=1
    echo "== ${dir%/}$([[ -f "$dir/.done" ]] || echo ' (not finished)')"
    cat "$dir/stdout.md"
    echo
  done
  if [[ "$found" == 0 ]]; then echo "engine: not run"; fi
}

case "$ACTION" in
  route)       route ;;
  engine)      engine ;;
  show-route)  show_route ;;
  show-engine) show_engine ;;
  selftest)      selftest ;;
  show-selftest) show_selftest ;;
  held)          held ;;
  show-held)     show_held ;;
  ranges)        ranges_report ;;
  show-ranges)   show_ranges ;;
  cal)           cal ;;
  all)     ready; part inspect --model "$LITERT_MODEL" --assistant "$DRAFTER"; part repack --model "$LITERT_MODEL"
           log "P3 finished: bash scripts/ncp/e1_p3.sh show" ;;
  inspect) ready; part inspect --model "$LITERT_MODEL" --assistant "$DRAFTER" ;;
  repack)  ready; part repack --model "$LITERT_MODEL" ;;
  show)    show ;;
  *)       die "usage: e1_p3.sh [all|inspect|repack|show|route|engine|show-route|show-engine|selftest|show-selftest|held|show-held|ranges|show-ranges|cal]" ;;
esac
