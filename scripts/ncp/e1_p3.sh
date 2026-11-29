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
PASS_VARS="OUT ASSETS A2 ENGINE_BACKENDS ENGINE_PROMPTS ENGINE_TAGS THREADS MAX_NEW SHARED INT4 ROUTE_ROLES"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-all}"
OUT="$(runs_dir "${OUT:-runs/e1-p3}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
LITERT_PY="$ASSETS/venvs/litert/bin/python"
LITERT_MODEL="$ASSETS/litert/gemma-4-E2B-it.litertlm"
DRAFTER="$ASSETS/models/gemma-4-E2B-it-assistant"
A2="$(runs_dir "${A2:-runs/e1-step1/a2/final}")"
ENGINE_BACKENDS="${ENGINE_BACKENDS:-cpu}"
ENGINE_PROMPTS="${ENGINE_PROMPTS:-50}"
THREADS="${THREADS:-4}"
MAX_NEW="${MAX_NEW:-256}"
SHARED="${SHARED:-mean}"
INT4="${INT4:-mse}"
ENGINE_TAGS="${ENGINE_TAGS:-google a1 a2 control}"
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
  all)     ready; part inspect --model "$LITERT_MODEL" --assistant "$DRAFTER"; part repack --model "$LITERT_MODEL"
           log "P3 finished: bash scripts/ncp/e1_p3.sh show" ;;
  inspect) ready; part inspect --model "$LITERT_MODEL" --assistant "$DRAFTER" ;;
  repack)  ready; part repack --model "$LITERT_MODEL" ;;
  show)    show ;;
  *)       die "usage: e1_p3.sh [all|inspect|repack|show|route|engine|show-route|show-engine]" ;;
esac
