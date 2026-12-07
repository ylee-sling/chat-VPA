#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# e1_backup.sh -- what E0 and E1 leave on the server, in one archive to copy off before the server is stopped
# (docs/e1.md, Section 12.7). It uses no GPU, deletes nothing and writes only under runs/backup/.
#
#   bash scripts/ncp/e1_backup.sh          plan: what is kept and what is left out, with sizes and the free space
#   bash scripts/ncp/e1_backup.sh pack     the archive, in tmux (session e1-backup)
#   bash scripts/ncp/e1_backup.sh run      the same in the foreground
#   bash scripts/ncp/e1_backup.sh show     the last archive's report: its size, and how to copy it off and check it
#
# Kept: everything under runs/ (tables, readings, logs, checkpoints, rollouts, the prompt files), except what is
# fetched or rebuilt again, which LEFT-OUT.tsv lists with its size:
#   runs/assets/*, but prompts/   the downloads (e1_setup.sh), the environments, the runtimes' homes; the downloads'
#                                 sha256 are in ASSETS.sha256, to check a fresh download against
#   *.litertlm elsewhere          P3's patched copies of Google's file (e1_p3.sh rewrites them on the CPU)
#   runs/tmp/, runs/backup/       temporary files and the archives themselves
# Beside the files the archive holds runs/backup/<name>/: SHA256SUMS (every kept file), LEFT-OUT.tsv, ASSETS.sha256
# and ENVIRONMENT.txt (the checkout's commit and state, the GPU, each environment's packages). It is written only if
# the disk has room for it and 1 GiB more.
#
# Variables (defaults in brackets): NAME [chat-vpa-runs-<date>-<time>]   SESSION [e1-backup]
# Never shuts the server down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="NAME SESSION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-plan}"
SESSION="${SESSION:-e1-backup}"
BACKUP="$(runs_dir runs/backup)"
GIB=$((1 << 30))
COPIES="P3's copies of Google's file (e1_p3.sh rewrites them on the CPU)"
# Every distribution of an interpreter's environment, as name==version (run with -I: nothing of the checkout).
LIST_PACKAGES='import importlib.metadata as m
print("\n".join(sorted({str(d.metadata["Name"]) + "==" + d.version for d in m.distributions()}, key=str.lower)))'

# left_out_dirs: the directories left out whole, relative to the repository, each with its reason after a tab.
# runs/tmp and runs/backup are always among them, so that an archive never holds itself.
left_out_dirs() {
  local dir
  for dir in runs/assets/*/; do
    [[ -d "$dir" ]] || continue
    dir="${dir%/}"
    case "${dir##*/}" in
      prompts) ;;
      venvs) printf '%s\t%s\n' "$dir" "the environments (e1_setup.sh runtimes)" ;;
      home) printf '%s\t%s\n' "$dir" "the foreign runtimes' homes and caches" ;;
      *) printf '%s\t%s\n' "$dir" "a download (e1_setup.sh)" ;;
    esac
  done
  printf '%s\t%s\n' runs/tmp "temporary files" runs/backup "the archives themselves"
}

PRUNE=()
while IFS=$'\t' read -r dir _; do PRUNE+=(-path "$dir" -o); done < <(left_out_dirs)
PRUNE+=(-false)

# kept <find tests and actions...>: every entry kept under runs/ that passes them (P3's copies are left out).
kept() { find runs -mindepth 1 \( "${PRUNE[@]}" \) -prune -o ! -name '*.litertlm' "$@"; }
# copies <format>: P3's copies of Google's file, outside the directories left out.
copies() { find runs -mindepth 1 \( "${PRUNE[@]}" \) -prune -o -type f -name '*.litertlm' -printf "$1"; }
# kept_bytes: the size of every kept regular file, summed.
kept_bytes() { kept -type f -printf '%s\n' | awk '{ s += $1 } END { printf "%.0f", s }'; }
free_bytes() { df -PB1 runs | awk 'NR == 2 { print $4 }'; }
gib() { awk -v b="$1" -v g="$GIB" 'BEGIN { printf "%.2f", b / g }'; }

plan() {
  log "what 'bash scripts/ncp/e1_backup.sh pack' keeps and leaves out (GiB)"
  echo "kept:"
  kept \( -type f -o -type l \) -printf '%s\t%p\n' | awk -F '\t' -v gib="$GIB" '
    { n = split($2, p, "/"); top = (n > 3 ? p[1] "/" p[2] "/" p[3] : (n > 2 ? p[1] "/" p[2] : $2))
      size[top] += $1; files[top]++; all += $1; count++ }
    END { for (t in size) printf "  %8.2f  %s (%d files)\n", size[t] / gib, t, files[t] | "sort -k2"
          close("sort -k2"); printf "  %8.2f  in all (%d files)\n", all / gib, count }'
  echo "left out:"
  local dir why
  while IFS=$'\t' read -r dir why; do
    if [[ -d "$dir" ]]; then printf '  %8s  %s (%s)\n' "$(gib "$(du -sb "$dir" | cut -f1)")" "$dir" "$why"; fi
  done < <(left_out_dirs)
  copies '%s\n' | awk -v gib="$GIB" -v why="$COPIES" \
    '{ s += $1; n++ } END { if (n) printf "  %8.2f  %d *.litertlm files elsewhere (%s)\n", s / gib, n, why }'
  local bytes free
  bytes="$(kept_bytes)"
  free="$(free_bytes)"
  if (( free > bytes + GIB )); then
    echo "free on this disk: $(gib "$free") GiB: the archive fits"
  else
    echo "free on this disk: $(gib "$free") GiB: NOT enough for the archive ($(gib "$bytes") GiB) and 1 GiB more"
  fi
}

pack() {
  local name="${NAME:-chat-vpa-runs-$(date +%Y%m%d-%H%M)}" meta bytes free listed archived dir why python where
  meta="runs/backup/$name"
  [[ ! -e "$meta" && ! -e "$meta.tar" ]] || die "$meta exists already (set NAME)"
  bytes="$(kept_bytes)"
  free="$(free_bytes)"
  (( free > bytes + GIB )) || die "the disk has $(gib "$free") GiB free; the archive needs $(gib "$bytes") and 1 more"
  mkdir -p "$meta"
  kept \( -type f -o -type l \) -print0 > "$meta/files.nul"
  log "the sha256 of every kept file ($(gib "$bytes") GiB)"
  kept -type f -print0 | xargs -0 -r sha256sum > "$meta/SHA256SUMS"
  {
    while IFS=$'\t' read -r dir why; do
      if [[ -d "$dir" && "$dir" != runs/backup ]]; then printf '%s\t%s\t%s\n' "$(du -sb "$dir" | cut -f1)" "$dir" "$why"; fi
    done < <(left_out_dirs)
    copies "%s\t%p\tone of $COPIES\n"
  } > "$meta/LEFT-OUT.tsv"
  log "the sha256 of the downloads, which are left out"
  for dir in runs/assets/models runs/assets/litert runs/assets/data; do
    if [[ -d "$dir" ]]; then find -L "$dir" -type f -print0 | sort -z | xargs -0 -r sha256sum; fi
  done > "$meta/ASSETS.sha256"
  {
    echo "written by scripts/ncp/e1_backup.sh on $(date '+%F %T %Z') on $(hostname)"
    echo "checkout: $(git rev-parse HEAD 2>/dev/null || echo unknown) on branch" \
      "$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown); $(git status --porcelain 2>/dev/null | wc -l)" \
      "paths differ from it"
    if [[ -e runs/assets/ifeval/.git ]]; then echo "IFEval's checker: $(git -C runs/assets/ifeval rev-parse HEAD)"; fi
    if command -v nvidia-smi >/dev/null; then nvidia-smi -L || true; fi
    for python in "$PY" runs/assets/venvs/*/bin/python; do
      [[ -x "$python" ]] || continue
      echo
      echo "== $python"
      "$python" -I -c "$LIST_PACKAGES" || echo "(its packages could not be listed)"
    done
  } > "$meta/ENVIRONMENT.txt"
  log "writing $meta.tar"
  tar -cf "$meta.tar" --null -T "$meta/files.nul" "$meta/SHA256SUMS" "$meta/LEFT-OUT.tsv" "$meta/ASSETS.sha256" \
    "$meta/ENVIRONMENT.txt"
  listed="$(tr -cd '\0' < "$meta/files.nul" | wc -c)"
  archived="$(tar -tf "$meta.tar" | wc -l)"
  (( archived == listed + 4 )) || die "the archive holds $archived entries where $((listed + 4)) were listed"
  where="$ROOT/$meta.tar"
  if [[ "$where" == "$HOME/"* ]]; then where="${where#"$HOME"/}"; fi
  {
    echo "the archive: $meta.tar, $(gib "$(du -b "$meta.tar" | cut -f1)") GiB: $listed files kept, and the 4 of $meta/"
    echo "left out: $(gib "$(awk -F '\t' '{ s += $1 } END { printf "%.0f", s }' "$meta/LEFT-OUT.tsv")") GiB," \
      "listed in $meta/LEFT-OUT.tsv"
    echo "copy it off, from your machine:  scp <server>:$where ."
    echo "check it there:                  tar -xf $name.tar && shasum -a 256 -c $meta/SHA256SUMS"
  } | tee "$meta/REPORT.txt"
}

show() {
  local report
  report="$(find "$BACKUP" -mindepth 2 -maxdepth 2 -name REPORT.txt -printf '%T@\t%p\n' 2>/dev/null \
    | sort -rn | head -n 1 | cut -f2)"
  if [[ -n "$report" ]]; then cat "$report"; else echo "no archive yet (bash scripts/ncp/e1_backup.sh pack)"; fi
}

case "$ACTION" in
  plan) plan ;;
  pack) start_tmux "$SESSION" "$BACKUP/backup.log" "bash scripts/ncp/e1_backup.sh run" ;;
  run)  pack ;;
  show) show ;;
  *)    die "usage: e1_backup.sh [plan|pack|run|show]" ;;
esac
