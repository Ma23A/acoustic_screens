#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../config.sh"
case_file="$1"
outdir="$2"
mkdir -p "$outdir"
outdir="$(cd "$outdir" && pwd)"
[[ -f "$case_file" ]] || { echo "Missing case: $case_file" >&2; exit 2; }
[[ -x "$R4_BIN" ]] || { echo "Missing binary: $R4_BIN" >&2; exit 2; }
(
  cd "$outdir"
  /usr/bin/time -f '%e' -o "$outdir/wall_seconds.txt" \
    bash -c 'source "$1"; run_solver "$2" "$3"' bash "$PROJECT_ROOT/config.sh" "$case_file" "$outdir" \
    >"$outdir/stdout.txt" 2>"$outdir/stderr.txt"
)
