#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../config.sh"
cd "$PROJECT_ROOT"
echo "=== repository ==="; git rev-parse HEAD; git status --short
echo "=== tools ==="
for p in git bash python3 rustc cargo sbatch srun; do
  if command -v "$p" >/dev/null 2>&1; then command -v "$p"; else echo "NOT FOUND: $p"; fi
done
command -v rustc >/dev/null && rustc --version || true
command -v cargo >/dev/null && cargo --version || true
command -v sinfo >/dev/null && sinfo -o '%P %a %l %c %m' || true
command -v squeue >/dev/null && squeue -u "$USER" || true
for c in "$CASE_CAVITY" "$CASE_SCREEN" "$BENCH_CASE"; do
  if [[ -f "$c" ]]; then echo "CASE OK: $c"; else echo "MISSING CASE: $c"; fi
done
printf 'BIN CONFIGURED: %s\n' "$R4_BIN"
if [[ "$R4_BIN" == *CHANGE_ME_BINARY_NAME* ]]; then echo 'ACTION REQUIRED: edit R4_BIN and run_solver() in config.sh'; fi
