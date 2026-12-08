#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../config.sh"
outdir="$1"; mkdir -p "$outdir"
{
  date -Is
  hostname
  echo "JOB_ID=${SLURM_JOB_ID:-none}"
  echo "CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"
  echo "SLURM_NODELIST=${SLURM_NODELIST:-unset}"
  echo "git_commit=$(git -C "$PROJECT_ROOT" rev-parse HEAD)"
  git -C "$PROJECT_ROOT" status --short
  rustc --version || true
  cargo --version || true
  gcc --version | head -1 || true
  lscpu || true
  free -h || true
  env | sort | grep -E '^(SLURM_|RUST|RAYON|CARGO)' || true
} >"$outdir/environment.txt" 2>&1
cp "$PROJECT_ROOT/config.sh" "$outdir/config_used.sh"
