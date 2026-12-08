#!/usr/bin/env bash
# Edit ONE function and (optionally) the case paths before submitting jobs.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
CASE_CAVITY="$REPO_ROOT/inputs/r4/cavity_v1.case"
CASE_SCREEN="$REPO_ROOT/inputs/r4/screen_pulse_v1.case"
BENCH_CASE="$REPO_ROOT/inputs/r4/cavity_bench_v1.case"
THREAD_COUNTS=(1 2 4 8)
REPEATS=5
R4_BIN="$REPO_ROOT/target/release/screens_rust"

run_solver() {
    local case_file="$1"
    local output_dir="$2"
    "$R4_BIN" "$case_file"
}

# На кластере запускает одну задачу через srun. Без Slurm выполняет команду напрямую.
run_bound() {
    local n="$1"
    shift
    if command -v srun >/dev/null 2>&1; then
        RAYON_NUM_THREADS="$n" srun --ntasks=1 --cpus-per-task="$n" --cpu-bind=cores "$@"
    else
        RAYON_NUM_THREADS="$n" "$@"
    fi
}
