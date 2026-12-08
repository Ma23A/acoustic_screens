#!/usr/bin/env bash
# Edit ONE function and (optionally) the case paths before submitting jobs.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CASE_CAVITY="$PROJECT_ROOT/inputs/r4/cavity_v1.case"
CASE_SCREEN="$PROJECT_ROOT/inputs/r4/screen_pulse_v1.case"
BENCH_CASE="$CASE_CAVITY"
THREAD_COUNTS=(1 2 4 8)
REPEATS=5
# REPLACE this path with your actual release binary name:
R4_BIN="$PROJECT_ROOT/target/release/CHANGE_ME_BINARY_NAME"

run_solver() {
    local case_file="$1"
    local output_dir="$2"
    # ADAPT to your real CLI, do not assume these options exist.
    # The cwd is output_dir. The input case_file is absolute.
    "$R4_BIN" --case "$case_file"
    # Example only if your binary supports output directory:
    # "$R4_BIN" --case "$case_file" --output "$output_dir"
}
