#!/usr/bin/env bash
#SBATCH --job-name=r4-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=slurm-bench-%j.log
# If needed add a verified partition: #SBATCH --partition=compute
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
out="$PROJECT_ROOT/results/bench_${SLURM_JOB_ID}"
mkdir -p "$out"
bash scripts/metadata.sh "$out"
[[ -x "$R4_BIN" ]] || { echo 'Missing release binary; run tests job first' >&2; exit 2; }
[[ -f "$BENCH_CASE" ]] || { echo 'Missing benchmark case' >&2; exit 2; }
cp "$BENCH_CASE" "$out/bench_input.case"
printf 'threads,repeat,time_seconds\n' > "$out/timings.csv"
# Warm-up per thread count; excluded from timings.
for n in "${THREAD_COUNTS[@]}"; do
  RAYON_NUM_THREADS="$n" srun --ntasks=1 --cpus-per-task="$n" --cpu-bind=cores \
    bash scripts/run_one.sh "$BENCH_CASE" "$out/warmup/t$n"
done
# Interleave repetition groups to reduce systematic drift.
for ((r=1; r<=REPEATS; r++)); do
  for n in "${THREAD_COUNTS[@]}"; do
    dest="$out/t$n/r$r"
    RAYON_NUM_THREADS="$n" srun --ntasks=1 --cpus-per-task="$n" --cpu-bind=cores \
      bash scripts/run_one.sh "$BENCH_CASE" "$dest"
    seconds="$(cat "$dest/wall_seconds.txt")"
    printf '%d,%d,%s\n' "$n" "$r" "$seconds" >> "$out/timings.csv"
  done
done
python3 scripts/analyze.py "$out/timings.csv" "$out"
echo "BENCH_RESULTS=$out"
