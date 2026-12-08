#!/usr/bin/env bash
#SBATCH --job-name=r4-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-tests-%j.log
# If needed add a verified partition: #SBATCH --partition=compute
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
source config.sh
out="$PROJECT_ROOT/results/tests_${SLURM_JOB_ID:-local}"
mkdir -p "$out"
bash scripts/metadata.sh "$out"
# Compile/test on the allocated compute node, not in the timing loop.
(cd "$REPO_ROOT" && cargo build --locked --release) >"$out/build.log" 2>&1
(cd "$REPO_ROOT" && cargo test --locked --release -- --nocapture) >"$out/cargo_test.log" 2>&1
(cd "$REPO_ROOT" && cargo test --locked --release -- --list) >"$out/test_names.txt" 2>&1
# A missing required test is recorded but not falsely marked as passed.
for pattern in legendre_reproduction mass_orthogonality element_derivatives standing_wave spatial_refinement temporal_refinement integrated_budget_defect backend_agreement; do
  if grep -Fq "$pattern" "$out/test_names.txt"; then echo "FOUND $pattern"; else echo "MISSING $pattern"; fi
done >"$out/required_test_inventory.txt"
for name in cavity screen; do
  if [[ "$name" == cavity ]]; then case_file="$CASE_CAVITY"; else case_file="$CASE_SCREEN"; fi
  for n in 1 8; do
    destination="$out/$name/t$n"
    run_bound "$n" bash scripts/run_one.sh "$case_file" "$destination"
  done
done
echo "TEST_RESULTS=$out"
