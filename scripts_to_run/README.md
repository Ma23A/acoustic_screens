# R4 — cluster test kit for epoch 1 (Rust + Rayon)

**Prerequisite:** your *actual* Rust repository must contain the `.case` files and a working solver binary. This kit cannot implement absent mathematical tests or infer your CLI. Read `config.sh` first.

## Setup
From the root of your Git checkout on the cluster (NOT from the login node for heavy computations):

```bash
# Transfer or copy the kit's files to repository root, preserving paths.
nano config.sh   # set R4_BIN and adapt run_solver() to actual CLI
bash scripts/preflight.sh
```

If the cluster requires Slurm partition/account/constraint options, add the correct `#SBATCH` settings to **both** `.sbatch` files using instructions from your cluster administrators. Ensure the jobs are accepted and within permitted resource quotas. If Rust needs modules, add `module load ...` lines near the top **after the `#SBATCH` headers**, not a guessed module name.

## Commands in order

```bash
sbatch 01_tests.sbatch
squeue -u "$USER"
# After the test job completed successfully:
cat slurm-tests-JOBID.log
cat results/tests_JOBID/required_test_inventory.txt
cat results/tests_JOBID/cargo_test.log

sbatch 02_benchmark.sbatch
squeue -u "$USER"
# After the benchmark job completed successfully:
cat slurm-bench-JOBID.log
cat results/bench_JOBID/summary.csv
```

Before benchmark, manually check results/tests_JOBID/cavity and /screen from 1 and 8 threads for physical correctness and output isolation. A successful process exit does not prove correctness. When the solver writes result CSVs, use `compare_numeric_csv.py` on corresponding files; this is only an auxiliary diagnostic. Official R4 metrics require code-level access to full state, energies and receiver values.

Run benchmark on a fixed, sufficiently large case with enough work to show measurable scaling. Warm-ups are excluded, 20 runs measured; timing covers end-to-end solver process excluding srun startup. If your solver times the evolution loop internally, prefer a separately recorded internal `evolution_seconds` metric and state the timer scope exactly. Keep final result output and diagnostics consistent across runs.

## Data to send for report
- Full `description.html` (requirements), `report (2).pdf` (structure example), repository URL and exact git commit
- `results/tests_JOBID/environment.txt`, `config_used.sh`, `cargo_test.log`, `test_names.txt`, `required_test_inventory.txt`
- `results/tests_JOBID/{cavity,screen}/t{1,8}/` including output files and stdout/stderr
- `results/bench_JOBID/bench_input.case`, `timings.csv`, `summary.csv`, `summary.json`, PNG plots, `environment.txt`
- Slurm stdout files and the two sbatch scripts
- Actual problem dimensions, active cells, time step, RK4 step count, material properties, and output settings
- Numeric results: standing-wave error, spatial/temporal convergence ratios, energy-budget defect, maximum coefficient difference, receiver history comparisons, field snapshots (as numerical data, not only plots)
- Work assignment by team member; list of code files and algorithms owned by each

Never claim missing tests passed. Do not copy performance numbers from the example PDF. Initial instructions for R4 prescribe timing on **Nieve**; Lomonosov measurements may require teacher approval.
