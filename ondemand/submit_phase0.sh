#!/bin/bash
set -euo pipefail
cd /u/yxu30/moe-post-training
mkdir -p logs results/olmoe_phase0_v2/manifests
account=${DELTA_GPU_ACCOUNT:?Set DELTA_GPU_ACCOUNT to an account reported by /sw/user/scripts/accounts}
cpu_account=${DELTA_CPU_ACCOUNT:?Set DELTA_CPU_ACCOUNT to a CPU account reported by /sw/user/scripts/accounts}
jobs_file=results/olmoe_phase0_v2/manifests/submitted_jobs.txt
: > "$jobs_file"
smoke=$(sbatch --parsable --account="$account" ondemand/00_smoke.sbatch)
printf 'smoke=%s\n' "$smoke" | tee -a "$jobs_file"
small=$(sbatch --parsable --account="$account" --dependency=afterok:"$smoke" ondemand/01_small_e2e.sbatch)
printf 'small=%s\n' "$small" | tee -a "$jobs_file"
reference=$(sbatch --parsable --account="$account" --dependency=afterok:"$small" ondemand/02_reference.sbatch)
printf 'reference=%s\n' "$reference" | tee -a "$jobs_file"
full=$(sbatch --parsable --account="$account" --dependency=afterok:"$reference" ondemand/03_full_array.sbatch)
printf 'full_array=%s\n' "$full" | tee -a "$jobs_file"
aggregate=$(sbatch --parsable --account="$cpu_account" --dependency=afterok:"$full" ondemand/04_aggregate.sbatch)
printf 'aggregate=%s\n' "$aggregate" | tee -a "$jobs_file"
