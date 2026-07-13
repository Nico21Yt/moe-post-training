#!/bin/bash
#SBATCH --job-name=epmi_p0_agg
# Slurm account is supplied by ondemand/submit_phase0.sh after validation.
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/u/yxu30/moe-post-training/logs/aggregate_%j.out
#SBATCH --error=/u/yxu30/moe-post-training/logs/aggregate_%j.err
set -euo pipefail
export STAGE_NAME=aggregate
PROJECT=/u/yxu30/moe-post-training
PYTHON=/projects/bexq/yxu30/conda/envs/olmoe/bin/python
CONFIG=$PROJECT/configs/phase0.yaml
RUN_ROOT=$PROJECT/results/olmoe_phase0_v2
START_EPOCH=$(date +%s)
record_exit() {
  status=$?
  end_epoch=$(date +%s)
  "$PYTHON" scripts/record_job_audit.py \
    --output "$RUN_ROOT/manifests/slurm_${SLURM_JOB_ID}_aggregate.json" \
    --stage aggregate --status "$status" --start "$START_EPOCH" --end "$end_epoch"
  exit "$status"
}
trap record_exit EXIT
cd "$PROJECT"
echo "hostname=$(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:?Aggregation must run in Slurm}"
for dataset in gsm8k medmcqa arc_challenge mmlu; do
  for seed in 42 43 44 45 46; do
    "$PYTHON" scripts/validate_stage.py --config "$CONFIG" --stage target --path "$RUN_ROOT/$dataset/seed_$seed/short"
  done
done
for seed in 42 43 44 45 46; do "$PYTHON" scripts/validate_stage.py --config "$CONFIG" --stage target --path "$RUN_ROOT/gsm8k/seed_$seed/full"; done
/usr/bin/time -v "$PYTHON" scripts/aggregate_results.py --config "$CONFIG"
/usr/bin/time -v "$PYTHON" scripts/make_figures.py --config "$CONFIG"
"$PYTHON" - <<'PY'
from pathlib import Path
from phase0 import SCHEMA_VERSION
from phase0.config import load_config, results_root
from phase0.identity import ensure_immutable_run_metadata, sha256_file
from phase0.io_utils import atomic_json
cfg=load_config("configs/phase0.yaml")
root=results_root(cfg); identity=ensure_immutable_run_metadata(root,cfg)
artifacts=[p for p in sorted((root/"summary").rglob("*")) if p.is_file() and p.name != "_SUCCESS.json"]
atomic_json(root/"summary"/"_SUCCESS.json", {"stage":"aggregate","schema_version":SCHEMA_VERSION,
    "run_id":cfg["run"]["id"],"config_sha256":identity["config_sha256"],
    "model_commit":identity["model_commit"],
    "artifact_sha256":{str(p.relative_to(root/"summary")):sha256_file(p) for p in artifacts}})
PY
