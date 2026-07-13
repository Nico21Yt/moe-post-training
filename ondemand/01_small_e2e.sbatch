#!/bin/bash
#SBATCH --job-name=epmi_p0_small
# Slurm account is supplied by ondemand/submit_phase0.sh after validation.
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=/u/yxu30/moe-post-training/logs/small_%j.out
#SBATCH --error=/u/yxu30/moe-post-training/logs/small_%j.err
export STAGE_NAME=small_e2e
source /u/yxu30/moe-post-training/ondemand/common.sh
"$PYTHON" scripts/validate_stage.py --config "$CONFIG" --stage smoke
/usr/bin/time -v "$PYTHON" scripts/collect_reference.py --config "$SMALL_CONFIG"
for dataset in gsm8k medmcqa arc_challenge mmlu; do
  /usr/bin/time -v "$PYTHON" scripts/collect_dataset.py --config "$SMALL_CONFIG" --dataset "$dataset" --seed 42 --answer-mode short
done
/usr/bin/time -v "$PYTHON" scripts/collect_dataset.py --config "$SMALL_CONFIG" --dataset gsm8k --seed 42 --answer-mode full
/usr/bin/time -v "$PYTHON" scripts/gpu_invariance.py --config "$SMALL_CONFIG"
test -f "$SMALL_RUN_ROOT/small/invariance_SUCCESS.json"
"$PYTHON" scripts/aggregate_results.py --config "$SMALL_CONFIG"
"$PYTHON" scripts/make_figures.py --config "$SMALL_CONFIG"
"$PYTHON" - <<'PY'
import json, pathlib
p=pathlib.Path("results/olmoe_phase0_v2_small/small/_SUCCESS.json")
p.parent.mkdir(parents=True,exist_ok=True)
identity=json.loads(pathlib.Path("results/olmoe_phase0_v2_small/manifests/run_identity.json").read_text())
p.write_text(json.dumps({"stage":"small_e2e","schema_version":"phase0.v2","config_sha256":identity["config_sha256"],"model_commit":identity["model_commit"]},indent=2))
PY
