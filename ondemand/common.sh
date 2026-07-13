#!/bin/bash
set -euo pipefail

PROJECT=/u/yxu30/moe-post-training
PYTHON=/projects/bexq/yxu30/conda/envs/olmoe/bin/python
CONFIG=$PROJECT/configs/phase0.yaml
SMALL_CONFIG=$PROJECT/configs/phase0_small.yaml
RUN_ROOT=$PROJECT/results/olmoe_phase0_v2
SMALL_RUN_ROOT=$PROJECT/results/olmoe_phase0_v2_small
export HF_HOME=/work/hdd/bexq/yxu30/hf
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$HF_HOME" "$RUN_ROOT/manifests" "$PROJECT/logs"

if [[ -f "$HOME/.secrets/hf_token" ]]; then
  export HUGGINGFACE_HUB_TOKEN="$(<"$HOME/.secrets/hf_token")"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing configured Python: $PYTHON" >&2
  exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing GPU stage without SLURM_JOB_ID" >&2
  exit 2
fi

START_EPOCH=$(date +%s)
STAGE_NAME=${STAGE_NAME:-unknown}
record_exit() {
  status=$?
  end_epoch=$(date +%s)
  gpu_info=$(nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,driver_version --format=csv,noheader 2>&1 || true)
  task_suffix=${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}
  "$PYTHON" - "$RUN_ROOT/manifests/slurm_${SLURM_JOB_ID}_${STAGE_NAME}${task_suffix}.json" "$status" "$START_EPOCH" "$end_epoch" "$gpu_info" <<'PY'
import json, os, socket, sys
path,status,start,end,gpu=sys.argv[1:]
record={"stage":os.environ.get("STAGE_NAME"),"slurm_job_id":os.environ.get("SLURM_JOB_ID"),
 "slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID"),"slurm_account":os.environ.get("SLURM_JOB_ACCOUNT"),
 "slurm_partition":os.environ.get("SLURM_JOB_PARTITION","gpuA100x4"),"hostname":socket.gethostname(),"gpu_info":gpu,
 "start_epoch":int(start),"end_epoch":int(end),"runtime_seconds":int(end)-int(start),"exit_status":int(status)}
with open(path,"w") as f: json.dump(record,f,indent=2)
PY
  exit "$status"
}
trap record_exit EXIT

cd "$PROJECT"
echo "hostname=$(hostname)"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
nvidia-smi
"$PYTHON" -c 'import torch, transformers, datasets, pandas, pyarrow, matplotlib, seaborn; print("versions", torch.__version__, transformers.__version__, datasets.__version__)'
