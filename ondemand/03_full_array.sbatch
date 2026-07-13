#!/bin/bash
#SBATCH --job-name=epmi_p0_full
# Slurm account is supplied by ondemand/submit_phase0.sh after validation.
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --array=0-24%4
#SBATCH --output=/u/yxu30/moe-post-training/logs/full_%A_%a.out
#SBATCH --error=/u/yxu30/moe-post-training/logs/full_%A_%a.err
export STAGE_NAME=full_target
source /u/yxu30/moe-post-training/ondemand/common.sh
"$PYTHON" scripts/validate_stage.py --config "$CONFIG" --stage reference
datasets=(gsm8k medmcqa arc_challenge mmlu)
seeds=(42 43 44 45 46)
task=$SLURM_ARRAY_TASK_ID
if (( task < 20 )); then
  dataset=${datasets[$((task / 5))]}
  seed=${seeds[$((task % 5))]}
  mode=short
else
  dataset=gsm8k
  seed=${seeds[$((task - 20))]}
  mode=full
fi
/usr/bin/time -v "$PYTHON" scripts/collect_dataset.py --config "$CONFIG" --dataset "$dataset" --seed "$seed" --answer-mode "$mode"
