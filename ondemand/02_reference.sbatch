#!/bin/bash
#SBATCH --job-name=epmi_p0_ref
# Slurm account is supplied by ondemand/submit_phase0.sh after validation.
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=/u/yxu30/moe-post-training/logs/reference_%j.out
#SBATCH --error=/u/yxu30/moe-post-training/logs/reference_%j.err
export STAGE_NAME=full_reference
source /u/yxu30/moe-post-training/ondemand/common.sh
"$PYTHON" scripts/validate_stage.py --config "$CONFIG" --stage smoke
"$PYTHON" scripts/validate_stage.py --config "$SMALL_CONFIG" --stage invariance
"$PYTHON" scripts/validate_stage.py --config "$SMALL_CONFIG" --stage small
/usr/bin/time -v "$PYTHON" scripts/collect_reference.py --config "$CONFIG"
"$PYTHON" scripts/validate_stage.py --config "$CONFIG" --stage reference
