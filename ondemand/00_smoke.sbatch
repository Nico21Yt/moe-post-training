#!/bin/bash
#SBATCH --job-name=epmi_p0_smoke
# Slurm account is supplied by ondemand/submit_phase0.sh after validation.
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/u/yxu30/moe-post-training/logs/smoke_%j.out
#SBATCH --error=/u/yxu30/moe-post-training/logs/smoke_%j.err
export STAGE_NAME=smoke
source /u/yxu30/moe-post-training/ondemand/common.sh
/usr/bin/time -v "$PYTHON" scripts/smoke_test.py --config "$CONFIG"
