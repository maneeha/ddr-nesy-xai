#!/bin/bash
#SBATCH --job-name=ddr_llavamed
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=slurm_llavamed_%j.log
# LLaVA-Med v1.5 under the four VLM conditions; tables (with Lingshu, Qwen, InternVL) go to results/paper_compare.
cd "${PROJECT_DIR:-$PWD}"
export PYDEVD_DISABLE_FILE_VALIDATION=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
