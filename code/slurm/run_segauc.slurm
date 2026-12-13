#!/bin/bash
#SBATCH --job-name=ddr_segauc
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=slurm_segauc_%j.log
cd "${PROJECT_DIR:-$PWD}"
.venv/bin/python seg_auc.py ddr_nsxai runs/base_s43 runs/base_s44 runs/full_s42 runs/full_s43 runs/full_s44 \
   runs/lam_e025_l050_k16_s42 runs/lam_e025_l050_k16_s43 runs/lam_e025_l050_k16_s44 > ddr_nsxai/results/compare/seg_auc.log 2>&1
echo "seg_auc exit $?"
