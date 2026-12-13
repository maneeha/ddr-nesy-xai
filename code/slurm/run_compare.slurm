#!/bin/bash
#SBATCH --job-name=ddr_compare
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_compare_%j.log
# Comparison with published methods.
# GPU 0: pixel AUC-PR/AUC-ROC of all segmenters (DDR published protocol), then the Grad-CAM classifier baseline.
# GPU 1: medical VLM (Lingshu-7B) under the same four conditions; tables go to results/paper_compare.
cd "${PROJECT_DIR:-$PWD}"
export PYDEVD_DISABLE_FILE_VALIDATION=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv
(
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python seg_auc.py ddr_nsxai runs/base_s43 runs/base_s44 runs/full_s42 runs/full_s43 runs/full_s44 \
     runs/lam_e025_l050_k16_s42 runs/lam_e025_l050_k16_s43 runs/lam_e025_l050_k16_s44 > ddr_nsxai/results/compare/seg_auc.log 2>&1
  echo "seg_auc exit $?"
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python gradcam_baseline.py > ddr_nsxai/results/compare/gradcam.log 2>&1
  echo "gradcam exit $?"
) &
(
  CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 VLM_EXTRA_MEDICAL=1 VLM_KEYS=lingshu_7b VLM_PAPER_DIR=paper_compare \
    .venv/bin/python -m jupyter nbconvert --to notebook --execute DDR_VLM_Evaluation.ipynb \
    --output ddr_nsxai/results/compare/DDR_VLM_Evaluation_lingshu_executed.ipynb --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=qwen3vl_env > ddr_nsxai/results/compare/lingshu.log 2>&1
  echo "lingshu exit $?"
) &
wait
