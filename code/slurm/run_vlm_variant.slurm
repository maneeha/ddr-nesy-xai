#!/bin/bash
#SBATCH --job-name=ddr_vlm_full
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=slurm_vlm_variant_%j.log
# Re-runs the VLM evaluation on ROIs from another segmenter run: sbatch run_vlm_variant.slurm runs/full_s42
# Segmenter-independent conditions (direct, grounded_gold) are pre-copied into <root>/results/vlm, so only
# ROI-dependent conditions (grounded_pred, evidence_only, evidence counterfactuals) are generated.
cd "${PROJECT_DIR:-$PWD}"
root=$1
export PYDEVD_DISABLE_FILE_VALIDATION=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NSXAI_ROOT=$PWD/$root IPYTHONDIR=$PWD/$root/.ipython_vlm
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -m jupyter nbconvert --to notebook --execute DDR_VLM_Evaluation.ipynb \
  --output $root/DDR_VLM_Evaluation_executed.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=qwen3vl_env
