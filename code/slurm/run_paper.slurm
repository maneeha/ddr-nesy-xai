#!/bin/bash
#SBATCH --job-name=ddr_paper
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_paper_%j.log
# Final analysis over all VLM predictions + regenerated Word manuscript.
cd "${PROJECT_DIR:-$PWD}"
export PYDEVD_DISABLE_FILE_VALIDATION=1
.venv/bin/python -W ignore run_analysis.py paper_final
.venv/bin/python -W ignore build_paper_docx.py paper_final DDR_NeuroSymbolic_Paper_Final.docx
