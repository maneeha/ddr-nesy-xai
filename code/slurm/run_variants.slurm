#!/bin/bash
#SBATCH --job-name=ddr_loss
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=slurm_loss_%j.log
# Usage: sbatch --partition=<p> run_variants.slurm "<name>|<json overrides>" "<name>|<json overrides>"
# Each variant trains + runs the full evaluation pipeline on its own GPU into runs/<name>/.
cd "${PROJECT_DIR:-$PWD}"
export JUPYTER_PATH=$PWD/.venv/share/jupyter PYDEVD_DISABLE_FILE_VALIDATION=1
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu=0
for spec in "$@"; do
  name=${spec%%|*}; overrides=${spec#*|}
  dir=runs/$name; mkdir -p $dir/data
  ln -sfn $PWD/ddr_nsxai/data/DDR-dataset $dir/data/DDR-dataset
  json=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['project_dir']='./$dir'; d['num_workers']=6; print(json.dumps(d))" "$overrides")
  echo "[$name] GPU $gpu overrides $json"
  IPYTHONDIR=$PWD/$dir/.ipython CUDA_VISIBLE_DEVICES=$gpu NSXAI_OVERRIDES="$json" .venv/bin/python -m jupyter nbconvert --to notebook --execute DDR_run.ipynb \
    --output $dir/executed.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=ddr-venv > $dir/nbconvert.log 2>&1 &
  gpu=$((gpu+1))
done
wait
for spec in "$@"; do name=${spec%%|*}; echo "[$name] $(tail -1 runs/$name/nbconvert.log)"; ls runs/$name/results/summary.json 2>/dev/null; done
