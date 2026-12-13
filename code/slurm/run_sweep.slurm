#!/bin/bash
#SBATCH --job-name=ddr_sweep
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_sweep_%j.log
# Usage: sbatch run_sweep.slurm "<lane0>" "<lane1>"   where a lane is "name|json;name|json;..."
# Each lane runs on its own GPU: train + full test pipeline (DDR_run.ipynb), then validation scoring (eval_val.py).
# A spec with json "EVAL" only runs eval_val.py on an existing run directory (name = path).
cd "${PROJECT_DIR:-$PWD}"
export JUPYTER_PATH=$PWD/.venv/share/jupyter PYDEVD_DISABLE_FILE_VALIDATION=1
nvidia-smi --query-gpu=name,memory.total --format=csv
lane() {
  local gpu=$1; IFS=';' read -ra specs <<< "$2"
  for spec in "${specs[@]}"; do
    name=${spec%%|*}; overrides=${spec#*|}
    if [ "$overrides" = "EVAL" ]; then
      CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python eval_val.py $name > $name/results/eval_val.log 2>&1; echo "[$name] val eval exit $?"; continue
    fi
    dir=runs/$name; mkdir -p $dir/data
    ln -sfn $PWD/ddr_nsxai/data/DDR-dataset $dir/data/DDR-dataset
    json=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['project_dir']='./$dir'; d['num_workers']=6; print(json.dumps(d))" "$overrides")
    echo "[$name] GPU $gpu overrides $json"
    IPYTHONDIR=$PWD/$dir/.ipython CUDA_VISIBLE_DEVICES=$gpu NSXAI_OVERRIDES="$json" .venv/bin/python -m jupyter nbconvert --to notebook --execute DDR_run.ipynb \
      --output $dir/executed.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=ddr-venv > $dir/nbconvert.log 2>&1
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python eval_val.py $dir > $dir/results/eval_val.log 2>&1
    echo "[$name] done: $(ls $dir/results/summary.json $dir/results/val_summary.json 2>&1 | tr '\n' ' ')"
  done
}
lane 0 "$1" & lane 1 "$2" & wait
