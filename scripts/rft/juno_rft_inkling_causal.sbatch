#!/bin/bash
#SBATCH --job-name=rft_inkling_causal
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:2
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=jobs/rft_inkling_causal_%j.out
#
# 10-round STaR-RFT for Inkling with FAULT_SIM_TOOL_VIEW=causal, starting from the
# 30-step causal SFT checkpoint.
set -uo pipefail
PLAN="${1:-scripts/rft/configs/rft_tml_d24_varloop_v5_causal_juno.json}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO" || exit 1

unset BUFFER_SIZE DATASET DATASET_HF_REPO_NAME GRADIENT_ACCUMULATION_STEPS MAX_STEPS METHOD MODEL OUTPUT_DIR \
    PER_DEVICE_TRAIN_BATCH_SIZE REPORT_TO RESUME_FROM RESUME_TRAINING_STATE TRAIN_DATASET USE_DDP \
    USE_DUAL_ADAPTER USE_UNSLOTH USE_VLLM VLLM_MODE SFT_EXTRA_MESSAGES SFT_EXTRA_FRACTION SFT_LEARNING_RATE \
    ATPG_PROMPT
source /work/cxv200006/myenv-inkling/bin/activate
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export DATA_PREPROCESSING_ROOT="$(cd "$REPO/../data_preprocessing" && pwd)"
export HF_HOME=/work/cxv200006/.cache/huggingface
export VLLM_PYTHON_VENV=/work/cxv200006/myenv-inkling-vllm
export C_INCLUDE_PATH=/work/cxv200006/myenv-inkling/include/python3.11${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export TMAX_LOCK_DIR="$(cd "$REPO/.." && pwd)/.runtime/tmax_locks/${SLURM_JOB_ID:-nojob}_$(hostname -s)"
export TMAX_SERVICE_MODULE=tetramax/vO-2018.06-SP1
export VLLM_DISABLE_COMPILE_CACHE=1
export FAULT_SIM_TOOL_VIEW=causal
export SFT_GROUNDED_TEXT=1 SFT_READ_OUTPUTS=1 SFT_PLAN_THINK=1
mkdir -p jobs "$TMAX_LOCK_DIR"

finished="$(python -c "import json,pathlib; p=pathlib.Path(json.load(open('$PLAN'))['run_dir']) / 'state.json'; p=p if p.is_absolute() else pathlib.Path('$REPO')/p; s=json.load(open(p)) if p.exists() else {}; print(s.get('best',{}).get('round','') if s.get('best') else '')")"
if [ -n "$finished" ]; then
    echo "RFT already finished (best round $finished)"
    exit 0
fi
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds); FAULT_SIM_TOOL_VIEW=$FAULT_SIM_TOOL_VIEW"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

export NCCL_P2P_DISABLE=1
ngpu=$(nvidia-smi -L | wc -l)
if [ "$ngpu" -gt 1 ] && ! timeout 240 torchrun --standalone --nproc-per-node "$ngpu" scripts/train/nccl_check.py; then
    echo "NCCL check failed with NCCL_P2P_DISABLE=1; not starting the rounds"
    exit 1
fi

python scripts/rft/run_rft.py --plan "$PLAN" --no_gdpo &
child=$!
trap 'kill -TERM $child 2>/dev/null' TERM
wait $child
code=$?
if kill -0 $child 2>/dev/null; then wait $child; code=$?; fi
echo "driver exit $code at $(date -Iseconds)"
exit $code
