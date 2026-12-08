#!/bin/bash
#SBATCH --job-name=rft_inkling_v5
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:2
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=jobs/rft_inkling_%j.out
#
# STaR-RFT rounds for Inkling (TML-d24-varloop) on one juno h200 node (2x H200),
# scripts/rft/run_rft.py --no_gdpo. A job ends at the 2-day limit: Slurm sends
# TERM 15 min before, the driver stops its stage and exits 143, and the next job
# of the chain resumes every stage where it stopped. From the repo root:
#   sbatch scripts/rft/juno_rft_inkling.sbatch scripts/rft/configs/rft_tml_d24_varloop_v5_retry_juno.json
#   sbatch --dependency=afterany:<previous> scripts/rft/juno_rft_inkling.sbatch <same plan>
# Two environments: training and the driver run in myenv-inkling (torch 2.11,
# transformers 5.25), vLLM sampling and evaluation in myenv-inkling-vllm.
set -uo pipefail
PLAN="${1:?give the RFT plan json}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO" || exit 1

# The juno login shell exports run settings that the configs must not inherit.
unset BUFFER_SIZE DATASET DATASET_HF_REPO_NAME GRADIENT_ACCUMULATION_STEPS MAX_STEPS METHOD MODEL OUTPUT_DIR \
    PER_DEVICE_TRAIN_BATCH_SIZE REPORT_TO RESUME_FROM RESUME_TRAINING_STATE TRAIN_DATASET USE_DDP \
    USE_DUAL_ADAPTER USE_UNSLOTH USE_VLLM VLLM_MODE SFT_EXTRA_MESSAGES SFT_EXTRA_FRACTION SFT_LEARNING_RATE \
    ATPG_PROMPT
source /work/cxv200006/myenv-inkling/bin/activate
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export DATA_PREPROCESSING_ROOT="$(cd "$REPO/../data_preprocessing" && pwd)"
export HF_HOME=/work/cxv200006/.cache/huggingface
export VLLM_PYTHON_VENV=/work/cxv200006/myenv-inkling-vllm
# Triton compiles a CUDA helper at vLLM start and needs Python.h (none on the compute nodes).
export C_INCLUDE_PATH=/work/cxv200006/myenv-inkling/include/python3.11${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
# Separate TetraMAX seat pool per job (the shared juno pools are bound to other hosts).
export TMAX_LOCK_DIR="$(cd "$REPO/.." && pwd)/.runtime/tmax_locks/${SLURM_JOB_ID:-nojob}_$(hostname -s)"
export TMAX_SERVICE_MODULE=tetramax/vO-2018.06-SP1
export VLLM_DISABLE_COMPILE_CACHE=1
# Text settings of the warm-up SFT, used by the retry builder (readings, grounded finals)
# and by every round SFT.
export SFT_GROUNDED_TEXT=1 SFT_READ_OUTPUTS=1 SFT_PLAN_THINK=1
mkdir -p jobs "$TMAX_LOCK_DIR"

finished="$(python -c "import json,pathlib; p=pathlib.Path(json.load(open('$PLAN'))['run_dir']) / 'state.json'; p=p if p.is_absolute() else pathlib.Path('$REPO')/p; s=json.load(open(p)) if p.exists() else {}; print(s.get('best',{}).get('round','') if s.get('best') else '')")"
if [ -n "$finished" ]; then
    echo "RFT already finished (best round $finished)"
    exit 0
fi
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds); repo $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null) $(git -C "$REPO" status --short --untracked-files=no | wc -l) modified files"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# The two H200 NVL cards of a node share no NVLink: GPU peer to peer stays off.
export NCCL_P2P_DISABLE=1
ngpu=$(nvidia-smi -L | wc -l)
if [ "$ngpu" -gt 1 ] && ! timeout 240 torchrun --standalone --nproc-per-node "$ngpu" scripts/train/nccl_check.py; then
    echo "NCCL check failed with NCCL_P2P_DISABLE=1; not starting the rounds"
    exit 1
fi

# In the background so the TERM trap runs while python works; python stops its
# stage on TERM (run_rft.on_signal) and exits 143.
python scripts/rft/run_rft.py --plan "$PLAN" --no_gdpo &
child=$!
trap 'kill -TERM $child 2>/dev/null' TERM
wait $child
code=$?
if kill -0 $child 2>/dev/null; then wait $child; code=$?; fi
echo "driver exit $code at $(date -Iseconds)"
exit $code
