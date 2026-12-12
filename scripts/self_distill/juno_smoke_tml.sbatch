#!/bin/bash
#SBATCH --job-name=sd_smoke
#SBATCH --partition=h200,h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=jobs/self_distill_smoke_%j.out
#
# Smoke tests of atpgllm/training/self_distill.py (OPSD and SDFT) with TML-d24-varloop-research
# on one GPU (scripts/self_distill/smoke_tml.py). From the repo root:
#   sbatch --mail-type=BEGIN,END,FAIL --mail-user="$JOB_MAIL_USER" scripts/self_distill/juno_smoke_tml.sbatch
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO" || exit 1

# The juno login shell exports run settings that must not leak into this job.
unset BUFFER_SIZE DATASET DATASET_HF_REPO_NAME GRADIENT_ACCUMULATION_STEPS MAX_STEPS METHOD MODEL OUTPUT_DIR \
    PER_DEVICE_TRAIN_BATCH_SIZE REPORT_TO RESUME_FROM RESUME_TRAINING_STATE TRAIN_DATASET USE_DDP \
    USE_DUAL_ADAPTER USE_UNSLOTH USE_VLLM VLLM_MODE SFT_EXTRA_MESSAGES SFT_EXTRA_FRACTION SFT_LEARNING_RATE \
    ATPG_PROMPT
source /work/cxv200006/myenv-inkling/bin/activate
export PYTHONPATH="$REPO"
export DATA_PREPROCESSING_ROOT="$(cd "$REPO/../data_preprocessing" && pwd)"
export HF_HOME=/work/cxv200006/.cache/huggingface
export C_INCLUDE_PATH=/work/cxv200006/myenv-inkling/include/python3.11${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
mkdir -p jobs runs/self_distill_smoke

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Iseconds)"
cat PROVENANCE.txt 2>/dev/null
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c "import atpgllm.training.self_distill as m; print('module', m.__file__)"

python scripts/self_distill/smoke_tml.py --out "runs/self_distill_smoke/report_${SLURM_JOB_ID:-local}.json"
code=$?
echo "smoke exit $code at $(date -Iseconds)"
exit $code
