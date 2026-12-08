#!/bin/bash
#SBATCH --job-name=sft_causal_30step
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:2
#SBATCH --time=04:00:00
#SBATCH --output=jobs/sft_causal_30step_%j.out
#
# 30-step SFT shift from RFT round 10 checkpoint onto the synthetic causal JSON dataset.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO"

unset BUFFER_SIZE DATASET DATASET_HF_REPO_NAME GRADIENT_ACCUMULATION_STEPS MAX_STEPS METHOD MODEL OUTPUT_DIR \
    PER_DEVICE_TRAIN_BATCH_SIZE REPORT_TO RESUME_FROM RESUME_TRAINING_STATE TRAIN_DATASET USE_DDP \
    USE_DUAL_ADAPTER USE_UNSLOTH USE_VLLM VLLM_MODE SFT_EXTRA_MESSAGES SFT_EXTRA_FRACTION SFT_LEARNING_RATE \
    ATPG_PROMPT

source /work/cxv200006/myenv-inkling/bin/activate
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export DATA_PREPROCESSING_ROOT="$(cd "$REPO/../data_preprocessing" && pwd)"
export HF_HOME=/work/cxv200006/.cache/huggingface
export HF_HUB_OFFLINE=1
export NCCL_P2P_DISABLE=1
export FAULT_SIM_TOOL_VIEW=causal
export SFT_GROUNDED_TEXT=1
export SFT_READ_OUTPUTS=1
export SFT_PLAN_THINK=1

RFT_DIR="${RFT_DIR:-/work/cxv200006/atpg_moe/libatpgllm/runs/rft_tml_d24_varloop_v5_retry}"
RESUME_FROM="$(python - "$RFT_DIR" <<'PY'
import pathlib, sys
rft = pathlib.Path(sys.argv[1])
def resolve_ckpt(sft_dir: pathlib.Path):
    if (sft_dir / "adapter_config.json").exists():
        return sft_dir
    ckpts = sorted(sft_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for c in reversed(ckpts):
        if (c / "adapter_config.json").exists():
            return c
    return None

target = resolve_ckpt(rft / "round_10" / "sft")
if target is None:
    rounds = sorted(rft.glob("round_*"), key=lambda p: int(p.name.split("_")[1]), reverse=True)
    for r in rounds:
        target = resolve_ckpt(r / "sft")
        if target is not None:
            break
if target is None:
    raise SystemExit(f"No completed SFT adapter found under {rft}")
print(target)
PY
)"
export RESUME_FROM
export OUTPUT_DIR="$REPO/runs/sft_tml_d24_varloop_v5_causal_30step"
export SFT_EXTRA_MESSAGES="$OUTPUT_DIR/data/causal_sft.jsonl"

test -s "$SFT_EXTRA_MESSAGES" || { echo "Missing or empty $SFT_EXTRA_MESSAGES"; exit 1; }
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds); RESUME_FROM=$RESUME_FROM"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

ngpu=$(nvidia-smi -L | wc -l)
if [ "$ngpu" -gt 1 ] && ! timeout 240 torchrun --standalone --nproc-per-node "$ngpu" scripts/train/nccl_check.py; then
    echo "NCCL check failed with NCCL_P2P_DISABLE=1"
    exit 1
fi

bash scripts/train/run_training_code.sh scripts/train/configs/sft_tml_d24_varloop_v5_causal_30step_juno.conf
test -f "$OUTPUT_DIR/checkpoint-30/adapter_config.json" || test -f "$OUTPUT_DIR/adapter_config.json"
echo "30-step causal SFT finished cleanly at $(date -Iseconds)"
