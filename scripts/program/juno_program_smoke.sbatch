#!/bin/bash
#SBATCH --job-name=program_smoke
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --output=jobs/program_smoke_%j.out
#
# Smoke of the juno test-program chain before the takeover from eng-tamale3.
# Needs runs/program_smoke/checkpoint-10 (copy of sft_p1_r1/checkpoint-10) and
# runs/program_smoke/rft_data (copy of rft_p1_r1/data), both relocated.
# Checks: TetraMAX module, NCCL, launcher GPU layouts (dry run), evaluation of
# 4 validation circuits at TP=1 with TetraMAX, a 10-step SFT on 2 ranks with a
# tiny batch that must leave a complete checkpoint-10.
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO" || exit 1
source scripts/program/juno_env.sh
S=$REPO/runs/program_smoke
DATA=$(cd "$REPO/../data/freeset" && pwd)
ok() { echo "SMOKE $1: $2"; }
echo "job ${SLURM_JOB_ID:-} on $(hostname) at $(date -Iseconds)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
command -v tmax && ok tmax_on_path pass || ok tmax_on_path FAIL
timeout 240 torchrun --standalone --nproc-per-node 2 scripts/train/nccl_check.py && ok nccl pass || ok nccl FAIL

for c in sft_granite_4.2_8b_program_v1_juno_h200 grpo_granite_4.2_8b_program_v1_juno_h200_tetramax; do
    echo "== layout $c"
    DRY_RUN=True TRAIN_DATASET=$S/rft_data OUTPUT_DIR=$S/dry_$c MAX_STEPS=10 RESUME_FROM=$S/checkpoint-10 \
        REPORT_TO=none bash scripts/train/run_training_code.sh scripts/train/configs/$c.conf 2>&1 \
        | grep -E 'ERROR|vLLM server GPU|TRAINING_GPUS|Command: accelerate' | cut -c1-200
    DRY_RUN=True TRAIN_DATASET=$S/rft_data OUTPUT_DIR=$S/dry_$c MAX_STEPS=10 RESUME_FROM=$S/checkpoint-10 \
        REPORT_TO=none bash scripts/train/run_training_code.sh scripts/train/configs/$c.conf 2>&1 \
        | grep -oE -- '--num_processes [0-9]+|--(gradient_accumulation_steps|max_model_len|max_prompt_length|steps_per_generation) [0-9]+' | sort -u | tr '\n' ' '; echo
done

echo "== evaluation, 4 validation circuits, TP 1, doubled window (32,768 new tokens, 65,536 context)"
start=$(date +%s)
python scripts/program/evaluate_program.py model --model $S/checkpoint-10 --dataset $DATA/dataset-test-program-v1-netlist \
    --split validation --out $S/eval --rounds 1 --samples 1 --tp_size 1 --limit 4 --max_tokens 32768 --max_model_len 65536 \
    && ok evaluation "pass in $(( $(date +%s) - start )) s" || ok evaluation FAIL
python - <<EOF
import json
m = json.load(open('$S/eval/metrics.json'))['rounds_1']
print('SMOKE eval metrics:', {k: m.get(k) for k in ('episodes', 'valid_episodes', 'best_c_sa', 'best_c_tf', 'invalid_rate')})
EOF

echo "== SFT 10 steps on 2 ranks, tiny batch"
start=$(date +%s)
TRAIN_DATASET=$S/rft_data OUTPUT_DIR=$S/sft MAX_STEPS=10 GRADIENT_ACCUMULATION_STEPS=2 RESUME_FROM=$S/checkpoint-10 \
    RESUME_TRAINING_STATE=False AUTO_SKIP_FROM_RESUME=False SFT_LEARNING_RATE=5e-05 REPORT_TO=none \
    bash scripts/train/run_training_code.sh scripts/train/configs/sft_granite_4.2_8b_program_v1_juno_h200.conf > $S/sft.log 2>&1 \
    && ok sft "pass in $(( $(date +%s) - start )) s" || { ok sft FAIL; tail -30 $S/sft.log; }
latest=$(python atpgllm/training/checkpoints.py $S/sft 2>/dev/null)
[ -n "$latest" ] && ok sft_checkpoint "$latest" || ok sft_checkpoint FAIL
echo "done at $(date -Iseconds)"
