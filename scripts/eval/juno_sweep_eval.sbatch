#!/bin/bash
#SBATCH --job-name=sweep_eval
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=runs/sweep_eval/slurm_%j.out
# Evaluation of one sweep encoder arm, chained after its training job:
#
#   ARM=A sbatch --dependency=afterany:<train job> scripts/eval/juno_sweep_eval.sbatch
#
# 1. hints for the v5 validation split from runs/sweep_encoder/<ARM>/best.pt
# 2. the graph decoder with 16 attempts on the 603 rows of the decision brief
#    (fast simulator, which agreed with TetraMAX on 4,392 of 4,392 attempts)
# 3. accuracy by hop distance on v5 validation (every 3rd problem)
# 4. paired comparison with the r3s decoder run on the same rows
# afterany plus the best.pt check: a failed training job ends here with a message.
set -euo pipefail
_REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$_REPO_ROOT"
source "${PYTHON_VENV:-/work/cxv200006/myenv}/bin/activate"
export PYTHONPATH="$_REPO_ROOT" FAULT_SIM_BACKEND=fast OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export DATA_PREPROCESSING_ROOT="${DATA_PREPROCESSING_ROOT:-/work/cxv200006/transformers_atpg/data_preprocessing_seq-v5}"
export PYG_HOME="${TMPDIR:-/tmp}/pyg_${SLURM_JOB_ID:-$$}"
ARM="${ARM:?set ARM=G, A or A2}"
LABELS="${LABELS:-../data/freeset/retest_labels_v5}"
CKPT="runs/sweep_encoder/$ARM/best.pt"
EVAL="runs/sweep_eval/$ARM"
R3S_DECODER="${R3S_DECODER:-/work/cxv200006/atpg_retest_seq/libatpgllm/runs/hint_arms_eval_fastcheck}"
echo "[sweep-eval] arm=$ARM $(hostname) start=$(date -Is)"
head -1 PROVENANCE.txt
if [ ! -s "$CKPT" ]; then echo "[sweep-eval] no $CKPT: training did not finish"; exit 1; fi
mkdir -p "$EVAL"
[ -s "$EVAL/rows.jsonl" ] || cp /work/cxv200006/atpg_retest_seq/libatpgllm/runs/hint_arms_eval/rows.jsonl "$EVAL/"

CHECKPOINT="$CKPT" OUT="runs/sweep_encoder/$ARM/hints" SPLITS=validation LABELS="$LABELS" \
    bash scripts/train/juno_retest_seq_hints.sbatch
echo "[sweep-eval] hints done $(date -Is)"

python scripts/eval/hint_arms_eval.py decoder --out "$EVAL" --hints "runs/sweep_encoder/$ARM/hints" \
    --labels "$LABELS" --attempts 16
echo "[sweep-eval] decoder done $(date -Is)"

OMP_NUM_THREADS=16 python scripts/eval/reach_by_hops.py "$CKPT" "$LABELS" --split validation --every 3 \
    --threads 16 --out "$EVAL/reach_v5.json" --per-problem "$EVAL/reach_v5_problems.jsonl" > "$EVAL/reach_v5.log" 2>&1
echo "[sweep-eval] reach done $(date -Is)"

python scripts/eval/compare_decoders.py --base "$R3S_DECODER" --arm "$EVAL" --rows "$EVAL/rows.jsonl" \
    --per-problem "$EVAL/reach_v5_problems.jsonl" --attempts 1 3 8 16 --out "$EVAL/compare_vs_r3s.json"
echo "[sweep-eval] done $(date -Is)"
