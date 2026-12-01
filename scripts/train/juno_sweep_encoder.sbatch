#!/bin/bash
#SBATCH --job-name=sweep_encoder
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=runs/sweep_encoder/slurm_%j.out
# Sweep encoder arms (docs/superpowers/specs/2026-11-17-sweep-encoder-design.md).
#
#   MODE=smoke sbatch -t 01:00:00 scripts/train/juno_sweep_encoder.sbatch     # 2 steps of each encoder
#   MODE=speed ARM=A2 sbatch -t 02:00:00 scripts/train/juno_sweep_encoder.sbatch  # 50 full-batch steps
#   ARM=G|A|A2 sbatch scripts/train/juno_sweep_encoder.sbatch                 # full run
#
# G is the 6-layer GIN encoder, A the level-order attention sweep, A2 the
# sweep with good and faulty forward states. Every arm uses the r3s
# hyperparameters from scratch: 20,000 steps, batch 64, lr 1e-4, state cells,
# text losses, v5 labels. The tree is an rsync of the sweep-encoder worktree:
# PROVENANCE.txt names the commit.
set -euo pipefail
_REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$_REPO_ROOT"
source "${PYTHON_VENV:-/work/cxv200006/myenv}/bin/activate"
export PYTHONPATH="$_REPO_ROOT" HF_HUB_OFFLINE=1 FAULT_SIM_BACKEND=fast
export DATA_PREPROCESSING_ROOT="${DATA_PREPROCESSING_ROOT:-/work/cxv200006/transformers_atpg/data_preprocessing_seq-v5}"
export PYG_HOME="${TMPDIR:-/tmp}/pyg_${SLURM_JOB_ID:-$$}"
LABELS="${LABELS:-../data/freeset/retest_labels_v5}"
MODE="${MODE:-full}"
OUT="${OUT:-runs/sweep_encoder}"
mkdir -p "$OUT"
encoder_of() { case "$1" in G) echo gin ;; A) echo sweep ;; A2) echo sweep2 ;; *) echo "ARM must be G, A or A2" >&2; exit 1 ;; esac; }
echo "[sweep] mode=$MODE arm=${ARM:-} $(hostname) GPUs=${CUDA_VISIBLE_DEVICES:-unset} start=$(date -Is)"
head -1 PROVENANCE.txt
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
COMMON=(--labels "$LABELS" --lr 1e-4 --state-cells --text-weight 1 --seed 42)
case "$MODE" in
    smoke)
        for arm in G A A2; do
            python -m atpgllm.graph.scripts.train_retest "${COMMON[@]}" --train-split validation \
                --eval-split validation --max-train 64 --max-eval 64 --steps 2 --batch-size 8 --eval-every 2 \
                --encoder "$(encoder_of $arm)" --out "$OUT/smoke_${SLURM_JOB_ID:-local}/$arm"
            echo "[sweep] smoke $arm passed $(date -Is)"
        done ;;
    speed)
        python -m atpgllm.graph.scripts.train_retest "${COMMON[@]}" --steps 50 --batch-size 64 --max-eval 64 \
            --eval-every 50 --encoder "$(encoder_of "${ARM:?set ARM}")" --out "$OUT/speed_${SLURM_JOB_ID:-local}/$ARM"
        grep '"seconds"' "$OUT/speed_${SLURM_JOB_ID:-local}/$ARM/metrics.jsonl" | tail -2 ;;
    full)
        python -m atpgllm.graph.scripts.train_retest "${COMMON[@]}" --steps "${STEPS:-20000}" --batch-size 64 \
            --max-eval 4000 --eval-every 1000 --encoder "$(encoder_of "${ARM:?set ARM}")" --out "$OUT/$ARM" ;;
    *) echo "MODE must be smoke, speed or full"; exit 1 ;;
esac
echo "[sweep] done $(date -Is)"
