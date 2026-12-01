#!/bin/bash
# Arm A-local (user go 2026-11-20): arm A with arm S's six size-free node features (log levels,
# log degrees, port flags) in place of the r3s five (depth / max depth, port index / port count).
# Everything else is arm A's recipe (sweep-encoder runs/sweep_encoder/A): v5 labels, 20,000 steps,
# batch 64, lr 1e-4, state cells, text weight 1, seed 42, from scratch. Question: how much of A's
# lead over S-W on v5 comes from the features, and how much from the fault-aware whole-circuit sweep.
#
#   GPU=1 bash runs/a_local/run_arm.sh               # train, then the 603-row chain and all 34,266 problems
#   MODE=eval bash runs/a_local/run_arm.sh
set -euo pipefail
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
source /proj/trela/christos/myenv/bin/activate
umask 0002
M=/proj/trela/christos/transformers_atpg
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 FAULT_SIM_BACKEND=fast
export DATA_PREPROCESSING_ROOT=$M/data_preprocessing_seq-v5
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export OMP_NUM_THREADS="${THREADS:-8}" MKL_NUM_THREADS="${THREADS:-8}"
export PYG_HOME="/var/tmp/pyg_a_local_$$"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LABELS=../data/freeset/retest_labels_v5
DIR=runs/a_local/ALOCAL
R3S_BASE=$M/libatpgllm_sweep-encoder/runs/sweep_eval/R3S
MODE="${MODE:-full}"
mkdir -p "$DIR"
echo "[a-local] mode=$MODE $(hostname) GPU=$CUDA_VISIBLE_DEVICES commit=$(git rev-parse --short HEAD) start=$(date -Is)"

train() {
    python -m atpgllm.graph.scripts.train_retest --encoder sweep --local-features --labels "$LABELS" \
        --lr 1e-4 --state-cells --text-weight 1 --seed 42 --steps "${STEPS:-20000}" --batch-size 64 \
        --max-eval 4000 --eval-every 1000 --out "$DIR/train"
    echo "[a-local] train done $(date -Is)"
}

run_eval() {
    local ckpt=$DIR/train/best.pt ev=$DIR/eval hints=$DIR/eval/hints
    [ -s "$ckpt" ] || { echo "[a-local] no $ckpt: training did not finish"; exit 1; }
    mkdir -p "$ev" "$hints/logs"
    [ -s "$ev/rows.jsonl" ] || cp $M/libatpgllm_stage-ab/runs/ref/hint_arms_eval/rows.jsonl "$ev/"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    local shards="${SHARDS:-10}" pids=() shard
    for shard in $(seq 0 $((shards - 1))); do
        PYG_HOME="/var/tmp/pyg_alocal_hints_$shard" nice -n 5 python -m atpgllm.graph.scripts.retest_hints \
            --checkpoint "$ckpt" --labels "$LABELS" --split validation --out "$hints" --shards "$shards" \
            --shard "$shard" --device cpu > "$hints/logs/validation_$shard.log" 2>&1 &
        pids+=($!)
    done
    for shard in $(seq 0 $((shards - 1))); do wait "${pids[$shard]}" || echo "[a-local] hint shard $shard failed"; done
    echo "[a-local] hints done $(date -Is): $(cat "$hints"/validation_*.jsonl | wc -l) problems"
    python scripts/eval/hint_arms_eval.py search --out "$ev" --hints "$hints" --labels "$LABELS" --attempts 16
    OMP_NUM_THREADS=8 python scripts/eval/reach_by_hops.py "$ckpt" "$LABELS" --split validation --every 3 \
        --threads 8 --out "$ev/reach_v5.json" --per-problem "$ev/reach_v5_problems.jsonl" > "$ev/reach_v5.log" 2>&1
    python scripts/eval/compare_search.py --base "$R3S_BASE" --arm "$ev" --rows "$ev/rows.jsonl" \
        --per-problem "$ev/reach_v5_problems.jsonl" --attempts 1 3 8 16 --out "$ev/compare_vs_r3s.json"
    echo "[a-local] 603-row eval done $(date -Is)"
    # All 34,266 held-out problems, next to the 19 models in runs/full_v5.
    local F=runs/full_v5
    mkdir -p $F/ALOCAL/logs
    ln -sf $PWD/$F/rows/rows.jsonl $F/ALOCAL/rows.jsonl
    for s in $(seq 0 7); do
        python scripts/eval/hint_arms_eval.py search --out $F/ALOCAL --hints "$hints" --labels "$LABELS" \
            --attempts 16 --shards 8 --shard $s > $F/ALOCAL/logs/search_$s.log 2>&1 &
    done
    wait
    for base in A SW256 S G R3S; do
        python scripts/eval/compare_search.py --base $F/$base --arm $F/ALOCAL --rows $F/rows/rows.jsonl \
            --attempts 1 3 8 16 --out $F/compare/ALOCAL_vs_$base.json | grep -E "^all" | sed "s/^/ALOCAL vs $base: /"
    done
    chgrp -R trela "$DIR" $F/ALOCAL $F/compare 2>/dev/null || true
    echo "[a-local] eval done $(date -Is)"
}

case "$MODE" in
    train) train ;;
    eval) run_eval ;;
    full) train; run_eval ;;
    *) echo "MODE must be train, eval or full"; exit 1 ;;
esac
echo "[a-local] done $(date -Is)"
