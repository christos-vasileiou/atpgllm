#!/bin/bash
# Start S-AB on eng-tamale3 GPU 1 once G12 has stopped training there.
set -u
LOG=/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_local/logs/full_G12.log
echo "[wait] $(date -Is) waiting for G12 to leave GPU 1"
while true; do
    grep -q "\[sweep\] train done" "$LOG" 2>/dev/null && { echo "[wait] G12 training done $(date -Is)"; break; }
    tmux has-session -t depth_G12 2>/dev/null || { echo "[wait] depth_G12 gone $(date -Is)"; break; }
    sleep 120
done
sleep 30
cd /proj/trela/christos/transformers_atpg/libatpgllm_stage-ab
GPU=1 MODE=full ARM=SAB bash runs/stage_ab/run_arm.sh
