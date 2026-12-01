#!/bin/bash
# Environment for the test-program chain on a juno h200 node. Sourced by
# scripts/program/juno_program_chain.sbatch and juno_program_smoke.sbatch from
# the repo root (REPO must be set). Juno layout (2026-11-21):
#   /work/cxv200006/atpg_program/{libatpgllm,data_preprocessing,data/freeset,.runtime}

# The juno login shell exports run settings and sbatch passes them on, and the
# training configs read many settings as ${VAR:-default}. Clear them so the
# configs and run_schedule decide (the eng-tamale3 tmux server leaked the
# ~/.bashrc defaults the same way on 2026-11-20).
unset BUFFER_SIZE DATASET DATASET_HF_REPO_NAME GRADIENT_ACCUMULATION_STEPS MAX_COMPLETION_LENGTH \
    MAX_MODEL_LEN MAX_PROMPT_LENGTH MAX_STEPS METHOD MODEL NUM_GENERATIONS OUTPUT_DIR \
    PER_DEVICE_TRAIN_BATCH_SIZE PORT REPORT_TO RESUME_FROM RESUME_TRAINING_STATE SIM_CONFIG \
    STEPS_PER_GENERATION TRAIN_DATASET USE_DDP USE_DUAL_ADAPTER USE_UNSLOTH USE_VLLM VLLM_MODE \
    SFT_EXTRA_MESSAGES SFT_EXTRA_FRACTION SFT_LEARNING_RATE LIBRARY LIB_VARIANT PVT_CORNER \
    TENSOR_PARALLEL_SIZE

# TetraMAX through the site module (same licence server as the tamale hosts,
# 1700@engdmv). program_sim finds the binary on PATH.
if ! command -v module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh; do
        [ -f "$init" ] && source "$init" && break
    done
fi
module load tetramax/vO-2018.06-SP1 >/dev/null 2>&1 || echo "WARNING: module load tetramax failed"

source /work/cxv200006/myenv/bin/activate
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export DATA_PREPROCESSING_ROOT="$(cd "$REPO/../data_preprocessing" && pwd)"
export HF_HOME=/work/cxv200006/.cache/huggingface HF_HUB_OFFLINE=1 VLLM_DISABLE_COMPILE_CACHE=1
# Same Granite snapshot as on the tamale hosts (checked 2026-11-21).
export MODEL=/work/cxv200006/.cache/huggingface/hub/models--ibm-granite--granite-4.2-8b/snapshots/a7042144125ce5ae64f89610e8289647fc000b9a
export FAULT_SIM_BACKEND=tetramax TMAX_MAX_CONCURRENT=16 TMAX_TIMEOUT_S=1800 TMAX_ACQUIRE_TIMEOUT_S=3600
# A seat pool per job: a pool is bound to the host that created it.
export TMAX_LOCK_DIR="$(cd "$REPO/.." && pwd)/.runtime/tmax_locks/${SLURM_JOB_ID:-nojob}_$(hostname -s)"
export WANDB_PROJECT=test-program-generation WANDB_RUN_GROUP=program_v1_tamale2
# The two H200 NVL cards of a node share no NVLink: NCCL hangs with peer to
# peer on (stage C 11-08, v5 smoke 514981 on 11-18).
export NCCL_P2P_DISABLE=1
mkdir -p "$TMAX_LOCK_DIR" "$REPO/jobs"
