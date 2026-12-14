#!/bin/bash
# Freeze a training config at SLURM *submit* time, then queue run_training_code.sh.
#
# Why: sbatch only runs the launcher when the job starts. If you pass
# configs/grpo.conf directly, that file may change while the job waits in the
# queue. This wrapper copies the config immediately and submits the copy.
#
# Usage (from libatpgllm repo root or scripts/train):
#   ./scripts/train/submit_training_code.sh scripts/train/configs/grpo.conf
#   ./scripts/train/submit_training_code.sh configs/grpo.conf
#
# Direct / interactive runs (no queue delay) may use either:
#   ./scripts/train/run_training_code.sh configs/sft.conf
#   ./scripts/train/submit_training_code.sh configs/sft.conf   # also freezes at submit time

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG_ARG="${1:-}"

if [ -z "$CONFIG_ARG" ]; then
    echo "ERROR: no configuration file provided."
    echo "Usage: $0 <config_file>   (e.g. configs/grpo.conf)"
    exit 1
fi

CONFIG_FILE="$CONFIG_ARG"
if [ ! -f "$CONFIG_FILE" ]; then
    [ -f "$SCRIPT_DIR/$CONFIG_ARG" ] && CONFIG_FILE="$SCRIPT_DIR/$CONFIG_ARG"
fi
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: configuration file not found: $CONFIG_ARG"
    exit 1
fi

LAUNCH_CONFIG_DIR="$REPO_ROOT/jobs/launch_configs"
mkdir -p "$LAUNCH_CONFIG_DIR" "$REPO_ROOT/jobs" "$REPO_ROOT/runs"

STAMP="$(date +%Y%m%d_%H%M%S)"
BASE="$(basename "$CONFIG_FILE")"
FROZEN="$LAUNCH_CONFIG_DIR/submit_${STAMP}_${BASE}"

cp "$CONFIG_FILE" "$FROZEN"
FROZEN_AT="$(date -Iseconds 2>/dev/null || date)"

cat > "${FROZEN}.meta" <<EOF
launch_config_original=${CONFIG_FILE}
launch_config_frozen_at=${FROZEN_AT}
launch_config_frozen_by=submit
submit_host=$(hostname)
submit_user=${USER:-unknown}
submit_cwd=$(pwd)
EOF

echo "Frozen config at submit time:"
echo "  original: $CONFIG_FILE"
echo "  frozen:   $FROZEN"
echo "  meta:     ${FROZEN}.meta"

# ---------------------------------------------------------------------------
# Build sbatch resource overrides from the (frozen) config.
#
# #SBATCH directives inside run_training_code.sh are static, so the topology
# (partition, optional node list, node count, GPUs/node, CPUs, memory, wall time)
# is driven here instead:
# sbatch CLI flags take precedence over #SBATCH lines. This is what makes the
# SAME launcher work for single-node (4xH100: PARTITION=h100, NUM_NODES=1,
# GPUS_PER_NODE=4) and multi-node (H200: NUM_NODES=2/3, GPUS_PER_NODE=2).
# ---------------------------------------------------------------------------
# shellcheck source=/dev/null
source "$FROZEN"
PARTITION="${PARTITION:-h200}"
NODELIST="${NODELIST:-}"
NUM_NODES="${NUM_NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
CPUS_PER_TASK="${CPUS_PER_TASK:-32}"
MEM="${MEM:-128G}"
TIME_LIMIT="${TIME_LIMIT:-7-00:00:00}"
JOB_NAME="$(basename "${OUTPUT_DIR:-${METHOD:-train}}")"

SBATCH_FLAGS=(
    --partition="$PARTITION"
    --nodes="$NUM_NODES"
    --ntasks-per-node=1
    --gres=gpu:"$GPUS_PER_NODE"
    --cpus-per-task="$CPUS_PER_TASK"
    --mem="$MEM"
    --time="$TIME_LIMIT"
    --job-name="$JOB_NAME"
)

if [ -n "$NODELIST" ]; then
    SBATCH_FLAGS+=(--nodelist="$NODELIST")
else
    echo "No node list specified; Slurm will choose the node(s)"
fi

RESERVATION="${RESERVATION:-}"
if [ -n "$RESERVATION" ]; then
    SBATCH_FLAGS+=(--reservation="$RESERVATION")
else
    echo "No reservation specified"
fi

if [ -n "${SBATCH_DEPENDENCY:-}" ]; then
    SBATCH_FLAGS+=(--dependency="$SBATCH_DEPENDENCY")
fi

# Slurm email notifications. The address comes from the environment (for
# example an export in ~/.bashrc on the cluster), so it never lands in git.
# A config can set JOB_MAIL_USER="" to turn mail off for one launch.
if [ -n "${JOB_MAIL_USER:-}" ]; then
    SBATCH_FLAGS+=(--mail-type="${JOB_MAIL_TYPE:-BEGIN,END,FAIL}" --mail-user="$JOB_MAIL_USER")
fi

echo "sbatch resource overrides (from config):"
echo "  ${SBATCH_FLAGS[*]}"

# Submit from scripts/train so SLURM_SUBMIT_DIR resolves training_code.py locally.
cd "$SCRIPT_DIR"
exec sbatch --chdir="$REPO_ROOT" "${SBATCH_FLAGS[@]}" "$SCRIPT_DIR/run_training_code.sh" "$FROZEN"
