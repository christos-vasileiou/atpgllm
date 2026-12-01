#!/bin/bash
#SBATCH --job-name=program_chain
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --gres=gpu:2
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=jobs/program_chain_%j.out
#
# The test-program schedule (scripts/program/run_schedule.py) on one juno h200
# node. Every stage that finished is in <run_dir>/state.json, SFT checkpoints
# every 10 steps and GDPO every step, and an interrupted SFT or GDPO resumes
# from its latest complete checkpoint, so a job that reaches the 2-day limit
# loses at most the evaluation or RFT sampling pass it was in. Slurm sends TERM
# 15 minutes before the limit: the job stops every process it started (so
# TetraMAX licences are released) and the next job of the chain continues.
#   scripts/program/submit_juno_program.sh <jobs>
set -uo pipefail
PLAN="${1:-scripts/program/configs/program_v1_juno_h200.json}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$REPO" || exit 1
source scripts/program/juno_env.sh

RUN="$(python -c "import json; print(json.load(open('$PLAN'))['run_dir'])")"
case "$RUN" in /*) ;; *) RUN="$REPO/$RUN" ;; esac
if [ -f "$RUN/FINISHED" ] || python -c "import json,sys; sys.exit(0 if json.load(open('$RUN/state.json')).get('finished') else 1)" 2>/dev/null; then
    echo "schedule already finished ($RUN)"; exit 0
fi
[ -f "$RUN/state.json" ] || { echo "no state.json in $RUN: run transfer_to_juno.sh first"; exit 1; }
echo "job ${SLURM_JOB_ID:-} on $(hostname) at $(date -Iseconds); $(head -1 PROVENANCE.txt 2>/dev/null)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
command -v tmax >/dev/null || { echo "TetraMAX not on PATH after module load"; exit 1; }
ngpu=$(nvidia-smi -L | wc -l)
if [ "$ngpu" -gt 1 ] && ! timeout 240 torchrun --standalone --nproc-per-node "$ngpu" scripts/train/nccl_check.py; then
    echo "NCCL check failed with NCCL_P2P_DISABLE=1; not starting the schedule"; exit 1
fi

stop_job() {
    echo "TERM at $(date -Iseconds): stopping the schedule and its stages"
    for pid in $(scontrol listpids "${SLURM_JOB_ID}" 2>/dev/null | awk 'NR>1 {print $1}'); do
        [ "$pid" != "$$" ] && kill -TERM "$pid" 2>/dev/null
    done
    sleep 60
    for pid in $(scontrol listpids "${SLURM_JOB_ID}" 2>/dev/null | awk 'NR>1 {print $1}'); do
        [ "$pid" != "$$" ] && kill -KILL "$pid" 2>/dev/null
    done
    exit 143
}
trap stop_job TERM
python -u scripts/program/run_schedule.py --plan "$PLAN" &
child=$!
wait $child
code=$?
echo "schedule exit $code at $(date -Iseconds)"
[ "$code" -eq 0 ] && touch "$RUN/FINISHED"
exit $code
