#!/bin/bash
# Submit the test-program chain on juno: <jobs> 2-day jobs, each starting when
# the one before it ends (afterany), each resuming from state.json and the
# latest checkpoints. Run from the juno repo root:
#   scripts/program/submit_juno_program.sh 5 [plan json]
# Prints the job ids. Cancel the chain with scancel on every id.
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS="${1:?number of 2-day jobs}"
PLAN="${2:-scripts/program/configs/program_v1_juno_h200.json}"
previous=""
for _ in $(seq 1 "$JOBS"); do
    dependency=${previous:+--dependency=afterany:$previous}
    previous=$(sbatch --parsable $dependency scripts/program/juno_program_chain.sbatch "$PLAN")
    echo "$previous"
done
