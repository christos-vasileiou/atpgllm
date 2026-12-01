#!/bin/bash
# Move the test-program chain to juno as soon as the juno smoke job passes
# (user decision 2026-11-21: "Move on when smoke passes"). Run on eng-tamale3,
# in tmux so it outlives the shell:
#   tmux new-session -d -s handoff "bash scripts/program/handoff_when_smoke_passes.sh <smoke job id>"
# Polls the smoke job on juno every 10 minutes. When it has ended, the job
# passes only if every SMOKE line says pass (none says FAIL), all checks are
# present, and the launcher layouts are the expected ones (SFT on 2 ranks at
# 28,672, GDPO with vLLM on one GPU and one training rank). Then it runs
# transfer_to_juno.sh --stop --jobs 5. Otherwise nothing moves.
# Result: runs/program_v1_tamale2/HANDOFF_DONE or HANDOFF_BLOCKED, log handoff.log.
set -uo pipefail
umask 002
JOB="${1:?smoke job id}"
L=/proj/trela/christos/transformers_atpg/libatpgllm_test-program
# Overrides for testing the pass rule without moving anything.
RUN=${HANDOFF_RUN:-$L/runs/program_v1_tamale2}
TRANSFER=${HANDOFF_TRANSFER:-"bash $L/scripts/program/transfer_to_juno.sh --stop --jobs 5"}
SLOG=/work/cxv200006/atpg_program/libatpgllm/jobs/program_smoke_$JOB.out
OUT=$RUN/handoff.log
say() { echo "[handoff $(date '+%F %T')] $*" | tee -a "$OUT"; }
juno() { ssh -q -o BatchMode=yes -o ConnectTimeout=30 juno "echo __S__; $1" 2>/dev/null | sed -n '/^__S__$/,$p' | tail -n +2; }
rm -f "$RUN/HANDOFF_DONE" "$RUN/HANDOFF_BLOCKED"
say "watching juno smoke job $JOB"
while true; do
    state=$(juno "sacct -j $JOB -X -n -o State" | head -1 | tr -d ' ')
    case "$state" in
        PENDING|RUNNING|CONFIGURING|REQUEUED|"") sleep 600 ;;
        *) break ;;
    esac
done
say "smoke job $JOB ended: $state"
lines=$(juno "grep -E '^SMOKE' $SLOG")
# Launcher errors start with "ERROR:"; vLLM's shutdown messages ("ERROR 11-21 ...") are harmless.
layout=$(juno "grep -E 'vLLM server GPU|--num_processes|^ERROR:' $SLOG")
echo "$lines" >> "$OUT"; echo "$layout" >> "$OUT"
problems=""
[ "$state" = COMPLETED ] || problems="$problems job state $state;"
echo "$lines" | grep -q 'FAIL' && problems="$problems a SMOKE line says FAIL;"
for check in tmax_on_path nccl evaluation sft sft_checkpoint; do
    echo "$lines" | grep -qE "^SMOKE $check: " || problems="$problems no $check line;"
done
echo "$lines" | grep -qE "^SMOKE eval metrics: \{.episodes.: 4," || problems="$problems evaluation did not score 4 circuits;"
echo "$layout" | grep -q '^ERROR:' && problems="$problems launcher ERROR;"
echo "$layout" | grep -qE 'vLLM server GPU\(s\): [0-9]+ ' || problems="$problems GDPO vLLM not on one GPU;"
echo "$layout" | grep -qE -- '--num_processes 1' || problems="$problems GDPO not on one training rank;"
echo "$layout" | grep -qE -- '--num_processes 2' || problems="$problems SFT not on two ranks;"
if [ -n "$problems" ]; then
    say "NOT moving the chain:$problems"
    echo "$problems" > "$RUN/HANDOFF_BLOCKED"
    exit 1
fi
say "smoke passed, handing the chain to juno"
if $TRANSFER >> "$OUT" 2>&1; then
    ids=$(tail -n 20 "$OUT" | grep -E '^[0-9]+$' | tr '\n' ' ')
    say "handoff done, juno jobs: $ids"
    echo "$ids" > "$RUN/HANDOFF_DONE"
else
    say "transfer_to_juno failed, see above"
    echo "transfer failed" > "$RUN/HANDOFF_BLOCKED"
    exit 1
fi
