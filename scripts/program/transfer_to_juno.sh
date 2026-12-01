#!/bin/bash
# Hand the test-program chain from eng-tamale3 to juno (reminder of 2026-11-21).
# Run on eng-tamale3:
#   bash scripts/program/transfer_to_juno.sh --stop [--jobs 5] [--no_submit]
# 1. Writes "juno" into runs/program_v1_tamale2/HOST, so the tamale watchdog
#    (cron and @reboot) never starts the chain here again.
# 2. With --stop, stops a running chain and every process it started. Without
#    --stop it refuses while the chain runs.
# 3. Copies the run folder to juno without the merged bf16 exports (17 GB each,
#    rebuilt on demand), repoints its paths and links to the juno tree.
# 4. Submits the juno chain (--jobs 2-day jobs, afterany), unless --no_submit.
# Finished stages are kept, an interrupted SFT or GDPO resumes from its latest
# complete checkpoint, an interrupted evaluation or RFT sampling pass reruns.
set -uo pipefail
L=/proj/trela/christos/transformers_atpg/libatpgllm_test-program
RUN=$L/runs/program_v1_tamale2
J=/work/cxv200006/atpg_program
JRUN=$J/libatpgllm/runs/program_v1_tamale2
STOP=0; SUBMIT=1; JOBS=5
while [ $# -gt 0 ]; do
    case "$1" in
        --stop) STOP=1 ;;
        --no_submit) SUBMIT=0 ;;
        --jobs) JOBS="$2"; shift ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
    shift
done
say() { echo "[transfer $(date '+%F %T')] $*"; }

roots=$(pgrep -u "$USER" -f '^bash .*star_then_schedule|scripts/program/run_schedule.py --plan scripts/program/configs/program_v1_tamale2.json' | tr '\n' ' ')
if [ -n "$roots" ] && [ "$STOP" -ne 1 ]; then
    say "the chain is running (pids $roots); rerun with --stop to stop it and transfer"; exit 1
fi
echo juno > "$RUN/HOST"
say "HOST set to juno: the eng-tamale3 watchdog will not restart the chain"
if [ -n "$roots" ]; then
    # Every descendant of the chain, including the setsid'd trainer and vLLM server.
    all="$roots"; frontier="$roots"
    while [ -n "$frontier" ]; do
        next=""
        for p in $frontier; do next="$next $(pgrep -P "$p" | tr '\n' ' ')"; done
        frontier=$(echo $next); all="$all $frontier"
    done
    say "stopping $(echo $all | wc -w) processes"
    kill -TERM $all 2>/dev/null
    for _ in $(seq 1 24); do
        alive=""; for p in $all; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
        [ -z "$alive" ] && break; sleep 5
    done
    [ -n "$alive" ] && { say "killing$alive"; kill -KILL $alive 2>/dev/null; sleep 5; }
    tmux kill-session -t star_schedule 2>/dev/null
fi
say "state: $(python3 -c "import json; s=json.load(open('$RUN/state.json')); print('done', list(s['done'])[-3:], 'best', s['best']['checkpoint'].split('/')[-2:], round(s['best']['coverage'],3))")"

say "copying the run folder to juno"
rsync -a --exclude='*_merged_bf16' "$RUN/" "juno:$JRUN/" || { say "rsync failed"; exit 1; }
ssh -q -o BatchMode=yes juno "cd $J/libatpgllm && python3 scripts/program/relocate_paths.py runs/program_v1_tamale2 \
    --map /proj/trela/christos/transformers_atpg/libatpgllm_test-program=$J/libatpgllm \
    --map /proj/trela/christos/transformers_atpg/data_preprocessing_test-program=$J/data_preprocessing \
    --map /proj/trela/christos/transformers_atpg/data=$J/data \
    --map /proj/trela/christos/.cache/huggingface=/work/cxv200006/.cache/huggingface \
    | tail -1 && rm -f runs/program_v1_tamale2/HOST && \
    if grep -rq /proj/trela --include=state.json runs/program_v1_tamale2; then echo 'paths left in state.json'; exit 1; fi" \
    || { say "relocation on juno failed"; exit 1; }
if [ "$SUBMIT" -eq 1 ]; then
    say "submitting $JOBS jobs on juno"
    ssh -q -o BatchMode=yes juno "cd $J/libatpgllm && scripts/program/submit_juno_program.sh $JOBS" || { say "submit failed"; exit 1; }
fi
say "done. Juno logs: $J/libatpgllm/jobs/program_chain_<id>.out, stage logs in $JRUN/logs"
