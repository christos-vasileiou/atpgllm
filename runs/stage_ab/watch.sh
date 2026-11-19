#!/bin/bash
# Exit when any stage-ab arm crashes or reaches a milestone not seen before.
# Seen milestones live in runs/stage_ab/logs/.seen, so each run of this script reports new ones only.
L=/proj/trela/christos/transformers_atpg/libatpgllm_stage-ab/runs/stage_ab/logs
SEEN=$L/.seen; touch "$SEEN"
end=$(( $(date +%s) + ${HOURS:-8} * 3600 ))
while [ "$(date +%s)" -lt "$end" ]; do
    new=()
    for a in GAB AAB A2AB SAB G30K; do
        f=$L/full_$a.log
        [ -f "$f" ] || continue
        for m in "stage A done" "stage B done" "hints done" "eval done" "Traceback" "Error" "no .*best.pt" "Killed"; do
            if grep -q -- "$m" "$f" && ! grep -qxF "$a|$m" "$SEEN"; then
                echo "$a|$m" >> "$SEEN"; new+=("$a: $m")
            fi
        done
    done
    if [ ${#new[@]} -gt 0 ]; then printf '%s\n' "${new[@]}"; date -Is; exit 0; fi
    sleep 60
done
echo "timeout $(date -Is)"
