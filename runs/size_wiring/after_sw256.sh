#!/bin/bash
# After SW256's own eval: evaluate SW256 with views capped at 128, 64 and 32, then run every comparison.
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
W=runs/size_wiring
until grep -q "eval done" $W/logs/full_SW256.log 2>/dev/null; do
    grep -q Traceback $W/logs/full_SW256.log && { echo "[after_sw256] SW256 crashed"; exit 1; }
    sleep 60
done
for c in 128 64 32; do
    MODE=evalcap ARM=SW256 CAP=$c bash $W/run_arm.sh > $W/logs/evalcap_SW256_at$c.log 2>&1 || echo "[after_sw256] cap $c failed"
done
until grep -q "eval done" $W/logs/full_SW128.log && grep -q "eval done" $W/logs/full_SW64.log; do sleep 60; done
bash $W/compare_all.sh > $W/logs/compare_all.log 2>&1
chgrp -R trela $W 2>/dev/null
echo "[after_sw256] all done $(date -Is)" >> $W/logs/compare_all.log
