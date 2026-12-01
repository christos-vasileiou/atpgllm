#!/bin/bash
# Paired comparisons for the S-W arms on the 603 v5 rows, for every pair whose scripted search results exist.
# Questions: does the wiring sweep help at the same cap (S vs SW256)? How does detection fall with the
# cap when the model is trained at that cap (SW256 vs SW128, SW64, SW32)? Is training at a small cap
# better than capping the cap-256 model at test time (SW<c> vs SW256_at<c>)?
# Writes runs/size_wiring/compare/<arm>_vs_<base>.json and a first-attempt summary.
set -u
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
source /proj/trela/christos/myenv/bin/activate
export PYTHONPATH="$PWD"
M=/proj/trela/christos/transformers_atpg
W=runs/size_wiring
declare -A DIR=([R3S]=$M/libatpgllm_sweep-encoder/runs/sweep_eval/R3S [A]=$M/libatpgllm_sweep-encoder/runs/sweep_eval/A
                [S]=$M/libatpgllm_size-arm/runs/sweep_eval/S [SAB]=$M/libatpgllm_stage-ab/runs/stage_ab/SAB/eval)
for a in SW256 SW128 SW64 SW32; do DIR[$a]=$W/$a/eval; done
for c in 128 64 32; do DIR[SW256_at$c]=$W/SW256_at$c/eval; done
PAIRS="S:SW256 SAB:SW256 A:SW256 R3S:SW256 S:SW128 S:SW64 S:SW32 SW256:SW128 SW256:SW64 SW256:SW32 SW256_at128:SW128 SW256_at64:SW64 SW256_at32:SW32 SW256:SW256_at128 SW256:SW256_at64 SW256:SW256_at32"
has_search() { ls "$1"/decoder*.jsonl "$1"/search*.jsonl 2>/dev/null | grep -q . ; }  # decoder*: files before 11-20
mkdir -p $W/compare
for p in $PAIRS; do
    base=${p%%:*} arm=${p##*:}
    has_search "${DIR[$base]}" && has_search "${DIR[$arm]}" || continue
    python scripts/eval/compare_search.py --base "${DIR[$base]}" --arm "${DIR[$arm]}" --rows "${DIR[$arm]}/rows.jsonl" \
        --per-problem "${DIR[$arm]}/reach_v5_problems.jsonl" --attempts 1 3 8 16 \
        --out "$W/compare/${arm}_vs_${base}.json" 2>&1 | grep -E "^(all|kind)" | sed "s/^/$arm vs $base: /"
done
python - "$W/compare" <<'PY'
import json, os, sys
out = sys.argv[1]
print("\nby pair: first attempt and within 16 (percent, change, 95% interval over circuits)")
for f in sorted(os.listdir(out)):
    rep = json.load(open(os.path.join(out, f)))["report"]["all"]
    line = []
    for k in ("within_1", "within_16"):
        r = rep[k]
        line.append(f"{100*r['base']:.1f} -> {100*r['arm']:.1f} {100*r['diff']:+.1f} ({100*r['ci'][0]:+.1f} to {100*r['ci'][1]:+.1f})")
    print(f"{f[:-5]:22s} k=1 {line[0]}   k=16 {line[1]}")
PY
chgrp -R trela $W/compare 2>/dev/null || true
