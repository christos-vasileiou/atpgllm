#!/bin/bash
# Paired comparisons for the stage-ab arms on the 603 rows, for every pair whose
# scripted search results exist. Writes runs/stage_ab/compare/<arm>_vs_<base>.json and
# prints the overall, kind and hop lines, then the reach table.
set -u
cd /proj/trela/christos/transformers_atpg/libatpgllm_stage-ab
source /proj/trela/christos/myenv/bin/activate
export PYTHONPATH="$PWD"
SW=/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval
SZ=/proj/trela/christos/transformers_atpg/libatpgllm_size-arm/runs/sweep_eval
AB=runs/stage_ab
declare -A DIR=([R3S]=$SW/R3S [G]=$SW/G [A]=$SW/A [A2]=$SW/A2 [S]=$SZ/S [G12]=$SW/G12 [G18]=$SW/G18
                [GAB]=$AB/GAB/eval [AAB]=$AB/AAB/eval [A2AB]=$AB/A2AB/eval [SAB]=$AB/SAB/eval [G30K]=$AB/G30K/eval)
PAIRS="G:GAB A:AAB A2:A2AB S:SAB G:G30K G30K:GAB GAB:AAB GAB:A2AB GAB:SAB R3S:GAB R3S:AAB R3S:A2AB R3S:SAB R3S:G30K"
has_search() { ls "$1"/decoder*.jsonl "$1"/search*.jsonl 2>/dev/null | grep -q . ; }  # decoder*: files before 11-20
mkdir -p $AB/compare
for p in $PAIRS; do
    base=${p%%:*} arm=${p##*:}
    has_search "${DIR[$base]}" && has_search "${DIR[$arm]}" || continue
    python scripts/eval/compare_search.py --base "${DIR[$base]}" --arm "${DIR[$arm]}" --rows "${DIR[$arm]}/rows.jsonl" \
        --per-problem "${DIR[$arm]}/reach_v5_problems.jsonl" --attempts 1 3 8 16 \
        --out "$AB/compare/${arm}_vs_${base}.json" 2>&1 | grep -E "^(all|kind|hops)" | sed "s/^/$arm vs $base: /"
done
python - "$AB/compare" <<'PY'
import json, os, sys
out = sys.argv[1]
print("\nfirst call by pair (percent, change, 95% interval over circuits)")
for f in sorted(os.listdir(out)):
    r = json.load(open(os.path.join(out, f)))["report"]["all"]["within_1"]
    print(f"{f[:-5]:16s} {100*r['base']:.1f} -> {100*r['arm']:.1f}  {100*r['diff']:+.1f} ({100*r['ci'][0]:+.1f} to {100*r['ci'][1]:+.1f})")
PY
python - <<'PY'
import json, os
dirs = {"R3S": "/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval/R3S",
        "G": "/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval/G",
        "A": "/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval/A",
        "A2": "/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval/A2",
        "S": "/proj/trela/christos/transformers_atpg/libatpgllm_size-arm/runs/sweep_eval/S"}
dirs.update({a: f"runs/stage_ab/{a}/eval" for a in ("G30K", "GAB", "AAB", "A2AB", "SAB")})
near, far = ("1", "2", "3", "4", "5", "6"), ("7", "8", "9-12", "13+")
def wavg(v, ks): return sum(v[k]["acc"] * v[k]["n"] for k in ks) / sum(v[k]["n"] for k in ks)
def recall(c, ks):
    pos = sum(c[k]["positives"] for k in ks)
    return sum(c[k]["recall"] * c[k]["positives"] for k in ks) / pos
print("\narm   value 1-6  value 7+  care recall 7+  all right <=6  all right >6")
for a, d in dirs.items():
    p = os.path.join(d, "reach_v5.json")
    if not os.path.exists(p): continue
    r = json.load(open(p))
    print(f"{a:5s} {wavg(r['value'], near):.3f}      {wavg(r['value'], far):.3f}     {recall(r['care'], far):.3f}           "
          f"{r['problem']['<=6']['all_right']:.3f}          {r['problem']['>6']['all_right']:.3f}")
PY
chgrp -R trela $AB/compare 2>/dev/null
