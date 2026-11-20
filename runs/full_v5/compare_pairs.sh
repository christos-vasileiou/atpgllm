#!/bin/bash
# Paired comparisons on all 34,266 held-out problems: rows and coverage per netlist, with 95%
# intervals over circuit groups. Writes runs/full_v5/compare/<arm>_vs_<base>.json.
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
source /proj/trela/christos/myenv/bin/activate
export PYTHONPATH=$PWD
F=runs/full_v5
has_search() { ls "$1"/decoder*.jsonl "$1"/search*.jsonl 2>/dev/null | grep -q . ; }  # decoder*: files before 11-20
mkdir -p $F/compare
for p in ${PAIRS:-"S:SW256 A:SW256 R3S:SW256 SW256:SW128 SW256:SW64 SW256:SW32 G:A R3S:A A:AAB A:A2 G:GAB S:SAB G:G30K G:G12 G:G18"}; do
    base=${p%%:*} arm=${p##*:}
    has_search $F/$base && has_search $F/$arm || continue
    python scripts/eval/compare_search.py --base $F/$base --arm $F/$arm --rows $F/rows/rows.jsonl \
        --attempts 1 3 8 16 --out $F/compare/${arm}_vs_${base}.json | grep -E "^all" | sed "s/^/$arm vs $base: /"
done
chgrp -R trela $F/compare 2>/dev/null
