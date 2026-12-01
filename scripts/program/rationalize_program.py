#!/usr/bin/env python
"""Rewrite the templated reasoning of program rows with a teacher model (arm R).

    python scripts/program/rationalize_program.py --teacher ibm-granite/granite-4.2-30b \\
        --dataset ../data/freeset/dataset-test-program-v1 --out ../data/freeset/dataset-test-program-v1-teacher \\
        --tp_size 4 [--split train] [--limit 50]

Gate first: run with ``--limit`` on the rows of 50 training circuits and read
``rationalize_stats.json`` (fallback rate and violation counts) before
rewriting the whole split. Rows keep TetraMAX's target program; only
``reasoning_content`` changes, and ``reasoning_source`` records teacher,
teacher_retry or template. The output directory shares the source's circuit
files, so it trains with the same configs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atpgllm.program import rationalize, task  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--teacher', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', default='train')
    parser.add_argument('--kinds', default='', help='comma separated row kinds (default: all)')
    parser.add_argument('--limit', type=int, help='first N circuits only (the gate)')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--words', type=int, default=400)
    parser.add_argument('--temperature', type=float, default=0.3)
    parser.add_argument('--max_model_len', type=int, default=32768)
    parser.add_argument('--max_tokens', type=int, default=16384, help='room for the teacher\'s own analysis')
    parser.add_argument('--reasoning_effort', default='high', help='gpt-oss chat template effort (low, medium, high)')
    parser.add_argument('--tp_size', type=int, default=4)
    args = parser.parse_args(argv)
    import pyarrow.parquet as pq
    from generation import load_generator
    from rft_round import write_dataset

    dataset = Path(args.dataset)
    rows = [r for shard in sorted((dataset / args.split).glob('*.parquet')) for r in pq.read_table(shard).to_pylist()]
    rows = [r for r in rows if r.get('program_after')]
    if args.kinds:
        rows = [r for r in rows if r['row_kind'] in set(args.kinds.split(','))]
    if args.limit:
        keep = sorted({r['doc_id'] for r in rows})[:args.limit]
        rows = [r for r in rows if r['doc_id'] in set(keep)]
    store = task.circuit_store(str(dataset))
    generate, tokenizer, info = load_generator(args.teacher, max_model_len=args.max_model_len,
                                               max_tokens=args.max_tokens, temperature=args.temperature,
                                               tp_size=args.tp_size, skip_special_tokens=False)
    rejected = []
    out_rows, totals = [], {'rows': 0, 'teacher': 0, 'teacher_retry': 0, 'template_fallback': 0, 'violations': {}}
    for start in range(0, len(rows), args.batch):
        batch, stats = rationalize.rationalize_rows(rows[start:start + args.batch], generate, tokenizer,
                                                    store=store, retries=args.retries, words=args.words,
                                                    reasoning_effort=args.reasoning_effort)
        out_rows += batch
        rejected += stats['rejected']
        for key in ('rows', 'teacher', 'teacher_retry', 'template_fallback'):
            totals[key] += stats[key]
        for kind, n in stats['violations'].items():
            totals['violations'][kind] = totals['violations'].get(kind, 0) + n
        print(f'[teacher] {start + len(batch)}/{len(rows)} rows, fallback so far '
              f'{totals["template_fallback"] / max(1, totals["rows"]):.1%}', flush=True)
    totals['fallback_rate'] = totals['template_fallback'] / max(1, totals['rows'])
    out = Path(args.out)
    write_dataset(out, dataset, out_rows, {'teacher': {**info, **totals}}, split=args.split)
    (out / 'rationalize_stats.json').write_text(json.dumps({'teacher': info, **totals}, indent=1) + '\n')
    (out / 'rejected.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rejected))
    print(json.dumps(totals, indent=1))


if __name__ == '__main__':
    main()
