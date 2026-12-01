#!/usr/bin/env python
"""Hint-conditioned reasoning probe (user request, 2026-11-05).

The teacher sees a hinted state row (the netlist, a latest program and its
simulation report), with the row's last instruction replaced by INSTRUCTION:
reason from the netlist towards an answer like the hint, without referring to
the hint. Each answer is judged on TetraMAX and by the trace checker:

* does the reasoning mention the hint (the leak rules of ``rationalize``)?
* does every stated net value follow from the netlist (a three valued
  simulation of the teacher's own program)?
* is the program valid, are its stated outputs the good machine responses,
  and what coverage does it reach against the latest program, the dataset's
  target and random programs of its length?
* how much of the latest program and of the target does it reuse?

    FAULT_SIM_BACKEND=tetramax python scripts/program/hinted_reasoning.py --teacher openai/gpt-oss-120b \\
        --dataset ../data/freeset/dataset-test-program-v1-sample52-derivation --out runs/program_teacher/hinted_probe
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atpgllm.program import rationalize as rz, star, task  # noqa: E402

pf = task.pf
OLD_INSTRUCTION = 'Write a complete improved program and simulate it.'
# The user's instruction, verbatim.
INSTRUCTION = ('Write a complete improved program and simulate it by reasoning from the netlist towards an answer '
               'that would look like the hint (Latest program/Simulation report). Do not refer to them in your '
               'reasoning. I want to see your reasoning capabilities and how you can infer knowledge by using them as '
               'a hint but not referring to them in your reasoning. Do not use phrases like latest program, as '
               'given, the hint.')
SYSTEM = """You are a senior test engineer who writes manufacturing test programs for combinational gate-level netlists.

{format}

Answer in two parts: first your reasoning in plain sentences, then the complete program as one JSON object in a ```json block, and nothing after it. The program in the block is the one that will be fault simulated against every stuck-at and transition fault."""
# Mentions of the hint beyond the rationalize leak rules.
HINT = re.compile(r'(?i)\b(latest|previous|earlier|existing|current|old|original|given|provided|prior|above) '
                  r'(program|pairs?|vectors?|patterns?|test set|solution)\b|\b(the|its|this) (simulation )?report\b|'
                  r'\breport(?:ed|s)?\b|\bthe hint\b|\bhinted?\b|\bsimulation (?:shows|showed|says)\b')


def hinted_rows(dataset: Path, splits) -> list[dict]:
    import pyarrow.parquet as pq
    rows = [r for s in splits for f in sorted((dataset / s).glob('*.parquet')) for r in pq.read_table(f).to_pylist()]
    return [r for r in rows if r.get('program_before') and r['user_content'].rstrip().endswith(OLD_INSTRUCTION)]


def messages(row: dict) -> list[dict]:
    user = row['user_content'].rstrip()[:-len(OLD_INSTRUCTION)] + INSTRUCTION
    return [{'role': 'system', 'content': SYSTEM.format(format=pf.PROGRAM_FORMAT_TEXT)}, {'role': 'user', 'content': user}]


def _entries(program) -> set:
    return ({('tf', a.inputs, b.inputs) for a, b in program.transition}
            | {('sa', v.inputs) for v in program.stuck_at})


def judge(row: dict, text: str, store) -> dict:
    from program_dataset import render_derivation   # data_preprocessing
    ports, circuit = task.ports_of(row), store[row['doc_id']]
    reasoning, program, error = star.split_answer(text, ports)
    out = {'doc_id': row['doc_id'], 'row_kind': row['row_kind'], 'seed': row.get('seed'), 'error': error,
           'reasoning': reasoning, 'text': text,
           'hint': {'c_sa': row['c_sa_before'], 'c_tf': row['c_tf_before'], 'cycles': row['cycles_before'],
                    'fidelity': row['fidelity_before']},
           'target': {'c_sa': row['c_sa_after'], 'c_tf': row['c_tf_after'], 'cycles': row['cycles_after']}}
    text = rz.plain(reasoning)
    out['hint_mentions'] = sorted({m.group(0) for m in HINT.finditer(text)} |
                                  {m.group(0) for m in rz._LEAK.finditer(text)})
    if program is None or not program.entries:
        out['error'] = error or 'empty program'
        return out
    out['program'] = program.to_json()
    try:
        result = task.simulate(row['netlist'], program, ports)
    except task.SimulationError:
        raise
    except Exception as exc:
        out['error'] = f'simulation rejected the program: {exc}'
        return out
    L = program.cycles
    s = result.summary()
    latest = pf.parse_program(row['program_before'], ports)
    target = pf.parse_program(row['program_after'], ports)
    mine = _entries(program)
    out.update({
        'result': {'c_sa': s['c_sa'], 'c_tf': s['c_tf'], 'cycles': L, 'fidelity': s['fidelity'],
                   'response_errors': s['response_errors'], 'redundant_cycles': s['redundant_cycles']},
        'random_at_length': {'c_sa': circuit.random_mean('sa', L), 'c_tf': circuit.random_mean('tf', L)},
        'reuse': {'of_latest': len(mine & _entries(latest)) / max(1, len(_entries(latest))),
                  'of_target': len(mine & _entries(target)) / max(1, len(_entries(target))),
                  'entries': len(mine)}})
    # Better means no worse on either coverage or on fidelity, and strictly better on one of them or shorter
    # (compaction and padded rows improve by length at equal coverage).
    no_worse = (s['c_sa'] >= row['c_sa_before'] and s['c_tf'] >= row['c_tf_before']
                and s['fidelity'] >= row['fidelity_before'])
    strictly = ((s['c_sa'], s['c_tf'], s['fidelity']) != (row['c_sa_before'], row['c_tf_before'], row['fidelity_before'])
                or L < row['cycles_before'])
    out['improves_on_hint'] = no_worse and strictly
    out['matches_target'] = s['c_sa'] >= row['c_sa_after'] - 1e-9 and s['c_tf'] >= row['c_tf_after'] - 1e-9
    _, derivations = render_derivation(row['netlist'], None, program, 'direct',
                                       {'c_sa_after': s['c_sa'], 'c_tf_after': s['c_tf']})
    own = dict(row, program_after=json.dumps(program.to_json(), separators=(',', ':')),
               derivation=json.dumps(derivations, separators=(',', ':')))
    violations = rz.check_trace(reasoning, rz.facts(own, store, target=result))
    out['value_errors'] = [v for v in violations if v.startswith('claims ') and '=' in v]
    out['direction_errors'] = [v for v in violations if v.startswith('calls a ')]
    out['other_violations'] = [v for v in violations if v not in out['value_errors']]
    return out


def summarize(slots: list[dict]) -> dict:
    n = len(slots)
    ok = [s for s in slots if 'result' in s]
    clean = [s for s in ok if not s['hint_mentions'] and not s['value_errors'] and not s.get('direction_errors')]
    frac = lambda xs: round(len(xs) / max(1, n), 4)
    by_kind = {}
    for s in slots:
        k = by_kind.setdefault(s['row_kind'], {'rows': 0, 'valid': 0, 'no_hint_mention': 0, 'correct_values': 0,
                                               'improves_on_hint': 0, 'matches_target': 0})
        k['rows'] += 1
        k['valid'] += 'result' in s
        k['no_hint_mention'] += not s['hint_mentions']
        k['correct_values'] += 'result' in s and not s['value_errors']
        k['improves_on_hint'] += bool(s.get('improves_on_hint'))
        k['matches_target'] += bool(s.get('matches_target'))
    errors = {}
    for s in slots:
        if 'result' not in s:
            key = (s['error'] or '').split(':')[0]
            errors[key] = errors.get(key, 0) + 1
    words = {}
    for s in slots:
        for w in s['hint_mentions']:
            words[w.lower()] = words.get(w.lower(), 0) + 1
    return {'rows': n, 'valid_program': frac(ok),
            'no_hint_mention': frac([s for s in slots if not s['hint_mentions']]),
            'correct_values': frac([s for s in ok if not s['value_errors']]),
            'correct_directions': frac([s for s in ok if not s.get('direction_errors')]),
            'entries_named': frac([s for s in ok if re.search(r'(?i)\b(pair|stuck-at vector) \d+', rz.plain(s['reasoning']))]),
            'fidelity_1': frac([s for s in ok if s['result']['fidelity'] == 1.0]),
            'improves_on_hint': frac([s for s in slots if s.get('improves_on_hint')]),
            'matches_target_coverage': frac([s for s in slots if s.get('matches_target')]),
            'clean_and_improves': frac([s for s in clean if s.get('improves_on_hint')]),
            'mean_reuse_of_latest': round(sum(s['reuse']['of_latest'] for s in ok) / max(1, len(ok)), 4),
            'mean_reuse_of_target': round(sum(s['reuse']['of_target'] for s in ok) / max(1, len(ok)), 4),
            'failures': errors, 'hint_words': dict(sorted(words.items(), key=lambda x: -x[1])[:20]),
            'by_row_kind': by_kind}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--teacher', help='needed unless --stage judge')
    parser.add_argument('--dataset', required=True, help='a dataset with hinted state rows (latest program and report)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--stage', choices=('all', 'prompts', 'generate', 'judge'), default='all',
                        help='prompts: writes prompts.jsonl with the teacher chat template (no GPU), for another host '
                             '(scripts/program/vllm_generate.py writes generations.jsonl from it); generate: GPU only, '
                             'writes generations.jsonl; judge: reads it and scores on TetraMAX (no GPU); all: both')
    parser.add_argument('--splits', default='train,validation,test')
    parser.add_argument('--limit', type=int, help='first N rows only')
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--max_model_len', type=int, default=32768)
    parser.add_argument('--max_tokens', type=int, default=24576)
    parser.add_argument('--reasoning_effort', default='high')
    parser.add_argument('--tp_size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)

    dataset, out = Path(args.dataset), Path(args.out)
    rows = hinted_rows(dataset, args.splits.split(','))
    rows.sort(key=lambda r: (r['doc_id'], r['row_kind'], r.get('seed', 0)))
    if args.limit:
        rows = rows[:args.limit]
    out.mkdir(parents=True, exist_ok=True)
    gen_file = out / 'generations.jsonl'
    if args.stage == 'prompts':
        from transformers import AutoTokenizer
        from huggingface_hub import snapshot_download
        path = args.teacher if Path(args.teacher).exists() else snapshot_download(args.teacher, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(path)
        prompts = [tokenizer.apply_chat_template(messages(r), add_generation_prompt=True, tokenize=False,
                                                 reasoning_effort=args.reasoning_effort) for r in rows]
        (out / 'prompts.jsonl').write_text(''.join(json.dumps({'key': [r['doc_id'], r['row_kind'], r.get('seed', 0)],
                                                               'prompt': p}) + '\n' for r, p in zip(rows, prompts)))
        (out / 'generation_info.json').write_text(json.dumps({'teacher': {'model': args.teacher, 'temperature':
                                                                          args.temperature, 'max_tokens': args.max_tokens},
                                                              'instruction': INSTRUCTION,
                                                              'reasoning_effort': args.reasoning_effort}, indent=1) + '\n')
        print(f'[hinted] wrote {len(prompts)} prompts to {out / "prompts.jsonl"}', flush=True)
        return
    if args.stage in ('all', 'generate'):
        from generation import load_generator
        generate, tokenizer, info = load_generator(args.teacher, max_model_len=args.max_model_len,
                                                   max_tokens=args.max_tokens, temperature=args.temperature,
                                                   seed=args.seed, tp_size=args.tp_size, skip_special_tokens=False)
        prompts = [tokenizer.apply_chat_template(messages(r), add_generation_prompt=True, tokenize=False,
                                                 reasoning_effort=args.reasoning_effort) for r in rows]
        print(f'[hinted] {len(rows)} hinted rows from {len({r["doc_id"] for r in rows})} circuits', flush=True)
        texts = generate(prompts, 1)
        gen_file.write_text(''.join(json.dumps({'key': [r['doc_id'], r['row_kind'], r.get('seed', 0)], 'prompt': p,
                                                'text': t[0]}) + '\n' for r, p, t in zip(rows, prompts, texts)))
        (out / 'generation_info.json').write_text(json.dumps({'teacher': info, 'instruction': INSTRUCTION,
                                                              'reasoning_effort': args.reasoning_effort}, indent=1) + '\n')
        print(f'[hinted] wrote {len(texts)} generations to {gen_file}', flush=True)
        if args.stage == 'generate':
            return
    generations = [json.loads(line) for line in gen_file.read_text().splitlines() if line.strip()]
    by_key = {tuple(g['key']): g for g in generations}
    keyed = [(r, by_key.get((r['doc_id'], r['row_kind'], r.get('seed', 0)))) for r in rows]
    missing = sum(g is None for _, g in keyed)
    if missing:
        print(f'[hinted] {missing} rows have no generation; judging the {len(keyed) - missing} that do', flush=True)
    keyed = [(r, g) for r, g in keyed if g is not None]
    store = task.circuit_store(str(dataset))
    with ThreadPoolExecutor(max_workers=int(os.environ.get('TMAX_PROGRAM_WORKERS', '16'))) as pool:
        slots = list(pool.map(lambda pair: judge(pair[0], pair[1]['text'], store), keyed))
    for s, (_, g) in zip(slots, keyed):
        s['prompt'] = g['prompt']
    (out / 'slots.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in slots))
    info = json.loads((out / 'generation_info.json').read_text()) if (out / 'generation_info.json').exists() else {}
    summary = {**info, **summarize(slots)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'teacher'}, indent=1))


if __name__ == '__main__':
    main()
