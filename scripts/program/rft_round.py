#!/usr/bin/env python
"""One coverage-guided RFT round for test programs (design Section 6.3).

    python scripts/program/rft_round.py --model <adapter> --dataset <dataset-test-program-v1> \\
        --out <run>/round_1/data --circuits 400 --stage grow

1. The policy runs two rounds from the empty state on a seeded sample of
   train circuits.
2. Up to three states per circuit are selected: the worst coverage state, a
   failed state, and the median state when it is far enough from the worst.
3. Every selected state gets the imitation transition (TetraMAX top-off from
   that state) and, with ``--self_samples``, the policy's own samples, of which
   the best that passes the keep rule is kept.
4. The rows are written as a dataset directory (``train/`` parquet, the
   circuit files of the source dataset, a manifest), ready for SFT, and the
   selected states are written to ``states.jsonl`` for the next GDPO phase.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atpgllm.program import episode as ep, task  # noqa: E402
from evaluate_program import start_rows  # noqa: E402


def write_dataset(out: Path, source: Path, rows: list[dict], info: dict, split: str = 'train'):
    """A dataset directory that shares the source's circuit files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    (out / split).mkdir(exist_ok=True)
    if rows:  # an empty round writes only its manifest (rows: 0)
        columns = sorted({k for r in rows for k in r})
        table = pa.Table.from_pylist([{k: r.get(k) for k in columns} for r in rows])
        pq.write_table(table, out / split / 'data-00000.parquet')
    link = out / 'circuits'
    if not link.exists():
        link.symlink_to((source / 'circuits').resolve(), target_is_directory=True)
    manifest = json.loads((source / 'program_manifest.json').read_text())
    manifest.update({'derived_from': str(source.resolve()), 'rows': {split: len(rows)}, **info})
    (out / 'program_manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')


def netlist_round(args, dataset, out, store, starts, generate, tokenizer):
    """RFT where every row conditions on the netlist alone, in the STaR order.

    The policy first writes ``self_samples`` programs from the netlist. A sample
    is kept with its own reasoning when its program is valid, states correct
    responses, beats random programs of its own length on both coverages and
    its reasoning passes the trace checker. Circuits that every sample failed are
    attempted again with each mode of ``--hint_modes`` after ``none`` (the
    ``targets`` hint names faults and gates, no bit values), and the hint is
    removed from the stored row. A circuit that still fails gets the TetraMAX
    reference with its netlist derivation (imitation).
    """
    from atpgllm.program import star
    from program_dataset import render_derivation   # data_preprocessing
    circuits = []
    for s in starts:
        reference = s
        if s.get('target_source') != 'reference' or not s.get('derivation') or s.get('derivation') == '[]':
            circuit, ports = store[s['doc_id']], task.ports_of(s)
            program = task.pf.parse_program(circuit.data['reference'], ports)
            summary = circuit.data['reference_summary']
            text, derivations = render_derivation(s['netlist'], None, program, 'direct',
                                                  {'c_sa_after': summary['c_sa'], 'c_tf_after': summary['c_tf']})
            reference = dict(s, reasoning_content=text, program_after=json.dumps(program.to_json(), separators=(',', ':')),
                             answer_content=task.pf.tool_call_text(program, s['doc_id']), target_source='reference',
                             c_sa_after=summary['c_sa'], c_tf_after=summary['c_tf'], cycles_after=program.cycles,
                             derivation=json.dumps(derivations, separators=(',', ':')), reasoning_source='derivation')
        circuits.append({'start': s, 'reference': reference, 'rows': [reference]})

    def render(messages):
        return tokenizer.apply_chat_template(messages, tools=task.PROGRAM_TOOLS, add_generation_prompt=True,
                                             tokenize=False)

    modes = [m for m in args.hint_modes.split(',') if m]
    accepted, slots, stats = star.escalate(circuits, generate, render, store, modes=modes, samples=args.self_samples,
                                           keep=1, messages_fn=star.student_messages,
                                           log=lambda m: print(m, flush=True))
    rows = []
    for c in circuits:
        got = accepted[c['start']['doc_id']]
        solved = any(r['reasoning_source'] != 'derivation' for r in got)
        for r in got:
            source = r['reasoning_source']
            kind = 'rft_imitation' if source == 'derivation' else 'rft_self'
            rows.append(dict(r, row_kind=kind, stage=args.stage,
                             reasoning_source={'teacher_unhinted': 'policy',
                                               'teacher_hinted_targets': 'policy_hinted_targets'}.get(source, source)))
        if solved and args.add_derivation_rows:
            # User decision (2026-11-05): a circuit the policy solves keeps its own row and the reference derivation.
            rows.append(dict(c['reference'], system_content=task.pf.NETLIST_SYSTEM_PROMPT, row_kind='rft_imitation',
                             stage=args.stage, reasoning_source='derivation'))
    kinds = {'self': sum(r['row_kind'] == 'rft_self' for r in rows),
             'imitation': sum(r['row_kind'] == 'rft_imitation' for r in rows)}
    write_dataset(out, dataset, rows, {'rft': {'model': str(args.model), 'stage': args.stage, 'netlist_only': True,
                                               'hint_modes': modes, 'circuits': len(starts),
                                               'self_rows': kinds['self'], 'imitation_rows': kinds['imitation'],
                                               'star': stats}})
    (out / 'slots.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in slots))
    (out / 'states.jsonl').write_text('')   # netlist-only: no state with a program is ever trained on
    print(f'[rft] netlist-only: {kinds["self"]} self rows, {kinds["imitation"]} imitation rows; '
          f'{json.dumps(stats["circuits_by_source"])}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--circuits', type=int, default=400)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--samples', type=int, default=1, help='episodes per circuit')
    parser.add_argument('--self_samples', type=int, default=4, help='policy samples per selected state')
    parser.add_argument('--stage', choices=('grow', 'compact'), default='grow')
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--max_model_len', type=int, default=32768)
    parser.add_argument('--max_tokens', type=int, default=16384)
    parser.add_argument('--tp_size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--backend', choices=('vllm', 'hf'), default='vllm')
    parser.add_argument('--hint_modes', default='none',
                        help='STaR order for netlist-only rounds: unhinted first, then hints for failures only. '
                             'Default none (user decision 2026-11-05): a failed circuit gets the derivation row')
    parser.add_argument('--add_derivation_rows', action=argparse.BooleanOptionalAction, default=True,
                        help='a circuit the policy solves also gets the reference derivation row (default)')
    parser.add_argument('--netlist_only', action=argparse.BooleanOptionalAction, default=True,
                        help='every row conditions on the netlist alone (default); --no-netlist_only keeps '
                             'the multi-round states of the original design')
    args = parser.parse_args(argv)
    from generation import load_generator

    dataset, out = Path(args.dataset), Path(args.out)
    store = task.circuit_store(str(dataset))
    starts = start_rows(dataset, 'train')
    random.Random(args.seed).shuffle(starts)
    starts = starts[:args.circuits]
    generate, tokenizer, info = load_generator(args.model, max_model_len=args.max_model_len,
                                               max_tokens=args.max_tokens, temperature=args.temperature,
                                               seed=args.seed, tp_size=args.tp_size, backend=args.backend)
    if args.netlist_only:
        return netlist_round(args, dataset, out, store, starts, generate, tokenizer)
    episodes = ep.run_episodes(starts, generate, tokenizer, rounds=args.rounds, samples=args.samples)
    states = ep.select_states(episodes)
    print(f'[rft] {len(episodes)} episodes, {len(states)} selected states', flush=True)
    workers = int(os.environ.get('TMAX_PROGRAM_WORKERS', '16'))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        imitation = list(pool.map(lambda s: ep.imitation_row(s, args.stage, store), states))
    rows = [r for r in imitation if r is not None]
    kept_self = 0
    if args.self_samples:
        texts = generate([ep.render_prompt(tokenizer, s) for s in states], args.self_samples)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            selves = list(pool.map(lambda pair: ep.self_rows(pair[0], pair[1], store[pair[0]['doc_id']],
                                                             tau=args.tau, stage=args.stage), zip(states, texts)))
        for found in selves:
            rows += found
            kept_self += len(found)
    write_dataset(out, dataset, rows, {'rft': {'model': str(args.model), 'stage': args.stage, 'tau': args.tau,
                                               'circuits': len(starts), 'states': len(states),
                                               'imitation_rows': sum(r is not None for r in imitation),
                                               'imitation_dropped_by_keep_rule': sum(r is None for r in imitation),
                                               'self_rows': kept_self}})
    (out / 'states.jsonl').write_text(''.join(json.dumps({k: v for k, v in s.items()
                                                          if isinstance(v, (str, int, float, bool)) or v is None}) + '\n'
                                              for s in states))
    rows_metrics = [ep.episode_metrics(e, store) for e in episodes]
    (out / 'sampling_metrics.json').write_text(json.dumps(ep.summarize(rows_metrics), indent=1) + '\n')
    print(f'[rft] wrote {len(rows)} rows ({kept_self} self) to {out}', flush=True)


if __name__ == '__main__':
    main()
