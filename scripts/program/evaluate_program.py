#!/usr/bin/env python
"""Evaluate test program generation (design Section 7).

Model episodes from the empty state of every circuit of a split:

    python scripts/program/evaluate_program.py model --model runs/.../checkpoint-N \\
        --dataset ../data/freeset/dataset-test-program-v1 --split validation --rounds 5 --samples 5 \\
        --out runs/program_eval/<tag>

writes ``episodes.jsonl`` (every attempt), ``metrics.json`` (summaries for the
first 1, 2, 3 and 5 rounds) and, with ``--checks``, the initialization check
(every T0 replaced by a random vector) and the care bit check (every x filled
at random) on the best program of each episode.

Baselines without a model, simulated with TetraMAX at each circuit's
reference length:

    python scripts/program/evaluate_program.py baselines --dataset ... --split test --out ...

``random`` (mean and best of ``--samples`` random pair programs), ``constants``
(pairs that switch every input between all zeros and all ones), ``stuck_at_atpg``
(the v4 stuck-at ATPG program filled at random, consecutive vectors paired),
``reference`` and ``compact``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atpgllm.program import episode as ep, task  # noqa: E402

pf, ps = task.pf, task.ps


def start_rows(dataset: Path, split: str, limit: int | None = None) -> list[dict]:
    import pyarrow.parquet as pq
    rows = []
    for shard in sorted((dataset / split).glob('*.parquet')):
        rows += [r for r in pq.read_table(shard).to_pylist() if r['row_kind'] == 'direct']
    rows.sort(key=lambda r: (r['doc_id'], r.get('target_source') != 'reference', r.get('seed', 0)))
    # Netlist-only datasets hold several rows (programs) per circuit; a start is the circuit's netlist.
    rows = list({r['doc_id']: r for r in reversed(rows)}.values())[::-1]
    rows.sort(key=lambda r: r['doc_id'])
    return rows[:limit] if limit else rows


def _attempt_json(e: ep.Episode, a: ep.Attempt) -> dict:
    return {'doc_id': e.start['doc_id'], 'sample': e.sample, 'round': a.round, 'valid': a.valid, 'error': a.error,
            'text': a.text, 'program': a.program.to_json() if a.program else None,
            'summary': a.result.summary() if a.valid else None}


def _check(start: dict, attempt: ep.Attempt, rng: random.Random) -> dict:
    program, ports = attempt.program, task.ports_of(start)
    bits = lambda n: ''.join(rng.choice('01') for _ in range(n))
    fill = lambda s: ''.join(rng.choice('01') if c == 'x' else c for c in s)
    random_t0 = pf.Program(program.stuck_at, tuple((pf.Vector(bits(len(ports.inputs)), 'x' * len(ports.outputs)), b)
                                                   for _, b in program.transition))
    filled = pf.Program(tuple(pf.Vector(fill(v.inputs), v.outputs) for v in program.stuck_at),
                        tuple((pf.Vector(fill(a.inputs), a.outputs), pf.Vector(fill(b.inputs), b.outputs))
                              for a, b in program.transition))
    r0 = task.simulate(start['netlist'], random_t0, ports)
    rf = task.simulate(start['netlist'], filled, ports)
    return {'doc_id': start['doc_id'], 'c_tf': attempt.result.c_tf, 'c_sa': attempt.result.c_sa,
            'random_t0_c_tf': r0.c_tf, 'filled_c_sa': rf.c_sa, 'filled_c_tf': rf.c_tf,
            'x_fraction': ps.x_fraction(program)}


def model_eval(args):
    from generation import load_generator
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = task.circuit_store(str(Path(args.dataset)))
    starts = start_rows(Path(args.dataset), args.split, args.limit)
    temperature = args.temperature if args.temperature is not None else (0.7 if args.samples > 1 else 0.0)
    generate, tokenizer, info = load_generator(args.model, max_model_len=args.max_model_len,
                                               max_tokens=args.max_tokens, temperature=temperature,
                                               top_p=args.top_p, seed=args.seed, tp_size=args.tp_size,
                                               backend=args.backend)
    (out / 'run.json').write_text(json.dumps({'args': vars(args), **info, 'circuits': len(starts)}, indent=1))
    episodes = ep.run_episodes(starts, generate, tokenizer, rounds=args.rounds, samples=args.samples,
                               stop_at_full=not args.no_stop)
    with open(out / 'episodes.jsonl', 'w') as f:
        for e in episodes:
            for a in e.attempts:
                f.write(json.dumps(_attempt_json(e, a)) + '\n')
    metrics = {}
    for n in sorted({1, 2, 3, 5, args.rounds} & set(range(1, args.rounds + 1))):
        rows = [ep.episode_metrics(e, store, n) for e in episodes]
        metrics[f'rounds_{n}'] = ep.summarize(rows)
        if n == args.rounds:
            with open(out / 'episode_metrics.jsonl', 'w') as f:
                for row in rows:
                    f.write(json.dumps(row) + '\n')
    if args.checks:
        rng = random.Random(args.seed)
        checks = [_check(e.start, e.best, rng) for e in episodes if e.best is not None]
        (out / 'checks.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in checks))
        mean = lambda k: sum(c[k] for c in checks) / len(checks) if checks else None
        metrics['initialization_check'] = {'c_tf': mean('c_tf'), 'random_t0_c_tf': mean('random_t0_c_tf')}
        metrics['care_bit_check'] = {'c_sa': mean('c_sa'), 'filled_c_sa': mean('filled_c_sa'),
                                     'c_tf': mean('c_tf'), 'filled_c_tf': mean('filled_c_tf'),
                                     'x_fraction': mean('x_fraction')}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1) + '\n')
    print(json.dumps({k: {m: v.get(m) for m in ('best_c_sa', 'best_c_tf', 'best_cycles', 'pass_rate', 'invalid_rate')}
                      for k, v in metrics.items() if k.startswith('rounds_')}, indent=1))


def baseline_programs(start: dict, circuit: task.Circuit, samples: int, rng: random.Random, stil_dir: Path | None):
    ports = task.ports_of(start)
    pairs = max(1, circuit.L_ref // 2)
    npi, npo = len(ports.inputs), len(ports.outputs)
    out = {f'random_{k}': ps.random_program(ports, pairs, rng) for k in range(samples)}
    zero, one, x = pf.Vector('0' * npi, 'x' * npo), pf.Vector('1' * npi, 'x' * npo), 'x' * npo
    out['constants'] = pf.Program((), tuple((zero, one) if k % 2 == 0 else (one, zero) for k in range(pairs)))
    out['reference'] = pf.parse_program(circuit.data['reference'], ports)
    out['compact'] = pf.parse_program(circuit.data['compact'], ports)
    if stil_dir is not None:
        path = stil_dir / start['doc_id'] / 'simulation.stil'
        if path.is_file():
            rows = pf.read_program_stil(path.read_text(), ports)
            fill = lambda s: ''.join(rng.choice('01') if c == 'x' else c for c in s)
            vectors = [pf.Vector(fill(t1), x) for _, t1, _ in rows]
            while len(vectors) < 2 * pairs:  # pad by repeating, cut to the reference length
                vectors += vectors or [zero]
            vectors = vectors[:2 * pairs]
            out['stuck_at_atpg'] = pf.Program((), tuple((vectors[2 * k], vectors[2 * k + 1]) for k in range(pairs)))
    return out


def baselines(args):
    from concurrent.futures import ThreadPoolExecutor
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = task.circuit_store(str(Path(args.dataset)))
    starts = start_rows(Path(args.dataset), args.split, args.limit)
    stil_dir = Path(args.stil) if args.stil else None
    rng = random.Random(args.seed)
    jobs = []
    for start in starts:
        circuit = store[start['doc_id']]
        for name, program in baseline_programs(start, circuit, args.samples, rng, stil_dir).items():
            jobs.append((start, name, program))

    def run(job):
        start, name, program = job
        r = task.simulate(start['netlist'], program, task.ports_of(start))
        return {'doc_id': start['doc_id'], 'baseline': name, 'c_sa': r.c_sa, 'c_tf': r.c_tf, 'cycles': program.cycles}

    with ThreadPoolExecutor(max_workers=int(os.environ.get('TMAX_PROGRAM_WORKERS', '16'))) as pool:
        rows = list(pool.map(run, jobs))
    (out / 'baselines.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    summary = {}
    by = {}
    for r in rows:
        kind = 'random' if r['baseline'].startswith('random_') else r['baseline']
        by.setdefault((kind, r['doc_id']), []).append(r)
    for (kind, _), items in by.items():
        s = summary.setdefault(kind, {'c_sa': [], 'c_tf': []} if kind != 'random' else
                               {'c_sa': [], 'c_tf': [], 'best_c_sa': [], 'best_c_tf': []})
        s['c_sa'].append(sum(i['c_sa'] for i in items) / len(items))
        s['c_tf'].append(sum(i['c_tf'] for i in items) / len(items))
        if kind == 'random':
            s['best_c_sa'].append(max(i['c_sa'] for i in items))
            s['best_c_tf'].append(max(i['c_tf'] for i in items))
    summary = {k: {m: sum(v) / len(v) for m, v in s.items()} | {'circuits': len(s['c_sa'])} for k, s in summary.items()}
    (out / 'metrics.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('model', 'baselines'):
        p = sub.add_parser(name)
        p.add_argument('--dataset', required=True)
        p.add_argument('--split', default='validation')
        p.add_argument('--out', required=True)
        p.add_argument('--limit', type=int)
        p.add_argument('--samples', type=int, default=5)
        p.add_argument('--seed', type=int, default=1729)
    m = sub.choices['model']
    m.add_argument('--model', required=True)
    m.add_argument('--rounds', type=int, default=5)
    m.add_argument('--temperature', type=float)
    m.add_argument('--top_p', type=float, default=0.95)
    m.add_argument('--max_model_len', type=int, default=32768)
    m.add_argument('--max_tokens', type=int, default=16384)
    m.add_argument('--tp_size', type=int, default=1)
    m.add_argument('--checks', action='store_true')
    m.add_argument('--backend', choices=('vllm', 'hf'), default='vllm', help='hf: transformers generate (CPU smoke runs)')
    m.add_argument('--no_stop', action='store_true', help='keep going after both coverages reach 100%%')
    sub.choices['baselines'].add_argument('--stil', help='v4_source/out for the stuck-at ATPG baseline')
    args = parser.parse_args(argv)
    return model_eval(args) if args.command == 'model' else baselines(args)


if __name__ == '__main__':
    main()
