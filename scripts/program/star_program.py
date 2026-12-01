#!/usr/bin/env python
"""Teacher data in the STaR order: unhinted first, hints only for failures.

    FAULT_SIM_BACKEND=tetramax python scripts/program/star_program.py --teacher openai/gpt-oss-120b \\
        --dataset ../data/freeset/dataset-test-program-v1-netlist --out <dir> --tp_size 4 \\
        [--split train] [--limit 50] [--modes none,targets,full] [--samples 4]

Each circuit is first attempted from the netlist alone. Only circuits that
every sample failed get the least revealing hint (faults and gates, no bit
values), then the full rationalization prompt, and a circuit that fails all
of them keeps its algorithmic derivation rows. See ``atpgllm.program.star``.

Writes a dataset directory (``<split>/`` parquet with the netlist-only prompt in
every row, the source's circuit files, a manifest), ``star_stats.json`` and
``slots.jsonl`` (every judged attempt with its text and the reason it failed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atpgllm.program import star, task  # noqa: E402


def merge_stats(parts: list, circuits: int) -> dict:
    """Sum the per-chunk stats of star.escalate."""
    modes, rows, by_circuit = {}, {}, {}
    for p in parts:
        for mode, m in p.get('modes', {}).items():
            into = modes.setdefault(mode, {'attempted': 0, 'solved': 0})
            into['attempted'] += m.get('attempted', 0)
            into['solved'] += m.get('solved', 0)
            for key in ('reasons', 'violations'):
                for reason, n in m.get(key, {}).items():
                    into.setdefault(key, {})
                    into[key][reason] = into[key].get(reason, 0) + n
        for k, n in p.get('rows_by_source', {}).items():
            rows[k] = rows.get(k, 0) + n
        for k, n in p.get('circuits_by_source', {}).items():
            by_circuit[k] = by_circuit.get(k, 0) + n
    return {'circuits': circuits, 'modes': modes, 'rows_by_source': rows, 'circuits_by_source': by_circuit,
            'unhinted_circuit_share': by_circuit.get(star.SOURCE['none'], 0) / max(1, circuits)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--teacher', required=True)
    parser.add_argument('--dataset', required=True, help='a netlist-only dataset (program_dataset.py netlist-only)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', default='train')
    parser.add_argument('--limit', type=int, help='first N circuits only (the gate)')
    parser.add_argument('--modes', default='none,targets,full')
    parser.add_argument('--samples', type=int, default=4, help='attempts per circuit in the solve modes')
    parser.add_argument('--keep', type=int, default=2, help='distinct successful programs kept per circuit')
    parser.add_argument('--words', type=int, default=600)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--max_model_len', type=int, default=32768)
    parser.add_argument('--max_tokens', type=int, default=24576, help='room for the teacher\'s own analysis')
    parser.add_argument('--reasoning_effort', default='high', help='gpt-oss chat template effort (low, medium, high)')
    parser.add_argument('--tp_size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--chunk', type=int, default=0,
                        help='circuits per chunk (0 = all at once); each finished chunk is saved under '
                             '<out>/chunks/ and skipped when the run is started again')
    args = parser.parse_args(argv)
    import pyarrow.parquet as pq
    from generation import load_generator
    from rft_round import write_dataset

    dataset = Path(args.dataset)
    rows = [r for shard in sorted((dataset / args.split).glob('*.parquet')) for r in pq.read_table(shard).to_pylist()]
    if any(r.get('program_before') for r in rows):
        sys.exit('this dataset has rows conditioned on a program; build the netlist-only dataset first')
    circuits = star.circuits_of(rows)
    if args.limit:
        circuits = circuits[:args.limit]
    modes = [m for m in args.modes.split(',') if m]
    unknown = set(modes) - set(star.MODES)
    if unknown:
        sys.exit(f'unknown modes {sorted(unknown)}')
    store = task.circuit_store(str(dataset))
    generate, tokenizer, info = load_generator(args.teacher, max_model_len=args.max_model_len,
                                               max_tokens=args.max_tokens, temperature=args.temperature,
                                               seed=args.seed, tp_size=args.tp_size, skip_special_tokens=False)

    def render(messages):
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                             reasoning_effort=args.reasoning_effort, enable_thinking=False)

    out = Path(args.out)
    size = args.chunk or len(circuits)
    chunk_dir = out / 'chunks'
    chunk_dir.mkdir(parents=True, exist_ok=True)
    accepted, slots, chunk_stats = {}, [], []
    run = _wandb_run(args, out, len(circuits))
    for i in range(0, len(circuits), size):
        part, path = circuits[i:i + size], chunk_dir / f'chunk_{i // size:04d}.json'
        if path.exists():
            saved = json.loads(path.read_text())
        else:
            got, got_slots, got_stats = star.escalate(part, generate, render, store, modes=modes, samples=args.samples,
                                                      words=args.words, keep=args.keep,
                                                      log=lambda m: print(m, flush=True))
            saved = {'accepted': got, 'stats': got_stats}
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(saved))
            tmp.replace(path)
            with (out / 'slots.jsonl').open('a') as f:
                f.write(''.join(json.dumps(x) + '\n' for x in got_slots))
        accepted.update(saved['accepted'])
        chunk_stats.append(saved['stats'])
        print(f'[star] {min(i + size, len(circuits))}/{len(circuits)} circuits done', flush=True)
        if run is not None:
            so_far = merge_stats(chunk_stats, min(i + size, len(circuits)))
            none = so_far['modes'].get('none', {})
            run.log({'circuits_done': min(i + size, len(circuits)), 'chunk': i // size,
                     'unhinted_share': so_far['unhinted_circuit_share'],
                     'unhinted_solved': none.get('solved', 0), 'unhinted_attempted': none.get('attempted', 0),
                     **{f'rows/{k}': v for k, v in so_far['rows_by_source'].items()},
                     **{f'fail/{k[:60]}': v for k, v in none.get('reasons', {}).items()}})
    stats = merge_stats(chunk_stats, len(circuits))
    out_rows = [r for c in circuits for r in accepted[c['start']['doc_id']]]
    stats.update({'teacher': info, 'reasoning_effort': args.reasoning_effort, 'temperature': args.temperature,
                  'max_tokens': args.max_tokens, 'rows': len(out_rows)})
    write_dataset(out, dataset, out_rows, {'star': {k: v for k, v in stats.items() if k != 'teacher'},
                                           'teacher': info}, split=args.split)
    for split in ('train', 'validation', 'test'):
        # The other splits keep the source's netlist-only rows, so evaluation during training still finds them.
        if split != args.split and (dataset / split).is_dir() and not (out / split).exists():
            (out / split).symlink_to((dataset / split).resolve(), target_is_directory=True)
    (out / 'star_stats.json').write_text(json.dumps(stats, indent=1) + '\n')
    print(json.dumps({k: v for k, v in stats.items() if k != 'teacher'}, indent=1))
    if run is not None:
        run.summary.update({'rows': len(out_rows), 'unhinted_share': stats['unhinted_circuit_share']})
        run.finish()


def _wandb_run(args, out: Path, circuits: int):
    """A W&B run for the teacher stage when WANDB_PROJECT is set; resumed by id across restarts."""
    import os
    if not os.environ.get('WANDB_PROJECT'):
        return None
    try:
        import wandb
        id_file = out / 'wandb_run_id'
        run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
        id_file.write_text(run_id + '\n')
        return wandb.init(project=os.environ['WANDB_PROJECT'], group=os.environ.get('WANDB_RUN_GROUP'),
                          name=os.environ.get('WANDB_NAME', f'{out.name}/teacher'), id=run_id, resume='allow',
                          job_type='teacher', config={'teacher': args.teacher, 'modes': args.modes,
                                                      'samples': args.samples, 'circuits': circuits,
                                                      'max_tokens': args.max_tokens,
                                                      'reasoning_effort': args.reasoning_effort})
    except Exception as exc:  # logging must never stop the teacher
        print(f'[star] W&B disabled: {exc}', flush=True)
        return None


if __name__ == '__main__':
    main()
