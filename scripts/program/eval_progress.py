#!/usr/bin/env python
"""Send the schedule's checkpoint evaluations to one W&B run (user request of 2026-11-23).

The training runs log only training loss. This run holds one point per evaluated
checkpoint, in the order the schedule evaluated them: the SFT warm start at its last
step, every RFT round, and every GDPO phase at its last step. A re-measurement of the
best checkpoint under a new token limit (eval_rebase_<tokens>) is a point too.

    python scripts/program/eval_progress.py --run_dir runs/program_v1_tamale2 --plan <plan.json>
    python scripts/program/eval_progress.py --run_dir ... --plan ... --dry_run   # print the points

run_schedule calls it after every evaluation. It reads state.json, logs the
evaluations not logged yet, and records them in eval_progress_wandb.json, so a
rerun never logs a point twice.

Metrics (validation split, every circuit counts, an invalid program scores zero):
  eval/coverage             mean of stuck-at and transition coverage (the selection metric)
  eval/valid_ratio          circuits with a valid program / circuits evaluated
  eval/coverage_stuck_at, eval/coverage_transition   the two halves of eval/coverage
  eval/pass_rate            circuits whose program reaches the TetraMAX reference on both models
  eval/coverage_valid       eval/coverage over valid programs only
  eval/best_coverage        the schedule's best checkpoint after this evaluation
The x axis is chain/eval_index (0, 1, 2, ... in evaluation order).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

MARKER = 'eval_progress_wandb.json'


def kind_of(name: str):
    """(kind, phase, round) of a history entry name."""
    if name == 'eval_sft_0':
        return 'sft', 0, 0
    if m := re.fullmatch(r'eval_sft_p(\d+)_r(\d+)', name):
        return 'rft', int(m[1]), int(m[2])
    if m := re.fullmatch(r'eval_gdpo_p(\d+)', name):
        return 'gdpo', int(m[1]), 0
    if m := re.fullmatch(r'eval_sft_(\d+)', name):       # cycle schedule (no plan["phases"])
        return 'rft', int(m[1]), 1
    if m := re.fullmatch(r'eval_gdpo_(\d+)', name):
        return 'gdpo', int(m[1]), 0
    if name.startswith('eval_rebase_'):
        return 'rebase', None, None
    return 'other', None, None


def per_model(run_dir: Path, name: str, rounds: int):
    """Stuck-at and transition coverage over valid programs, from the evaluation's metrics.json."""
    path = run_dir / name / 'metrics.json'
    if not path.exists():
        return None, None
    m = json.loads(path.read_text()).get(f'rounds_{rounds}') or {}
    return m.get('best_c_sa'), m.get('best_c_tf')


def points(state: dict, plan: dict, run_dir: Path) -> list[dict]:
    """One point per history entry, in order."""
    steps = {'sft': plan.get('sft', {}).get('max_steps'), 'rft': plan.get('rft', {}).get('max_steps'),
             'gdpo': plan.get('gdpo', {}).get('max_steps')}
    rounds = int(plan.get('eval', {}).get('rounds', 1 if plan.get('netlist_only', True) else 3))
    out, best, seen = [], None, {}
    for i, h in enumerate(state.get('history', [])):
        name = h['name']
        kind, phase, rnd = kind_of(name)
        trained = kind
        if kind == 'rebase':   # the re-measured checkpoint keeps the kind, phase and round it came from
            trained, phase, rnd = seen.get(h.get('checkpoint'), ('rebase', None, None))
        seen.setdefault(h.get('checkpoint'), (kind, phase, rnd))
        if h.get('rebaseline_of') is not None or h.get('improved'):
            best = h['coverage']
        episodes = max(1, int(h.get('episodes') or 0))
        share = (h.get('valid_episodes') or 0) / episodes
        c_sa, c_tf = per_model(run_dir, name, rounds)
        row = {'chain/eval_index': i, 'chain/phase': phase, 'chain/round': rnd,
               'chain/train_steps': steps.get(trained),
               'eval/coverage': h.get('coverage'), 'eval/valid_ratio': share,
               'eval/coverage_stuck_at': None if c_sa is None else c_sa * share,
               'eval/coverage_transition': None if c_tf is None else c_tf * share,
               'eval/pass_rate': h.get('pass_rate'), 'eval/coverage_valid': h.get('coverage_valid'),
               'eval/cycles_valid': h.get('cycles'), 'eval/valid_programs': h.get('valid_episodes'),
               'eval/circuits': h.get('episodes'), 'eval/max_tokens': h.get('max_tokens', 16384),
               'eval/improved': int(bool(h.get('improved'))), 'eval/best_coverage': best}
        out.append({'name': name, 'kind': kind, 'checkpoint': h.get('checkpoint'),
                    'row': {k: v for k, v in row.items() if v is not None}})
    return out


def table_rows(pts):
    cols = ['index', 'evaluation', 'kind', 'phase', 'round', 'checkpoint', 'coverage', 'valid_ratio',
            'pass_rate', 'max_tokens', 'improved']
    rows = []
    for p in pts:
        r = p['row']
        ckpt = '/'.join(Path(p['checkpoint']).parts[-2:]) if p.get('checkpoint') else ''
        rows.append([r['chain/eval_index'], p['name'], p['kind'], r.get('chain/phase'), r.get('chain/round'), ckpt,
                     r.get('eval/coverage'), r.get('eval/valid_ratio'), r.get('eval/pass_rate'),
                     r.get('eval/max_tokens'), r.get('eval/improved')])
    return cols, rows


def sync(run_dir: Path, plan: dict, dry_run: bool = False, state_path: Path | None = None) -> int:
    state_path = state_path or run_dir / 'state.json'
    if not state_path.exists():
        print(f'[eval_progress] no {state_path}; nothing to log')
        return 0
    state = json.loads(state_path.read_text())
    pts = points(state, plan, run_dir)
    marker_path = run_dir / MARKER
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    logged = set(marker.get('logged', []))
    new = [p for p in pts if p['name'] not in logged]
    if dry_run:
        for p in pts:
            print(('NEW ' if p in new else 'old ') + p['name'], json.dumps(p['row']))
        return len(new)
    if not new:
        print('[eval_progress] nothing new to log')
        return 0
    import wandb
    run_id = marker.get('run_id') or wandb.util.generate_id()
    e = plan.get('eval', {})
    config = {'run_dir': run_dir.name, 'dataset': plan.get('dataset'), 'split': e.get('split', 'validation'),
              'eval_rounds': e.get('rounds', 1), 'eval_samples': e.get('samples', 1), 'decoding': 'greedy',
              'simulator': 'TetraMAX', 'phases': plan.get('phases'), 'stages': plan.get('stages'),
              'coverage': 'mean of stuck-at and transition coverage over all evaluated circuits, invalid = 0',
              'valid_ratio': 'circuits with a valid program / circuits evaluated'}
    run = wandb.init(project=os.environ.get('WANDB_PROJECT', 'test-program-generation'),
                     group=os.environ.get('WANDB_RUN_GROUP', run_dir.name), name=f'{run_dir.name}/evaluations',
                     id=run_id, resume='allow', job_type='evaluation', config=config)
    wandb.define_metric('chain/eval_index')
    wandb.define_metric('eval/*', step_metric='chain/eval_index')
    wandb.define_metric('chain/phase', step_metric='chain/eval_index')
    wandb.define_metric('chain/round', step_metric='chain/eval_index')
    wandb.define_metric('chain/train_steps', step_metric='chain/eval_index')
    # A previous sync that logged but died before writing the marker left its last index in the summary.
    last = run.summary.get('chain/eval_index')
    last = -1 if last is None else int(last)
    sent = []
    for p in new:
        if p['row']['chain/eval_index'] <= last:
            sent.append(p['name'])
            continue
        wandb.log(p['row'])
        sent.append(p['name'])
    cols, rows = table_rows(pts)
    wandb.log({'evaluations': wandb.Table(columns=cols, data=rows)})
    run.summary['best_checkpoint'] = (state.get('best') or {}).get('checkpoint')
    run.summary['best_coverage'] = (state.get('best') or {}).get('coverage')
    url = run.url
    run.finish()
    marker = {'run_id': run_id, 'url': url, 'logged': sorted(logged | set(sent))}
    tmp = marker_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(marker, indent=1) + '\n')
    tmp.replace(marker_path)
    print(f'[eval_progress] logged {len(sent)} evaluation(s) to {url}')
    return len(sent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run_dir', required=True)
    parser.add_argument('--plan', help='plan json (default: <run_dir>/plan.json)')
    parser.add_argument('--state', help='state json to read (default: <run_dir>/state.json), for tests')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    plan = json.loads(Path(args.plan or run_dir / 'plan.json').read_text())
    sync(run_dir, plan, args.dry_run, Path(args.state) if args.state else None)


if __name__ == '__main__':
    main()
