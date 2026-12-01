#!/usr/bin/env python
"""The prompt set of a GDPO phase: base train rows plus states the policy reached.

    python scripts/program/build_phase_dataset.py --base <dataset-test-program-v1> \\
        --states <run>/gdpo_1/pushed_states <run>/round_1/data/states.jsonl --out <run>/gdpo_2/data

States pushed by the reward during a GDPO phase (``<output_dir>/pushed_states/rank*.jsonl``)
and the states an RFT round selected join the next phase's prompts, so the
policy keeps training on states it reached itself (design Section 6.4). The
rolling buffer stays a pure function of its dataset, which keeps resumes exact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rft_round import write_dataset  # noqa: E402


def read_states(paths) -> list[dict]:
    states = []
    for path in map(Path, paths):
        files = sorted(path.glob('*.jsonl')) if path.is_dir() else [path]
        for f in files:
            for line in f.read_text().splitlines():
                line = line.strip()
                if line:
                    try:
                        states.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a torn last line of an interrupted phase
    return states


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True)
    parser.add_argument('--states', nargs='*', default=[])
    parser.add_argument('--out', required=True)
    parser.add_argument('--max_state_fraction', type=float, default=0.5,
                        help='states are capped at this fraction of the prompt set')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    import pyarrow.parquet as pq
    base = Path(args.base)
    rows = [r for shard in sorted((base / 'train').glob('*.parquet')) for r in pq.read_table(shard).to_pylist()]
    states = read_states(args.states)
    cap = int(args.max_state_fraction / max(1e-9, 1 - args.max_state_fraction) * len(rows))
    random.Random(args.seed).shuffle(states)
    seen, unique = set(), []
    for s in states:
        if s.get('user_content') in seen:
            continue
        seen.add(s.get('user_content'))
        s.setdefault('program_after', '')
        unique.append(s)
    states = unique[:cap]
    for s in states:  # every row of one table carries every column
        for k in rows[0]:
            s.setdefault(k, None)
    write_dataset(Path(args.out), base, rows + states, {'phase': {'base_rows': len(rows), 'states': len(states)}})
    print(f'[phase] {len(rows)} base rows and {len(states)} states in {args.out}')


if __name__ == '__main__':
    main()
