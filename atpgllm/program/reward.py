"""GDPO objectives of the program task (design Section 6.4).

``TMAX_REWARD_PROFILE=program`` selects them. The stage comes from
``TMAX_PROGRAM_STAGE`` (``grow``, the default, or ``compact``):

* ``sa``, ``tf``: weighted coverage with weights fixed for each circuit at the
  reference length, so a program that detects more faults never scores lower;
* ``fidelity``: fraction of stated output bits equal to the good machine;
* ``format``: the completion holds one valid program tool call;
* ``lean``: minus the redundant test cycles over the reference length;
* ``compact`` (compact stage): ``-log(L / L_compact)`` for samples within
  ``delta`` of the group's best coverage on both models, the group minimum
  otherwise;
* ``excess`` (optional, ``TMAX_PROGRAM_EXCESS`` > 0): weighted coverage minus
  the expected weighted coverage of random programs of the same length;
* ``grow`` (optional, grow stage, ``TMAX_PROGRAM_GROW_BONUS`` > 0): the useful
  (non-redundant) test cycles, capped at the reference length, over the
  reference length. Off by default (decision D13): coverage already rewards
  every useful entry, and the cap keeps the bonus from paying for length.

A TetraMAX infrastructure failure marks ``simulator_error_logonly``; the GRPO
trainers then stop every rank together before any update (as for v4 tools).

GDPO normalizes each objective inside a group of samples of one state, so the
absolute coverage of the new program rewards its gain over the state.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path

from atpgllm.program import task

BASE_WEIGHTS = {'sa': 1.0, 'tf': 1.0, 'fidelity': 0.2, 'format': 0.05, 'lean': 0.1}
LOGONLY = '_logonly'


def stage() -> str:
    value = os.environ.get('TMAX_PROGRAM_STAGE', 'grow')
    if value not in ('grow', 'compact'):
        raise ValueError(f'TMAX_PROGRAM_STAGE must be grow or compact, not {value!r}')
    return value


def program_objectives() -> tuple[tuple[str, ...], tuple[float, ...]]:
    weights = dict(BASE_WEIGHTS)
    if stage() == 'compact':
        weights['compact'] = float(os.environ.get('TMAX_PROGRAM_COMPACT_WEIGHT', '0.5'))
    excess = float(os.environ.get('TMAX_PROGRAM_EXCESS', '0') or 0)
    if excess > 0:
        weights['excess'] = excess
    bonus = float(os.environ.get('TMAX_PROGRAM_GROW_BONUS', '0') or 0)
    if bonus > 0 and stage() == 'grow':
        weights['grow'] = bonus
    return tuple(weights), tuple(weights.values())


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):  # conversational completions
        parts = []
        for message in completion:
            parts.append(str(message.get('content') or ''))
            for call in message.get('tool_calls') or []:
                fn = call.get('function', {})
                parts.append('<tool_call>' + json.dumps({'name': fn.get('name'),
                                                         'arguments': fn.get('arguments')}) + '</tool_call>')
        return '\n'.join(parts)
    return str(completion)


def _groups(prompts) -> list[list[int]]:
    groups, start = [], 0
    for i in range(1, len(prompts) + 1):
        if i == len(prompts) or prompts[i] != prompts[start]:
            groups.append(list(range(start, i)))
            start = i
    return groups


class ProgramReward:
    """``reward_fn(prompts, completions, **columns)`` for the GRPO trainers."""

    __name__ = 'program_reward'

    def __init__(self, dataset_dir=None, *, push_dir=None, rounds=None, delta=0.01, workers=None):
        self.store = task.circuit_store(str(dataset_dir) if dataset_dir else None)
        self.push_dir = Path(push_dir) if push_dir else None
        self.rounds = int(rounds or os.environ.get('TMAX_PROGRAM_ROUNDS', '3'))
        self.delta = delta
        self.workers = workers or int(os.environ.get('TMAX_PROGRAM_WORKERS', '16'))
        self.last = []   # per completion: (record, program, result) of the latest call
        # The GRPO trainers normalize each objective within its group (GDPO) only
        # when the reward function names its objectives, as the v4 factory does.
        self.gdpo_objective_keys, self.gdpo_objective_weights = program_objectives()

    def _score(self, record, text):
        ports = task.ports_of(record)
        parsed = task.parse_completion(text, ports, record.get('doc_id'))
        if parsed.program is None:
            return {'valid': False, 'error': parsed.error, 'called': parsed.called}
        try:
            result = task.simulate(record['netlist'], parsed.program, ports)
        except task.pf.ProgramError as exc:
            return {'valid': False, 'error': str(exc), 'called': True}
        except (task.SimulationError, OSError, MemoryError) as exc:
            print(f'[program reward] {type(exc).__name__}: {exc}', flush=True)
            return {'valid': False, 'error': str(exc), 'called': True, 'infra': True}
        return {'valid': True, 'program': parsed.program, 'result': result}

    def __call__(self, prompts, completions, **columns):
        n = len(completions)
        records = [{k: (v[i] if isinstance(v, (list, tuple)) else v) for k, v in columns.items()} for i in range(n)]
        texts = [_text(c) for c in completions]
        with ThreadPoolExecutor(max_workers=max(1, min(self.workers, n))) as pool:
            scored = list(pool.map(lambda pair: self._score(*pair), zip(records, texts)))
        keys, _ = program_objectives()
        rows = []
        for record, s in zip(records, scored):
            circuit = self.store[record['doc_id']]
            if s.get('infra'):
                # No score: every rank aborts together before the update.
                row = {k: float('nan') for k in keys}
                row.update({f'simulator_error{LOGONLY}': 1.0, f'valid{LOGONLY}': 0.0, f'called{LOGONLY}': 1.0})
            elif not s['valid']:
                row = {'sa': 0.0, 'tf': 0.0, 'fidelity': 0.0, 'format': 0.0, 'lean': -1.0}
                row.update({f'valid{LOGONLY}': 0.0, f'called{LOGONLY}': float(s['called'])})
            else:
                r, p = s['result'], s['program']
                row = {'sa': circuit.weighted(r.sa, 'sa'), 'tf': circuit.weighted(r.tf, 'tf'),
                       'fidelity': r.fidelity, 'format': 1.0,
                       'lean': -r.redundant_cycles() / max(2, circuit.L_ref)}
                if 'grow' in keys:
                    useful = p.cycles - r.redundant_cycles()
                    row['grow'] = min(useful, circuit.L_ref) / max(2, circuit.L_ref)
                if 'excess' in keys:
                    row['excess'] = 0.5 * (row['sa'] - circuit.random_weighted('sa', p.cycles)
                                           + row['tf'] - circuit.random_weighted('tf', p.cycles))
                row.update({f'valid{LOGONLY}': 1.0, f'called{LOGONLY}': 1.0,
                            f'c_sa{LOGONLY}': r.c_sa, f'c_tf{LOGONLY}': r.c_tf,
                            f'cycles{LOGONLY}': float(p.cycles), f'x_fraction{LOGONLY}': ps_x(p),
                            f'gain_sa{LOGONLY}': r.c_sa - float(record.get('c_sa_before') or 0.0),
                            f'gain_tf{LOGONLY}': r.c_tf - float(record.get('c_tf_before') or 0.0)})
            rows.append(row)
        groups = _groups(prompts)
        sizes = {len(g) for g in groups}
        if len(sizes) > 1:
            # A split or merged group would be scored against the wrong peers.
            print(f'[program reward] unequal groups {sorted(sizes)}: group objectives use one sample each', flush=True)
            groups = [[i] for i in range(n)]
        for group in groups:
            self._group_objectives(group, rows, scored, records, keys)
        self.last = [(rec, s.get('program'), s.get('result')) for rec, s in zip(records, scored)]
        if self.push_dir is not None:
            self._push(prompts, records, scored)
        # Every row carries the same keys, which GDPO requires.
        for row in rows:
            row.setdefault(f'simulator_error{LOGONLY}', 0.0)
        all_keys = sorted({k for row in rows for k in row})
        return [{k: row.get(k, float('nan') if k.endswith(LOGONLY) else 0.0) for k in all_keys} for row in rows]

    def _group_objectives(self, group, rows, scored, records, keys):
        valid = [i for i in group if scored[i]['valid']]
        # An invalid sample is never leaner than the worst valid one.
        floor = min([rows[i]['lean'] for i in valid] + [-1.0])
        for i in group:
            if not scored[i]['valid'] and not scored[i].get('infra'):
                rows[i]['lean'] = floor
        for name in ('compact', 'excess', 'grow'):
            if name not in keys:
                continue
            if name == 'compact':
                if valid:
                    best_sa = max(scored[i]['result'].c_sa for i in valid)
                    best_tf = max(scored[i]['result'].c_tf for i in valid)
                    for i in valid:
                        r, p = scored[i]['result'], scored[i]['program']
                        if r.c_sa >= best_sa - self.delta and r.c_tf >= best_tf - self.delta:
                            L_c = max(1, self.store[records[i]['doc_id']].L_compact)
                            rows[i]['compact'] = -math.log(max(1, p.cycles) / L_c)
            values = [rows[i][name] for i in group if name in rows[i] and not math.isnan(rows[i][name])]
            floor = min(values) if values else 0.0
            for i in group:
                if not scored[i].get('infra'):
                    rows[i].setdefault(name, floor)

    def _push(self, prompts, records, scored):
        """Write the worst valid sample of each group as a new state (Section 6.4)."""
        rank = int(os.environ.get('RANK', '0'))
        out = []
        for group in _groups(prompts):
            record = records[group[0]]
            if int(record.get('round') or 0) + 1 >= self.rounds:
                continue
            valid = [i for i in group if scored[i]['valid'] and scored[i]['result'].fidelity == 1.0]
            if stage() == 'grow':
                valid = [i for i in valid if not (scored[i]['result'].c_sa >= 1.0 and scored[i]['result'].c_tf >= 1.0)]
            if not valid:
                continue
            worst = min(valid, key=lambda i: scored[i]['result'].c_sa + scored[i]['result'].c_tf)
            r = scored[worst]['result']
            history = json.loads(record.get('history') or '[]')
            history.append(task.history_entry(int(record.get('round') or 0), r))
            state = task.next_state_record(record, scored[worst]['program'], r, history)
            state['history'] = json.dumps(history)
            out.append(state)
        if out:
            self.push_dir.mkdir(parents=True, exist_ok=True)
            with open(self.push_dir / f'rank{rank}.jsonl', 'a', encoding='utf-8') as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                for state in out:
                    f.write(json.dumps({k: v for k, v in state.items() if _jsonable(v)}) + '\n')
                fcntl.flock(f, fcntl.LOCK_UN)


def _jsonable(value) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def ps_x(program) -> float:
    return task.ps.x_fraction(program)
