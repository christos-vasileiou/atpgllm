"""Memoryless episodes, evaluation metrics and RFT data (design Sections 3.5, 6.3, 7).

``generate(prompts, n)`` is any callable that maps rendered prompt texts to ``n``
completion texts each (vLLM in production, a stub in tests). Every round
renders the state as system plus user prompt, the model answers with one tool
call carrying a complete program, the simulator scores it, and the next state
holds that program, its report and a one-line coverage history.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
import re
from typing import Callable, Sequence

from atpgllm.program import task

ps, pf = task.ps, task.pf


def render_prompt(tokenizer, record: dict) -> str:
    return tokenizer.apply_chat_template(task.prompt_messages(record), tools=task.PROGRAM_TOOLS,
                                         add_generation_prompt=True, tokenize=False)


@dataclass
class Attempt:
    round: int
    state: dict                      # the prompt record the model answered
    text: str
    program: pf.Program | None = None
    result: object | None = None     # program_sim.ProgramResult
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.result is not None

    def key(self):
        """Ranking of programs: coverage of both models, then fewer cycles."""
        r = self.result
        return (r.fidelity == 1.0, r.c_sa + r.c_tf, -r.program.cycles)


@dataclass
class Episode:
    start: dict
    sample: int
    attempts: list = field(default_factory=list)

    def best_upto(self, rounds: int | None = None) -> Attempt | None:
        valid = [a for a in self.attempts if a.valid and (rounds is None or a.round < rounds)]
        return max(valid, key=Attempt.key) if valid else None

    def final_upto(self, rounds: int | None = None) -> Attempt | None:
        valid = [a for a in self.attempts if a.valid and (rounds is None or a.round < rounds)]
        return valid[-1] if valid else None

    @property
    def best(self) -> Attempt | None:
        return self.best_upto()

    @property
    def final(self) -> Attempt | None:
        return self.final_upto()


def _error_state(record: dict, error: str) -> dict:
    state = dict(record)
    state['user_content'] = (record['user_content'] + f'\nThe last tool call was rejected: {error}\n'
                             'Write a complete valid program and simulate it.')
    state['round'] = int(record.get('round') or 0) + 1
    return state


def _simulate(attempts: Sequence[Attempt], workers: int):
    def run(a: Attempt):
        if a.program is None:
            return
        try:
            a.result = task.simulate(a.state['netlist'], a.program, task.ports_of(a.state))
        except pf.ProgramError as exc:
            a.error, a.program = str(exc), None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(run, attempts))


def run_episodes(starts: Sequence[dict], generate: Callable, tokenizer, *, rounds: int = 3, samples: int = 1,
                 stop_at_full: bool = True, workers: int | None = None) -> list[Episode]:
    """Run ``samples`` episodes of ``rounds`` rounds from every start record."""
    workers = workers or int(os.environ.get('TMAX_PROGRAM_WORKERS', '16'))
    episodes = [Episode(dict(s), k) for s in starts for k in range(samples)]
    states = {i: dict(e.start) for i, e in enumerate(episodes)}
    histories = {i: [] for i in range(len(episodes))}
    for t in range(rounds):
        active = sorted(states)
        if not active:
            break
        texts = generate([render_prompt(tokenizer, states[i]) for i in active], 1)
        attempts = []
        for i, outs in zip(active, texts):
            text = outs[0]
            state = states[i]
            parsed = task.parse_completion(text, task.ports_of(state), state.get('doc_id'))
            attempts.append(Attempt(t, state, text, parsed.program, None, parsed.error))
        _simulate(attempts, workers)
        for i, a in zip(active, attempts):
            episodes[i].attempts.append(a)
            if a.valid:
                histories[i].append(task.history_entry(t, a.result))
                done = stop_at_full and a.result.c_sa >= 1.0 and a.result.c_tf >= 1.0
                if done or t + 1 == rounds:
                    states.pop(i)
                else:
                    states[i] = task.next_state_record(a.state, a.program, a.result, histories[i], t + 1)
            elif t + 1 == rounds:
                states.pop(i)
            else:
                states[i] = _error_state(a.state, a.error or 'invalid program')
    return episodes


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
BANDS = (('easy', 0.0, 0.5), ('medium', 0.5, 0.9), ('hard', 0.9, 0.99), ('very_hard', 0.99, 1.0))


def band(miss: float) -> str:
    """Difficulty from the random miss rate at the reference length."""
    if miss >= 1.0:
        return 'random_never_detects'
    return next(name for name, lo, hi in BANDS if lo <= miss < hi)


def episode_metrics(episode: Episode, store: task.CircuitStore, rounds: int | None = None) -> dict:
    """Metrics of the episode's first ``rounds`` rounds (all rounds by default)."""
    circuit = store[episode.start['doc_id']]
    attempts = [a for a in episode.attempts if rounds is None or a.round < rounds]
    out = {'doc_id': circuit.name, 'circuit_id': episode.start.get('circuit_id'), 'sample': episode.sample,
           'attempts': len(attempts), 'invalid': sum(not a.valid for a in attempts),
           'reference_sa': circuit.data['reference_summary']['c_sa'],
           'reference_tf': circuit.data['reference_summary']['c_tf'],
           'L_ref': circuit.L_ref, 'L_compact': circuit.L_compact}
    for name, attempt in (('best', episode.best_upto(rounds)), ('final', episode.final_upto(rounds))):
        if attempt is None:
            out.update({f'{name}_valid': False})
            continue
        r, p = attempt.result, attempt.program
        out.update({f'{name}_valid': True, f'{name}_round': attempt.round, f'{name}_c_sa': r.c_sa,
                    f'{name}_c_tf': r.c_tf, f'{name}_cycles': p.cycles, f'{name}_fidelity': r.fidelity,
                    f'{name}_redundant_cycles': r.redundant_cycles(), f'{name}_x_fraction': ps.x_fraction(p),
                    f'{name}_random_sa': circuit.random_mean('sa', p.cycles),
                    f'{name}_random_tf': circuit.random_mean('tf', p.cycles),
                    f'{name}_pass': r.c_sa >= out['reference_sa'] - 1e-9 and r.c_tf >= out['reference_tf'] - 1e-9})
        if name == 'best':
            bands = {}
            for key in ('sa', 'tf'):
                miss = ps.interpolate_miss(circuit.miss[key], circuit.L_ref)
                found = getattr(r, key).detected()
                for f, m in miss.items():
                    b = bands.setdefault(f'{key}_{band(m)}', [0, 0])
                    b[0] += f in found
                    b[1] += 1
            out['best_bands'] = bands
    return out


def summarize(rows: Sequence[dict]) -> dict:
    """Means over episodes, and detection rates by band pooled over faults."""
    def mean(key, subset=None):
        values = [r[key] for r in (subset or rows) if key in r and r[key] is not None]
        return sum(float(v) for v in values) / len(values) if values else None
    valid = [r for r in rows if r.get('best_valid')]
    bands = {}
    for r in valid:
        for name, (hit, total) in r.get('best_bands', {}).items():
            b = bands.setdefault(name, [0, 0])
            b[0] += hit
            b[1] += total
    return {'episodes': len(rows), 'valid_episodes': len(valid),
            **{k: mean(k, valid) for k in ('best_c_sa', 'best_c_tf', 'best_cycles', 'best_fidelity',
                                            'best_random_sa', 'best_random_tf', 'final_c_sa', 'final_c_tf',
                                            'best_x_fraction', 'best_redundant_cycles')},
            'pass_rate': mean('best_pass', valid) if valid else 0.0,
            'invalid_rate': sum(r['invalid'] for r in rows) / max(1, sum(r['attempts'] for r in rows)),
            'bands': {k: {'detected': h, 'faults': t, 'rate': h / t if t else None} for k, (h, t) in sorted(bands.items())}}


# ---------------------------------------------------------------------------
# RFT (Section 6.3)
# ---------------------------------------------------------------------------
def select_states(episodes: Sequence[Episode], *, median_gap: float = 0.05) -> list[dict]:
    """Up to three states per circuit: worst coverage, a failed state, and the median."""
    by_circuit: dict[str, list[Attempt]] = {}
    for e in episodes:
        for a in e.attempts:
            by_circuit.setdefault(a.state['doc_id'], []).append(a)
    chosen = []
    for _, attempts in sorted(by_circuit.items()):
        valid = sorted([a for a in attempts if a.valid], key=lambda a: a.result.c_sa + a.result.c_tf)
        picks = []
        if valid:
            worst = valid[0]
            picks.append(task.next_state_record(worst.state, worst.program, worst.result, round_index=worst.round + 1))
            median = valid[len(valid) // 2]
            gap = (median.result.c_sa + median.result.c_tf) - (worst.result.c_sa + worst.result.c_tf)
            if median is not worst and gap >= median_gap:
                picks.append(task.next_state_record(median.state, median.program, median.result,
                                                    round_index=median.round + 1))
        failed = [a for a in attempts if not a.valid]
        if failed:
            picks.append(failed[0].state)  # the state in which the model failed
        chosen.extend(picks)
    return chosen


def state_program(state: dict) -> pf.Program:
    if not state.get('program_before'):
        return pf.EMPTY
    return pf.parse_program(state['program_before'], task.ports_of(state))


def keep(state_result, target_result, circuit: task.Circuit, *, tau: float = 0.005,
         compact_stage: bool = False, min_cut: float = 0.1) -> bool:
    """The keep rule: correct responses and a weighted coverage gain of at least tau.

    In the compact stage, a target that keeps both coverages and cuts the test
    cycles by at least ``min_cut`` is kept as well.
    """
    if target_result.fidelity != 1.0:
        return False
    before = 0.0 if state_result is None else (circuit.weighted(state_result.sa, 'sa') + circuit.weighted(state_result.tf, 'tf'))
    after = circuit.weighted(target_result.sa, 'sa') + circuit.weighted(target_result.tf, 'tf')
    if after - before >= tau:
        return True
    if compact_stage and state_result is not None:
        same = target_result.c_sa >= state_result.c_sa - 1e-12 and target_result.c_tf >= state_result.c_tf - 1e-12
        return same and target_result.program.cycles <= (1 - min_cut) * state_result.program.cycles
    return False


_THINK = re.compile(r'<think>(.*?)</think>', re.S)


def own_reasoning(text: str) -> str:
    match = _THINK.search(text or '')
    return (match.group(1) if match else re.split(r'<tool_call>', text or '')[0]).strip()


def sft_row(state: dict, program: pf.Program, result, reasoning: str, kind: str, stage: str) -> dict:
    """A training row in the dataset schema; redundant entries are pruned first (exact)."""
    pruned = ps.prune(program, result)
    if pruned != program:
        result = task.simulate(state['netlist'], pruned, task.ports_of(state))
        program = pruned
    s = result.summary()
    row = {k: v for k, v in state.items()}
    # Provenance of the reasoning: the policy's own text, unless a caller sets a derivation.
    row.update({'reasoning_source': 'policy' if kind == 'rft_self' else 'template', 'derivation': '[]'})
    row.update({'reasoning_content': reasoning, 'answer_content': pf.tool_call_text(program, state['doc_id']),
                'program_after': json.dumps(program.to_json(), separators=(',', ':')),
                'row_kind': kind, 'stage': stage,
                **{f'{k}_after': s[k] for k in ('c_sa', 'c_tf', 'fidelity', 'cycles', 'n_sa', 'n_tf',
                                                'redundant_cycles', 'x_fraction')}})
    return row


def imitation_row(state: dict, stage: str = 'grow', store: task.CircuitStore | None = None) -> dict | None:
    """TetraMAX top-off from the student's state: the exact expert transition.

    None when the transition fails the keep rule, unless it repairs wrong responses.
    """
    from program_dataset import render_derivation  # data_preprocessing
    program = state_program(state)
    ports = task.ports_of(state)
    before = task.simulate(state['netlist'], program, ports) if program.entries else None
    start = ps.prune(program, before) if before is not None else program
    if stage == 'compact' and before is not None and before.c_sa >= 1.0 and before.c_tf >= 1.0:
        target = ps.compact(program, before)
    else:
        target = ps.topoff(state['netlist'], start)
    result = task.simulate(state['netlist'], target, ports)
    repair = before is not None and before.fidelity < 1.0
    if not repair and not keep(before, result, (store or task.circuit_store())[state['doc_id']],
                               compact_stage=stage == 'compact'):
        return None  # e.g. a state already at full coverage in the grow stage
    # The same netlist-grounded derivation as the dataset rows (program_dataset.render_derivation).
    context = {'c_sa_before': before.c_sa if before else 0.0, 'c_tf_before': before.c_tf if before else 0.0,
               'c_sa_after': result.c_sa, 'c_tf_after': result.c_tf,
               'report_before': ps.render_report(before, state['module_name']) if before else ''}
    reasoning, derivations = render_derivation(state['netlist'], program if program.entries else None, target,
                                               'compaction' if stage == 'compact' else 'rft', context)
    row = sft_row(state, target, result, reasoning, 'rft_imitation', stage)
    row['derivation'] = json.dumps(derivations, separators=(',', ':'))
    row['reasoning_source'] = 'derivation'
    return row


def self_rows(state: dict, texts: Sequence[str], circuit: task.Circuit, *, tau: float = 0.005,
              stage: str = 'grow') -> list[dict]:
    """The policy's own samples from a state that pass the keep rule; the best one wins."""
    ports = task.ports_of(state)
    program = state_program(state)
    before = task.simulate(state['netlist'], program, ports) if program.entries else None
    kept = []
    for text in texts:
        parsed = task.parse_completion(text, ports, state.get('doc_id'))
        if parsed.program is None or not parsed.called:
            continue
        result = task.simulate(state['netlist'], parsed.program, ports)
        if keep(before, result, circuit, tau=tau, compact_stage=stage == 'compact'):
            gain = circuit.weighted(result.sa, 'sa') + circuit.weighted(result.tf, 'tf')
            kept.append((gain, -parsed.program.cycles, text, parsed.program, result))
    if not kept:
        return []
    _, _, text, program, result = max(kept, key=lambda k: (k[0], k[1]))
    return [sft_row(state, program, result, own_reasoning(text), 'rft_self', stage)]
