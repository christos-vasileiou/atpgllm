"""STaR ordering for netlist-only program reasoning (2026-11-05).

A teacher (or the policy) that is shown the answer can write reasoning the
student cannot learn from: it cites what it was shown, it works backward to
values that do not follow from the inputs, and it copies one particular answer.
So the hint comes last, as in the hard-faults RFT (``scripts/star``):

1. ``none``: every circuit is attempted ``samples`` times from the student's
   own information, the netlist alone. A sample succeeds when its program is
   valid, every stated output is the good machine response, it beats random
   programs of its own length on both coverages, and its reasoning passes the
   trace checker against a simulation of its own program.
2. ``targets``: only circuits that every unhinted sample failed are attempted
   again with the least revealing hint, the faults and propagation gates of a
   TetraMAX program without any bit values. The solver still writes its own
   program and derives every value.
3. ``full``: only circuits that still failed get the rationalization prompt of
   :mod:`atpgllm.program.rationalize`, the reference program with its exact
   derivation, and the trace must pass the checker with the leak rules.
4. A circuit that fails all of them keeps its algorithmic derivation rows.

Every stored row has the netlist-only prompt: the hint is removed. Its
``reasoning_source`` says which step produced it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
import re
from typing import Callable, Sequence

from atpgllm.program import rationalize as rz, task

pf, ps = task.pf, task.ps

MODES = ('none', 'targets', 'full')
SOURCE = {'none': 'teacher_unhinted', 'targets': 'teacher_hinted_targets', 'full': 'teacher_hinted_full'}

SOLVE_SYSTEM = """You are a senior test engineer who writes manufacturing test programs for combinational gate-level netlists.

{format}

You will see a netlist. Design a complete test program for it: the highest stuck-at and transition coverage you can reach, every entry useful, and only the input bits a test needs specified.

Answer in two parts.
1. Your reasoning, in plain first-person sentences, as an engineer who sees only this netlist. Start from its structure (inputs, outputs, gates, the paths between them), then design each entry and name it the way the program does ("pair 0", "stuck-at vector 0"). For each pair, say which fault it is for, which inputs and gates set the site to its initial value in T0, how T1 switches it, and which gates carry the change to an output and why their other inputs let it pass. For each stuck-at vector, say how it excites its fault and propagates it. Say why bits stay x and how the expected outputs follow from the gates. Every net value you state must follow from the inputs by the gate functions. Coverage claims are expectations ("should detect"); do not state coverage percentages. The netlist is combinational: there is no clock, state or edge.
2. The program, as one JSON object in a ```json block, and nothing after it.

Keep the reasoning under {words} words."""


def student_messages(row: dict, words: int = 600, hint: str | None = None) -> list[dict]:
    """The policy's own prompt (netlist-only system prompt and the netlist), with an optional hint."""
    user = row['user_content'] + ('\n\n' + hint if hint else '')
    return [{'role': 'system', 'content': pf.NETLIST_SYSTEM_PROMPT}, {'role': 'user', 'content': user}]


def solve_messages(row: dict, words: int = 600, hint: str | None = None) -> list[dict]:
    user = row['user_content']
    if hint:
        user += '\n\n' + hint
    return [{'role': 'system', 'content': SOLVE_SYSTEM.format(format=pf.PROGRAM_FORMAT_TEXT, words=words)},
            {'role': 'user', 'content': user}]


def targets_hint(reference_row: dict) -> str:
    """The faults and propagation gates of a TetraMAX program, without one bit value."""
    lines = []
    for d in json.loads(reference_row.get('derivation') or '[]'):
        what = f"pair {d['index']}" if d['entry'] == 'tf' else f"stuck-at vector {d['index']}"
        gates = ', '.join(g['instance'] for g in d.get('path', []))
        to = ', '.join(d.get('observed', [])[:3])
        lines.append(f"- {what}: {d['fault']}" + (f", through {gates}" if gates else '') + (f" to {to}" if to else ''))
    if not lines:
        return ''
    program = json.loads(reference_row['program_after'])
    n_tf, n_sa = len(program.get('transition', {})), len(program.get('stuck-at', {}))
    return ('A hint for this netlist. One complete program has '
            f'{n_tf} transition pair{"s" * (n_tf != 1)} and {n_sa} stuck-at vector{"s" * (n_sa != 1)}, written for these '
            'faults along these gates. It gives no bit values: derive every value yourself from the netlist, and '
            'write your reasoning as if you had found these targets yourself, never mentioning this hint.\n'
            + '\n'.join(lines))


# A training row holds at most 16,384 tokens; reasoning past this many characters cannot fit one.
MAX_REASONING_CHARS = 40000
_HEADER_LINE = re.compile(r'(?i)^[\s*#]*(?:1\.|part 1)?[\s*]*reasoning[\s*]*:?[\s*]*$')


def _strip_headers(reasoning: str) -> str:
    """Drop a leading "Reasoning:" line and a trailing "... program:" line, by lines.

    (A regex over the whole text with [^\\n]* and $ backtracked cubically in the line
    length and hung the full teacher run on 2026-11-09.)
    """
    lines = reasoning.split('\n')
    while lines and not lines[-1].strip():
        lines.pop()
    if lines:
        tail = lines[-1].strip()
        if tail.endswith(':') and 'program' in tail.lower() and len(tail) < 200:
            lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and len(lines[0]) < 80 and _HEADER_LINE.match(lines[0]):
        lines.pop(0)
    return '\n'.join(lines).strip()


_JSON_BLOCK = re.compile(r'```(?:json)?\s*(\{.*?\})\s*```', re.S)


def split_answer(text: str, ports: pf.Ports, doc_id: str | None = None):
    """(reasoning, program, error) from a teacher's text answer or a policy's tool call."""
    if '<tool_call>' in (text or ''):
        from atpgllm.program import episode as ep
        parsed = task.parse_completion(text, ports, doc_id)
        return ep.own_reasoning(text), parsed.program, parsed.error
    answer = rz.answer_text(text or '')
    if not answer:
        return '', None, 'no final answer (truncated in analysis)'
    blocks = list(_JSON_BLOCK.finditer(answer))
    if not blocks:
        return answer, None, 'no JSON program'
    last = blocks[-1]
    reasoning = rz.plain(answer[:last.start()]).strip()
    if len(reasoning) > MAX_REASONING_CHARS:
        # Far beyond what a training row can hold; also keeps every check below fast.
        return reasoning[:200], None, 'reasoning too long'
    reasoning = _strip_headers(reasoning)
    try:
        return reasoning, pf.parse_program(last.group(1), ports), None
    except (pf.ProgramError, ValueError) as exc:
        return reasoning, None, f'invalid program: {exc}'


@dataclass
class Slot:
    """One judged attempt."""
    doc_id: str
    mode: str
    sample: int
    ok: bool
    reason: str                      # 'ok' or why it failed
    text: str = ''
    reasoning: str = ''
    program: object | None = None
    result: object | None = None
    derivations: list = field(default_factory=list)
    violations: list = field(default_factory=list)

    def record(self) -> dict:
        s = self.result.summary() if self.result is not None else None
        return {'doc_id': self.doc_id, 'mode': self.mode, 'sample': self.sample, 'ok': self.ok, 'reason': self.reason,
                'violations': self.violations, 'summary': s, 'text': self.text,
                'program': self.program.to_json() if self.program is not None else None}


def judge(row: dict, text: str, store, mode: str, sample: int, simulate=task.simulate) -> Slot:
    """Judge a solve attempt (modes none and targets) on TetraMAX and the trace checker."""
    from program_dataset import render_derivation   # data_preprocessing
    ports, circuit = task.ports_of(row), store[row['doc_id']]
    reasoning, program, error = split_answer(text, ports, row['doc_id'])
    slot = Slot(row['doc_id'], mode, sample, False, error or '', text, reasoning, program)
    if program is None:
        return slot
    if not program.entries:
        slot.reason = 'empty program'
        return slot
    try:
        result = simulate(row['netlist'], program, ports)
    except task.SimulationError:
        raise
    except Exception as exc:  # a program TetraMAX rejects
        slot.reason = f'simulation rejected the program: {exc}'
        return slot
    slot.result = result
    L = program.cycles
    if result.fidelity < 1.0:
        slot.reason = 'stated outputs disagree with the good machine'
        return slot
    if result.c_sa < circuit.random_mean('sa', L) or result.c_tf < circuit.random_mean('tf', L):
        slot.reason = 'no better than random programs of its length'
        return slot
    _, derivations = render_derivation(row['netlist'], None, program, 'direct',
                                       {'c_sa_after': result.c_sa, 'c_tf_after': result.c_tf})
    slot.derivations = derivations
    own = dict(row, program_after=json.dumps(program.to_json(), separators=(',', ':')), program_before='',
               report_before='', derivation=json.dumps(derivations, separators=(',', ':')))
    slot.violations = rz.check_trace(reasoning, rz.facts(own, store, target=result))
    if slot.violations:
        slot.reason = 'reasoning fails the trace checker'
        return slot
    slot.ok, slot.reason = True, 'ok'
    return slot


def row_from_slot(start: dict, slot: Slot, source: str) -> dict:
    """A netlist-only training row from a successful solve (the hint is not in it)."""
    program, result = slot.program, slot.result
    s = result.summary()
    pruned = ps.prune(program, result)
    row = dict(start)
    row.update({
        'system_content': pf.NETLIST_SYSTEM_PROMPT, 'program_before': '', 'report_before': '',
        'reasoning_content': slot.reasoning, 'answer_content': pf.tool_call_text(program, start['doc_id']),
        'program_after': json.dumps(program.to_json(), separators=(',', ':')),
        'row_kind': 'direct', 'target_source': source, 'stage': 'grow', 'round': 0,
        'c_sa_after': s['c_sa'], 'c_tf_after': s['c_tf'], 'fidelity_after': s['fidelity'],
        'cycles_after': program.cycles, 'n_sa_after': len(program.stuck_at), 'n_tf_after': len(program.transition),
        'redundant_cycles_after': program.cycles - pruned.cycles, 'x_fraction_after': ps.x_fraction(program),
        'derivation': json.dumps(slot.derivations, separators=(',', ':')), 'reasoning_source': source})
    return row


def escalate(circuits: Sequence[dict], generate: Callable, render: Callable, store, *, modes: Sequence[str] = MODES,
             samples: int = 4, words: int = 600, keep: int = 2, workers: int | None = None,
             log: Callable = print, simulate=task.simulate,
             messages_fn: Callable = None) -> tuple[dict, list[dict], dict]:
    """Run the STaR ordering over circuits.

    ``circuits`` holds one entry per circuit: ``{'start': row, 'reference': row, 'rows': [derivation rows]}``.
    ``render(messages) -> prompt`` applies the solver's chat template. Returns the
    accepted rows per circuit (``{doc_id: [rows]}``), every judged slot, and stats.
    """
    workers = workers or int(os.environ.get('TMAX_PROGRAM_WORKERS', '16'))
    messages_fn = messages_fn or solve_messages
    pending = [c for c in circuits]
    accepted, slots = {}, []
    stats = {'circuits': len(circuits), 'modes': {}}
    for mode in modes:
        if not pending:
            break
        log(f'[star] mode {mode}: {len(pending)} circuits')
        if mode == 'full':
            rows, rstats = rz.rationalize_rows([c['reference'] for c in pending], generate, _Template(render),
                                               store=store)
            still = []
            for c, row in zip(pending, rows):
                if row['reasoning_source'] in ('teacher', 'teacher_retry'):
                    row = dict(row, system_content=pf.NETLIST_SYSTEM_PROMPT, target_source='reference',
                               reasoning_source=SOURCE['full'])
                    accepted[c['start']['doc_id']] = [row]
                else:
                    still.append(c)
            slots += [dict(r, mode='full') for r in rstats['rejected']]
            stats['modes'][mode] = {'attempted': len(pending), 'solved': len(pending) - len(still),
                                    'violations': rstats['violations']}
            pending = still
            continue
        hints = [targets_hint(c['reference']) if mode == 'targets' else None for c in pending]
        todo = [(c, h) for c, h in zip(pending, hints) if mode == 'none' or h]
        prompts = [render(messages_fn(c['start'], words, h)) for c, h in todo]
        texts = generate(prompts, samples)

        def judge_all(item):
            (c, _), outs = item
            return [judge(c['start'], t, store, mode, i, simulate) for i, t in enumerate(outs)]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            judged = list(pool.map(judge_all, zip(todo, texts)))
        reasons, still = {}, []
        solved_ids = set()
        for (c, _), found in zip(todo, judged):
            slots += [s.record() for s in found]
            for s in found:
                reasons[s.reason] = reasons.get(s.reason, 0) + 1
            good, seen = [], set()
            for s in sorted((s for s in found if s.ok),
                            key=lambda s: (-(s.result.c_sa + s.result.c_tf), s.program.cycles)):
                key = json.dumps(s.program.to_json(), sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    good.append(s)
            if good:
                accepted[c['start']['doc_id']] = [row_from_slot(c['start'], s, SOURCE[mode]) for s in good[:keep]]
                solved_ids.add(c['start']['doc_id'])
        still = [c for c in pending if c['start']['doc_id'] not in solved_ids]
        stats['modes'][mode] = {'attempted': len(todo), 'solved': len(solved_ids), 'samples': samples,
                                'reasons': reasons}
        pending = still
    for c in pending:
        accepted[c['start']['doc_id']] = [dict(r, system_content=pf.NETLIST_SYSTEM_PROMPT) for r in c['rows']]
    counts = {}
    for rows in accepted.values():
        for r in rows:
            counts[r['reasoning_source']] = counts.get(r['reasoning_source'], 0) + 1
    by_circuit = {}
    for rows in accepted.values():
        by_circuit[rows[0]['reasoning_source']] = by_circuit.get(rows[0]['reasoning_source'], 0) + 1
    stats.update({'rows_by_source': counts, 'circuits_by_source': by_circuit,
                  # Circuits whose reasoning was written without any view of an answer.
                  'unhinted_circuit_share': by_circuit.get(SOURCE['none'], 0) / max(1, len(circuits))})
    return accepted, slots, stats


class _Template:
    """Adapts ``render`` to the tokenizer interface ``rationalize_rows`` expects."""

    def __init__(self, render):
        self.render = render

    def apply_chat_template(self, messages, **_):
        return self.render(messages)


def circuits_of(rows: Sequence[dict]) -> list[dict]:
    """Group netlist-only rows by circuit: start (the reference row), reference and every row."""
    groups = {}
    for r in rows:
        groups.setdefault(r['doc_id'], []).append(r)
    out = []
    for doc_id in sorted(groups):
        rows_ = sorted(groups[doc_id], key=lambda r: (r.get('target_source') != 'reference', r.get('seed', 0)))
        out.append({'start': rows_[0], 'reference': rows_[0], 'rows': rows_})
    return out
