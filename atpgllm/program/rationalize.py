"""Teacher reasoning for program rows (design Section 6.5, arm R; decision D6b).

The teacher (Granite 4.2 30B) receives the state, the target program that
TetraMAX produced and the simulator facts the templates render, and writes the
reasoning that leads from the state to the target. TetraMAX decides the
program; the teacher only explains it. A trace is kept when every checkable
claim holds:

* every fault it names exists in the circuit (or in the state's report);
* a sentence that names one entry of the new program and some faults claims
  only faults that entry really detects first or at all;
* every percentage is one of the state's or the target's coverages, and every
  cycle count one of their lengths;
* every pair and vector index exists;
* claims about the new program are predictions, never quoted results
  ("the simulation shows", "TetraMAX reports");
* no tool call and no JSON program.

A failing trace is regenerated once with the violations listed, and otherwise
replaced by its template. The fallback rate is reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import unicodedata
from typing import Callable, Sequence

from atpgllm.program import task

pf, ps = task.pf, task.ps

TEACHER_SYSTEM = """You are a senior test engineer who writes manufacturing test programs for combinational gate-level netlists.

You will see a netlist, a complete test program for it, and an exact derivation of each entry of that program from the netlist. Write the reasoning an engineer goes through when, given only this netlist, they design this test program: the reasoning that a model which sees only the netlist must learn to produce.

Rules:
- Reason forward from the netlist. Start from its structure (inputs, outputs, gates, the paths between them), then design each entry. Never mention an earlier program, a report, the derivation, these instructions, or that the program was given to you.
- Write in the first person as the engineer, in plain sentences. No JSON, code or tool calls.
- For each pair, say which fault it is for, why T0 sets the site to its initial value (which inputs and gates), how T1 switches it, and which gates carry the change to an output and why their other inputs let it pass. For each stuck-at vector, say how it excites the fault and propagates it.
- Explain why bits stay x and how the expected outputs follow from the gates.
- Every net value, index, fault name, percentage and cycle count must match the derivation. Never write a value the derivation does not support.
- Claims about coverage are expectations ("should detect"), never observed results.
- The netlist is combinational: there is no clock, state or edge. T0 and T1 are two consecutive input vectors.
- Stay under {words} words."""


def teacher_messages(row: dict, words: int = 400, violations: Sequence[str] = ()) -> list[dict]:
    program = json.dumps(json.loads(row['program_after']), indent=None)
    user = (row['user_content'] + '\n\nThe test program to arrive at:\n```json\n' + program + '\n```\n\n'
            'Its exact derivation from the netlist (simulated values):\n' + row['reasoning_content']
            + '\n\nWrite the reasoning that designs this program from the netlist alone.')
    if violations:
        user += ('\n\nYour previous answer broke these rules, so write it again without them:\n- '
                 + '\n- '.join(violations))
    return [{'role': 'system', 'content': TEACHER_SYSTEM.format(words=words)}, {'role': 'user', 'content': user}]


def answer_text(text: str) -> str:
    """The teacher's answer without its own thinking block.

    A reply that opens a thinking block and never closes it (it ran out of
    tokens while thinking) has no answer: its thinking is not a trace.
    """
    if '<|channel|>' in text or '<|message|>' in text:   # gpt-oss harmony output
        if '<|channel|>final<|message|>' not in text:
            return ''                                     # still in its analysis channel
        text = text.rsplit('<|channel|>final<|message|>', 1)[1]
        return re.sub(r'<\|(?:return|end|call)\|>.*', '', text, flags=re.S).strip()
    if '</think>' in text:
        return text.rsplit('</think>', 1)[1].strip()
    if '<think>' in text:
        return ''
    return text.strip()


_FAULT = re.compile(r'\b(sa0|sa1|str|stf) (\\\S+|[A-Za-z_](?:[\w$\[\]/.]*[\w\]])?)')
_WORDS = {'fault', 'faults', 'fault.', 'transition', 'transitions', 'and', 'or', 'on', 'at', 'the', 'of', 'in', 'to', 'is'}
# The student never sees the facts the teacher is given, so the trace must not cite them.
_LEAK = re.compile(r'(?i)\b(verified facts?|the facts?|given facts?|facts? (?:say|says|state|states|tell|show)|'
                   r'i am told|i was told|i(?:\'m| am) given|as instructed|the derivation|the given program|'
                   r'the program (?:i was|we were|is) given|latest program|previous program|earlier program|'
                   r'the report|simulation report|old program|original program|'
                   r'as given|given (?:to me|above|below|here|program|pattern|answer|solution|target)|'
                   r'expected (?:pattern|program|answer|solution)|the hint|hints?(?= say| says| list| lists| show)|'
                   r'arrive at|target program|reference program|the answer is|listed faults|faults? listed)\b')
# The netlists are combinational: sequential vocabulary describes another circuit.
_SEQUENTIAL = re.compile(r'(?i)\b(clock edges?|rising edges?|falling edges?|clock cycles?|flip[- ]flops?|registers? (?:hold|store)|latch(?:es|ed)?)\b')
_PAIR = re.compile(r'\bpairs? (\d+)', re.I)
_VECTOR = re.compile(r'\bstuck-at vectors? (\d+)', re.I)
_PCT = re.compile(r'(\d+(?:\.\d+)?)\s*%')
_CYCLES = re.compile(r'\b(\d+) (?:test )?cycles?\b')
# Results of simulating the NEW program are not known yet. The latest program's
# report is, so "the report shows" about it is fine.
_NEW_PROGRAM = re.compile(r'(?i)\b(new|next) program\b')
_RESULT_VERB = re.compile(r'(?i)\b(achieves|achieved|reaches|reached|covers|covered|confirms|confirmed|'
                          r'shows|showed|reports|reported|scores|scored|was simulated|has been simulated)\b')
_HEDGE = re.compile(r'(?i)\b(should|expect|expected|will|would|aims?|plan|intend|hope|predict|target)\b')
_STATE_WORDS = re.compile(r'(?i)\b(latest|current|old|previous|earlier|state|report|redundant|keep|kept|drop)\b')


_CLAIM = re.compile(r'(\\\S+?|[A-Za-z_][\w$\[\]/.]*?)\s*(?:=|\bis\b|\bat\b|\bstays\b|\bbecomes\b)\s*([01x])\b')


def _entry_values(d: dict, inputs) -> dict:
    """{'T0': {net: value}, 'T1': {...}} (or 'V' for a vector) from one derivation."""
    def vector(bits):
        return dict(zip(inputs, bits))
    if d['model'] == 'transition':
        t0, t1 = vector(d['t0']), vector(d['t1'])
        t0[d['net']] = d['t0_site']
        t1[d['net']] = d['t1_site']
        for drv, values in ((d.get('driver_t0'), t0), (d.get('driver_t1'), t1)):
            for _, net, v in (drv or {}).get('inputs', []):
                values.setdefault(net, v)
        for g in d['path']:
            t1.setdefault(g['out'], g['good'])
            for _, net, v in g['side']:
                t1.setdefault(net, v)
        return {'T0': t0, 'T1': t1}
    v = vector(d['v'])
    v[d['net']] = d['site_value']
    for _, net, val in (d.get('driver') or {}).get('inputs', []):
        v.setdefault(net, val)
    for g in d['path']:
        v.setdefault(g['out'], g['good'])
        for _, net, val in g['side']:
            v.setdefault(net, val)
    # One vector of a pair derived for a stuck-at fault belongs to that pair's frame.
    return {d.get('frame') or ('T1' if d.get('entry') == 'tf' else 'V'): v}


@dataclass
class Facts:
    names: set                          # every fault name the trace may use
    state: object | None                # ProgramResult of the state program (None for an empty state)
    target: object                      # ProgramResult of the target program
    by_pair: list = field(default_factory=list)     # names detected by each target pair (both models)
    by_vector: list = field(default_factory=list)   # names detected by each target stuck-at vector
    values: dict = field(default_factory=dict)      # (entry kind, index) -> {'T0'|'T1'|'V': {net: value}}


def facts(row: dict, store=None, target=None) -> Facts:
    """Everything a trace about ``row``'s target program may state, from simulation.

    ``target`` is the target's ProgramResult when the caller already simulated it.
    ``values`` holds the good machine value of every net of the netlist for each
    frame of each entry (three valued simulation), so a stated value is checked
    whether or not it lies on the derivation's path.
    """
    store = store or task.circuit_store()
    circuit = store[row['doc_id']]
    ports = task.ports_of(row)
    target_program = pf.parse_program(row['program_after'], ports)
    if target is None:
        target = task.simulate(row['netlist'], target_program, ports)
    state_program = pf.parse_program(row['program_before'], ports) if row.get('program_before') else None
    state = task.simulate(row['netlist'], state_program, ports) if state_program and state_program.entries else None
    names = set(circuit.data.get('names_sa', [])) | set(circuit.data.get('names_tf', []))
    # A stem fault is reported by its net, but the netlist also shows it by pin; both name it.
    aliases = lambda f: {target.fault_name(f), f'{f[0]} {f[1]}'}
    for f in list(target.sa.final) + list(target.tf.final):
        names |= aliases(f)
    names |= {m.group(0) for m in _FAULT.finditer(row.get('report_before') or '')}
    n = len(target_program.transition)
    by_pair = [set().union(*[aliases(f) for f in target.tf.detected_by[k]
                             | target.sa.detected_by[2 * k] | target.sa.detected_by[2 * k + 1]] or [set()])
               for k in range(n)]
    by_vector = [set().union(*[aliases(f) for f in target.sa.detected_by[2 * n + i]] or [set()])
                 for i in range(len(target_program.stuck_at))]
    values = _simulated_values(row['netlist'], target_program)
    for d in json.loads(row.get('derivation') or '[]'):
        for frame, known in _entry_values(d, ports.inputs).items():   # pin names of the path's side inputs
            for net, v in known.items():
                values.setdefault((d['entry'], d['index']), {}).setdefault(frame, {}).setdefault(net, v)
    return Facts(names, state, target, by_pair, by_vector, values)


def _simulated_values(netlist: str, program) -> dict:
    """(entry kind, index) -> {frame: {net: '0'|'1'|'x'}} by three valued simulation."""
    import program_derivation as pd   # data_preprocessing
    try:
        logic = pd.Logic(netlist)
    except Exception:   # a netlist the derivation engine cannot read keeps the derivation's values only
        return {}
    show = lambda values: {str(net): pd._v(v) for net, v in values.items()}
    out = {('tf', k): {'T0': show(logic.simulate(a.inputs)), 'T1': show(logic.simulate(b.inputs))}
           for k, (a, b) in enumerate(program.transition)}
    out.update({('sa', i): {'V': show(logic.simulate(v.inputs))} for i, v in enumerate(program.stuck_at)})
    return out


def _sentences(text: str) -> list[str]:
    return [s for _, s in _sentences_by_line(text)]


def _sentences_by_line(text: str) -> list[tuple[int, str]]:
    return [(i, s.strip()) for i, line in enumerate(text.split('\n'))
            for s in re.split(r'(?<=[.!?])\s+', line) if s.strip()]


def plain(text: str) -> str:
    """ASCII spelling of the typography some teachers use (gpt-oss writes "stuck\u2011at" and "Pair\u202f0").

    Without it the checker's patterns never see an entry index, a fault name or a stated value.
    """
    text = unicodedata.normalize('NFKC', text or '')
    text = re.sub('[\u2010-\u2015\u2212]', '-', text)
    return text.replace('`', '').replace('\u2192', '->').replace('\u2190', '<-')


# A transition's direction must match its fault: str is slow to rise (a rising site), stf slow to fall.
_RISE = re.compile(r'(?i)\brising\b|\brises?\b|\b0\s*(?:->|to)\s*1\b|slow[- ]to[- ]rise')
_FALL = re.compile(r'(?i)\bfalling\b|\bfalls?\b|\b1\s*(?:->|to)\s*0\b|slow[- ]to[- ]fall')


def _direction_errors(sentence: str) -> list[str]:
    out = []
    for clause in re.split(r'[,;]', sentence):
        rise, fall = _RISE.search(clause), _FALL.search(clause)
        has_str, has_stf = re.search(r'\bstr\b', clause), re.search(r'\bstf\b', clause)
        if rise and not fall and has_stf and not has_str:
            out.append(f'calls a rising transition stf (stf is slow to fall): "{clause.strip()[:120]}"')
        if fall and not rise and has_str and not has_stf:
            out.append(f'calls a falling transition str (str is slow to rise): "{clause.strip()[:120]}"')
    return out


def check_trace(text: str, f: Facts) -> list[str]:
    """Violations of the rules in the module docstring (empty when the trace is kept)."""
    out = []
    text = plain(text)
    if not text.strip():
        return ['the answer is empty']
    if '<tool_call>' in text or '"stuck-at"' in text or '"transition"' in text:
        out.append('the answer contains a tool call or a JSON program')
    results = [r for r in (f.state, f.target) if r is not None]
    coverages = {round(100 * v, 1) for r in results for v in (r.c_sa, r.c_tf)}
    cycles = {r.program.cycles for r in results}
    n_pairs = max(len(r.program.transition) for r in results)
    n_vectors = max(len(r.program.stuck_at) for r in results)
    current, frame_now, line_now = None, None, None   # the entry and frame a line is talking about
    for line, sentence in _sentences_by_line(text):
        if line != line_now:
            current, frame_now, line_now = None, None, line
        if _NEW_PROGRAM.search(sentence) and _RESULT_VERB.search(sentence) and not _HEDGE.search(sentence):
            out.append(f'states a simulation result of the new program as known: "{sentence[:120]}"')
        out += _direction_errors(sentence)
        if _SEQUENTIAL.search(sentence):
            out.append(f'describes the combinational netlist as sequential: "{sentence[:120]}"')
        if _LEAK.search(sentence):
            out.append(f'cites the hidden facts or instructions: "{sentence[:120]}"')
        named = [f'{m.group(1)} {m.group(2).rstrip(".,;:)")}' for m in _FAULT.finditer(sentence)
                 if m.group(2).rstrip('.,;:)').lower() not in _WORDS]
        for name in named:
            if name not in f.names:
                out.append(f'names a fault that does not exist: {name}')
        pairs = [int(k) for k in _PAIR.findall(sentence)]
        vectors = [int(k) for k in _VECTOR.findall(sentence)]
        for k in pairs:
            if k >= n_pairs:
                out.append(f'names pair {k}, which does not exist')
        for k in vectors:
            if k >= n_vectors:
                out.append(f'names stuck-at vector {k}, which does not exist')
        # Without a state program every sentence is about the target (a net may be named "state").
        about_target = f.state is None or not _STATE_WORDS.search(sentence)
        if about_target and named and len(pairs) + len(vectors) == 1:
            detected = (f.by_pair[pairs[0]] if pairs and pairs[0] < len(f.by_pair) else
                        f.by_vector[vectors[0]] if vectors and vectors[0] < len(f.by_vector) else set())
            for name in named:
                if name in f.names and name not in detected:
                    which = f'pair {pairs[0]}' if pairs else f'stuck-at vector {vectors[0]}'
                    out.append(f'claims {which} detects {name}, which it does not')
        entries = [('tf', k) for k in pairs] + [('sa', k) for k in vectors]
        frames = [t for t in ('T0', 'T1') if re.search(rf'\b{t}\b', sentence)]
        # A sentence that names no entry continues the last one named on its line.
        if len(entries) == 1:
            if entries[0] != current:
                frame_now = None
            current = entries[0]
        elif entries:
            current = frame_now = None
        if len(frames) == 1:
            frame_now = frames[0]
        elif len(frames) > 1:
            frame_now = None
        if current is not None and current in f.values and about_target and len(entries) <= 1:
            known = f.values[current]
            frame = 'V' if 'V' in known else frame_now
            entries = [current]
            if frame is not None:
                for net, value in _CLAIM.findall(sentence):
                    net = net.rstrip('.,;:)')
                    true = known.get(frame, {}).get(net)
                    if true is not None and true != value:
                        which = f'pair {entries[0][1]}' if entries[0][0] == 'tf' else f'stuck-at vector {entries[0][1]}'
                        out.append(f'claims {net}={value} in {which} {frame if frame != "V" else ""}, '
                                   f'but it is {true}'.replace('  ', ' '))
        for value in _PCT.findall(sentence):
            if not any(abs(float(value) - c) <= 0.05 + 1e-9 for c in coverages) and float(value) not in (0.0, 100.0):
                out.append(f'uses the percentage {value}%, which is not a coverage of either program')
        for value in _CYCLES.findall(sentence):
            if int(value) not in cycles:
                out.append(f'uses {value} cycles, which is not the length of either program')
    return list(dict.fromkeys(out))


def rationalize_rows(rows: Sequence[dict], generate: Callable, tokenizer, *, store=None, retries: int = 1,
                     words: int = 400, reasoning_effort: str = 'high') -> tuple[list[dict], dict]:
    """Teacher reasoning for every row; the template stays when the teacher fails twice."""
    store = store or task.circuit_store()
    all_facts = [facts(r, store) for r in rows]
    pending = list(range(len(rows)))
    violations = {i: [] for i in pending}
    accepted, attempts = {}, {i: 0 for i in pending}
    rejected = []   # every failing reply with its violations, for auditing the checker
    for attempt in range(retries + 1):
        if not pending:
            break
        # Thinking off: the teacher's answer is the trace (Granite 4.2 renders <think></think>).
        prompts = [tokenizer.apply_chat_template(teacher_messages(rows[i], words, violations[i]),
                                                 add_generation_prompt=True, tokenize=False, enable_thinking=False,
                                                 reasoning_effort=reasoning_effort)
                   for i in pending]
        texts = generate(prompts, 1)
        still = []
        for i, outs in zip(pending, texts):
            attempts[i] += 1
            text = answer_text(outs[0])
            found = check_trace(text, all_facts[i])
            if found:
                violations[i] = found
                rejected.append({'doc_id': rows[i]['doc_id'], 'row_kind': rows[i]['row_kind'], 'attempt': attempt,
                                 'violations': found, 'text': outs[0]})
                still.append(i)
            else:
                accepted[i] = text
        pending = still
    out, counts = [], {}
    for i, row in enumerate(rows):
        new = dict(row)
        if i in accepted:
            new['reasoning_content'] = accepted[i]
            new['reasoning_source'] = 'teacher' if attempts[i] == 1 else 'teacher_retry'
        else:
            new['reasoning_source'] = 'template'
            for v in violations[i]:
                kind = re.sub(r'\b(pair|vector) \d+', r'\1 k', v.split(':')[0])
                kind = re.sub(r' (detects|names a fault that does not exist) .*', r' \1', kind)
                kind = re.sub(r'\d+(\.\d+)?', 'N', kind)
                counts[kind] = counts.get(kind, 0) + 1
        out.append(new)
    sources = [r['reasoning_source'] for r in out]
    stats = {'rows': len(rows), 'teacher': sources.count('teacher'), 'teacher_retry': sources.count('teacher_retry'),
             'template_fallback': sources.count('template'),
             'fallback_rate': sources.count('template') / max(1, len(rows)), 'violations': counts,
             'rejected': rejected}
    return out, stats
