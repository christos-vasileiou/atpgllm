"""STaR ordering for netlist-only program reasoning, without TetraMAX.

DATA_PREPROCESSING_ROOT=../data_preprocessing_test-program PYTHONPATH=$PWD pytest tests/unit/test_program_star.py
"""
import json

from atpgllm.program import rationalize as rz, star, task
from test_program_task import MUX, PORTS, PROGRAM, SA, TF, _fake_result, _record, store  # noqa: F401

pf = task.pf
JSON = json.dumps(PROGRAM.to_json())
GOOD = ('The mux selects i1 when s is 0.\n'
        'Pair 0 is for str i1. In T0, i1 = 0 and s = 0. In T1, i1 = 1 and s = 0, so n2 = 1 and o should be 1.\n'
        'Stuck-at vector 0 sets i1 = 1 with s = 0, so o is 1.')


def harmony(final):
    return ('<|channel|>analysis<|message|>long private analysis<|end|><|start|>assistant'
            f'<|channel|>final<|message|>{final}<|return|>')


def _facts(store, program=PROGRAM):
    target = _fake_result(program, SA, TF)
    row = dict(_record(), program_after=json.dumps(program.to_json()), derivation='[]')
    return rz.facts(row, store, target=target)


def test_split_answer_reads_text_answers_and_tool_calls():
    reasoning, program, error = star.split_answer(harmony(GOOD + '\n\nThe program:\n```json\n' + JSON + '\n```'), PORTS)
    assert error is None and program == PROGRAM and reasoning == GOOD
    assert star.split_answer('<|channel|>analysis<|message|>still going', PORTS)[2].startswith('no final answer')
    assert star.split_answer(harmony('Only prose.'), PORTS)[2] == 'no JSON program'
    assert star.split_answer(harmony('R.\n```json\n{"stuck-at": {"0": ["1", "1"]}}\n```'), PORTS)[2].startswith('invalid')
    call = '<think>I derive it.</think>' + pf.tool_call_text(PROGRAM, '1001_mux')
    assert star.split_answer(call, PORTS, '1001_mux')[:2] == ('I derive it.', PROGRAM)


def test_targets_hint_names_faults_and_gates_but_no_bits():
    d = [{'entry': 'tf', 'index': 0, 'fault': 'str i1', 'path': [{'instance': 'U4'}], 'observed': ['o']},
         {'entry': 'sa', 'index': 0, 'fault': 'sa0 i1', 'path': [{'instance': 'U4'}], 'observed': ['o']}]
    hint = star.targets_hint(dict(_record(), derivation=json.dumps(d)))
    assert '- pair 0: str i1, through U4 to o' in hint and '- stuck-at vector 0: sa0 i1' in hint
    assert '1 transition pair and 1 stuck-at vector' in hint
    assert '0x0' not in hint and '1x0' not in hint and '100' not in hint
    assert star.targets_hint(dict(_record(), derivation='[]')) == ''


def test_leaks_from_a_hint_or_an_answer_are_rejected(store):
    f = _facts(store)
    for leak in ('As given, pair 0 sets i1.', 'The hint lists str i1.', 'Since the expected pattern is 0110, s is 0.',
                 'I arrive at a program with one pair.', 'The target program has one pair.'):
        assert any('hidden facts' in v for v in rz.check_trace(leak, f)), leak
    assert rz.check_trace('The expected outputs follow from the gates.', f) == []


def test_values_are_simulated_for_every_net_and_carry_within_a_line(store):
    f = _facts(store)
    assert f.values[('tf', 0)]['T1']['n2'] == '1' and f.values[('sa', 0)]['V']['o'] == '1'
    assert rz.check_trace(GOOD, f) == []
    # A net off any derivation path is checked too (s = 0 makes n2 = 1).
    assert any('claims n2=0 in pair 0 T0' in v for v in rz.check_trace('In T0 of pair 0, n2 = 0.', f))
    # A follow-up sentence continues the pair and frame named before it on the same line.
    found = rz.check_trace('Pair 0 is for str i1. In T1, s = 1 opens the path.', f)
    assert any('claims s=1 in pair 0 T1' in v for v in found)
    # A new line starts fresh: a general remark is not read as a claim about pair 0.
    assert rz.check_trace('Pair 0 is for str i1.\nIn general, s = 1 selects i2.', f) == []


def test_escalation_hints_only_failures_and_strips_the_hint(store, monkeypatch):
    start = dict(_record(), user_content=pf.user_prompt('mux', '1001_mux', MUX, PORTS), target_source='reference',
                 derivation=json.dumps([{'entry': 'tf', 'index': 0, 'fault': 'str i1', 'path': [{'instance': 'U4'}],
                                         'observed': ['o']}]), reasoning_source='derivation')
    circuit = {'start': start, 'reference': start, 'rows': [start]}
    good = harmony(GOOD + '\n```json\n' + JSON + '\n```')
    lie = harmony(GOOD.replace('so n2 = 1', 'so n2 = 0') + '\n```json\n' + JSON + '\n```')
    fake = lambda netlist, program, ports, cancel=None: _fake_result(program, SA, TF)
    seen = []

    def generate(answers):
        def gen(prompts, n):
            seen.extend(prompts)
            return [next(answers) for _ in prompts]
        return gen

    render = lambda messages: messages[-1]['content']
    # Unhinted samples that fail (a false value, no program) lead to the targets hint, which succeeds.
    answers = iter([[lie, harmony('no program')], [good, good]])
    accepted, slots, stats = star.escalate([circuit], generate(answers), render, store, modes=('none', 'targets'),
                                           samples=2, simulate=fake, workers=1, log=lambda m: None)
    (row,) = accepted['1001_mux']
    assert row['reasoning_source'] == 'teacher_hinted_targets' and row['reasoning_content'] == GOOD
    assert 'hint' not in row['user_content'].lower() and 'hint' in seen[1].lower() and 'hint' not in seen[0].lower()
    assert row['system_content'] == pf.NETLIST_SYSTEM_PROMPT and 'report' not in row['system_content']
    assert [s['reason'] for s in slots[:2]] == ['reasoning fails the trace checker', 'no JSON program']
    assert stats['modes']['none'] == {'attempted': 1, 'solved': 0, 'samples': 2,
                                      'reasons': {'reasoning fails the trace checker': 1, 'no JSON program': 1}}
    # A circuit solved unhinted never sees a hint; one that fails everything keeps its derivation rows.
    seen.clear()
    accepted, _, stats = star.escalate([circuit], generate(iter([[good, good]])), render, store,
                                       modes=('none', 'targets'), samples=2, simulate=fake, workers=1, log=lambda m: None)
    assert accepted['1001_mux'][0]['reasoning_source'] == 'teacher_unhinted' and len(seen) == 1
    assert len(accepted['1001_mux']) == 1                 # two identical programs are one row
    assert stats['unhinted_circuit_share'] == 1.0
    accepted, _, stats = star.escalate([circuit], generate(iter([[lie], [lie]])), render, store,
                                       modes=('none', 'targets'), samples=1, simulate=fake, workers=1, log=lambda m: None)
    assert accepted['1001_mux'][0]['reasoning_source'] == 'derivation'
    assert stats['circuits_by_source'] == {'derivation': 1}


def test_teacher_typography_is_normalized_and_directions_checked(store):
    """gpt-oss writes non-breaking hyphens and narrow spaces; a rising transition is str, not stf."""
    f = _facts(store)
    text = 'Pair 0 is for str i1. In T1, s = 1 opens the path.'
    assert any('claims s=1 in pair 0 T1' in v for v in rz.check_trace(text, f))
    assert rz.plain('stuck‑at vector 0, `i1` → o') == 'stuck-at vector 0, i1 -> o'
    wrong = 'Pair 0 gives a rising transition on i1 (covers i1 stf).'
    assert any('stf is slow to fall' in v for v in rz.check_trace(wrong, f))
    assert not any('slow to' in v for v in rz.check_trace('Pair 0 gives a rising transition on i1 for str i1.', f))


def test_long_answers_parse_in_linear_time():
    """A huge single-line answer hung the full teacher run (2026-11-09) on a backtracking regex."""
    import time
    body = 'the program keeps going and n2 = 1 ' * 1100   # about 38,000 characters on one line
    t = time.time()
    reasoning, program, error = star.split_answer(harmony(body + '\n```json\n' + JSON + '\n```'), PORTS)
    assert time.time() - t < 1.0 and error is None and program == PROGRAM
    assert star.split_answer(harmony('x ' * 30000 + '\n```json\n' + JSON + '\n```'), PORTS)[2] == 'reasoning too long'
