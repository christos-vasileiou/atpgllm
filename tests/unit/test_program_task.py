"""The complete test program task without TetraMAX: messages, parsing, rewards, RFT rules.

Run paired with the data_preprocessing branch that has program_format and program_sim:
DATA_PREPROCESSING_ROOT=../data_preprocessing_test-program PYTHONPATH=$PWD pytest tests/unit/test_program_task.py
"""
import json
import math

import pytest

from atpgllm.program import episode, reward, task
from atpgllm.training.conversation import ConversationExample, is_program_record
from atpgllm.training.dataset_utils import _format_sft_messages_record, record_tools

pf, ps = task.pf, task.ps
MUX = '''module mux ( o, i1, i2, s );
input i1, i2, s;
output o;
wire   n2;
INVxp33_ASAP7_75t_R U3 ( .A(s), .Y(n2) );
AO22x1_ASAP7_75t_R U4 ( .A1(s), .A2(i2), .B1(n2), .B2(i1), .Y(o) );
endmodule'''
PORTS = pf.Ports(('i1', 'i2', 's'), ('o',))
PROGRAM = pf.parse_program({'stuck-at': {'0': ['100', '1']},
                            'transition': {'0': {'T0': ['0x0', '0'], 'T1': ['1x0', '1']}}}, PORTS)
SA = [('sa0', 'i1'), ('sa1', 'i1'), ('sa0', 'o'), ('sa1', 'o')]
TF = [('str', 'i1'), ('stf', 'i1'), ('str', 'o'), ('stf', 'o')]


def _record(program_before=None, round_index=0):
    row = {'system_content': pf.SYSTEM_PROMPT,
           'user_content': pf.user_prompt('mux', '1001_mux', MUX, PORTS, program_before, 'REPORT' if program_before else None),
           'reasoning_content': 'I write pairs first.', 'answer_content': pf.tool_call_text(PROGRAM, '1001_mux'),
           'module_name': 'mux', 'source_module_name': '1001_mux', 'doc_id': '1001_mux', 'netlist': MUX,
           'netlist_id': 'n', 'circuit_id': 'c', 'split': 'train', 'mapping_version': pf.FORMAT_VERSION,
           'row_kind': 'direct', 'stage': 'grow', 'round': round_index, 'seed': 1,
           'inputs': 'i1 i2 s', 'outputs': 'o',
           'program_before': json.dumps(program_before.to_json()) if program_before else '',
           'report_before': '', 'program_after': json.dumps(PROGRAM.to_json()),
           'c_sa_before': 0.0, 'c_tf_before': 0.0}
    return row


@pytest.fixture
def store(tmp_path, monkeypatch):
    circuit = {'source_module_name': '1001_mux', 'inputs': list(PORTS.inputs), 'outputs': list(PORTS.outputs),
               'L_ref': 4, 'L_compact': 4, 'grid': [2, 4, 8],
               'reference_summary': {'c_sa': 1.0, 'c_tf': 1.0},
               'faults_sa': [f'{k} {p}' for k, p in SA], 'faults_tf': [f'{k} {p}' for k, p in TF],
               'weights_sa': [0.1, 1.0, 0.1, 1.0], 'weights_tf': [1.0, 1.0, 0.1, 0.1],
               'miss_sa': {'2': [0.5] * 4, '4': [0.0, 1.0, 0.0, 1.0], '8': [0.0] * 4},
               'miss_tf': {'2': [1.0] * 4, '4': [1.0, 1.0, 0.0, 0.0], '8': [0.5] * 4}}
    (tmp_path / 'circuits').mkdir()
    (tmp_path / 'circuits' / '1001_mux.json').write_text(json.dumps(circuit))
    monkeypatch.setenv(task.DATASET_ENV, str(tmp_path))
    task.circuit_store.cache_clear()
    return task.circuit_store(str(tmp_path))


def _fake_result(program, sa_found, tf_found, fidelity_errors=0):
    def model(key, faults, found):
        sets = [set(found)] + [set() for _ in range(max(0, (len(program.static_vectors()) if key == 'sa'
                                                           else len(program.transition)) - 1))]
        return ps.ModelResult(key, {f: 'NC' for f in faults}, {f: f for f in faults}, sets,
                              {f: 'DT' if f in found else 'ND' for f in faults}, {f: 'NC' for f in faults})
    outputs = [v.outputs for _, v in program.static_vectors()]
    if fidelity_errors:
        outputs[0] = ('0' if outputs[0][0] == '1' else '1') + outputs[0][1:]
    return ps.ProgramResult(PORTS, program, outputs, model('sa', SA, sa_found), model('tf', TF, tf_found))


def test_program_rows_render_with_the_program_tool():
    row = _record()
    assert is_program_record(row)
    messages = ConversationExample.from_record(dict(row)).messages
    assert [m['role'] for m in messages] == ['system', 'user', 'assistant']
    call = messages[-1]['tool_calls'][0]['function']
    assert call['name'] == task.TOOL_NAME
    assert pf.parse_program(call['arguments']['program'], PORTS) == PROGRAM
    assert messages[-1]['content'].startswith('<think>I write pairs first.</think>')
    assert record_tools(row, True) == task.PROGRAM_TOOLS
    assert _format_sft_messages_record(dict(row), True)['tools'] == task.PROGRAM_TOOLS
    assert ConversationExample.prompt_messages_from_record(dict(row)) == messages[:2]


@pytest.mark.parametrize('text, error, called', [
    ('no call', 'no tool call', False),
    ('<tool_call>{"name": "fault_simulation_tool", "arguments": {}}</tool_call>', 'unknown tool', False),
    ('<tool_call>{"name": "fault_simulate_program", "arguments": {"doc_id": "1001_mux"}}</tool_call>',
     'no program argument', True),
    ('<tool_call>{"name": "fault_simulate_program", "arguments": {"program": {"stuck-at": {}}, '
     '"doc_id": "1001_mux"}}</tool_call>', 'missing', True),
    ('<tool_call>{"name": "fault_simulate_program", "arguments": {"program": {"stuck-at": {}, '
     '"transition": {}}, "doc_id": "other"}}</tool_call>', 'another netlist', True),
])
def test_completion_errors(text, error, called):
    parsed = task.parse_completion(text, PORTS, '1001_mux')
    assert parsed.program is None and error in parsed.error and parsed.called == called


def test_completion_json_and_granite_xml():
    json_call = pf.tool_call_text(PROGRAM, '1001_mux')
    assert task.parse_completion('<think>r</think>' + json_call, PORTS, '1001_mux').program == PROGRAM
    xml = ('<tool_call>\n<function=fault_simulate_program>\n<parameter=program>\n'
           + json.dumps(PROGRAM.to_json()) + '\n</parameter>\n<parameter=doc_id>\n1001_mux\n</parameter>\n'
           '</function>\n</tool_call>')
    assert task.parse_completion(xml, PORTS, '1001_mux').program == PROGRAM


def test_weights_are_fixed_so_coverage_is_monotone(store):
    circuit = store['1001_mux']
    short = _fake_result(PROGRAM, SA[:2], TF[:1])
    longer = _fake_result(PROGRAM + PROGRAM, SA[:3], TF[:2])
    for key in ('sa', 'tf'):
        assert circuit.weighted(getattr(longer, key), key) >= circuit.weighted(getattr(short, key), key)
    assert circuit.weighted(short.sa, 'sa') == pytest.approx(1.1 / 2.2)
    assert circuit.random_mean('sa', 4) == pytest.approx(0.5)
    assert circuit.random_weighted('tf', 2) == pytest.approx(0.0)


def test_reward_objectives_groups_and_invalid_floor(store, monkeypatch, tmp_path):
    monkeypatch.setenv('TMAX_PROGRAM_STAGE', 'compact')
    monkeypatch.setenv('TMAX_PROGRAM_EXCESS', '0.5')
    keys, weights = reward.program_objectives()
    assert keys == ('sa', 'tf', 'fidelity', 'format', 'lean', 'compact', 'excess')
    full = _fake_result(PROGRAM, SA, TF)
    half = _fake_result(PROGRAM, SA[:2], TF[:2])
    padded_program = PROGRAM + pf.Program((), PROGRAM.transition * 3)
    padded = _fake_result(padded_program, SA, TF)
    results = {PROGRAM.dumps(): None}
    outcomes = iter([full, padded, half])
    monkeypatch.setattr(task, 'simulate', lambda netlist, program, ports, cancel=None: next(outcomes))
    fn = reward.ProgramReward(str(tmp_path), push_dir=tmp_path / 'push', rounds=3)
    row = _record()
    columns = {k: [row[k]] * 4 for k in row}
    texts = [pf.tool_call_text(PROGRAM, '1001_mux'), pf.tool_call_text(padded_program, '1001_mux'),
             pf.tool_call_text(PROGRAM, '1001_mux'), 'no tool call']
    out = fn(['p'] * 4, texts, **columns)
    assert len({tuple(sorted(r)) for r in out}) == 1
    assert out[0]['sa'] == 1.0 and out[2]['sa'] < 1.0 and out[3]['format'] == 0.0
    # The full program is shortest among those at the best coverage.
    assert out[0]['compact'] > out[1]['compact']
    assert out[2]['compact'] == out[3]['compact'] == min(r['compact'] for r in out[:2])
    assert out[3]['lean'] <= min(r['lean'] for r in out[:3])
    assert math.isnan(out[3]['c_sa_logonly'])
    pushed = [json.loads(l) for l in (tmp_path / 'push' / 'rank0.jsonl').read_text().splitlines()]
    assert len(pushed) == 1 and pushed[0]['round'] == 1 and pushed[0]['row_kind'] == 'state'
    assert pf.parse_program(pushed[0]['program_before'], PORTS) == PROGRAM  # the worst valid sample
    assert 'Coverage history: round 0' in pushed[0]['user_content']


def test_grow_stage_has_no_length_objective(monkeypatch):
    monkeypatch.delenv('TMAX_PROGRAM_STAGE', raising=False)
    monkeypatch.delenv('TMAX_PROGRAM_EXCESS', raising=False)
    assert reward.program_objectives()[0] == ('sa', 'tf', 'fidelity', 'format', 'lean')
    monkeypatch.setenv('TMAX_REWARD_PROFILE', 'program')
    from atpgllm.llm.reward_funcs import active_reward_objectives
    assert active_reward_objectives()[0] == ('sa', 'tf', 'fidelity', 'format', 'lean')


def test_keep_rule_and_bands(store):
    circuit = store['1001_mux']
    weak, strong = _fake_result(PROGRAM, SA[:1], []), _fake_result(PROGRAM, SA, TF)
    assert episode.keep(weak, strong, circuit)
    assert not episode.keep(strong, strong, circuit)
    assert not episode.keep(weak, _fake_result(PROGRAM, SA, TF, fidelity_errors=1), circuit)
    long_strong = _fake_result(PROGRAM + PROGRAM, SA, TF)
    assert episode.keep(long_strong, strong, circuit, compact_stage=True)
    assert not episode.keep(strong, long_strong, circuit, compact_stage=True)
    assert [episode.band(m) for m in (0.1, 0.6, 0.95, 0.995, 1.0)] == [
        'easy', 'medium', 'hard', 'very_hard', 'random_never_detects']


def test_episodes_run_rounds_and_track_the_best(store, monkeypatch):
    results = iter([_fake_result(PROGRAM, SA[:2], TF[:1]), _fake_result(PROGRAM, SA, TF)])
    monkeypatch.setattr(task, 'simulate', lambda netlist, program, ports, cancel=None: next(results))
    calls = []

    class Tok:
        def apply_chat_template(self, messages, **kwargs):
            calls.append(messages[-1]['content'])
            return messages[-1]['content']

    replies = iter(['nothing', pf.tool_call_text(PROGRAM, '1001_mux'), pf.tool_call_text(PROGRAM, '1001_mux')])
    generate = lambda prompts, n: [[next(replies)] for _ in prompts]
    eps = episode.run_episodes([_record()], generate, Tok(), rounds=4, workers=1)
    attempts = eps[0].attempts
    assert [a.valid for a in attempts] == [False, True, True]   # stops once both coverages are 100%
    assert 'The last tool call was rejected: no tool call' in calls[1]
    assert 'Coverage history: round 1' in calls[2]
    assert eps[0].best is attempts[2]
    metrics = episode.episode_metrics(eps[0], store)
    assert metrics['best_pass'] and metrics['invalid'] == 1 and metrics['best_cycles'] == 3
    summary = episode.summarize([metrics])
    assert summary['pass_rate'] == 1.0 and summary['invalid_rate'] == pytest.approx(1 / 3)
    states = episode.select_states(eps)
    assert any(s['row_kind'] == 'state' for s in states)
    assert any(s['user_content'] == attempts[0].state['user_content'] for s in states)  # where the model failed


def test_own_reasoning():
    assert episode.own_reasoning('<think>because</think>\n<tool_call>{}</tool_call>') == 'because'
    assert episode.own_reasoning('plain <tool_call>{}</tool_call>') == 'plain'


def test_infrastructure_failure_marks_the_row_for_a_synchronized_abort(store, monkeypatch, tmp_path):
    def broken(netlist, program, ports, cancel=None):
        raise task.SimulationError('seat wait timed out')
    monkeypatch.setattr(task, 'simulate', broken)
    fn = reward.ProgramReward(str(tmp_path), rounds=3)
    row = _record()
    out = fn(['p', 'p'], [pf.tool_call_text(PROGRAM, '1001_mux'), 'nothing'], **{k: [row[k]] * 2 for k in row})
    assert out[0]['simulator_error_logonly'] == 1.0 and math.isnan(out[0]['sa'])
    assert out[1]['simulator_error_logonly'] == 0.0 and out[1]['format'] == 0.0


def test_unequal_groups_are_not_scored_against_each_other(store, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('TMAX_PROGRAM_STAGE', 'compact')
    monkeypatch.setattr(task, 'simulate', lambda netlist, program, ports, cancel=None: _fake_result(program, SA, TF))
    fn = reward.ProgramReward(str(tmp_path))
    row = _record()
    long_program = PROGRAM + PROGRAM
    texts = [pf.tool_call_text(PROGRAM, '1001_mux'), pf.tool_call_text(long_program, '1001_mux'),
             pf.tool_call_text(PROGRAM, '1001_mux')]
    out = fn(['a', 'a', 'b'], texts, **{k: [row[k]] * 3 for k in row})
    assert 'unequal groups' in capsys.readouterr().out
    # Each sample is its own group, so compact cannot rank the long program below the short one.
    assert out[1]['compact'] == pytest.approx(-math.log(long_program.cycles / 4))


def test_grow_bonus_is_capped_at_the_reference_length(store, monkeypatch, tmp_path):
    monkeypatch.delenv('TMAX_PROGRAM_STAGE', raising=False)
    monkeypatch.setenv('TMAX_PROGRAM_GROW_BONUS', '0.2')
    assert 'grow' in reward.program_objectives()[0]
    def useful_pairs(program, netlist=None):
        """Every pair detects its own transition fault, so no entry is redundant."""
        faults = [('str', f'n{k}') for k in range(len(program.transition))]
        r = _fake_result(program, SA, TF)
        r.tf = ps.ModelResult('tf', {f: 'NC' for f in faults}, {f: f for f in faults}, [{f} for f in faults],
                              {f: 'DT' for f in faults}, {f: 'DS' for f in faults})
        r.sa.detected_by = [set(SA)] + [set() for _ in range(len(program.static_vectors()) - 1)]
        return r
    monkeypatch.setattr(task, 'simulate', lambda netlist, program, ports, cancel=None: useful_pairs(program))
    fn = reward.ProgramReward(str(tmp_path))
    row = _record()
    small = pf.Program((), PROGRAM.transition)       # 2 useful cycles, L_ref is 4
    big = pf.Program((), PROGRAM.transition * 10)    # 20 useful cycles
    out = fn(['p', 'p'], [pf.tool_call_text(small, '1001_mux'), pf.tool_call_text(big, '1001_mux')],
             **{k: [row[k]] * 2 for k in row})
    assert out[0]['grow'] == pytest.approx(2 / 4) and out[1]['grow'] == pytest.approx(1.0)  # capped
    monkeypatch.setenv('TMAX_PROGRAM_STAGE', 'compact')
    assert 'grow' not in reward.program_objectives()[0]


def test_generation_seeds_every_request(monkeypatch):
    import sys
    import types
    seen = []

    class Params:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Out:
        def __init__(self, text):
            self.text = text

    class LLM:
        def __init__(self, **kw):
            pass

        def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=False):
            seen.extend(p.seed for p in sampling_params)
            return [types.SimpleNamespace(outputs=[Out(f'seed {p.seed}')]) for p in sampling_params]

    class Tok:
        eos_token_id, pad_token_id = 0, None

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

    vllm = types.ModuleType('vllm')
    vllm.LLM, vllm.SamplingParams = LLM, Params
    lora = types.ModuleType('vllm.lora.request')
    lora.LoRARequest = object
    monkeypatch.setitem(sys.modules, 'vllm', vllm)
    monkeypatch.setitem(sys.modules, 'vllm.lora', types.ModuleType('vllm.lora'))
    monkeypatch.setitem(sys.modules, 'vllm.lora.request', lora)
    star = types.ModuleType('rationalize')
    star.local_model = lambda name: name
    monkeypatch.setitem(sys.modules, 'rationalize', star)
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **k: Tok())
    sys.path.insert(0, 'scripts/program')
    import importlib
    generation = importlib.import_module('generation')
    generate, _, _ = generation.load_generator('base-model', temperature=0.7, seed=10)
    first = generate(['same'] * 3)
    second = generate(['same'] * 2)
    assert seen == [10, 11, 12, 13, 14]
    assert len({t[0] for t in first + second}) == 5


def test_trace_checker():
    from atpgllm.program import rationalize as rz
    prog = pf.Program((pf.Vector('100', '1'),), ((pf.Vector('0x0', '0'), pf.Vector('1x0', '1')),))
    target = _fake_result(prog, SA[:2], TF[:2])
    facts = rz.Facts(names={'sa0 i1', 'sa1 i1', 'sa0 o', 'sa1 o', 'str i1', 'stf i1', 'str o', 'stf o'},
                     state=None, target=target,
                     by_pair=[{target.fault_name(f) for f in target.tf.detected_by[0]
                               | target.sa.detected_by[0] | target.sa.detected_by[1]}], by_vector=[set()])
    good = 'Pair 0 should detect str i1 and stf i1. The new program should reach 50.0% transition coverage in 3 cycles.'
    assert rz.check_trace(good, facts) == []
    bad = ('Pair 0 detects sa0 o. The new program reaches 87.5% coverage. Pair 4 is new. '
           'It takes 9 cycles. It catches str zz.')
    found = rz.check_trace(bad, facts)
    assert any('claims pair 0 detects sa0 o' in v for v in found)
    assert any('states a simulation result of the new program' in v for v in found)
    assert any('87.5%' in v for v in found) and any('pair 4' in v for v in found)
    assert any('9 cycles' in v for v in found) and any('str zz' in v for v in found)
    assert rz.check_trace('<tool_call>{}</tool_call>', facts)
    assert rz.answer_text('<think>private</think>\n Answer.') == 'Answer.'
    assert rz.answer_text('<think>ran out of tokens while thinking') == ''
    harmony = '<|channel|>analysis<|message|>private<|end|><|start|>assistant<|channel|>final<|message|>Answer.<|return|>'
    assert rz.answer_text(harmony) == 'Answer.'
    assert rz.answer_text('<|channel|>analysis<|message|>still thinking') == ''
    # Trailing punctuation and plain words are not fault names; citing the hidden facts is a leak.
    assert rz.check_trace('Pair 0 should detect str i1. It targets stf faults on the mux.', facts) == []
    assert any('hidden facts' in v for v in rz.check_trace('The verified facts state 50.0% coverage.', facts))
    assert any('sequential' in v for v in rz.check_trace('T0 is applied before the first rising edge.', facts))
    # Net values claimed for one pair and frame are checked against the derivation.
    d = {'model': 'transition', 'net': 'i1', 't0': '0x0', 't1': '1x0', 't0_site': '0', 't1_site': '1',
         'driver_t0': None, 'driver_t1': None,
         'path': [{'out': 'o', 'good': '1', 'side': [('A1', 's', '0'), ('B2', 'n2', '1')]}]}
    facts.values = {('tf', 0): rz._entry_values(d, ('i1', 'i2', 's'))}
    assert rz.check_trace('In T1 of pair 0, s=0 and n2 is 1, so o should be 1.', facts) == []
    assert any('claims s=1 in pair 0 T1, but it is 0' in v
               for v in rz.check_trace('In T1 of pair 0, s=1 keeps the path open.', facts))
    assert rz.check_trace('Pair 0 should detect str i1, a slow rise.', facts) == []
    # The student sees only the netlist: an earlier program or a report is a leak; a hedged claim is a prediction.
    assert rz.check_trace('The program should reach 50.0% transition coverage.', facts) == []
    assert any('hidden facts' in v for v in rz.check_trace('The report shows 50.0% transition coverage.', facts))
    assert any('hidden facts' in v for v in rz.check_trace('The latest program has 2 pairs.', facts))


def test_reward_declares_its_gdpo_objectives(store, monkeypatch, tmp_path):
    monkeypatch.setenv('TMAX_PROGRAM_STAGE', 'compact')
    fn = reward.ProgramReward(str(tmp_path))
    keys, weights = reward.program_objectives()
    assert fn.gdpo_objective_keys == keys and list(fn.gdpo_objective_weights) == list(weights)
    from atpgllm.training.gdpo import reward_output_to_tensors, select_objective_columns
    import torch
    monkeypatch.setattr(task, 'simulate', lambda netlist, program, ports, cancel=None: _fake_result(program, SA, TF))
    row = _record()
    out = fn(['p', 'p'], [pf.tool_call_text(PROGRAM, '1001_mux'), 'no call'], **{k: [row[k]] * 2 for k in row})
    _, matrix, names = reward_output_to_tensors(out, torch.device('cpu'))
    assert select_objective_columns(matrix, names, fn.gdpo_objective_keys).shape == (2, len(keys))


def test_both_grpo_trainers_get_the_program_tool():
    """The trainers re-render reverted prompts with their tools (default: the v4 tool),
    so training_code must hand the program tool to both of them."""
    from pathlib import Path
    source = (Path(__file__).resolve().parents[2] / 'scripts' / 'train' / 'training_code.py').read_text()
    for trainer in ('trainer = trainer_class(', 'trainer = ToolCallingGRPOTrainer('):
        block = source[source.index(trainer):source.index(')\n', source.index(trainer))]
        assert 'tools=trainer_tools' in block and 'tool_functions=trainer_tool_functions' in block, trainer
