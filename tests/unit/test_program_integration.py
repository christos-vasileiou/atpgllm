"""Program task end to end on TetraMAX, with a scripted generator instead of a model.

Opt in: RUN_TETRAMAX_TESTS=1, paired with the data_preprocessing branch, on a host
with the v4 source netlists. Builds a one-circuit dataset (1001_mux), then runs the
reward, episodes, evaluation metrics, an RFT round's rows and a phase dataset.
"""
import json
import os
from pathlib import Path
import sys

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('RUN_TETRAMAX_TESTS') != '1',
                                reason='Requires an explicitly authorized licensed TetraMAX run')

from atpgllm.program import episode as ep, reward, task  # noqa: E402

M = Path(__file__).resolve().parents[3]
V4 = M / 'data/freeset/dataset.freeset.asap7sc7p5t_28.rvt.tt.v4'
SRC = M / 'data/freeset/v4_source'
NETLIST_ONLY = {}   # built dataset -> its netlist-only conversion


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    if not (V4 / 'split_manifest.json').exists():
        pytest.skip('v4 dataset not on this host')
    import program_dataset
    out = tmp_path_factory.mktemp('program_ds')
    assert program_dataset.main(['build', '--v4', str(V4), '--netlists', str(SRC / 'netlists'), '--stil', str(SRC / 'out'),
                                 '--out', str(out), '--workers', '1', '--only', '1001_mux',
                                 '--counts', 'truncated=1', 'random_start=1']) == 0
    assert program_dataset.main(['assemble', '--out', str(out)]) == 0
    netlist = tmp_path_factory.mktemp('program_ds_netlist')
    assert program_dataset.main(['netlist-only', '--source', str(out), '--out', str(netlist), '--workers', '1']) == 0
    NETLIST_ONLY[str(out)] = netlist
    task.circuit_store.cache_clear()
    return out


def _rows(dataset, split='train'):
    import pyarrow.parquet as pq
    return [r for f in sorted((dataset / split).glob('*.parquet')) for r in pq.read_table(f).to_pylist()]


class Tok:
    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]['content']


def test_reward_scores_dataset_targets(dataset, monkeypatch, tmp_path):
    monkeypatch.delenv('TMAX_PROGRAM_STAGE', raising=False)
    rows = [r for r in _rows(dataset) if r['row_kind'] in ('direct', 'random_start')]
    fn = reward.ProgramReward(str(dataset), push_dir=tmp_path / 'push')
    for row in rows:
        columns = {k: [row[k]] * 3 for k in row}
        state = ep.state_program(row)
        weak = task.pf.tool_call_text(state if state.entries else task.pf.EMPTY, row['doc_id'])
        out = fn(['p'] * 3, [row['answer_content'], weak, 'garbage'], **columns)
        target, before, invalid = out
        assert target['format'] == 1.0 and target['fidelity'] == 1.0 and target['lean'] == 0.0
        assert target['c_sa_logonly'] == row['c_sa_after'] and target['c_tf_logonly'] == row['c_tf_after']
        assert target['sa'] >= before['sa'] and target['tf'] >= before['tf']
        assert invalid['format'] == 0.0 and invalid['sa'] == 0.0
    pushed = (tmp_path / 'push' / 'rank0.jsonl').read_text().splitlines()
    assert pushed and all(json.loads(p)['row_kind'] == 'state' for p in pushed)


def test_scripted_episodes_rft_rows_and_phase_dataset(dataset, tmp_path):
    store = task.circuit_store(str(dataset))
    start = [r for r in _rows(dataset) if r['row_kind'] == 'direct'][0]
    circuit = store[start['doc_id']]
    reference = task.pf.parse_program(circuit.data['reference'], task.ports_of(start))
    replies = iter([task.pf.tool_call_text(task.pf.Program((), reference.transition[:2]), start['doc_id']),
                    task.pf.tool_call_text(reference, start['doc_id'])])
    eps = ep.run_episodes([start], lambda prompts, n: [[next(replies)] for _ in prompts], Tok(), rounds=3, workers=4)
    assert [a.valid for a in eps[0].attempts] == [True, True] and eps[0].best.result.c_tf == 1.0
    assert 'Coverage history: round 0' in eps[0].attempts[1].state['user_content']
    metrics = ep.summarize([ep.episode_metrics(eps[0], store)])
    assert metrics['pass_rate'] == 1.0
    states = ep.select_states(eps)
    row = ep.imitation_row(states[0], store=store)
    assert row['row_kind'] == 'rft_imitation' and row['c_tf_after'] == 1.0 and row['fidelity_after'] == 1.0
    selves = ep.self_rows(states[0], [task.pf.tool_call_text(reference, start['doc_id'])], circuit)
    assert len(selves) == 1 and selves[0]['row_kind'] == 'rft_self'
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'program'))
    from rft_round import write_dataset
    import build_phase_dataset
    rft = tmp_path / 'rft'
    write_dataset(rft, dataset, [row] + selves, {'rft': {'test': True}})
    (rft / 'states.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in states))
    build_phase_dataset.main(['--base', str(dataset), '--states', str(rft / 'states.jsonl'), '--out', str(tmp_path / 'phase')])
    phase = _rows(tmp_path / 'phase')
    assert any(r['row_kind'] == 'state' for r in phase) and (tmp_path / 'phase' / 'circuits').is_dir()
    from atpgllm.training.conversation import ConversationExample
    messages = ConversationExample.from_record(dict(_rows(rft)[0])).messages
    assert messages[-1]['tool_calls'][0]['function']['name'] == task.TOOL_NAME


def test_templates_pass_the_trace_checker_and_teacher_fallback(dataset):
    from atpgllm.program import rationalize as rz
    netlist = NETLIST_ONLY[str(dataset)]
    store = task.circuit_store(str(netlist))
    rows = [r for r in _rows(netlist) + _rows(netlist, 'validation') + _rows(netlist, 'test') if r.get('program_after')]
    assert rows and all('Latest program' not in r['user_content'] for r in rows)
    assert all(r['derivation'] != '[]' for r in rows)   # every netlist-only row derives its entries
    for row in rows:
        assert rz.check_trace(row['reasoning_content'], rz.facts(row, store)) == [], row['row_kind']
    # A teacher that copies the facts is kept; one that invents a coverage falls back after one retry.
    answers = iter([[f"<think>x</think>{rows[0]['reasoning_content']}"], ['It should reach 12.3% coverage.'],
                    ['It reached 45.6%, the simulation shows.']])
    out, stats = rz.rationalize_rows(rows[:2], lambda prompts, n: [next(answers) for _ in prompts], Tok(), store=store)
    assert [r['reasoning_source'] for r in out] == ['teacher', 'template']
    assert out[1]['reasoning_content'] == rows[1]['reasoning_content'] and stats['fallback_rate'] == 0.5


def test_star_order_on_tetramax(dataset):
    """Unhinted success on TetraMAX keeps the solver's program; a wrong value or a hint leak escalates."""
    from atpgllm.program import star
    netlist = NETLIST_ONLY[str(dataset)]
    store = task.circuit_store(str(netlist))
    circuits = star.circuits_of(_rows(netlist))
    ref = circuits[0]['reference']
    answer = lambda reasoning: ('<|channel|>final<|message|>' + reasoning + '\n```json\n' + ref['program_after']
                                + '\n```<|return|>')
    leak = answer('As given, ' + ref['reasoning_content'])
    good = answer(ref['reasoning_content'])
    answers = iter([[leak], [good]])
    accepted, slots, stats = star.escalate(circuits[:1], lambda prompts, n: [next(answers) for _ in prompts],
                                           lambda m: m[-1]['content'], store, modes=('none', 'targets'), samples=1,
                                           workers=1, log=lambda m: None)
    (row,) = accepted[ref['doc_id']]
    assert slots[0]['reason'] == 'reasoning fails the trace checker'
    assert row['reasoning_source'] == 'teacher_hinted_targets' and row['c_sa_after'] == ref['c_sa_after']
    assert 'hint' not in row['user_content'].lower() and row['program_before'] == ''
    assert json.loads(row['derivation']) and stats['modes']['targets']['solved'] == 1
