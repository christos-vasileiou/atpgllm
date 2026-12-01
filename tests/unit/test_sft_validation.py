import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atpgllm.training.sft_validation import (
    check_sft_dataset, prepare_circuit_validation, sft_evaluation_config,
)


class FakeTokenizer:
    chat_template = None

    def apply_chat_template(self, messages, **kwargs):
        return ' '.join(m['content'] for m in messages)

    def __call__(self, text, **kwargs):
        return {'input_ids': [t.split() for t in text]} if isinstance(text, list) else {'input_ids': text.split()}


def write_validation(tmp_path):
    folder = tmp_path / 'validation'
    folder.mkdir()
    rows = []
    for circuit in ('one', 'two'):
        for i in range(3):
            rows.append(dict(circuit_id=circuit, netlist_id=circuit + '_netlist',
                             source_module_name=circuit, module_name=circuit,
                             netlist='BUF_X u0 (.A(a));\nBUF_X u1 (.A(a));\n',
                             system_content='system', user_content='user', reasoning_content='',
                             answer_content='answer', fault=f'sa0 n{i}', pattern_index=i,
                             input_vector='{}', expected_output='{}'))
    pq.write_table(pa.Table.from_pylist(rows), folder / 'data.parquet')
    return dict(seed=42, circuits=[dict(circuit_id=cid, split='validation') for cid in ('one', 'two')])


def test_validation_balances_circuits_and_is_deterministic(tmp_path):
    manifest = write_validation(tmp_path)
    kwargs = dict(sft_format='messages', max_prompt_length=100, max_model_len=100, per_circuit=2)
    a, report_a = prepare_circuit_validation(tmp_path, manifest, FakeTokenizer(), **kwargs)
    b, report_b = prepare_circuit_validation(tmp_path, manifest, FakeTokenizer(), **kwargs)
    assert a.to_list() == b.to_list()
    assert report_a == report_b
    assert len(a) == 4
    assert all(info['selected'] == 2 for info in report_a['circuits'].values())
    assert a.column_names == ['messages']


@pytest.mark.parametrize('max_prompt,max_length', [(1, 100), (100, 1)])
def test_validation_fails_only_when_every_circuit_is_skipped(tmp_path, max_prompt, max_length, capsys):
    manifest = write_validation(tmp_path)
    with pytest.raises(ValueError, match='all 2 validation circuits were skipped'):
        prepare_circuit_validation(tmp_path, manifest, FakeTokenizer(), sft_format='messages',
                                   max_prompt_length=max_prompt, max_model_len=max_length)
    assert capsys.readouterr().out.count('Skipping validation circuit') == 2


def test_unusable_circuit_is_skipped_and_logged(tmp_path, capsys):
    manifest = write_validation(tmp_path)
    folder = tmp_path / 'validation'
    rows = pq.read_table(folder / 'data.parquet').to_pylist()
    for row in rows:
        if row['circuit_id'] == 'two':
            row['user_content'] = 'user ' + 'long ' * 200
    pq.write_table(pa.Table.from_pylist(rows), folder / 'data.parquet')
    data, report = prepare_circuit_validation(tmp_path, manifest, FakeTokenizer(), sft_format='messages',
                                              max_prompt_length=100, max_model_len=1000, per_circuit=2)
    assert len(data) == 2 and set(report['circuits']) == {'one'}
    assert report['skipped_circuits']['two']['filtering'] == {'length': 3}
    log = capsys.readouterr().out
    assert 'Skipping validation circuit two' in log
    assert 'prompt reaches max_prompt_length (3 rows)' in log
    assert 'training data is unaffected' in log


def test_resume_requires_matching_repaired_dataset_provenance(tmp_path, monkeypatch):
    import atpgllm.training.sft_validation as module
    monkeypatch.setattr(module, 'audit_dataset', lambda _: {'verified': True})
    (tmp_path / 'split_manifest.json').write_text('{}')
    checkpoint = tmp_path / 'old_run' / 'checkpoint-10'
    checkpoint.mkdir(parents=True)
    with pytest.raises(ValueError, match='old SFT weights'):
        check_sft_dataset(tmp_path, checkpoint)
    _, fingerprint = check_sft_dataset(tmp_path)
    sidecar = checkpoint.parent / 'sft_data_manifest.json'
    sidecar.write_text(json.dumps({'dataset_sha256': 'different'}))
    with pytest.raises(ValueError, match='provenance'):
        check_sft_dataset(tmp_path, checkpoint)
    sidecar.write_text(json.dumps({'dataset_sha256': fingerprint}))
    assert check_sft_dataset(tmp_path, checkpoint)[1] == fingerprint


def test_sft_evaluation_selects_lowest_loss_at_matching_save_steps():
    config = sft_evaluation_config(10)
    assert config['eval_on_start']
    assert config['eval_steps'] == config['save_steps'] == 10
    assert config['load_best_model_at_end'] and not config['greater_is_better']
    with pytest.raises(ValueError):
        sft_evaluation_config(0)


def test_validation_pretokenizes_when_tool_vectors_mix_ints_and_dont_cares(tmp_path):
    class InklingLikeTokenizer:
        chat_template = (
            '<|message_model|><|content_thinking|><|content_invoke_tool_json|>'
            '<|end_message|><|content_model_end_sampling|>tool'
        )

        def apply_chat_template(self, messages, *, tokenize=False, return_dict=False,
                                return_assistant_tokens_mask=False, tools=None, **kwargs):
            parts = []
            mask = []
            for msg in messages:
                if msg.get('tool_calls'):
                    for call in msg['tool_calls']:
                        assert isinstance(call['function']['arguments'], dict)
                toks = f"{msg['role']} {msg.get('reasoning_content', '')} {msg.get('content', '')}".split()
                if msg.get('tool_calls'):
                    toks.append(json.dumps(msg['tool_calls'], sort_keys=True))
                parts.extend(toks)
                mask.extend([1 if msg['role'] == 'assistant' else 0] * len(toks))
            if tokenize:
                ids = list(range(1, len(parts) + 1))
                out = {'input_ids': ids}
                if return_assistant_tokens_mask:
                    out['assistant_masks'] = mask
                return out if return_dict else ids
            return ' '.join(parts)

        def __call__(self, text, **kwargs):
            return {'input_ids': [t.split() for t in text]} if isinstance(text, list) else {'input_ids': text.split()}

    folder = tmp_path / 'validation'
    folder.mkdir()
    rows = [
        dict(circuit_id='one', netlist_id='one_netlist', source_module_name='one', module_name='one',
             netlist='BUF_X u0 (.A(a));\nBUF_X u1 (.A(a));\n',
             system_content='system', user_content='user', reasoning_content='think',
             answer_content='answer', fault='sa0 n0', pattern_index=0,
             input_vector=json.dumps({'a': 1, 'b': 0}), expected_output=json.dumps({'y': 1})),
        dict(circuit_id='one', netlist_id='one_netlist', source_module_name='one', module_name='one',
             netlist='BUF_X u0 (.A(a));\nBUF_X u1 (.A(a));\n',
             system_content='system', user_content='user', reasoning_content='think',
             answer_content='answer', fault='sa0 n1', pattern_index=1,
             input_vector=json.dumps({'a': 1, 'b': 'x'}), expected_output=json.dumps({'y': 1})),
    ]
    pq.write_table(pa.Table.from_pylist(rows), folder / 'data.parquet')
    manifest = dict(seed=42, circuits=[dict(circuit_id='one', split='validation')])
    data, report = prepare_circuit_validation(
        tmp_path, manifest, InklingLikeTokenizer(),
        sft_format='messages', max_prompt_length=100, max_model_len=200, per_circuit=2,
    )
    assert len(data) == 2
    assert set(data.column_names) == {'input_ids', 'assistant_masks'}
    assert all(1 in row['assistant_masks'] and 0 in row['assistant_masks'] for row in data)
    assert report['circuits']['one']['selected'] == 2
