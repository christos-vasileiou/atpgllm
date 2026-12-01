"""eval_progress: one W&B point per evaluated checkpoint, built from the schedule's state.json."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'program'))
import eval_progress as evp  # noqa: E402

PLAN = {'sft': {'max_steps': 150}, 'rft': {'max_steps': 10}, 'gdpo': {'max_steps': 30},
        'eval': {'rounds': 1, 'split': 'validation'}, 'netlist_only': True}


def entry(name, ckpt, coverage, valid, improved, **extra):
    return {'name': name, 'checkpoint': ckpt, 'coverage': coverage, 'valid_episodes': valid, 'episodes': 178,
            'pass_rate': 0.08, 'coverage_valid': coverage * 178 / max(1, valid), 'cycles': 30.0,
            'improved': improved, **extra}


def state():
    return {'history': [
        entry('eval_sft_0', 'r/sft_0/checkpoint-150', 0.207, 50, True),
        entry('eval_sft_p1_r1', 'r/sft_p1_r1/checkpoint-10', 0.252, 60, True),
        entry('eval_rebase_32768', 'r/sft_p1_r1/checkpoint-10', 0.260, 59, False, max_tokens=32768,
              rebaseline_of={'coverage': 0.252}),
        entry('eval_sft_p1_r2', 'r/sft_p1_r2/checkpoint-10', 0.322, 76, True, max_tokens=32768),
        entry('eval_sft_p1_r3', 'r/sft_p1_r3/checkpoint-10', 0.288, 73, False, max_tokens=32768),
        entry('eval_gdpo_p2', 'r/gdpo_p2/out/checkpoint-30', 0.30, 70, False, max_tokens=32768),
    ]}


def test_kind_of_names():
    assert evp.kind_of('eval_sft_0') == ('sft', 0, 0)
    assert evp.kind_of('eval_sft_p1_r12') == ('rft', 1, 12)
    assert evp.kind_of('eval_gdpo_p4') == ('gdpo', 4, 0)
    assert evp.kind_of('eval_rebase_32768')[0] == 'rebase'


def test_points_order_ratio_best_and_steps(tmp_path):
    (tmp_path / 'eval_sft_p1_r2').mkdir()
    (tmp_path / 'eval_sft_p1_r2' / 'metrics.json').write_text(json.dumps(
        {'rounds_1': {'best_c_sa': 0.8, 'best_c_tf': 0.7}}))
    pts = evp.points(state(), PLAN, tmp_path)
    assert [p['name'] for p in pts] == [h['name'] for h in state()['history']]
    rows = [p['row'] for p in pts]
    assert [r['chain/eval_index'] for r in rows] == list(range(6))
    assert abs(rows[0]['eval/valid_ratio'] - 50 / 178) < 1e-12
    # best: sft 0.207, r1 0.252, the rebase replaces it (0.260), r2 0.322, r3 and GDPO keep 0.322
    assert [r['eval/best_coverage'] for r in rows] == [0.207, 0.252, 0.260, 0.322, 0.322, 0.322]
    assert [r['chain/train_steps'] for r in rows] == [150, 10, 10, 10, 10, 30]
    # the rebase keeps the phase and round of the checkpoint it re-measures
    assert (rows[2]['chain/phase'], rows[2]['chain/round']) == (1, 1)
    assert rows[0]['eval/max_tokens'] == 16384 and rows[3]['eval/max_tokens'] == 32768
    # per model halves come from the evaluation's metrics.json, scaled by the valid share
    assert abs(rows[3]['eval/coverage_stuck_at'] - 0.8 * 76 / 178) < 1e-12
    assert 'eval/coverage_stuck_at' not in rows[0]


def test_dry_run_counts_only_new(tmp_path):
    (tmp_path / 'state.json').write_text(json.dumps(state()))
    assert evp.sync(tmp_path, PLAN, dry_run=True) == 6
    (tmp_path / evp.MARKER).write_text(json.dumps({'run_id': 'x', 'logged': ['eval_sft_0', 'eval_sft_p1_r1']}))
    assert evp.sync(tmp_path, PLAN, dry_run=True) == 4
