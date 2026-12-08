"""Unit tests for causal tool snapshots, excitation energy [0.75, 0.90], staged_v4, and turn-level GDPO."""

from __future__ import annotations

import json
import math
import pytest
import torch

from atpgllm.llm.propagation_signals import (
    ENERGY_ACT_FLOOR,
    ENERGY_ACT_HIGH,
    ENERGY_DETECTED,
    ENERGY_INVALID,
    ENERGY_UNACT_HIGH,
    ENERGY_UNACT_LOW,
    SignalGraph,
    causal_snapshot,
    d_frontier_blockers,
    excitation_proximity,
    signal_graph,
    state_energy,
)
from atpgllm.llm.reward_funcs import (
    CLAIM_HONEST_STOP,
    STAGED_V4_OBJECTIVE_KEYS,
    STEP_PENALTY_DUPLICATE,
    STEP_PENALTY_POST_DETECT,
    STEP_PENALTY_STAGNANT,
    TURN_REWARDS_KEY,
    active_reward_objectives,
    test_generation_grpo_reward as score_grpo_reward,
    train_scalar_from_reward_components,
)
from atpgllm.training.gdpo import (
    compute_gdpo_advantages,
    compute_turn_level_gdpo_advantages,
    expand_turn_advantages_to_tokens,
    reward_output_to_tensors,
    select_objective_columns,
)
from atpgllm.training.reward_function_factory import RewardFunctionFactory as RF
from atpgllm.training.simulator_provenance import runtime_provenance
from atpgllm.training.tool_feedback import (
    TOOL_VIEWS,
    output_pairs,
    read_snapshot,
    reading_correct,
    shown_snapshot,
)
from atpgllm.training.tools import observation, run_fault_simulation, simulation_model


NETLIST_AND2_OR2 = """module tiny(a, b, c, y);
input a, b, c;
output y;
wire n1;
AND2x2_ASAP7_75t_R U1 (.A(a), .B(b), .Y(n1));
OR2x2_ASAP7_75t_R U2 (.A(n1), .B(c), .Y(y));
endmodule"""

NETLIST_AND4_INV = """module chain(a, b, c, d, s, y);
input a, b, c, d, s;
output y;
wire n1, n2, n3, n4;
AND2x2_ASAP7_75t_R U1 (.A(a), .B(b), .Y(n1));
AND2x2_ASAP7_75t_R U2 (.A(c), .B(d), .Y(n2));
AND2x2_ASAP7_75t_R U3 (.A(n1), .B(n2), .Y(n3));
INVx1_ASAP7_75t_R U4 (.A(n3), .Y(n4));
AND2x2_ASAP7_75t_R U5 (.A(n4), .B(s), .Y(y));
endmodule"""


class _SyntheticAnd4Netlist:
    """Minimal compiled netlist with a single 4-input AND gate feeding a 2-input OR PO."""

    def __init__(self):
        # LUT index: bit0=A, bit1=B, bit2=C, bit3=D -> 1 only at index 15
        and4_lut = [1 if i == 15 else 0 for i in range(16)]
        or2_lut = [0, 1, 1, 1]
        self.output_nets = ["y"]
        self.input_nets = ["a", "b", "c", "d", "s"]
        self.instructions = [
            ("gate", "f", and4_lut, ["A", "B", "C", "D"], {"A": "a", "B": "b", "C": "c", "D": "d"}, []),
            ("gate", "y", or2_lut, ["A", "B"], {"A": "f", "B": "s"}, []),
        ]


def test_excitation_proximity_and4_and_regime_gaps():
    graph = SignalGraph(_SyntheticAnd4Netlist(), ["y"])

    # sa0 f needs f=1, so all 4 inputs of AND4 must be 1.
    cases = [
        ({"a": 0, "b": 0, "c": 0, "d": 0, "f": 0, "s": 0, "y": 0}, 0.00, 0.9000),
        ({"a": 1, "b": 0, "c": 0, "d": 0, "f": 0, "s": 0, "y": 0}, 0.25, 0.8625),
        ({"a": 1, "b": 1, "c": 0, "d": 0, "f": 0, "s": 0, "y": 0}, 0.50, 0.8250),
        ({"a": 1, "b": 1, "c": 1, "d": 0, "f": 0, "s": 0, "y": 0}, 0.75, 0.7875),
        # Don't-care x counts as mismatch, never free proximity.
        ({"a": 1, "b": 1, "c": 1, "d": "x", "f": "x", "s": 0, "y": "x"}, 0.75, 0.7875),
    ]
    for good, exp_prox, exp_energy in cases:
        prox = excitation_proximity(graph, good, "f", stuck_at=0)
        assert prox["proximity"] == pytest.approx(exp_prox)
        info = state_energy(graph, good, good, "f", stuck_at=0, activated=False, detected=False)
        assert ENERGY_UNACT_LOW <= info["energy"] <= ENERGY_UNACT_HIGH
        assert info["energy"] == pytest.approx(exp_energy)

    # Activated but blocked (s=1 blocks OR2): strictly below 0.70 and >= 0.35.
    good_blk = {"a": 1, "b": 1, "c": 1, "d": 1, "f": 1, "s": 1, "y": 1}
    bad_blk = {"a": 1, "b": 1, "c": 1, "d": 1, "f": 0, "s": 1, "y": 1}
    e_blk = state_energy(graph, good_blk, bad_blk, "f", stuck_at=0, activated=True, detected=False)
    assert ENERGY_ACT_FLOOR <= e_blk["energy"] <= ENERGY_ACT_HIGH
    assert e_blk["energy"] < ENERGY_UNACT_LOW

    # Detected: exact 0.0, strictly below ENERGY_ACT_FLOOR.
    good_det = {"a": 1, "b": 1, "c": 1, "d": 1, "f": 1, "s": 0, "y": 1}
    bad_det = {"a": 1, "b": 1, "c": 1, "d": 1, "f": 0, "s": 0, "y": 0}
    e_det = state_energy(graph, good_det, bad_det, "f", stuck_at=0, activated=True, detected=True)
    assert e_det["energy"] == ENERGY_DETECTED
    assert ENERGY_INVALID > ENERGY_UNACT_HIGH > ENERGY_UNACT_LOW > ENERGY_ACT_HIGH > ENERGY_ACT_FLOOR > ENERGY_DETECTED


def test_inverter_chain_resolution_and_pi_fault():
    model = simulation_model(NETLIST_AND4_INV)
    graph = signal_graph(model)
    assert graph is not None

    # Fault sa1 n4 needs n4=0 -> INV flips polarity -> needs n3=1 -> AND2(n1, n2)=1.
    target_net, target_need, idx = graph.resolve_driver("n4", 0)
    assert target_net == "n3"
    assert target_need == 1
    assert idx is not None

    # n1=1, n2=0 -> 1 of 2 inputs satisfied -> proximity 0.5 -> E = 0.825.
    good = {"a": 1, "b": 1, "c": 1, "d": 0, "s": 1, "n1": 1, "n2": 0, "n3": 0, "n4": 1, "y": 1}
    prox = excitation_proximity(graph, good, "n4", stuck_at=1)
    assert prox["proximity"] == pytest.approx(0.5)
    assert prox["fix_candidates"] == [{"n2": 1}]

    # Primary input fault (no driver): proximity 0.0, fix_candidates points to PI itself.
    pi_prox = excitation_proximity(graph, good, "a", stuck_at=1)
    assert pi_prox["driver"] is None
    assert pi_prox["proximity"] == 0.0
    assert pi_prox["fix_candidates"] == [{"a": 0}]


def test_causal_tool_view_all_three_regimes():
    assert "causal" in TOOL_VIEWS
    model = simulation_model(NETLIST_AND2_OR2)

    # 1. Unactivated: a=0, b=1, c=1 -> n1=0 (need 1 for sa0 n1).
    snap_unact = run_fault_simulation({"a": 0, "b": 1, "c": 1}, {"y": 1}, "sa0 n1", model=model)
    obs_unact = json.loads(observation(snap_unact, "sa0 n1", view="causal", outputs=["y"], model=model))
    assert set(obs_unact["Good Machine"]) == {"n1", "y"}
    assert obs_unact["Causal"]["status"] == "unactivated"
    assert obs_unact["Causal"]["fault"] == {"net": "n1", "good": 0, "need": 1}
    assert obs_unact["Causal"]["driver"]["min_flips"] == 1
    assert obs_unact["Causal"]["driver"]["fix_candidates"] == [{"a": 1}]
    # Backward compatible with existing snapshot readers.
    assert read_snapshot(json.dumps(obs_unact), "sa0 n1", ["y"]).activated is False
    assert output_pairs(obs_unact, ["y"]) == "Primary outputs, Good/Bad: y 1/1."

    # 2. Activated and blocked: a=1, b=1, c=1 -> n1=1/0, blocked at U2 by c=1 (needs c=0).
    snap_blk = run_fault_simulation({"a": 1, "b": 1, "c": 1}, {"y": 1}, "sa0 n1", model=model)
    obs_blk = json.loads(observation(snap_blk, "sa0 n1", view="causal", outputs=["y"], model=model))
    assert obs_blk["Causal"]["status"] == "blocked"
    assert len(obs_blk["Causal"]["d_frontier"]) == 1
    gate = obs_blk["Causal"]["d_frontier"][0]
    assert gate["out"] == "y"
    assert gate["dist_to_po"] == 0
    assert gate["d_inputs"] == {"n1": "1/0"}
    assert gate["blocking_sides"] == {"c": {"cur": 1, "need": 0}}
    assert read_snapshot(json.dumps(obs_blk), "sa0 n1", ["y"]).activated is True
    assert read_snapshot(json.dumps(obs_blk), "sa0 n1", ["y"]).detected is False

    # 3. Detected: a=1, b=1, c=0 -> y=1/0.
    snap_det = run_fault_simulation({"a": 1, "b": 1, "c": 0}, {"y": 1}, "sa0 n1", model=model)
    obs_det = json.loads(observation(snap_det, "sa0 n1", view="causal", outputs=["y"], model=model))
    assert obs_det["Causal"] == {"status": "detected", "diff_pos": ["y"]}
    assert read_snapshot(json.dumps(obs_det), "sa0 n1", ["y"]).detected is True


def test_reading_pairs_bypass_closed():
    good, bad = {"y0": 1, "y1": 0}, {"y0": 0, "y1": 0}
    # Malformed Primary outputs header fails even when require_pairs=False.
    malformed = "Primary outputs, Good/Bad: not_valid_pairs. The Good and Bad Machine differ at 1 primary output: y0."
    assert reading_correct(malformed, good, bad, detected=True, require_pairs=False) is False

    # Omitting pairs succeeds when require_pairs=False (v2/v3 compatibility), fails when True (v4).
    no_pairs = "The Good and Bad Machine differ at 1 primary output: y0."
    assert reading_correct(no_pairs, good, bad, detected=True, require_pairs=False) is True
    assert reading_correct(no_pairs, good, bad, detected=True, require_pairs=True, output_nets=["y0", "y1"]) is False

    # Partial pairs fail when output_nets requires all POs.
    partial = "Primary outputs, Good/Bad: y0 1/0. The Good and Bad Machine differ at 1 primary output: y0."
    assert reading_correct(partial, good, bad, detected=True, require_pairs=True, output_nets=["y0", "y1"]) is False

    # Complete, accurate pairs pass.
    complete = "Primary outputs, Good/Bad: y0 1/0, y1 0/0. The Good and Bad Machine differ at 1 primary output: y0."
    assert reading_correct(complete, good, bad, detected=True, require_pairs=True, output_nets=["y0", "y1"]) is True


def _make_trace(model, vectors, turn_texts, *, view="causal"):
    """Build a ToolTrace dict matching the trainer's recorded calls and turns."""
    calls = []
    for vec in vectors:
        snap = run_fault_simulation(vec, {"y": 0}, "sa0 n1", model=model)
        result = observation(snap, "sa0 n1", view=view, outputs=["y"], model=model)
        calls.append({
            "name": "fault_simulation_tool",
            "arguments": {"input_vector": vec, "output_vector": {"y": 0}, "fault": "sa0 n1", "doc_id": "d1"},
            "result": result,
        })
    return {"turns": turn_texts, "calls": calls}


def _score_v4(model, traces, completions=None):
    from fault_sim import resolve_fault_sim_runner
    from atpgllm.training.tools import _gates

    prompt = "Target fault sa0 n1 in module tiny."
    n = len(traces)
    if completions is None:
        completions = [t["turns"][-1] for t in traces]
    return score_grpo_reward(
        [prompt] * n,
        completions,
        netlists=[model] * n,
        fault=["sa0 n1"] * n,
        tool_trace=traces,
        fault_fn=RF.fault_fn,
        simulation_fn=RF.simulation_fn,
        input_vector_fn=RF.input_vector_fn,
        expected_output_fn=RF.expected_output_fn,
        detected_faults_fn=RF.detected_faults_fn,
        lib_gate_funcs=_gates(),
        fault_sim=resolve_fault_sim_runner(),
    )


def test_staged_v4_reward_profile_and_exploits(monkeypatch):
    monkeypatch.setenv("TMAX_REWARD_PROFILE", "staged_v4")
    monkeypatch.setenv("FAULT_SIM_BACKEND", "fast")
    keys, weights = active_reward_objectives()
    assert keys == STAGED_V4_OBJECTIVE_KEYS
    assert len(keys) == len(weights)
    prov = runtime_provenance()
    assert prov["reward_contract"] == "atpg-rewards-staged-v4"
    assert prov["profile"] == "staged_v4"

    model = simulation_model(NETLIST_AND2_OR2)
    final_det = (
        '<think>Primary outputs, Good/Bad: y 1/0. The Good and Bad Machine differ at 1 primary output: y.</think>\n'
        'INPUT_VECTOR: "a: 1, b: 1, c: 0"\nEXPECTED_OUTPUT: "y: 1"\nDETECTED_FAULTS: "sa0 n1"'
    )
    final_honest = (
        '<think>Primary outputs, Good/Bad: y 1/1. The Good and Bad Machine agree on every primary output, so this pattern does not detect sa0 n1.</think>\n'
        'NOT_DETECTED: "sa0 n1"'
    )
    call_turn = "<think>Check vector.</think>"
    read_miss_call = "<think>Primary outputs, Good/Bad: y 1/1. The Good and Bad Machine agree on every primary output, so this pattern does not detect sa0 n1.</think>"

    # 1. Fast 2-call solve (unact a=0,b=1,c=1 -> det a=1,b=1,c=0) using causal (non-full) view!
    t_fast = _make_trace(model, [{"a": 0, "b": 1, "c": 1}, {"a": 1, "b": 1, "c": 0}],
                         [call_turn, read_miss_call, final_det], view="causal")
    # 2. Sandbagged 2-call solve (worse Call 1 a=0,b=0,c=1 -> det a=1,b=1,c=0)
    t_sandbag = _make_trace(model, [{"a": 0, "b": 0, "c": 1}, {"a": 1, "b": 1, "c": 0}],
                            [call_turn, read_miss_call, final_det], view="causal")
    # 3. Duplicate + post-detect extra call
    t_dup_extra = _make_trace(
        model,
        [{"a": 0, "b": 1, "c": 1}, {"a": 0, "b": 1, "c": 1}, {"a": 1, "b": 1, "c": 0}, {"a": 1, "b": 1, "c": 0}],
        [call_turn, read_miss_call, read_miss_call, final_det, final_det],
        view="causal",
    )
    # 4. 0-call honest stop (lazy refusal)
    t_zero = {"turns": [final_honest], "calls": []}
    # 5. 1-call honest stop
    t_one = _make_trace(model, [{"a": 0, "b": 0, "c": 1}], [call_turn, final_honest], view="causal")
    # 6. 4-unique-call honest stop (full effort ceiling)
    t_four = _make_trace(
        model,
        [{"a": 0, "b": 0, "c": 1}, {"a": 1, "b": 0, "c": 1}, {"a": 0, "b": 1, "c": 1}, {"a": 1, "b": 1, "c": 1}],
        [call_turn, read_miss_call, read_miss_call, read_miss_call, final_honest],
        view="causal",
    )
    # 7. 8-call solve (7 misses + solve on call 8) must still outscore best non-detecting episode
    t_eight = _make_trace(
        model,
        [{"a": 0, "b": 0, "c": 1}] * 7 + [{"a": 1, "b": 1, "c": 0}],
        [call_turn] + [read_miss_call] * 7 + [final_det],
        view="causal",
    )

    rows = _score_v4(model, [t_fast, t_sandbag, t_dup_extra, t_zero, t_one, t_four, t_eight])
    r_fast, r_sandbag, r_dup, r_zero, r_one, r_four, r_eight = rows

    # Anti-sandbagging: fast Call 1 (q=0.5, E=0.825) beats sandbag Call 1 (q=0.0, E=0.90).
    assert r_fast["energy_descent"] > r_sandbag["energy_descent"]
    assert r_fast["detection"] == 1.0
    assert r_fast["reading"] == 1.0
    assert r_fast[TURN_REWARDS_KEY]["energies"][0] == pytest.approx(0.825)
    assert r_sandbag[TURN_REWARDS_KEY]["energies"][0] == pytest.approx(0.900)
    assert r_fast[TURN_REWARDS_KEY]["tool_steps"][1] == pytest.approx(1.0)
    assert r_sandbag[TURN_REWARDS_KEY]["tool_steps"][1] == pytest.approx(1.0)

    # Duplicate and post-detection extra call penalties.
    assert r_dup[TURN_REWARDS_KEY]["tool_steps"][1] == STEP_PENALTY_DUPLICATE
    assert r_dup[TURN_REWARDS_KEY]["tool_steps"][3] == STEP_PENALTY_POST_DETECT

    # Effort-scaled honest stop: 0 calls -> 0.0 (and no free format=1.0), 1 call -> 0.0625, 4 unique -> 0.25.
    assert r_zero["claim"] == 0.0
    assert r_zero["format"] < 1.0
    assert r_one["claim"] == pytest.approx(CLAIM_HONEST_STOP * 0.25)
    assert r_four["claim"] == pytest.approx(CLAIM_HONEST_STOP)
    assert r_four["unique_valid_calls_logonly"] == 4.0

    # 8-call detection strictly beats best non-detecting energy descent (<= 0.65).
    assert r_eight["detection"] == 1.0
    assert r_eight["energy_descent"] > 0.65
    assert r_eight["energy_descent"] > r_four["energy_descent"]

    # Scalar fallback and GDPO tensor conversion cleanly ignore _turn_rewards.
    assert math.isfinite(train_scalar_from_reward_components(r_fast))
    scalars, comp_mat, comp_keys = reward_output_to_tensors(rows, device=torch.device("cpu"))
    assert TURN_REWARDS_KEY not in comp_keys
    assert torch.isfinite(scalars).all()
    assert comp_mat.shape[0] == len(rows)


def test_turn_level_gdpo_matches_examples_1_and_2():
    # Example 1: Mixed group (A fast solve, B dup+reg+solve, C sandbag+solve, D partial+honest)
    gamma = 0.95
    ex1_rollouts = [
        ([0.55, 0.00],             [False, False],              1.00),
        ([0.55, 0.55, 0.85, 0.00], [False, True, False, False], 1.00),
        ([0.90, 0.00],             [False, False],              1.00),
        ([0.825, 0.60, 0.45],      [False, False, False],       0.1875),
    ]
    obj_rows_1 = []
    turn_rows_1 = []
    for es, dups, r_fin in ex1_rollouts:
        e_min, re, steps = 1.0, 0.0, []
        for t, (e, is_dup) in enumerate(zip(es, dups)):
            new_min = min(e_min, e)
            abs_drop = e_min - new_min
            re += (gamma ** t) * abs_drop
            if is_dup:
                s_t = STEP_PENALTY_DUPLICATE
            elif abs_drop <= 0.0:
                s_t = STEP_PENALTY_STAGNANT
            else:
                s_t = abs_drop / e_min
            steps.append(s_t)
            e_min = new_min
        obj_rows_1.append([re, 1.0 if e_min == 0.0 else 0.0, r_fin])
        turn_rows_1.append({"tool_steps": steps, "final_claim": r_fin})

    obj_keys = ("energy_descent", "detection", "claim")
    obj_weights = (1.0, 1.0, 0.5)
    gdpo1 = compute_gdpo_advantages(torch.tensor(obj_rows_1, dtype=torch.float32), 4, obj_weights)
    turn1 = compute_turn_level_gdpo_advantages(gdpo1, turn_rows_1, 4, obj_keys)

    # Rollout A (fast solve): all positive
    assert turn1.tool_advantages[0][0] == pytest.approx(0.312, abs=2e-3)
    assert turn1.tool_advantages[0][1] == pytest.approx(0.982, abs=2e-3)
    assert turn1.final_advantages[0] == pytest.approx(0.521, abs=2e-3)
    # Rollout B (dup + regression + solve): Turn 0 & 3 positive, Turn 1 (dup) & 2 (reg) NEGATIVE!
    assert turn1.tool_advantages[1][0] == pytest.approx(0.265, abs=2e-3)
    assert turn1.tool_advantages[1][1] == pytest.approx(-0.405, abs=2e-3)
    assert turn1.tool_advantages[1][2] == pytest.approx(-0.307, abs=2e-3)
    assert turn1.tool_advantages[1][3] == pytest.approx(0.934, abs=2e-3)
    # Rollout C (sandbagger): Turn 0 NEGATIVE, Turn 1 below Rollout A!
    assert turn1.tool_advantages[2][0] == pytest.approx(-0.130, abs=2e-3)
    assert turn1.tool_advantages[2][1] == pytest.approx(0.965, abs=2e-3)
    assert turn1.tool_advantages[2][1] < turn1.tool_advantages[0][1]
    # Rollout D (honest fail): all negative
    assert all(a < 0 for a in turn1.tool_advantages[3])

    # Example 2: All-fail hard fault group
    ex2_rollouts = [
        ([0.825, 0.60, 0.45, 0.40], [False, False, False, False],  0.25),
        ([0.60,  0.60, 0.60],       [False, True,  True],         -1.00),
        ([0.90],                    [False],                       0.0625),
        ([0.90,  0.825, 0.7875],    [False, False, False],         0.00),
    ]
    obj_rows_2, turn_rows_2 = [], []
    for es, dups, r_fin in ex2_rollouts:
        e_min, re, steps = 1.0, 0.0, []
        for t, (e, is_dup) in enumerate(zip(es, dups)):
            new_min = min(e_min, e)
            abs_drop = e_min - new_min
            re += (gamma ** t) * abs_drop
            s_t = STEP_PENALTY_DUPLICATE if is_dup else (STEP_PENALTY_STAGNANT if abs_drop <= 0.0 else abs_drop / e_min)
            steps.append(s_t)
            e_min = new_min
        obj_rows_2.append([re, 0.0, r_fin])
        turn_rows_2.append({"tool_steps": steps, "final_claim": r_fin})

    gdpo2 = compute_gdpo_advantages(torch.tensor(obj_rows_2, dtype=torch.float32), 4, obj_weights)
    turn2 = compute_turn_level_gdpo_advantages(gdpo2, turn_rows_2, 4, obj_keys)

    # E1: steady progress -> all 4 tool turns + honest stop strongly positive
    assert all(a > 0.65 for a in turn2.tool_advantages[0])
    assert turn2.final_advantages[0] == pytest.approx(1.108, abs=2e-3)
    # E2: salvages Turn 0 activation (+0.766) while crushing duplicates (-0.895) and false claim (-0.895)!
    assert turn2.tool_advantages[1][0] == pytest.approx(0.766, abs=2e-3)
    assert turn2.tool_advantages[1][1] == pytest.approx(-0.895, abs=2e-3)
    assert turn2.tool_advantages[1][2] == pytest.approx(-0.895, abs=2e-3)
    assert turn2.final_advantages[1] == pytest.approx(-0.895, abs=2e-3)
    # E3: 1-call lazy honest stop is negative on BOTH turns!
    assert turn2.tool_advantages[2][0] == pytest.approx(-0.464, abs=2e-3)
    assert turn2.final_advantages[2] == pytest.approx(-0.184, abs=2e-3)


def test_expand_turn_advantages_to_tokens_explicit_and_inferred():
    tool_advs = [[0.3, -0.4], []]
    final_advs = [0.5, -0.2]
    # Seq 0: turn0 (2 toks), tool (2 toks), turn1 (2 toks), tool (1 tok), final (2 toks), pad (1 tok)
    # Seq 1: 0 tool calls -> final (3 toks), pad (7 toks)
    comp_mask = torch.tensor([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.long)
    tool_mask = torch.tensor([
        [1, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ], dtype=torch.long)
    turn_ids = [
        [0, 0, -1, -1, 1, 1, -1, 2, 2],
        [0, 0, 0],
    ]
    expected = torch.tensor([
        [0.3, 0.3, 0.0, 0.0, -0.4, -0.4, 0.0, 0.5, 0.5, 0.0],
        [-0.2, -0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)

    out_explicit = expand_turn_advantages_to_tokens(tool_advs, final_advs, comp_mask, tool_mask, turn_ids=turn_ids)
    out_inferred = expand_turn_advantages_to_tokens(tool_advs, final_advs, comp_mask, tool_mask, turn_ids=None)
    assert torch.allclose(out_explicit, expected)
    assert torch.allclose(out_inferred, expected)


def test_trl_compute_loss_accepts_2d_turn_advantages():
    """Verify TRL's GRPOTrainer._compute_loss handles (B, L) advantages for token & sequence IS."""
    from collections import defaultdict
    from types import SimpleNamespace
    from trl.trainer.grpo_trainer import GRPOTrainer

    B, P, L = 2, 3, 6
    comp_mask = torch.ones((B, L), dtype=torch.long)
    tool_mask = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 0, 1, 1, 0, 1]], dtype=torch.long)
    advantages_2d = torch.tensor([
        [0.5, 0.5, 0.0, -0.4, -0.4, -0.4],
        [-0.3, 0.0, 0.8, 0.8, 0.0, 0.2],
    ], dtype=torch.float32)

    for is_level in ("token", "sequence"):
        logps = torch.full((B, L), -1.0, requires_grad=True)
        entropies = torch.full((B, L), 0.5)
        old_logps = torch.full((B, L), -1.1)
        dummy = SimpleNamespace(
            tools=["tool"],
            beta=0.0,
            loss_type="dapo",
            importance_sampling_level=is_level,
            epsilon_low=0.2,
            epsilon_high=0.28,
            top_entropy_quantile=1.0,
            use_vllm=False,
            vllm_importance_sampling_correction=False,
            model=SimpleNamespace(training=True),
            _metrics={"train": defaultdict(list)},
            accelerator=SimpleNamespace(gather=lambda x: x, num_processes=1),
            _get_per_token_logps_and_entropies=lambda *a, **kw: (logps, entropies),
            args=SimpleNamespace(
                mask_truncated_completions=False,
                delta=None,
                use_bias_correction_kl=False,
            ),
        )
        inputs = {
            "prompt_ids": torch.ones((B, P), dtype=torch.long),
            "prompt_mask": torch.ones((B, P), dtype=torch.long),
            "completion_ids": torch.ones((B, L), dtype=torch.long),
            "completion_mask": comp_mask,
            "tool_mask": tool_mask,
            "old_per_token_logps": old_logps,
            "ref_per_token_logps": None,
            "advantages": advantages_2d,
            "num_items_in_batch": (comp_mask * tool_mask).sum().float(),
        }
        loss = GRPOTrainer._compute_loss(dummy, dummy.model, inputs)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert logps.grad is not None
        # Tool tokens (tool_mask == 0) must receive zero gradient!
        assert (logps.grad[tool_mask == 0] == 0).all()
        if is_level == "token":
            # Turn 0 (+0.5) and Turn 1 (-0.4) of Seq 0 must have OPPOSITE gradient signs!
            assert logps.grad[0, 0].item() * logps.grad[0, 3].item() < 0


def test_dual_adapter_trainer_turn_gdpo_handoff():
    """Verify DualAdapterGRPOTrainer._calculate_rewards wires _turn_rewards into 2D advantages."""
    from types import SimpleNamespace
    from atpgllm.training.dual_adapter_grpo_trainer import DualAdapterGRPOTrainer

    def fake_reward(prompts, completions, **kwargs):
        return [
            {
                "energy_descent": 0.9725,
                "detection": 1.0,
                "claim": 1.0,
                "fidelity": 1.0,
                "format": 1.0,
                "reading": 1.0,
                TURN_REWARDS_KEY: {"tool_steps": [0.45, 1.0], "final_claim": 1.0, "has_final_turn": True},
            },
            {
                "energy_descent": 0.9216,
                "detection": 1.0,
                "claim": 1.0,
                "fidelity": 1.0,
                "format": 1.0,
                "reading": 1.0,
                TURN_REWARDS_KEY: {"tool_steps": [0.45, -0.10, -0.02, 1.0], "final_claim": 1.0, "has_final_turn": True},
            },
        ]

    fake_reward.gdpo_objective_keys = STAGED_V4_OBJECTIVE_KEYS
    fake_reward.gdpo_objective_weights = (1.0, 1.0, 0.5, 0.2, 0.05, 0.3)

    class _DummyTokenizer:
        def batch_decode(self, ids_list, skip_special_tokens=True):
            return ["c0", "c1"]

    trainer = DualAdapterGRPOTrainer.__new__(DualAdapterGRPOTrainer)
    trainer.accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=0,
        num_processes=1,
        is_main_process=True,
        gather=lambda x: x,
    )
    trainer.args = SimpleNamespace(report_to=[])
    trainer.reward_funcs = [fake_reward]
    trainer.reward_processing_classes = [None]
    trainer.reward_func_names = ["atpg"]
    trainer.processing_class = _DummyTokenizer()
    trainer.tools = ["tool"]
    trainer.chat_template_kwargs = {}
    trainer.print = False
    trainer.state = SimpleNamespace(global_step=0)
    trainer.model = SimpleNamespace(training=True)
    trainer.scale_rewards = False
    trainer.num_generations = 2
    trainer.num_generations_eval = 2
    trainer._metrics = {"train": {}, "eval": {}}
    trainer._prompts_per_effective_batch = 1
    trainer._netlist_seen = set()
    trainer._eff_batch_netlist_window = []

    inputs = [
        {"prompt": "p", "turn_ids": [0, 0, -1, 1, 1, -1, 2, 2]},
        {"prompt": "p", "turn_ids": [0, -1, 1, -1, 2, -1, 3, -1, 4]},
    ]
    trainer._calculate_rewards(inputs, ["p", "p"], ["c0", "c1"], [[1] * 8, [1] * 9])
    pending = getattr(trainer, "_pending_turn_gdpo_local", None)
    assert pending is not None
    local_tool_advs, local_final_advs, local_turn_ids = pending
    assert len(local_tool_advs) == 2
    assert len(local_tool_advs[1]) == 4
    # Duplicate turn (index 1) of seq 1 must be strictly lower than good turn 0 and solving turn 3!
    assert local_tool_advs[1][1] < local_tool_advs[1][0]
    assert local_tool_advs[1][1] < local_tool_advs[1][3]
    assert local_turn_ids == [inputs[0]["turn_ids"], inputs[1]["turn_ids"]]

    comp_mask = torch.tensor([[1] * 8 + [0], [1] * 9], dtype=torch.long)
    tool_mask = torch.tensor(
        [[1, 1, 0, 1, 1, 0, 1, 1, 1], [1, 0, 1, 0, 1, 0, 1, 0, 1]], dtype=torch.long
    )
    adv_2d = expand_turn_advantages_to_tokens(
        local_tool_advs, local_final_advs, comp_mask, tool_mask, turn_ids=local_turn_ids
    )
    assert adv_2d.shape == (2, 9)
    assert adv_2d[1, 2].item() == pytest.approx(local_tool_advs[1][1])
    assert adv_2d[1, 1].item() == 0.0
    assert adv_2d[0, 8].item() == 0.0


def test_causal_reading_sentence_and_mix_in_fraction_one():
    from atpgllm.training.dataset_utils import mix_in_examples
    from atpgllm.training.tool_feedback import causal_reading_sentence

    model = simulation_model(NETLIST_AND2_OR2)
    snap_unact = run_fault_simulation({"a": 0, "b": 1, "c": 1}, {"y": 1}, "sa0 n1", model=model)
    c_unact = observation(snap_unact, "sa0 n1", view="causal", outputs=["y"], model=model)
    s_unact = causal_reading_sentence(c_unact)
    assert "Causal status is unactivated" in s_unact and "fix_candidates" in s_unact

    snap_blk = run_fault_simulation({"a": 1, "b": 1, "c": 1}, {"y": 1}, "sa0 n1", model=model)
    c_blk = observation(snap_blk, "sa0 n1", view="causal", outputs=["y"], model=model)
    s_blk = causal_reading_sentence(c_blk)
    assert "Causal status is blocked" in s_blk and "blocking_sides" in s_blk and "dist_to_po=0" in s_blk

    snap_det = run_fault_simulation({"a": 1, "b": 1, "c": 0}, {"y": 1}, "sa0 n1", model=model)
    c_det = observation(snap_det, "sa0 n1", view="causal", outputs=["y"], model=model)
    s_det = causal_reading_sentence(c_det)
    assert "Causal status is detected" in s_det and "diff_pos y" in s_det

    # Non-causal snapshot returns empty string.
    po_only = observation(snap_det, "sa0 n1", view="po_fault", outputs=["y"], model=model)
    assert causal_reading_sentence(po_only) == ""

    # mix_in_examples supports fraction=1.0 purely from curated extra examples.
    extra = [{"id": 1}, {"id": 2}]
    stream = iter(mix_in_examples([], extra, fraction=1.0, seed=7))
    batch = [next(stream) for _ in range(4)]
    assert {row["id"] for row in batch} == {1, 2}


def test_build_causal_sft_quotas_and_pools(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "retry"))
    import build_causal_sft as bcs

    weights = bcs.parse_weights("easy=0.08,medium=0.12,hard=0.22,very_hard=0.26,random_never_detects=0.32")
    quotas = bcs.allocate_quotas(960, weights)
    assert sum(quotas.values()) == 960
    assert quotas == {"easy": 77, "medium": 115, "hard": 211, "very_hard": 250, "random_never_detects": 307}

    # Build a tiny synthetic round_1/gen directory with kept, missed-repairable, and 4-call-stop slots.
    model = simulation_model(NETLIST_AND2_OR2)
    user_msg = (
        f"Target sa0 n1.\nDocument: {json.dumps({'doc_id': 'd1', 'netlist': NETLIST_AND2_OR2})}\n"
    )
    prompt_msgs = [{"role": "system", "content": "ATPG assistant."}, {"role": "user", "content": user_msg}]

    def _call_msg(vec, out_vec, reason):
        return {
            "role": "assistant",
            "content": "",
            "reasoning_content": reason,
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "fault_simulation_tool",
                    "arguments": {"input_vector": vec, "output_vector": out_vec, "fault": "sa0 n1", "doc_id": "d1"},
                },
            }],
        }

    snap_miss = run_fault_simulation({"a": 0, "b": 1, "c": 1}, {"y": 1}, "sa0 n1", model=model)[["Good Machine", "Bad Machine"]].to_json()
    snap_det = run_fault_simulation({"a": 1, "b": 1, "c": 0}, {"y": 1}, "sa0 n1", model=model)[["Good Machine", "Bad Machine"]].to_json()

    gen_dir = tmp_path / "round_1" / "gen"
    gen_dir.mkdir(parents=True)
    # 1 detected slot + 1 missed 1-call slot (repairable via RepairSearch) + 1 missed 4-unique-call slot (honest stop)
    slot_det = {
        "problem": ["d1", "sa0 n1"], "difficulty": "hard", "hint_mode": "none", "status": "FINAL",
        "fault": "sa0 n1", "facts": {"detected": True}, "reward_components": {"detection": 1.0},
        "prompt_messages": prompt_msgs,
        "messages": [
            *prompt_msgs,
            _call_msg({"a": 1, "b": 1, "c": 0}, {"y": 1}, "Activate n1 and propagate through U2."),
            {"role": "tool", "name": "fault_simulation_tool", "content": snap_det},
            {"role": "assistant", "content": 'To sum up, the vectors are:\nINPUT_VECTOR: "a: 1, b: 1, c: 0"\nEXPECTED_OUTPUT: "y: 1"\nDETECTED_FAULTS: "sa0 n1"',
             "reasoning_content": "y differs 1/0."},
        ],
    }
    slot_miss = {
        "problem": ["d1", "sa0 n1"], "difficulty": "hard", "hint_mode": "none", "status": "FINAL",
        "fault": "sa0 n1", "facts": {"detected": False}, "reward_components": {"detection": 0.0},
        "seed": 1, "completion_slot": 0, "prompt_messages": prompt_msgs,
        "messages": [
            *prompt_msgs,
            _call_msg({"a": 0, "b": 1, "c": 1}, {"y": 1}, "Try a=0, b=1, c=1."),
            {"role": "tool", "name": "fault_simulation_tool", "content": snap_miss},
            {"role": "assistant", "content": 'NOT_DETECTED: "sa0 n1"'},
        ],
    }
    miss_vecs = [{"a": 0, "b": 0, "c": 1}, {"a": 1, "b": 0, "c": 1}, {"a": 0, "b": 1, "c": 1}, {"a": 1, "b": 1, "c": 1}]
    stop_msgs = list(prompt_msgs)
    for v in miss_vecs:
        stop_msgs.append(_call_msg(v, {"y": 1}, "Try vector."))
        stop_msgs.append({"role": "tool", "name": "fault_simulation_tool", "content": snap_miss})
    slot_stop = {
        "problem": ["d2", "sa0 n1"], "difficulty": "hard", "hint_mode": "none", "status": "EXHAUSTED",
        "fault": "sa0 n1", "facts": {"detected": False}, "reward_components": {"detection": 0.0},
        "seed": 2, "completion_slot": 1, "prompt_messages": prompt_msgs,
        "messages": stop_msgs,
    }
    with open(gen_dir / "slots.shard0.jsonl", "w") as f:
        for s in (slot_det, slot_miss, slot_stop):
            f.write(json.dumps(s) + "\n")

    out_dir = tmp_path / "out"
    bcs.main([
        "--rft_dir", str(tmp_path),
        "--out", str(out_dir),
        "--target_total", "3",
        "--weights", "hard=1.0",
        "--retry_share", "0.34",
        "--stop_max_share", "0.34",
        "--tokenizer", "",
        "--workers", "1",
        "--seed", "42",
    ])
    rows = [json.loads(line) for line in open(out_dir / "causal_sft.jsonl")]
    assert len(rows) == 3
    pools = {r["causal_meta"]["pool"] for r in rows}
    assert pools == {"kept", "retry", "stop"}
    # Every tool message in every example must contain the Causal JSON block!
    for r in rows:
        tool_msgs = [m for m in r["messages"] if m["role"] == "tool"]
        assert tool_msgs
        for tm in tool_msgs:
            payload = json.loads(tm["content"])
            assert "Causal" in payload and "status" in payload["Causal"]
        asst_msgs = [m for m in r["messages"] if m["role"] == "assistant"]
        assert "Causal status is " in asst_msgs[-1]["content"]

    # sft_problems.parquet must match scripts/star/rationalize.py:problem_keys schema.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "star"))
    from rationalize import problem_keys
    excluded = problem_keys([str(out_dir / "sft_problems.parquet")])
    assert excluded == {("d1", "sa0 n1"), ("d2", "sa0 n1")}
