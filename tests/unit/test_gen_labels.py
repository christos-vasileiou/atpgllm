"""Unit tests for Phase 0 generative dataset builders and 3-valued fast simulator."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest
import torch

os.environ.setdefault("FAULT_SIM_BACKEND", "fast")

from atpgllm.graph.gen_dataset import (
    GenProblemGraphs,
    fast_detect_pair_sa_tf,
    node_to_net_map,
    node_values_from_machine,
    pattern_dict_to_tensors,
    propagate_3valued,
)
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.netlist_parser import parse_netlist
from atpgllm.graph.scripts.build_gen_labels import (
    _ProblemAccumulator,
    check_split_leakage,
    compute_mode_disagreement,
    extract_minimal_care,
)
from atpgllm.graph.scripts.build_program_graph_dataset import greedy_canonical_order
from atpgllm.training._paths import DEFAULT_SIM_CONFIG

SAMPLE_NETLIST = """
module toy_mux (a, b, sel, y);
  input a, b, sel;
  output y;
  wire n1, n2, n3;
  INVx1_ASAP7_75t_R U1 (.A(sel), .Y(n1));
  AND2x2_ASAP7_75t_R U2 (.A(a), .B(n1), .Y(n2));
  AND2x2_ASAP7_75t_R U3 (.A(b), .B(sel), .Y(n3));
  OR2x2_ASAP7_75t_R U4 (.A(n2), .B(n3), .Y(y));
endmodule
"""


def _gate_funcs():
    return json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]


def test_individual_patterns_and_mode_disagreement():
    row1 = {
        "circuit_id": "c1",
        "netlist_id": "n1",
        "difficulty": "medium",
        "input_vector": json.dumps({"a": 1, "b": "x", "sel": 0}),
        "expected_output": json.dumps({"y": 1}),
        "fault_propagation_gates": "U2,U4",
        "fault_propagation_nets": "n2,y",
    }
    row2 = {
        "circuit_id": "c1",
        "netlist_id": "n1",
        "difficulty": "medium",
        "input_vector": json.dumps({"a": 0, "b": 1, "sel": 1}),
        "expected_output": json.dumps({"y": 1}),
        "fault_propagation_gates": "U3,U4",
        "fault_propagation_nets": "n3,y",
    }
    # Duplicate of row1 should be deduplicated in pattern_list
    row3 = dict(row1)

    acc = _ProblemAccumulator("deadbeef", "sa0 y", row1)
    for r in (row1, row2, row3):
        acc.add(r, max_patterns=16)

    rec = acc.to_record()
    assert rec["patterns"] == 3
    assert rec["unique_patterns"] == 2
    assert len(rec["pattern_list"]) == 2
    # Both `a` (1 vs 0) and `sel` (0 vs 1) disagree across valid patterns -> 2
    assert rec["mode_disagreement"] == 2
    assert compute_mode_disagreement(rec["pattern_list"]) == 2
    assert extract_minimal_care({"a": "1", "b": "x", "sel": 0}) == {"a": 1, "sel": 0}


def test_split_leakage_detector():
    clean = check_split_leakage({"train": {"a", "b"}, "validation": {"c"}, "test": {"d"}})
    assert all(v == 0 for v in clean.values())
    dirty = check_split_leakage({"train": {"a", "b"}, "validation": {"b", "c"}})
    assert dirty["train_vs_validation"] == 1


def test_3valued_propagation_and_sa_tf_detection():
    from atpgllm.training.tools import simulation_model

    gate_funcs = _gate_funcs()
    compiled = simulation_model(SAMPLE_NETLIST)
    parsed = parse_netlist(SAMPLE_NETLIST, gate_funcs)

    # With sel=0, a=1, b=x: n1=1, n2=1, n3=0 (AND with sel=0 absorbs x!), y=1
    gm = propagate_3valued(compiled, {"a": 1, "b": "x", "sel": 0})
    assert gm["n1"] == 1
    assert gm["n2"] == 1
    assert gm["n3"] == 0
    assert gm["y"] == 1

    # With a=x, b=x, sel=0: n1=1, n2=x, n3=0, y=x
    gm_x = propagate_3valued(compiled, {"a": "x", "b": "x", "sel": 0})
    assert gm_x["n3"] == 0
    assert gm_x["y"] == "x"

    node_vals = node_values_from_machine(parsed, gm)
    assert node_vals.shape == (len(parsed.gates), 3)
    assert torch.allclose(node_vals.sum(dim=-1), torch.ones(len(parsed.gates)))

    # Transition pair T0=(a=0,b=0,sel=0) -> T1=(a=1,b=0,sel=0) should detect str (t01) on a, n2, y
    cand_nets = sorted(parsed.net_drivers.keys())
    det = fast_detect_pair_sa_tf(
        compiled, cand_nets, ["y"],
        {"a": 0, "b": 0, "sel": 0},
        {"a": 1, "b": 0, "sel": 0},
    )
    assert "y" in det["sa0"]
    assert "a" in det["t01"]
    assert "y" in det["t01"]


def test_gen_problem_graphs_samples_individual_patterns():
    gate_funcs = _gate_funcs()
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    circuits = {
        "k1": {
            "netlist_key": "k1",
            "netlist": SAMPLE_NETLIST,
            "scan_chain": "",
            "circuit_kind": "combinational",
        }
    }
    problem = {
        "netlist_key": "k1",
        "fault": "sa0 y",
        "patterns": 2,
        "inputs": ["a", "b", "sel"],
        "outputs": ["y"],
        "care_freq": {"a": 0.5, "b": 0.5, "sel": 1.0},
        "one_freq": {"a": 1.0, "b": 1.0, "sel": 0.5},
        "path_freq": {"U2": 0.5, "U3": 0.5, "U4": 1.0},
        "obs_freq": {"y": 1.0},
        "pattern_list": [
            {"care": {"a": 1, "sel": 0}, "obs": ["y"], "path": ["U2", "U4"]},
            {"care": {"b": 1, "sel": 1}, "obs": ["y"], "path": ["U3", "U4"]},
        ],
        "example_input_vector": json.dumps({"a": 1, "b": "x", "sel": 0}),
        "example_expected_output": json.dumps({"y": 1}),
    }
    builder = GenProblemGraphs(circuits, gate_funcs, vocab, compute_hops=True)
    g0 = builder.build(problem, pattern_index=0)
    g1 = builder.build(problem, pattern_index=1)
    assert g0 is not None and g1 is not None
    idx = {name: i for i, name in enumerate(g0.node_names)}
    assert int(g0.pattern_class[idx["a"]]) == 1 and int(g0.pattern_class[idx["b"]]) == 2
    assert int(g1.pattern_class[idx["b"]]) == 1 and int(g1.pattern_class[idx["a"]]) == 2
    assert g0.fault_hops.shape[0] == g0.num_nodes
    assert g0.local_feats.shape == (g0.num_nodes, 6)


def test_greedy_canonical_order_places_highest_gain_first():
    entries = [
        {"type": "sa", "v0": {"a": 0}, "v1": None},
        {"type": "sa", "v0": {"a": 1}, "v1": None},
    ]
    detections = [
        {"sa0": {"n1"}, "sa1": set(), "t01": set(), "t10": set()},
        {"sa0": {"n1", "n2"}, "sa1": {"n3"}, "t01": set(), "t10": set()},
    ]
    steps, _ = greedy_canonical_order(entries, detections, ["n1", "n2", "n3"], {"n1": 0, "n2": 1, "n3": 2})
    assert len(steps) == 1  # entry 1 strictly dominates entry 0 so entry 0 has 0 marginal gain!
    assert steps[0]["entry"] == entries[1]
    assert steps[0]["marginal_gain"] == 3
