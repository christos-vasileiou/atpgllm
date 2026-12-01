"""Unit tests for Track 2 Implicit Program Generators (I1 Hybrid, I2 Neural Memory, RL, I3 Sketch)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

os.environ.setdefault("FAULT_SIM_BACKEND", "fast")

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import build_program_sample
from atpgllm.graph.prog_hybrid import HybridProgramGenerator
from atpgllm.graph.prog_neural_mem import NeuralMemoryProgramGenerator
from atpgllm.graph.prog_rl import gdpo_group_advantages, gdpo_rl_step
from atpgllm.graph.prog_sketch import build_program_sketch, inject_graph_sketch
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


def _make_program_sample():
    from atpgllm.training.tools import simulation_model

    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    row = {
        "doc_id": "toy_mux",
        "netlist_key": "deadbeef",
        "netlist": SAMPLE_NETLIST,
        "scan_chain": "",
        "inputs": ["a", "b", "sel"],
        "outputs": ["y"],
        "ref_sa_cov": 1.0,
        "ref_tf_cov": 1.0,
        "ref_cycles": 6,
        "L_compact": 4,
        "entries": [
            {
                "step": 0,
                "entry": {"type": "tf", "v0": {"a": 0, "b": 0, "sel": 0}, "v1": {"a": 1, "b": 0, "sel": 0}},
                "uncovered_before": {"sa0": [0, 1, 2], "sa1": [0, 1, 2], "t01": [0, 1], "t10": [0, 1]},
                "cov_before": {"sa": 0.0, "tf": 0.0},
            },
            {
                "step": 1,
                "entry": {"type": "tf", "v0": {"a": 1, "b": 1, "sel": 1}, "v1": {"a": 0, "b": 0, "sel": 1}},
                "uncovered_before": {"sa0": [2], "sa1": [2], "t01": [2], "t10": [2]},
                "cov_before": {"sa": 0.5, "tf": 0.5},
            },
        ],
    }
    sample = build_program_sample(row, gate_funcs, vocab)
    assert sample is not None
    compiled = simulation_model(SAMPLE_NETLIST)
    return vocab, sample, compiled


def test_i1_hybrid_supervised_rollout_and_rl():
    vocab, sample, compiled = _make_program_sample()
    model = HybridProgramGenerator(vocab, node_dim=64, q_hidden=64, q_layers=2, num_queries=8)
    losses = model.compute_supervised_loss(sample, torch.device("cpu"))
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])

    entries = model.generate_program(sample, compiled, max_steps=4)
    assert len(entries) >= 1

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rl_stats = gdpo_rl_step(model, None, sample, compiled, opt, group_size=3, max_steps=3, kl_coef=0.05)
    assert rl_stats["mean_sa"] >= 0.0 and rl_stats["mean_cycles"] >= 0.0


def test_i2_neural_memory_fault_list_free_and_rl():
    vocab, sample, compiled = _make_program_sample()
    model = NeuralMemoryProgramGenerator(vocab, node_dim=64, q_hidden=64, q_layers=2, num_queries=8)
    losses = model.compute_supervised_loss(sample, compiled, torch.device("cpu"))
    assert float(losses["probe"].item()) > 0.0
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])

    # Inference runs with Good-Machine-only excitation (zero fault list!)
    entries = model.generate_program(sample, compiled, max_steps=4)
    assert len(entries) >= 1

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rl_stats = gdpo_rl_step(model, None, sample, compiled, opt, group_size=3, max_steps=3, kl_coef=0.05)
    assert rl_stats["mean_sa"] >= 0.0


def test_gdpo_advantages_and_i3_sketch():
    scores = [
        {"sa": 0.9, "tf": 0.9, "combined": 0.9, "cycles": 4.0, "lean": 0.0},
        {"sa": 0.9, "tf": 0.9, "combined": 0.9, "cycles": 10.0, "lean": -0.5},
        {"sa": 0.4, "tf": 0.4, "combined": 0.4, "cycles": 4.0, "lean": 0.0},
    ]
    adv, _ = gdpo_group_advantages(scores, L_compact=4)
    assert adv[0] > adv[1] and adv[0] > adv[2]

    _, sample, compiled = _make_program_sample()
    entries = [st["entry"] for st in sample.entries]
    sketch = build_program_sketch(sample, entries, compiled, top_k=2)
    assert "// graph program sketch" in sketch
    assert "// uncovered cones:" in sketch
    rec = inject_graph_sketch({"user_content": "Generate a test program."}, sketch)
    assert sketch in rec["user_content"]
