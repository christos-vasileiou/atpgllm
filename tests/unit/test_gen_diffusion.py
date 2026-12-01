"""Unit tests for Track 1 Design E1: Masked Diffusion / E1-Prop + E-Seq."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch_geometric.data import Batch

os.environ.setdefault("FAULT_SIM_BACKEND", "fast")

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import GenProblemGraphs
from atpgllm.graph.gen_diffusion import (
    MaskedDiffusionATPG,
    attach_prop_conditioning,
    sample_diffusion_mask,
)
from atpgllm.graph.temporal_sweep import TransitionPairGenerator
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


def _make_sample():
    gate_funcs = json.loads(Path(DEFAULT_SIM_CONFIG).read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    circuits = {"k1": {"netlist_key": "k1", "netlist": SAMPLE_NETLIST, "scan_chain": "", "circuit_kind": "combinational"}}
    prob = {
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
    builder = GenProblemGraphs(circuits, gate_funcs, vocab, use_prop=True)
    return vocab, prob, builder


def test_diffusion_masking_prop_and_grad():
    vocab, prob, builder = _make_sample()
    g0 = builder.build(prob, pattern_index=0)
    g1 = builder.build(prob, pattern_index=1)
    batch = Batch.from_data_list([g0, g1])

    masked_pi, assign = sample_diffusion_mask(batch, empty_prob=0.0)
    assert masked_pi.dtype == torch.bool
    assert assign.shape == (batch.num_nodes, 3)
    # Masked PI nodes must have [0, 0, 0] assignment
    assert torch.all(assign[masked_pi] == 0.0)

    # E1-Prop fills non-PI nodes with 3-valued Good Machine propagation
    compiled = {"k1": builder.compiled_netlist("k1")}
    parsed = {"k1": builder.base_graph("k1")[0]}
    assign_prop = attach_prop_conditioning([g0, g1], masked_pi, assign, batch.batch, compiled, parsed)
    assert torch.all(assign_prop[masked_pi] == 0.0)
    non_pi = ~batch.pi_node_mask.bool()
    assert torch.allclose(assign_prop[non_pi].sum(dim=-1), torch.ones(int(non_pi.sum())))

    model = MaskedDiffusionATPG(vocab, node_dim=64, q_hidden=64, q_layers=2, prop_cond=True)
    losses = model.compute_losses(batch, masked_pi=masked_pi, assign_feats=assign_prop)
    total = losses["denoise"] + 0.5 * (losses["sp"] + losses["path"] + losses["obs"])
    total.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # K-step parallel unmasking produces 4 valid dicts
    vecs = model.sample_vectors(
        g0, prob["inputs"], num_samples=4, steps=2, temperature=0.8,
        compiled=compiled["k1"], parsed=parsed["k1"],
    )
    assert len(vecs) == 4
    for v in vecs:
        assert set(v.keys()) == set(prob["inputs"])
        assert all(val in (0, 1, "x") for val in v.values())


def test_temporal_sweep_transition_pair_generator():
    vocab, prob, builder = _make_sample()
    g0 = builder.build(prob, pattern_index=0)
    g1 = builder.build(prob, pattern_index=1)
    batch = Batch.from_data_list([g0, g1])
    model = TransitionPairGenerator(vocab, node_dim=64, q_hidden=64, q_layers=2)
    out = model.compute_loss(batch, batch.pattern_class, batch.pattern_class)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])

    pairs = model.sample_pairs(g0, prob["inputs"], num_samples=4, steps=2)
    assert len(pairs) == 4
    for v0, v1 in pairs:
        assert set(v0.keys()) == set(prob["inputs"])
        assert set(v1.keys()) == set(prob["inputs"])
