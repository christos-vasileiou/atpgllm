"""Unit tests for Track 1 Design E3: Continuous & Discrete CVAE Q-Former."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch_geometric.data import Batch

os.environ.setdefault("FAULT_SIM_BACKEND", "fast")

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_cvae import CVAEATPG
from atpgllm.graph.gen_dataset import GenProblemGraphs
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
    builder = GenProblemGraphs(circuits, gate_funcs, vocab)
    return vocab, prob, builder


def test_cvae_cont_and_disc_kl_annealing_and_sampling():
    vocab, prob, builder = _make_sample()
    g0 = builder.build(prob, pattern_index=0)
    g1 = builder.build(prob, pattern_index=1)
    batch = Batch.from_data_list([g0, g1])

    for mode in ("cont", "disc"):
        model = CVAEATPG(
            vocab, node_dim=64, q_hidden=64, q_layers=2, cvae_mode=mode, latent_dim=16, num_modes=8
        )
        # Step 0 should anneal beta to 0 -> kl loss == 0
        l0 = model.compute_losses(batch, step=0, kl_warmup=100, max_beta=0.5)
        assert float(l0["kl"].item()) == 0.0

        # Step 100 should apply full beta > 0
        l1 = model.compute_losses(batch, step=100, kl_warmup=100, max_beta=0.5)
        assert float(l1["kl"].item()) > 0.0
        total = l1["care"] + l1["value"] + l1["kl"] + 0.5 * (l1["sp"] + l1["path"] + l1["obs"])
        total.backward()
        assert torch.isfinite(total)

        vecs = model.sample_vectors(g0, prob["inputs"], num_samples=8, temperature=1.0)
        assert len(vecs) == 8
        for v in vecs:
            assert set(v.keys()) == set(prob["inputs"])
            assert all(val in (0, 1, "x") for val in v.values())
