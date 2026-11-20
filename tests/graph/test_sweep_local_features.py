"""Arm A-local (user go 2026-11-20): arm A with arm S's six size-free features.

The diagnostic splits A's lead over S-W on v5 into its features (depth divided by
the circuit's maximum depth, port position divided by the port count) and its
fault-aware sweep over the whole circuit. Only the node features change."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.scripts.train_retest import ProblemGraphs, build_model_from_args
from atpgllm.graph.size.trunk import NUM_LOCAL_FEATURES, local_features
from atpgllm.graph.sweep_encoder import SweepEncoder
from atpgllm.training._paths import DEFAULT_SIM_CONFIG

REPO = Path(__file__).resolve().parents[2]
V4_LABELS = REPO.parent / "data" / "freeset" / "retest_labels_v4"
GATE_FUNCS = json.loads(Path(DEFAULT_SIM_CONFIG).read_text())["gate_funcs"]
VOCAB = GateAttributeVocab(GATE_FUNCS, state_cells=True)
ARGS = {"node_dim": 32, "gin_layers": 2, "q_hidden": 32, "slots": 2, "q_layers": 2,
        "encoder": "sweep", "sweep_heads": 2}


@pytest.fixture(scope="module")
def graph():
    if not V4_LABELS.exists():
        pytest.skip("v4 labels absent")
    key = "a5a1438bd2762122"
    circuits = {}
    for line in open(V4_LABELS / "circuits_validation.jsonl"):
        if key in line:
            c = json.loads(line)
            circuits[c["netlist_key"]] = c
    problem = next(json.loads(line) for line in open(V4_LABELS / "problems_validation.jsonl")
                   if key in line and '"sa0 n15"' in line)
    return ProblemGraphs(circuits, GATE_FUNCS, VOCAB).build(problem)


def test_local_features_flag_is_off_for_old_checkpoints():
    assert build_model_from_args(VOCAB, ARGS).encoder.local_features is False
    assert build_model_from_args(VOCAB, {**ARGS, "local_features": True}).encoder.local_features is True


def test_node_features_are_the_size_arm_features(graph):
    enc = SweepEncoder(VOCAB, node_dim=32, heads=2, local_features=True)
    b = Batch.from_data_list([graph])
    level, rlevel = enc.levels(b)
    got = enc.node_features(b, level, rlevel)
    is_po = b.po_node_mask.bool()
    is_pi = ~b.gate_node_mask.bool() & ~is_po
    want = local_features(b.edge_index, int(b.num_nodes), level, rlevel, is_pi, is_po)
    assert got.shape[1] == NUM_LOCAL_FEATURES and torch.equal(got, want)
    assert not torch.equal(SweepEncoder(VOCAB, node_dim=32, heads=2).node_features(b, level, rlevel), want)


def test_local_encoder_ignores_the_r3s_features(graph):
    b = Batch.from_data_list([graph])
    scrambled = b.clone()
    scrambled.structural_feats = torch.rand_like(b.structural_feats)
    torch.manual_seed(0)
    local = SweepEncoder(VOCAB, node_dim=32, heads=2, local_features=True).eval()
    torch.manual_seed(0)
    plain = SweepEncoder(VOCAB, node_dim=32, heads=2).eval()
    with torch.no_grad():
        assert torch.allclose(local(b)["node_embs"], local(scrambled)["node_embs"])
        assert not torch.allclose(plain(b)["node_embs"], plain(scrambled)["node_embs"])


@pytest.mark.skipif(not V4_LABELS.exists(), reason="v4 labels absent")
def test_train_two_steps_with_local_features(tmp_path):
    out = tmp_path / "alocal"
    cmd = [sys.executable, "-m", "atpgllm.graph.scripts.train_retest", "--labels", str(V4_LABELS),
           "--train-split", "validation", "--eval-split", "validation", "--max-train", "16", "--max-eval", "8",
           "--steps", "2", "--batch-size", "4", "--eval-every", "2", "--node-dim", "32", "--gin-layers", "2",
           "--q-hidden", "32", "--q-layers", "2", "--device", "cpu", "--encoder", "sweep", "--local-features",
           "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(REPO), "FAULT_SIM_BACKEND": "fast"}
    subprocess.run(cmd, check=True, env=env, cwd=REPO, capture_output=True)
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert state["args"]["local_features"] is True
    model = build_model_from_args(GateAttributeVocab.from_dict(state["vocab"]), state["args"])
    assert model.encoder.local_features is True
