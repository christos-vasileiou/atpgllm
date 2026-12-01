"""--encoder gin|sweep|sweep2: one builder for every loader, old checkpoints unchanged."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.models_stage1 import NetlistGraphEncoder
from atpgllm.graph.scripts.train_retest import build_model_from_args
from atpgllm.graph.sweep_encoder import SweepEncoder
from atpgllm.training._paths import DEFAULT_SIM_CONFIG

REPO = Path(__file__).resolve().parents[2]
MONOREPO = REPO.parent
GATE_FUNCS = json.loads(Path(DEFAULT_SIM_CONFIG).read_text())["gate_funcs"]
VOCAB = GateAttributeVocab(GATE_FUNCS, state_cells=True)
V4_LABELS = MONOREPO / "data" / "freeset" / "retest_labels_v4"
R3S = Path(os.environ.get("R3S_CHECKPOINT",
                          MONOREPO / "libatpgllm_bridges-retest" / "runs" / "bridges_retest_seq" / "r3s" / "best.pt"))

# The args keys an r3s checkpoint carries, without the new ones.
OLD_ARGS = {"node_dim": 32, "gin_layers": 2, "q_hidden": 32, "slots": 2, "q_layers": 2}


def test_args_without_encoder_build_gin():
    model = build_model_from_args(VOCAB, OLD_ARGS)
    assert isinstance(model.encoder, NetlistGraphEncoder)


@pytest.mark.parametrize("name,dual", [("sweep", False), ("sweep2", True)])
def test_sweep_args_build_sweep(name, dual):
    model = build_model_from_args(VOCAB, {**OLD_ARGS, "encoder": name, "sweep_heads": 2, "sweep_rounds": 1})
    assert isinstance(model.encoder, SweepEncoder) and model.encoder.dual is dual


def test_unknown_encoder_rejected():
    with pytest.raises(ValueError, match="encoder"):
        build_model_from_args(VOCAB, {**OLD_ARGS, "encoder": "transformer"})


def _save(tmp_path, args):
    torch.manual_seed(0)
    model = build_model_from_args(VOCAB, args).eval()
    path = tmp_path / "best.pt"
    torch.save({"format": "bridges_retest_v1", "model": model.state_dict(), "args": args,
                "vocab": VOCAB.to_dict(), "step": 1}, path)
    return model, path


def test_sweep_checkpoint_roundtrip(tmp_path):
    from atpgllm.graph.scripts.retest_hints import load_graph_model

    args = {**OLD_ARGS, "encoder": "sweep2", "sweep_heads": 2, "sweep_rounds": 1}
    model, path = _save(tmp_path, args)
    loaded, _ = load_graph_model(str(path), torch.device("cpu"))
    assert isinstance(loaded.encoder, SweepEncoder) and loaded.encoder.dual
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name]), name


def test_multimodal_loader_rejects_sweep(tmp_path):
    from atpgllm.multimodal.loading import _load_retest_stack

    args = {**OLD_ARGS, "encoder": "sweep2", "sweep_heads": 2, "sweep_rounds": 1}
    _, path = _save(tmp_path, args)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    with pytest.raises(ValueError, match="sweep2"):
        _load_retest_stack(payload, VOCAB)


@pytest.mark.skipif(not (R3S.exists() and V4_LABELS.exists()), reason="r3s checkpoint or v4 labels absent")
def test_r3s_state_dict_loads():
    from atpgllm.graph.scripts.retest_hints import decode, load_graph_model
    from atpgllm.graph.scripts.train_retest import ProblemGraphs

    model, vocab = load_graph_model(str(R3S), torch.device("cpu"))
    assert isinstance(model.encoder, NetlistGraphEncoder)
    key = "a5a1438bd2762122"
    circuits = {}
    for line in open(V4_LABELS / "circuits_validation.jsonl"):
        if key in line:
            c = json.loads(line)
            circuits[c["netlist_key"]] = c
    problem = next(json.loads(line) for line in open(V4_LABELS / "problems_validation.jsonl")
                   if key in line and '"sa0 n15"' in line)
    graph = ProblemGraphs(circuits, GATE_FUNCS, vocab).build(problem)
    _, rich = decode(model, graph, torch.device("cpu"))
    assert rich["inputs"]["branchop[1]"][0] == pytest.approx(0.99, abs=0.005)


@pytest.mark.skipif(not V4_LABELS.exists(), reason="v4 labels absent")
@pytest.mark.parametrize("encoder", ["gin", "sweep", "sweep2"])
def test_train_two_steps_each_encoder(tmp_path, encoder):
    out = tmp_path / encoder
    cmd = [sys.executable, "-m", "atpgllm.graph.scripts.train_retest", "--labels", str(V4_LABELS),
           "--train-split", "validation", "--eval-split", "validation", "--max-train", "16", "--max-eval", "8",
           "--steps", "2", "--batch-size", "4", "--eval-every", "2", "--node-dim", "32", "--gin-layers", "2",
           "--q-hidden", "32", "--q-layers", "2", "--device", "cpu", "--encoder", encoder, "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(REPO), "FAULT_SIM_BACKEND": "fast"}
    subprocess.run(cmd, check=True, env=env, cwd=REPO, capture_output=True)
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert state["args"]["encoder"] == encoder
