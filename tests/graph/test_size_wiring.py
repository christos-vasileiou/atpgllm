"""Arm S-W: the bounded-view size encoder with a fault sweep over the view's wiring."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from test_size_arm import V4_LABELS, _problem_graphs

REPO = Path(__file__).resolve().parents[2]
VIEW = {"cap": 256, "side_cap": 64, "justify": True}


def _encoder(wiring):
    from atpgllm.graph.size_encoder import BoundedViewEncoder

    torch.manual_seed(0)
    vocab, _, graphs = _problem_graphs(VIEW)
    return BoundedViewEncoder(vocab, node_dim=32, heads=4, head_layers=1, wiring=wiring).eval(), graphs


def _view_parts(enc, g):
    b = Batch.from_data_list([g])
    h = enc.trunk(b)
    idx = torch.nonzero(b.view_mask).flatten()
    return b, h, idx, b.batch[idx]


def test_view_subgraph_keeps_only_edges_inside_the_view():
    from atpgllm.graph.size_encoder import BoundedViewEncoder

    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    view = torch.tensor([False, True, True, True, False])
    idx = torch.nonzero(view).flatten()
    src, dst, keep = BoundedViewEncoder.view_subgraph(edge_index, view, idx)
    assert keep.tolist() == [1, 2]                       # 1->2 and 2->3, both ends in the view
    assert src.tolist() == [0, 1] and dst.tolist() == [1, 2]


def test_wiring_sweep_reads_the_view_wiring():
    enc, (g1, _) = _encoder(True)
    b, h, idx, tok = _view_parts(enc, g1)
    src, dst, keep = enc.view_subgraph(b.edge_index, b.view_mask, idx)
    assert keep.numel() > 0, "the fixture view must hold edges"
    with torch.no_grad():
        real = enc.wire_view(b, h, idx, tok)
        # Same trunk vectors and tokens, wiring inside the view reversed.
        flipped = b.edge_index.clone()
        flipped[:, keep] = flipped[:, keep].flip(0)
        scrambled = enc.wire_view(b, h, idx, tok, edge_index=flipped)
    assert not torch.allclose(real, scrambled, atol=1e-5)


def test_plain_head_ignores_the_view_wiring():
    enc, (g1, _) = _encoder(False)
    b = Batch.from_data_list([g1])
    with torch.no_grad():
        h = enc.trunk(b)
        out = enc(b)["node_embs"]
    # The plain head sees only trunk vectors, roles, hops and the stuck value,
    # so its output is fixed once the trunk is.
    idx = torch.nonzero(b.view_mask).flatten()
    assert not hasattr(enc, "wire_fwd")
    assert torch.allclose(out[~b.view_mask], h[~b.view_mask])
    assert out[idx].shape == (idx.numel(), 32)


def test_wiring_cost_is_the_view_not_the_circuit():
    enc, (g1, _) = _encoder(True)
    seen = []
    orig = enc.wire_fwd.forward

    def spy(x, *a, **k):
        seen.append(x.size(0))
        return orig(x, *a, **k)

    enc.wire_fwd.forward = spy
    b = Batch.from_data_list([g1, g1])
    with torch.no_grad():
        enc(b)
    assert seen == [int(b.view_mask.sum())]


def test_wiring_keeps_trunk_outside_view_and_batches_like_single():
    enc, (g1, g2) = _encoder(True)
    with torch.no_grad():
        o1 = enc(Batch.from_data_list([g1]))
        o2 = enc(Batch.from_data_list([g2]))
        both = enc(Batch.from_data_list([g1, g2]))
    out = ~g1.view_mask
    if out.any():
        assert torch.allclose(o1["node_embs"][out], o1["trunk"][out])
    n = g1.num_nodes
    assert torch.allclose(both["node_embs"][:n], o1["node_embs"], atol=1e-5)
    assert torch.allclose(both["node_embs"][n:], o2["node_embs"], atol=1e-5)


def test_wiring_model_roundtrip_and_view_cap_override(tmp_path):
    from atpgllm.graph.scripts.retest_hints import load_graph_model
    from atpgllm.graph.scripts.train_retest import build_model_from_args, override_view_cap

    vocab, _, (g1, _) = _problem_graphs(VIEW)
    args = {"node_dim": 32, "gin_layers": 2, "q_hidden": 32, "slots": 2, "q_layers": 2, "encoder": "size",
            "sweep_heads": 4, "head_layers": 1, "view_cap": 256, "view_side_cap": 64, "view_rule": "justify",
            "size_wiring": True}
    model = build_model_from_args(vocab, args).eval()
    assert model.encoder.wiring and hasattr(model.encoder, "wire_fwd")
    path = tmp_path / "sw.pt"
    torch.save({"format": "bridges_retest_v1", "model": model.state_dict(), "args": args,
                "vocab": vocab.to_dict()}, path)
    m2, _ = load_graph_model(str(path), torch.device("cpu"))
    assert m2.encoder.wiring
    with torch.no_grad():
        b = Batch.from_data_list([g1])
        _, q1 = model(b)
        _, q2 = m2(b)
    assert torch.allclose(q1, q2, atol=1e-6)
    override_view_cap(m2, 32)
    assert m2.view_options == {"cap": 32, "side_cap": 64, "justify": True}
    old = build_model_from_args(vocab, {**args, "size_wiring": False, "encoder": "sweep"})
    override_view_cap(old, 32)
    assert old.view_options is None


@pytest.mark.skipif(not V4_LABELS.exists(), reason="v4 labels absent")
def test_train_two_steps_size_wiring(tmp_path):
    out = tmp_path / "sw"
    cmd = [sys.executable, "-m", "atpgllm.graph.scripts.train_retest", "--labels", str(V4_LABELS),
           "--train-split", "validation", "--eval-split", "validation", "--max-train", "16", "--max-eval", "8",
           "--steps", "2", "--batch-size", "4", "--eval-every", "2", "--node-dim", "32", "--gin-layers", "2",
           "--q-hidden", "32", "--q-layers", "2", "--device", "cpu", "--encoder", "size", "--head-layers", "1",
           "--size-wiring", "--view-cap", "32", "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(REPO), "FAULT_SIM_BACKEND": "fast"}
    subprocess.run(cmd, check=True, env=env, cwd=REPO, capture_output=True)
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert state["args"]["size_wiring"] is True and state["args"]["view_cap"] == 32
