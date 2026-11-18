"""Arm S: the bounded-view size encoder under the re-test queries and heads."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from atpgllm.graph.size.fovea import build_view
from atpgllm.graph.size.netgraph import build_netgraph, clean_netlist

REPO = Path(__file__).resolve().parents[2]
V4_LABELS = REPO.parent / "data" / "freeset" / "retest_labels_v4"

# y = OR(n1, n2), n1 = AND(a, b), n2 = AND(c, d): for a fault on n1, n2 is a
# side input whose fanin (c, d) sets it.
SIDE_CONE = """module m(a, b, c, d, y);
input a, b, c, d;
output y;
wire n1, n2;
AND2x2_ASAP7_75t_R U1 (.A(a), .B(b), .Y(n1));
AND2x2_ASAP7_75t_R U2 (.A(c), .B(d), .Y(n2));
OR2x2_ASAP7_75t_R U3 (.A(n1), .B(n2), .Y(y));
endmodule"""


@pytest.fixture()
def g(monkeypatch):
    monkeypatch.setenv("FAULT_SIM_BACKEND", "fast")
    from atpgllm.training.tools import simulation_model

    return build_netgraph(simulation_model(clean_netlist(SIDE_CONE)))


def test_plain_view_leaves_side_cone_out(g):
    v = build_view(g, "n1", cap=16)
    assert {"n1", "a", "b", "y"} <= v.net_set
    assert "c" not in v.net_set and v.side == ["n2"]


def test_justify_adds_side_input_fanin(g):
    v = build_view(g, "n1", cap=16, justify=True)
    assert {"n1", "a", "b", "y", "n2", "c", "d"} <= v.net_set
    assert v.side == []


def test_justify_respects_cap_and_keeps_rest_as_side_tokens(g):
    v = build_view(g, "n1", cap=5, fanin_share=0.6, justify=True)
    assert len(v.nets) == 5 and "n2" in v.net_set
    assert set(v.side) == {"c", "d"}


def test_fault_head_batch_equals_single():
    from atpgllm.graph.size.fault_head import FaultHead

    torch.manual_seed(0)
    head = FaultHead(16, 7, layers=2, heads=4).eval()
    lens = [3, 5]
    vecs = [torch.randn(n, 16) for n in lens]
    roles = [torch.tensor([0, 1, 2]), torch.tensor([0, 2, 2, 3, 1])]
    hops = [torch.tensor([0, 1, 1]), torch.tensor([0, 1, 2, 3, 1])]
    spec = torch.randn(2, 7)
    stuck = torch.tensor([0, 1])
    T = max(lens)
    x = torch.zeros(2, T, 16)
    r = torch.zeros(2, T, dtype=torch.long)
    h = torch.zeros(2, T)
    pad = torch.zeros(2, T, dtype=torch.bool)
    for b, n in enumerate(lens):
        x[b, :n], r[b, :n], h[b, :n], pad[b, :n] = vecs[b], roles[b], hops[b].float(), True
    with torch.no_grad():
        z = head.forward_batch(x, r, h, pad, stuck, spec)
        for b, n in enumerate(lens):
            single = head(vecs[b], roles[b], hops[b], int(stuck[b]), spec[b])
            assert torch.allclose(z[b, :n], single, atol=1e-5)


def _problem_graphs(view):
    """Two problems on one tiny circuit, built the way the trainer builds them."""
    import json

    from atpgllm.graph.gate_features import GateAttributeVocab
    from atpgllm.graph.scripts.train_retest import ProblemGraphs
    from atpgllm.training._paths import DEFAULT_SIM_CONFIG

    os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
    gate_funcs = json.load(open(DEFAULT_SIM_CONFIG))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    circuits = {"k": {"netlist_key": "k", "netlist": SIDE_CONE}}
    builder = ProblemGraphs(circuits, gate_funcs, vocab, view=view)
    inputs, outputs = ["a", "b", "c", "d"], ["y"]

    def problem(fault):
        return {"netlist_key": "k", "fault": fault, "example_input_vector": "1100", "inputs": inputs,
                "outputs": outputs, "patterns": 1, "care_freq": {i: 1.0 for i in inputs},
                "one_freq": {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}, "path_freq": {"U3": 1.0},
                "obs_freq": {"y": 1.0}, "fact_text": "t"}

    return vocab, builder, [builder.build(problem("sa0 n1")), builder.build(problem("sa1 n2"))]


def test_problem_graph_view_attributes():
    vocab, builder, (g1, g2) = _problem_graphs({"cap": 256, "side_cap": 64, "justify": True})
    assert g1 is not None and builder.rejected == 0
    for g in (g1, g2):
        assert g.view_mask.dtype == torch.bool and g.view_mask.shape[0] == g.num_nodes
        assert g.local_feats.shape == (g.num_nodes, 6) and g.spectrum.dim() == 2
        # the fault driver and the output port are tokens
        drivers = torch.nonzero(g.fault_feats[:, 1] > 0).flatten()
        assert g.view_mask[drivers].all()
        assert g.view_mask[g.po_node_mask].all()
    assert int(g1.view_stuck) == 0 and int(g2.view_stuck) == 1
    plain = _problem_graphs(None)[2][0]
    assert not hasattr(plain, "view_mask")


def test_encoder_trunk_ignores_fault_and_view_carries_it():
    from atpgllm.graph.size_encoder import BoundedViewEncoder

    torch.manual_seed(0)
    vocab, _, (g1, g2) = _problem_graphs({"cap": 256, "side_cap": 64, "justify": True})
    enc = BoundedViewEncoder(vocab, node_dim=32, heads=4, head_layers=1).eval()
    with torch.no_grad():
        o1 = enc(Batch.from_data_list([g1]))
        o2 = enc(Batch.from_data_list([g2]))
        both = enc(Batch.from_data_list([g1, g2]))
    assert torch.allclose(o1["trunk"], o2["trunk"], atol=1e-6)          # fault-free, once per circuit
    out = ~g1.view_mask
    if out.any():
        assert torch.allclose(o1["node_embs"][out], o1["trunk"][out])
    inside = g1.view_mask & g2.view_mask
    assert not torch.allclose(o1["node_embs"][inside], o2["node_embs"][inside])
    n = g1.num_nodes
    assert torch.allclose(both["node_embs"][:n], o1["node_embs"], atol=1e-5)
    assert torch.allclose(both["node_embs"][n:], o2["node_embs"], atol=1e-5)


def test_queries_read_view_only_and_pointers_outside_score_lowest():
    from atpgllm.graph.retest_qformer import RoleQueryFormer

    torch.manual_seed(0)
    f = RoleQueryFormer(d_node=8, hidden_dim=16, slots_per_role=2, num_layers=2, num_heads=2).eval()
    x = torch.randn(6, 8)
    batch = torch.zeros(6, dtype=torch.long)
    fault = torch.zeros(6, 5)
    fault[0, 0] = 1
    key = torch.tensor([True, True, True, False, False, False])
    with torch.no_grad():
        q = f(x, batch, fault, key_mask=key)
        logits = f.pointer_logits("care", q, f.last["nodes"])
        assert (logits[0, 3:] <= -1e3).all() and (logits[0, :3] > -1e3).all()
        x2 = x.clone()
        x2[3:] = torch.randn(3, 8)                 # change only nodes outside the view
        q2 = f(x2, batch, fault, key_mask=key)
        assert torch.allclose(q, q2, atol=1e-6)
        plain = f(x, batch, fault)
        assert f.last["view_mask"] is None
        assert f.pointer_logits("care", plain, f.last["nodes"]).min() > -1e3


def test_size_model_roundtrip(tmp_path):
    from atpgllm.graph.scripts.retest_hints import load_graph_model
    from atpgllm.graph.scripts.train_retest import build_model_from_args, view_options
    from atpgllm.graph.size_encoder import BoundedViewEncoder

    vocab, _, (g1, _) = _problem_graphs({"cap": 256, "side_cap": 64, "justify": True})
    args = {"node_dim": 32, "gin_layers": 2, "q_hidden": 32, "slots": 2, "q_layers": 2, "encoder": "size",
            "sweep_heads": 4, "head_layers": 1, "view_cap": 256, "view_side_cap": 64, "view_rule": "justify"}
    model = build_model_from_args(vocab, args).eval()
    assert isinstance(model.encoder, BoundedViewEncoder)
    assert view_options(args) == {"cap": 256, "side_cap": 64, "justify": True}
    assert view_options({"encoder": "sweep"}) is None
    path = tmp_path / "s.pt"
    torch.save({"format": "bridges_retest_v1", "model": model.state_dict(), "args": args,
                "vocab": vocab.to_dict()}, path)
    m2, _ = load_graph_model(str(path), torch.device("cpu"))
    with torch.no_grad():
        b = Batch.from_data_list([g1])
        _, q1 = model(b)
        _, q2 = m2(b)
    assert torch.allclose(q1, q2, atol=1e-6)


@pytest.mark.skipif(not V4_LABELS.exists(), reason="v4 labels absent")
def test_train_two_steps_size(tmp_path):
    out = tmp_path / "size"
    cmd = [sys.executable, "-m", "atpgllm.graph.scripts.train_retest", "--labels", str(V4_LABELS),
           "--train-split", "validation", "--eval-split", "validation", "--max-train", "16", "--max-eval", "8",
           "--steps", "2", "--batch-size", "4", "--eval-every", "2", "--node-dim", "32", "--gin-layers", "2",
           "--q-hidden", "32", "--q-layers", "2", "--device", "cpu", "--encoder", "size", "--head-layers", "1",
           "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(REPO), "FAULT_SIM_BACKEND": "fast"}
    subprocess.run(cmd, check=True, env=env, cwd=REPO, capture_output=True)
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert state["args"]["encoder"] == "size" and state["args"]["view_rule"] == "justify"
