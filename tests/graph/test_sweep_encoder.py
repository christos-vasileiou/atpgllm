"""Sweep encoder (arms A and A2): reach, attention, batching and the dual state."""

import json
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.netlist_parser import parse_verilog_to_graph, parsed_to_pyg
from atpgllm.graph.sweep_encoder import SweepEncoder
from atpgllm.training._paths import DEFAULT_SIM_CONFIG

GATE_FUNCS = json.loads(Path(DEFAULT_SIM_CONFIG).read_text())["gate_funcs"]
VOCAB = GateAttributeVocab(GATE_FUNCS)

# Inputs a and s. A chain of 12 cells from a to y (more than 6 levels), and a
# separate inverter from s to z that shares no wire with the chain.
CHAIN = "\n".join(
    ["module m(a, s, y, z);", "input a, s;", "output y, z;",
     "wire " + ", ".join(f"w{i}" for i in range(12)) + ";",
     "INVx1_ASAP7_75t_R U0 (.A(a), .Y(w0));"]
    + [f"BUFx2_ASAP7_75t_R U{i} (.A(w{i - 1}), .Y(w{i}));" for i in range(1, 12)]
    + ["BUFx2_ASAP7_75t_R UOUT (.A(w11), .Y(y));",
       "INVx1_ASAP7_75t_R S1 (.A(s), .Y(z));", "endmodule"])

FANIN = """module m(a, b, c, d, y, z);
input a, b, c, d;
output y, z;
wire n1;
AND2x2_ASAP7_75t_R U1 (.A(a), .B(b), .Y(n1));
OR2x2_ASAP7_75t_R U2 (.A(n1), .B(c), .Y(y));
NAND2xp33_ASAP7_75t_R U7 (.A(n1), .B(d), .Y(z));
endmodule"""

EDGE_CASES = """module m(a, u, y, z);
input a, u;
output y, z;
INVx1_ASAP7_75t_R U1 (.A(a), .Y(y));
NAND2xp33_ASAP7_75t_R U2 (.A(a), .B(*Logic0*), .Y(z));
endmodule"""


def _graph(text):
    data = parsed_to_pyg(parse_verilog_to_graph(text, GATE_FUNCS), vocab=VOCAB)
    data.fault_feats = torch.zeros(data.num_nodes, 5)
    data.fault_edge = torch.zeros(data.edge_index.size(1))
    return data


def _index(data, name):
    return data.node_names.index(name)


def _encoder(**kw):
    torch.manual_seed(0)
    return SweepEncoder(VOCAB, node_dim=32, heads=4, **kw).eval()


def _run(enc, *graphs):
    with torch.no_grad():
        return enc(Batch.from_data_list(list(graphs)))


def test_shapes():
    data = _graph(CHAIN)
    out = _run(_encoder(), data)
    assert out["node_embs"].shape == (data.num_nodes, 32)
    assert out["graph_embs"].shape == (1, 128)
    assert out["fwd"].shape == out["bwd"].shape == (data.num_nodes, 32)


def test_forward_reaches_any_depth():
    enc = _encoder()
    base = _graph(CHAIN)
    changed = _graph(CHAIN)
    u0, uout, s1 = _index(base, "U0"), _index(base, "UOUT"), _index(base, "S1")
    changed.gate_attrs[u0] = base.gate_attrs[_index(base, "U1")]   # INV becomes BUF
    a, b = _run(enc, base)["fwd"], _run(enc, changed)["fwd"]
    assert not torch.allclose(a[uout], b[uout], atol=1e-6)
    assert torch.equal(a[s1], b[s1])


def test_backward_reaches_any_depth():
    enc = _encoder()
    base = _graph(CHAIN)
    changed = _graph(CHAIN)
    u0, uout, s1 = _index(base, "U0"), _index(base, "UOUT"), _index(base, "S1")
    changed.gate_attrs[uout] = base.gate_attrs[u0]                 # BUF becomes INV
    a, b = _run(enc, base)["bwd"], _run(enc, changed)["bwd"]
    assert not torch.allclose(a[u0], b[u0], atol=1e-6)
    assert torch.equal(a[s1], b[s1])


def test_attention_sums_to_one():
    data = _graph(FANIN)
    enc = _encoder()
    _run(enc, data)
    for direction, receiver in (("fwd", data.edge_index[1]), ("bwd", data.edge_index[0])):
        weights = enc.last_attention[direction]                       # [E, heads]
        assert weights.shape == (data.edge_index.size(1), 4)
        totals = scatter(weights, receiver, dim=0, dim_size=data.num_nodes, reduce="sum")
        has_edges = torch.bincount(receiver, minlength=data.num_nodes) > 0
        assert torch.allclose(totals[has_edges], torch.ones_like(totals[has_edges]), atol=1e-5)


def test_batch_equals_single():
    enc = _encoder()
    chain, fanin = _graph(CHAIN), _graph(FANIN)
    together = _run(enc, chain, fanin)["node_embs"]
    alone = torch.cat([_run(enc, chain)["node_embs"], _run(enc, fanin)["node_embs"]])
    assert torch.allclose(together, alone, atol=1e-5)


def test_isolated_and_constant_nodes_finite():
    data = _graph(EDGE_CASES)
    assert "u" in data.node_names                                     # an input that feeds nothing
    out = _run(_encoder(), data)
    assert torch.isfinite(out["node_embs"]).all() and torch.isfinite(out["graph_embs"]).all()


def test_fault_flags_change_output():
    enc = _encoder()
    base = _graph(CHAIN)
    flagged = _graph(CHAIN)
    flagged.fault_feats[_index(base, "U2"), 0] = 1.0
    a, b = _run(enc, base)["node_embs"], _run(enc, flagged)["node_embs"]
    far = _index(base, "UOUT")                                         # 10 levels after U2
    assert not torch.allclose(a[far], b[far], atol=1e-6)


def test_rounds_parameter_runs():
    out = _run(_encoder(rounds=2), _graph(FANIN))
    assert torch.isfinite(out["node_embs"]).all()


# ---------------------------------------------------------------------
# Arm A2: good and faulty forward states
# ---------------------------------------------------------------------

from atpgllm.graph.sweep_encoder import fanout_cone  # noqa: E402


def _fault(data, driver, readers, stuck):
    """Mark the net driven by ``driver`` and read by ``readers`` as stuck at ``stuck``."""
    data.fault_feats.zero_()
    data.fault_edge.zero_()
    d = _index(data, driver)
    rs = [_index(data, r) for r in readers]
    for node in [d] + rs:
        data.fault_feats[node, 0] = 1.0
        data.fault_feats[node, 3 + stuck] = 1.0
    data.fault_feats[d, 1] = 1.0
    for r in rs:
        data.fault_feats[r, 2] = 1.0
    src, dst = data.edge_index
    for i in range(src.numel()):
        if int(src[i]) == d and int(dst[i]) in rs:
            data.fault_edge[i] = 1.0
    return data


def _cone(data):
    readers = data.edge_index[1][data.fault_edge > 0.5]
    return fanout_cone(data.edge_index, data.num_nodes, readers)


def test_fanout_cone_of_chain():
    data = _fault(_graph(CHAIN), "U5", ["U6"], 0)
    cone = _cone(data)
    names = {data.node_names[i] for i in range(data.num_nodes) if cone[i]}
    assert names == {f"U{i}" for i in range(6, 12)} | {"UOUT", "y"}


def test_dual_outside_cone_equal():
    data = _fault(_graph(CHAIN), "U5", ["U6"], 0)
    out = _run(_encoder(dual=True), data)
    cone = _cone(data)
    assert torch.equal(out["fwd_faulty"][~cone], out["fwd_good"][~cone])
    assert not torch.allclose(out["fwd_faulty"][cone], out["fwd_good"][cone], atol=1e-6)


def test_dual_stuck_value_changes_cone_only():
    enc = _encoder(dual=True)
    sa0 = _fault(_graph(CHAIN), "U5", ["U6"], 0)
    sa1 = _fault(_graph(CHAIN), "U5", ["U6"], 1)
    a, b = _run(enc, sa0)["fwd_faulty"], _run(enc, sa1)["fwd_faulty"]
    cone = _cone(sa0)
    assert torch.equal(a[~cone], b[~cone])
    assert not torch.allclose(a[cone], b[cone], atol=1e-6)


def test_dual_good_ignores_fault():
    enc = _encoder(dual=True)
    here = _fault(_graph(CHAIN), "U5", ["U6"], 0)
    there = _fault(_graph(CHAIN), "U8", ["U9"], 1)
    assert torch.equal(_run(enc, here)["fwd_good"], _run(enc, there)["fwd_good"])


def test_dual_fault_on_input_and_output_net():
    enc = _encoder(dual=True)
    on_input = _fault(_graph(CHAIN), "a", ["U0"], 1)
    on_output = _fault(_graph(CHAIN), "UOUT", ["y"], 0)
    for data in (on_input, on_output):
        assert _cone(data).any()
        out = _run(enc, data)
        assert torch.isfinite(out["node_embs"]).all()


def test_dual_rejects_rounds():
    with pytest.raises(ValueError, match="rounds"):
        SweepEncoder(VOCAB, node_dim=32, heads=4, rounds=2, dual=True)
