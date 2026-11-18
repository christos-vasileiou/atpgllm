"""Stage A for every re-test encoder, and the hand-off to Stage B."""

import json
import os
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from atpgllm.graph.fault_context import _discrepancy_mask
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.netlist_parser import parse_netlist
from atpgllm.graph.pretrain import EncoderPretrainingModel, GraphPretrainingModel
from atpgllm.graph.scripts.train_retest import build_model_from_args, view_options
from atpgllm.graph.scripts.train_stage_a import RowGraphs
from atpgllm.training._paths import DEFAULT_SIM_CONFIG

os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
GATE_FUNCS = json.loads(Path(DEFAULT_SIM_CONFIG).read_text())["gate_funcs"]
VOCAB = GateAttributeVocab(GATE_FUNCS, state_cells=True)
ROW = json.loads((Path(__file__).parents[1] / "unit" / "fixtures" / "v5_scan_row.json").read_text())


def _args(encoder):
    return {"node_dim": 32, "gin_layers": 2, "q_hidden": 32, "slots": 2, "q_layers": 2, "encoder": encoder,
            "sweep_heads": 4, "sweep_rounds": 1, "head_layers": 1, "view_cap": 256, "view_side_cap": 64,
            "view_rule": "justify"}


def _rows(encoder, definite=False):
    return RowGraphs(GATE_FUNCS, VOCAB, view_options(_args(encoder)), definite)


def test_scan_row_keeps_all_three_labels():
    rows = _rows("gin")
    graph = rows(dict(ROW))
    assert graph is not None, rows.rejections
    assert bool(graph.has_propagation_labels) and bool(graph.has_backtrack_labels)
    assert bool(graph.has_discrepancy_labels)
    assert int(graph.propagation_mask.sum()) == 2          # U20, U21
    assert int(graph.backtrack_mask.sum()) == 8


def test_loader_reads_scan_chain_and_skips_it_when_absent(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from atpgllm.graph.circuit_sampling import GRAPH_COLUMNS, load_rows

    keep = [c for c in GRAPH_COLUMNS if c in ROW]
    with_chain = tmp_path / "a.parquet"
    without = tmp_path / "b.parquet"
    pq.write_table(pa.table({c: [str(ROW[c])] for c in keep}), with_chain)
    pq.write_table(pa.table({c: [str(ROW[c])] for c in keep if c != "scan_chain"}), without)
    a, b = load_rows([str(with_chain), str(without)], [(0, 0), (1, 0)])
    assert a["scan_chain"] == ROW["scan_chain"]
    assert "scan_chain" not in b and b["fault"] == ROW["fault"]


def test_definite_discrepancy_drops_x_pairs():
    parsed = parse_netlist(ROW["netlist"], GATE_FUNCS, ROW["scan_chain"])
    snap = json.loads(ROW["snapshot"])
    net = next(n for n, (d,) in parsed.net_drivers.items() if not parsed.gates[d].cell.startswith("<PI"))
    snap["Good Machine"][net], snap["Bad Machine"][net] = 1, "x"
    loose, _ = _discrepancy_mask(parsed, json.dumps(snap))
    strict, _ = _discrepancy_mask(parsed, json.dumps(snap), definite_only=True)
    node = parsed.net_drivers[net][0]
    assert bool(loose[node]) and not bool(strict[node])
    assert bool((strict & ~loose).sum() == 0)


def test_wrapper_equals_original_for_gin():
    torch.manual_seed(0)
    original = GraphPretrainingModel(VOCAB, node_dim=32, gin_hidden_dim=32, gin_num_layers=2).eval()
    wrapped = EncoderPretrainingModel(original.graph_encoder).eval()
    wrapped.heads.load_state_dict(original.heads.state_dict())
    batch = Batch.from_data_list([_rows("gin")(dict(ROW))])
    with torch.no_grad():
        a, b = original.compute_losses(batch), wrapped.compute_losses(batch)
    assert torch.allclose(a.total, b.total)


@pytest.mark.parametrize("encoder", ["gin", "sweep", "sweep2", "size"])
def test_one_stage_a_step_each_encoder(encoder):
    torch.manual_seed(0)
    model = EncoderPretrainingModel(build_model_from_args(VOCAB, _args(encoder)).encoder)
    rows = _rows(encoder)
    graph = rows(dict(ROW))
    assert graph is not None, rows.rejections
    if encoder == "size":
        assert hasattr(graph, "view_mask") and bool(graph.view_mask.any())
    batch = Batch.from_data_list([graph, rows(dict(ROW))])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.compute_losses(batch).total
    before.backward()
    opt.step()
    assert torch.isfinite(before)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.graph_encoder.parameters())


@pytest.mark.parametrize("encoder", ["gin", "size"])
def test_stage_a_checkpoint_starts_stage_b(tmp_path, encoder):
    model = EncoderPretrainingModel(build_model_from_args(VOCAB, _args(encoder)).encoder)
    state = {"format": "stage_a_v1",
             "model": {f"encoder.{k}": v for k, v in model.graph_encoder.state_dict().items()},
             "vocab": VOCAB.to_dict()}
    stage_b = build_model_from_args(VOCAB, _args(encoder))
    own = stage_b.state_dict()
    loaded = {k: v for k, v in state["model"].items() if k in own and own[k].shape == v.shape}
    encoder_keys = [k for k in own if k.startswith("encoder.")]
    assert set(loaded) == set(encoder_keys)
    stage_b.load_state_dict(loaded, strict=False)
    for k in encoder_keys:
        assert torch.equal(stage_b.state_dict()[k], state["model"][k])
