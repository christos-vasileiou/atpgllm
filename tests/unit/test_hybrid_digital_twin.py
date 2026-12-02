"""Unit tests for the Hybrid Digital Twin upgrades (Phases 1, 2, 3, and 5)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from torch_geometric.data import Batch

from atpgllm.graph.dataset import record_to_pyg
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_ar import ARPointerValueATPG, export_joint_hint_entry
from atpgllm.graph.gen_dataset import build_program_sample
from atpgllm.graph.gen_diffusion import MaskedDiffusionATPG, attach_prop_conditioning, sample_diffusion_mask
from atpgllm.graph.netlist_parser import parse_netlist, parsed_to_pyg
from atpgllm.graph.prog_hybrid import HybridProgramGenerator
from atpgllm.graph.sweep_encoder import SweepEncoder
from atpgllm.multimodal.data import (
    collate_anchors,
    graph_position,
    joint_hint_text,
    load_hints,
    netlist_key,
    port_anchors,
)
from atpgllm.multimodal.loading import load_aligned_graph_stack
from atpgllm.multimodal.model import GraphConditionedCausalLM
from atpgllm.training._paths import resolve_sim_config_path


_XOR_NETLIST = (
    "module c_xor ( a, b, c, y, z );\n"
    "  input a, b, c;\n"
    "  output y, z;\n"
    "  XOR2x2_ASAP7_75t_R U1 ( .A(a), .B(b), .Y(y) );\n"
    "  AND2x2_ASAP7_75t_R U2 ( .A(b), .B(c), .Y(z) );\n"
    "endmodule\n"
)


def _vocab_and_funcs():
    gate_funcs = json.loads(resolve_sim_config_path().read_text(encoding="utf-8"))["gate_funcs"]
    vocab = GateAttributeVocab(gate_funcs, state_cells=True)
    return gate_funcs, vocab


def _make_xor_graph(gate_funcs, vocab, pattern: dict[str, int | str]):
    rec = {
        "netlist": _XOR_NETLIST,
        "fault": "sa0 y",
        "input_vector": json.dumps(pattern),
        "expected_output": json.dumps({"y": 1, "z": "x"}),
    }
    g = record_to_pyg(rec, gate_funcs, vocab)
    assert g is not None
    # Attach explicit-gen target tensors expected by ARPointerValueATPG and MaskedDiffusionATPG.
    n = int(g.num_nodes)
    pi_mask = g.pi_node_mask.bool()
    cls = torch.full((n,), 2, dtype=torch.long)
    care = torch.zeros(n, dtype=torch.float32)
    for i, name in enumerate(g.node_names):
        if pi_mask[i] and name in pattern and str(pattern[name]).lower() != "x":
            cls[i] = int(pattern[name])
            care[i] = 1.0
    g.pattern_class = cls
    g.pattern_care = care
    g.sp_mask = torch.zeros(n, dtype=torch.bool)
    g.sp_target = torch.zeros(n, dtype=torch.float32)
    g.path_target = torch.zeros(n, dtype=torch.float32)
    g.gate_target_mask = g.gate_node_mask.bool()
    g.obs_target = torch.tensor([1.0 if name == "y" else 0.0 for name in g.node_names], dtype=torch.float32)
    g.po_target_mask = g.po_node_mask.bool()
    g.netlist_key = "xor_test_key"
    return g


def test_phase1_dual_sweep_discrepancy_and_fault_free_cache():
    torch.manual_seed(0)
    gate_funcs, vocab = _vocab_and_funcs()
    g = _make_xor_graph(gate_funcs, vocab, {"a": 0, "b": 1, "c": "x"})

    enc = SweepEncoder(vocab, node_dim=32, heads=4, rounds=1, dual=True, local_features=True)
    enc.eval()

    out_full = enc(g)
    good_cached = enc.encode_fault_free(g)
    out_cached = enc(g, good_cache=good_cached)

    assert "discrepancy" in out_full
    assert torch.allclose(out_full["discrepancy"], out_full["fwd_faulty"] - out_full["fwd_good"], atol=1e-6)
    assert torch.allclose(out_full["node_embs"], out_cached["node_embs"], atol=1e-5)
    assert torch.allclose(out_full["discrepancy"], out_cached["discrepancy"], atol=1e-5)

    # Discrepancy must be strictly zero outside the fault's fanout cone (e.g. unrelated output z and input c).
    idx_c = g.node_names.index("c")
    idx_z = g.node_names.index("z")
    idx_y = g.node_names.index("y")
    assert out_full["discrepancy"][idx_c].abs().max().item() == 0.0
    assert out_full["discrepancy"][idx_z].abs().max().item() == 0.0
    assert out_full["discrepancy"][idx_y].abs().max().item() > 0.0


def test_phase2_xor_coupled_ar_and_diffusion_prop_dual_heads():
    torch.manual_seed(42)
    gate_funcs, vocab = _vocab_and_funcs()
    g01 = _make_xor_graph(gate_funcs, vocab, {"a": 0, "b": 1, "c": "x"})
    g10 = _make_xor_graph(gate_funcs, vocab, {"a": 1, "b": 0, "c": "x"})

    # 1. Dual-sweep ARPointerValueATPG (E2) learns the exact coupled XOR set {(0,1), (1,0)}.
    ar_model = ARPointerValueATPG(
        vocab,
        node_dim=32,
        sweep_heads=4,
        sweep_rounds=1,
        q_hidden=32,
        q_layers=2,
        slots=2,
        dec_layers=2,
        dec_heads=4,
        max_steps=8,
        local_features=True,
        dual=True,
    )
    opt = torch.optim.AdamW(ar_model.parameters(), lr=5e-3)
    batch = Batch.from_data_list([g01, g10])
    for _ in range(45):
        opt.zero_grad()
        losses = ar_model.compute_losses(batch)
        loss = losses["ar_nll"] + 0.2 * losses["obs"]
        loss.backward()
        opt.step()

    hint_entry = export_joint_hint_entry(
        ar_model, g01, inputs=["a", "b", "c"], outputs=["y", "z"], num_candidates=2, mode="beam"
    )
    cands = hint_entry["joint"]["candidates"]
    assert len(cands) >= 1
    # Top candidate must satisfy XOR(a, b) == 1 (coupled: a != b, never (0,0) or (1,1)).
    top = cands[0]
    assert "a" in top and "b" in top and (int(top["a"]) ^ int(top["b"])) == 1
    txt = joint_hint_text(hint_entry["joint"])
    assert f"a={top['a']}" in txt and f"b={top['b']}" in txt

    # 2. Dual-sweep MaskedDiffusionATPG with E1-Prop 3-valued gate propagation runs forward + backward cleanly.
    from atpgllm.training.tools import simulation_model

    parsed = parse_netlist(_XOR_NETLIST, gate_funcs)
    compiled = simulation_model(_XOR_NETLIST)
    diff_model = MaskedDiffusionATPG(
        vocab,
        node_dim=32,
        sweep_heads=4,
        sweep_rounds=1,
        q_hidden=32,
        q_layers=2,
        slots=2,
        local_features=True,
        prop_cond=True,
        dual=True,
    )
    masked_pi, assign_feats = sample_diffusion_mask(batch, empty_prob=0.0)
    assign_prop = attach_prop_conditioning(
        [g01, g10],
        masked_pi,
        assign_feats,
        batch.batch,
        {"xor_test_key": compiled},
        {"xor_test_key": parsed},
    )
    d_losses = diff_model.compute_losses(batch, masked_pi=masked_pi, assign_feats=assign_prop)
    (d_losses["denoise"] + d_losses["obs"]).backward()
    vecs = diff_model.sample_vectors(
        g01, ["a", "b", "c"], num_samples=2, steps=2, compiled=compiled, parsed=parsed
    )
    assert len(vecs) == 2


def test_phase3_load_dual_sweep_gen_ar_into_multimodal_inkling_lm_with_joint_hints(tmp_path):
    torch.manual_seed(0)
    gate_funcs, vocab = _vocab_and_funcs()
    g = _make_xor_graph(gate_funcs, vocab, {"a": 0, "b": 1, "c": "x"})

    ar_model = ARPointerValueATPG(
        vocab,
        node_dim=32,
        sweep_heads=4,
        sweep_rounds=1,
        q_hidden=32,
        q_layers=2,
        slots=2,
        dec_layers=2,
        dec_heads=4,
        local_features=True,
        dual=True,
    )
    ckpt_path = tmp_path / "gen_ar_dual.pt"
    torch.save(
        {
            "arch": "ar",
            "step": 100,
            "vocab": vocab.to_dict(),
            "args": {
                "node_dim": 32,
                "sweep_heads": 4,
                "sweep_rounds": 1,
                "q_hidden": 32,
                "q_layers": 2,
                "slots": 2,
                "local_features": True,
                "dual": True,
            },
            "model": ar_model.state_dict(),
        },
        ckpt_path,
    )

    loaded_enc, loaded_qf, meta = load_aligned_graph_stack(ckpt_path, vocab)
    assert isinstance(loaded_enc, SweepEncoder)
    assert loaded_enc.dual is True
    assert meta["architecture"]["encoder_type"] == "sweep"

    # Export and reload joint hints JSONL.
    rec = {
        "netlist": _XOR_NETLIST,
        "fault": "sa0 y",
        "input_vector": json.dumps({"a": 0, "b": 1}),
        "expected_output": json.dumps({"y": 1}),
        "system_content": "You are an ATPG assistant.",
        "user_content": "Find a test vector for {fault}:\n{netlist}",
    }
    entry = export_joint_hint_entry(ar_model, g, ["a", "b", "c"], ["y", "z"], num_candidates=2, mode="beam")
    hints_file = tmp_path / "joint_hints.jsonl"
    hints_file.write_text(
        json.dumps({"netlist_key": netlist_key(rec), "fault": "sa0 y", **entry}) + "\n",
        encoding="utf-8",
    )
    loaded_hints = load_hints(hints_file, style="joint")
    assert (netlist_key(rec), "sa0 y") in loaded_hints

    # Plug Dual-Sweep + RoleQueryFormer into GraphConditionedCausalLM(fusion="both") on Inkling-like LM.
    import sys

    unit_dir = str(Path(__file__).resolve().parent)
    if unit_dir not in sys.path:
        sys.path.insert(0, unit_dir)
    from test_inkling_multimodal import _ToyInklingTokenizer, _ToyMultimodalLM

    tok = _ToyInklingTokenizer()
    base_llm = _ToyMultimodalLM(vocab_size=512, hidden=32)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj.linear", "o_proj.linear"])
    llm = get_peft_model(base_llm, lora_cfg, adapter_name="reference")
    llm.add_adapter("policy", copy.deepcopy(lora_cfg))
    set_peft_model_state_dict(
        llm, get_peft_model_state_dict(llm, adapter_name="reference"), adapter_name="policy"
    )
    llm.set_adapter("policy")

    mm = GraphConditionedCausalLM(
        loaded_enc, loaded_qf, llm, prefix_at="placeholder", freeze_graph_batchnorm=True, fusion="both"
    )
    # set_graph_policy("last_layer") must work cleanly on SweepEncoder too (no dag_gin attr).
    mm.set_graph_policy("last_layer")
    assert any(p.requires_grad for p in mm.graph_encoder.bwd.parameters())
    assert not any(p.requires_grad for p in mm.graph_encoder.fwd.parameters())

    import scripts.train.multimodal_training as mt

    prompt_ids = mt._grpo_prompt(rec, tok, "ports", graph=g, port_bits=True, hints=loaded_hints)
    assert prompt_ids is not None
    g_at = graph_position(tok, prompt_ids)
    anchors = collate_anchors([SimpleNamespace(graph=g, anchors=port_anchors(tok, prompt_ids, g_at, g))])
    g_batch = Batch.from_data_list([g])
    ids = torch.tensor([prompt_ids + tok.encode("<|message_model|><|content_text|>ok<|end_message|>")])
    mask = torch.ones_like(ids)
    labels = ids.clone()
    labels[:, : len(prompt_ids)] = -100

    with torch.no_grad():
        mm.port_anchor.alpha.fill_(0.25)
    mm.train()
    out = mm(g_batch, ids, mask, labels=labels, graph_at=g_at, anchors=anchors)
    out.loss.backward()
    assert mm.port_anchor.alpha.grad is not None
    assert any(p.grad is not None for p in mm.graph_encoder.bwd.parameters())


def test_phase5_explicit_to_implicit_transfer_and_ar_v0_program_generator(tmp_path):
    torch.manual_seed(7)
    gate_funcs, vocab = _vocab_and_funcs()

    # 1. Save an explicit Dual-Sweep AR checkpoint (local_features=True, node_dim=32).
    explicit = ARPointerValueATPG(
        vocab,
        node_dim=32,
        sweep_heads=4,
        sweep_rounds=1,
        q_hidden=32,
        q_layers=2,
        slots=2,
        dec_layers=2,
        dec_heads=4,
        local_features=True,
        dual=True,
    )
    explicit_ckpt = tmp_path / "explicit_dual_sweep.pt"
    torch.save({"arch": "ar", "vocab": vocab.to_dict(), "model": explicit.state_dict()}, explicit_ckpt)

    # 2. Initialize HybridProgramGenerator(ar_v0=True) from the explicit SweepEncoder weights!
    prog_model = HybridProgramGenerator(
        vocab, node_dim=32, heads=4, q_hidden=32, q_layers=2, num_queries=4, ar_v0=True, ar_v0_layers=2
    )
    report = prog_model.init_from_explicit_checkpoint(explicit_ckpt)
    assert report["loaded"] > 10
    assert report["sliced"] == 1
    assert report["skipped"] == []

    # Verify exact weight copy for fwd sweep and fault-free slice of attr.mlp.0.weight.
    assert torch.equal(prog_model.trunk.fwd.q.weight, explicit.encoder.fwd.q.weight)
    trunk_w0 = prog_model.trunk.attr.mlp[0].weight
    explicit_w0 = explicit.encoder.attr.mlp[0].weight
    assert torch.equal(trunk_w0, explicit_w0[:, : trunk_w0.shape[1]])

    # 3. Verify supervised loss, backward, and GDPO-compatible rollout_episode(with_grad=True) with live fault sim!
    from atpgllm.training.tools import simulation_model

    compiled = simulation_model(_XOR_NETLIST)
    prog_row = {
        "doc_id": "xor_prog",
        "netlist_key": "xor_prog_key",
        "netlist": _XOR_NETLIST,
        "inputs": ["a", "b", "c"],
        "outputs": ["y", "z"],
        "ref_cycles": 4,
        "entries": [
            {
                "entry": {"type": "tf", "v0": {"a": 0, "b": 1, "c": 1}, "v1": {"a": 1, "b": 0, "c": 1}},
                "uncovered_before": {"sa0": ["y", "z"], "sa1": ["y", "z"], "t01": ["y"], "t10": ["y"]},
                "cov_before": {"sa": 0.0, "tf": 0.0},
            },
            {
                "entry": {"type": "sa", "v0": {"a": 1, "b": 1, "c": 0}, "v1": None},
                "uncovered_before": {"sa0": ["z"], "sa1": [], "t01": [], "t10": []},
                "cov_before": {"sa": 0.5, "tf": 0.5},
            },
        ],
    }
    sample = build_program_sample(prog_row, gate_funcs, vocab)
    assert sample is not None
    for st in sample.entries:
        st["uncovered_before"] = {
            k: [sample.net_to_node[m] for m in v if m in sample.net_to_node]
            for k, v in st["uncovered_before"].items()
        }

    losses = prog_model.compute_supervised_loss(sample, torch.device("cpu"))
    losses["loss"].backward()
    assert prog_model.v0_ar_decoder.bos_emb.grad is not None
    assert prog_model.trunk.fwd.q.weight.grad is not None

    prog_model.zero_grad(set_to_none=True)
    entries, total_lp, stats = prog_model.rollout_episode(
        sample, compiled, max_steps=4, temperature=0.8, device=torch.device("cpu"), with_grad=True
    )
    assert len(entries) >= 1
    assert total_lp.requires_grad
    (-total_lp).backward()
    assert prog_model.v0_ar_decoder.bos_emb.grad is not None
    assert stats["c_sa"] >= 0.0 and stats["c_tf"] >= 0.0

    # Verify generate_program exercises CausalPIAutoregressiveDecoder cleanly.
    gen_entries = prog_model.generate_program(sample, compiled, max_steps=4, device=torch.device("cpu"))
    assert len(gen_entries) >= 1 and set(gen_entries[0]["v0"].keys()) == {"a", "b", "c"}
