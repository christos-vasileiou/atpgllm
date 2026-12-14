"""CPU unit tests for ``atpgllm.training.muon``."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from atpgllm.training.muon import (
    MuonWithAuxAdam,
    build_muon_optimizer,
    build_muon_param_groups,
    classify_muon_parameter,
    collect_final_head_param_ids,
    make_muon_trainer_class,
    summarize_muon_optimizer,
    zeropower_via_newtonschulz5,
)


def _partition(model: nn.Module, **kwargs):
    """Return ``(muon_names, adamw_names)`` from ``build_muon_param_groups``."""
    names = {id(p): n for n, p in model.named_parameters()}
    groups = build_muon_param_groups([{"module": model, "lr": 1e-3}], **kwargs)
    muon = {names[id(p)] for g in groups if g["use_muon"] for p in g["params"]}
    adamw = {names[id(p)] for g in groups if not g["use_muon"] for p in g["params"]}
    assert not muon & adamw
    assert muon | adamw == {n for n, p in model.named_parameters() if p.requires_grad}
    return muon, adamw


# --------------------------------------------------------------------------- #
# Newton-Schulz
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("shape", [(32, 32), (64, 16), (16, 64)])
def test_newtonschulz_orthogonalizes(shape):
    torch.manual_seed(0)
    G = torch.randn(*shape)
    X = zeropower_via_newtonschulz5(G)
    assert X.shape == G.shape and X.dtype == G.dtype
    s = torch.linalg.svdvals(X)
    assert s.max() < 1.3 and s.median() > 0.6
    k = min(shape)
    gram = X @ X.T if shape[0] <= shape[1] else X.T @ X
    assert (gram - torch.eye(k)).abs().mean() < 0.15


def test_newtonschulz_rejects_non_2d():
    with pytest.raises(ValueError):
        zeropower_via_newtonschulz5(torch.randn(4, 4, 4))


# --------------------------------------------------------------------------- #
# Optimizer
# --------------------------------------------------------------------------- #

class _Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 16)
        self.fc1 = nn.Linear(16, 32)
        self.norm = nn.LayerNorm(32)
        self.fc2 = nn.Linear(32, 16)
        self.out_head = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, idx):
        h = self.fc2(torch.relu(self.norm(self.fc1(self.emb(idx)))))
        return self.out_head(h).squeeze(-1)


def test_optimizer_reduces_loss_on_mixed_model():
    torch.manual_seed(0)
    model = _Mixed()
    idx = torch.arange(10)
    target = torch.randn(10)
    opt = build_muon_optimizer(model, lr=0.01, weight_decay=0.01)
    assert any(g["use_muon"] for g in opt.param_groups)
    assert any(not g["use_muon"] for g in opt.param_groups)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(idx), target)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]
    assert "Muon 3 tensors" in summarize_muon_optimizer(opt)  # fc1, fc2, out_head.0


def test_moonshot_scaling_is_symmetric():
    torch.manual_seed(0)
    lr = 0.02
    tall, wide = nn.Parameter(torch.zeros(4096, 32)), nn.Parameter(torch.zeros(32, 4096))
    G = torch.randn(4096, 32)
    tall.grad, wide.grad = G.clone(), G.T.clone()
    MuonWithAuxAdam([{"params": [tall, wide], "use_muon": True, "lr": lr, "nesterov": False,
                      "momentum": 0.0}]).step()
    torch.testing.assert_close(tall.detach(), wide.detach().T, atol=1e-5, rtol=1e-4)
    for p in (tall, wide):
        rms = p.detach().pow(2).mean().sqrt().item()
        assert 0.15 * lr < rms < 0.25 * lr  # RMS ~ 0.2 * lr (AdamW-matched)


def test_state_dict_round_trip():
    torch.manual_seed(0)
    model = _Mixed()
    idx = torch.randint(0, 10, (8,))

    def run(opt, steps):
        for _ in range(steps):
            opt.zero_grad()
            model(idx).pow(2).mean().backward()
            opt.step()

    opt = build_muon_optimizer(model, lr=0.01)
    run(opt, 3)
    state = copy.deepcopy(opt.state_dict())
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}

    run(opt, 2)
    after_a = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(snapshot)
    opt2 = build_muon_optimizer(model, lr=0.01)
    opt2.load_state_dict(state)
    assert [g["use_muon"] for g in opt2.param_groups] == [g["use_muon"] for g in opt.param_groups]
    adam_state = opt2.state[model.fc1.bias]
    assert isinstance(adam_state["step"], int) or int(adam_state["step"]) == 3
    assert opt2.state[model.fc1.weight]["momentum_buffer"].dtype == torch.float32
    run(opt2, 2)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, after_a[k])


def test_cosine_scheduler_steps_all_groups():
    model = _Mixed()
    opt = build_muon_optimizer(model, lr=0.01, muon_lr=0.02)
    assert {g["lr"] for g in opt.param_groups if g["use_muon"]} == {0.02}
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    for _ in range(5):
        model(torch.randint(0, 10, (4,))).sum().backward()
        opt.step()
        sched.step()
    for g in opt.param_groups:
        base = 0.02 if g["use_muon"] else 0.01
        assert g["lr"] == pytest.approx(base * 0.5)


def test_muon_group_rejects_non_2d():
    with pytest.raises(ValueError):
        MuonWithAuxAdam([{"params": [nn.Parameter(torch.zeros(8))], "use_muon": True}])
    opt = MuonWithAuxAdam([nn.Parameter(torch.zeros(8))])  # AdamW group is fine
    with pytest.raises(ValueError):
        opt.add_param_group({"params": [nn.Parameter(torch.zeros(2, 2, 2))], "use_muon": True})


# --------------------------------------------------------------------------- #
# Partitioning
# --------------------------------------------------------------------------- #

class _Lora(nn.Module):
    def __init__(self, d_in, d_out, r=4):
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class _Wrap(nn.Module):  # Inkling ``q_proj.linear``
    def __init__(self, d):
        super().__init__()
        self.linear = _Lora(d, d)


class _Gated(nn.Module):  # Inkling ``o_proj.gate_proj``
    def __init__(self, d):
        super().__init__()
        self.gate_proj = _Lora(d, d)
        self.out = nn.Linear(d, d)


class _RMSNorm(nn.Module):  # HF-style norm class without ``nn.RMSNorm``
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))


class _Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.input_layernorm = _RMSNorm(d)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = _Wrap(d)
        self.self_attn.k_proj = _Lora(d, d)
        self.self_attn.o_proj = _Gated(d)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d, 4, bias=False)  # MoE router
        self.mlp.gate_proj = nn.Linear(d, 2 * d)
        self.mlp.down_proj = nn.Linear(2 * d, d)


class _TinyLLM(nn.Module):
    def __init__(self, d=16, vocab=32):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_Layer(d)])
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)


def test_partition_synthetic_llm():
    muon, adamw = _partition(_TinyLLM())
    L = "model.layers.0."
    assert {
        L + "self_attn.q_proj.linear.lora_A.default.weight",
        L + "self_attn.q_proj.linear.lora_B.default.weight",
        L + "self_attn.k_proj.lora_A.default.weight",
        L + "self_attn.o_proj.gate_proj.lora_A.default.weight",
        L + "self_attn.o_proj.gate_proj.lora_B.default.weight",
        L + "self_attn.o_proj.out.weight",
        L + "mlp.gate_proj.weight",
        L + "mlp.down_proj.weight",
    } <= muon
    assert {
        "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight", "model.norm.bias",
        L + "input_layernorm.weight", L + "mlp.gate.weight", L + "mlp.gate_proj.bias",
        L + "mlp.down_proj.bias", L + "self_attn.o_proj.out.bias",
    } <= adamw
    assert not any("base_layer" in n for n in muon | adamw)  # frozen


def test_classify_name_rules():
    w = nn.Parameter(torch.zeros(8, 8))
    for name in ("graph_to_llm.0.weight", "port_anchor.proj.weight", "ffn_gate.weight",
                 "layers.0.o_proj.gate_proj.lora_B.default.weight"):
        assert classify_muon_parameter(name, w), name
    for name in ("encoder.fault_edge_emb", "q_former.role_emb", "mode_codebook", "x.query_embeddings",
                 "ptr_q.dpi.weight", "graph_proj.weight", "classifier.1.weight", "moe.router.weight",
                 "block.gate.weight", "score.weight", "embed_out.weight", "val_emb.weight"):
        assert not classify_muon_parameter(name, w), name
    assert not classify_muon_parameter("fc.weight", nn.Parameter(torch.zeros(1, 8)))
    assert not classify_muon_parameter("fc.weight", w, owner_module=nn.Embedding(8, 8))
    assert not classify_muon_parameter("fc.weight", w, final_head_param_ids={id(w)})


def test_heads_moduledict_and_bare_params():
    model = nn.Module()
    model.trunk = nn.Linear(8, 8)
    model.heads = nn.ModuleDict({
        "propagation": nn.Linear(8, 4),
        "mlp": nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 3)),
    })
    ids = collect_final_head_param_ids(model)
    assert id(model.heads["propagation"].weight) in ids
    assert id(model.heads["mlp"][2].weight) in ids
    assert id(model.heads["mlp"][0].weight) not in ids
    muon, _ = _partition(model)
    assert muon == {"trunk.weight", "heads.mlp.0.weight"}

    alpha = nn.Parameter(torch.zeros(()))
    groups = build_muon_param_groups([
        {"module": model, "lr": 1e-3},
        {"params": [alpha, model.trunk.weight], "lr": 1e-4, "force_adamw": True},
    ])
    assert groups[-1]["params"] == [alpha] and groups[-1]["lr"] == 1e-4  # dedup, last spec last


def test_partition_cvae_cont_local():
    pytest.importorskip("torch_geometric")
    from atpgllm.graph.gate_features import GateAttributeVocab
    from atpgllm.graph.gen_cvae import CVAEATPG

    vocab = GateAttributeVocab({"AND2X1": {"Y": "A&B"}, "INVX1": {"Y": "!A"}})
    model = CVAEATPG(vocab, node_dim=16, sweep_heads=2, q_hidden=16, q_layers=2, slots=2,
                     cvae_mode="cont", latent_dim=8, local_features=True)
    muon, adamw = _partition(model)

    for sweep in ("fwd", "bwd"):
        assert {f"encoder.{sweep}.cell.weight_ih", f"encoder.{sweep}.cell.weight_hh",
                f"encoder.{sweep}.q.weight", f"encoder.{sweep}.msg.0.weight"} <= muon
    assert {"sp_head.0.weight", "prior_net.0.weight", "post_net.head.1.weight",
            "post_net.q_seed.0.weight", "post_net.layers.0.attn.in_proj_weight",
            "post_net.layers.0.ffn.2.weight", "q_former.value_head.0.weight",
            "q_former.fault_proj.2.weight", "q_former.z_proj.3.weight",
            "q_former.graph_in_proj.weight", "encoder.out.0.weight"} <= muon

    embeddings = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, nn.Embedding)}
    assert embeddings and embeddings <= adamw
    assert {n for n, p in model.named_parameters() if p.ndim < 2} <= adamw  # biases, norms
    assert {"encoder.fault_edge_emb", "q_former.role_emb", "q_former.slot_emb",
            "sp_head.3.weight", "prior_net.3.weight", "post_net.head.3.weight",
            "q_former.value_head.2.weight"} <= adamw
    assert not any(".ptr_q." in n or ".ptr_k." in n for n in muon)
    assert any(".ptr_q." in n for n in adamw) and any(".ptr_k." in n for n in adamw)


# --------------------------------------------------------------------------- #
# Trainer integration
# --------------------------------------------------------------------------- #

class _FakeTrainer:
    def __init__(self, model, deepspeed=None):
        self.model = model
        self.optimizer = None
        self.is_deepspeed_enabled = deepspeed is not None
        self.args = SimpleNamespace(learning_rate=1e-3, weight_decay=0.1, deepspeed=deepspeed,
                                    process_index=0)

    def create_optimizer(self):
        raise AssertionError("base create_optimizer must not run")


def test_make_muon_trainer_class():
    cls = make_muon_trainer_class(_FakeTrainer, muon_lr=2e-3, muon_weight_decay=0.0)
    trainer = cls(_Mixed())
    opt = trainer.create_optimizer()
    assert isinstance(opt, MuonWithAuxAdam) and trainer.optimizer is opt
    muon_groups = [g for g in opt.param_groups if g["use_muon"]]
    assert muon_groups and all(g["lr"] == 2e-3 and g["weight_decay"] == 0.0 for g in muon_groups)
    assert any(g["weight_decay"] == 0.1 for g in opt.param_groups if not g["use_muon"])

    with pytest.raises(ValueError, match="DeepSpeed"):
        cls(_Mixed(), deepspeed="ds_config.json").create_optimizer()


# --------------------------------------------------------------------------- #
# Script integration: multimodal_training._optimizer, latent_alignment.optimizer_for
# --------------------------------------------------------------------------- #

_ROOT = Path(__file__).resolve().parents[2]


def _load_train_script(name: str):
    """Import ``scripts/train/<name>.py`` once, as the top-level module ``name``."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / "train" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class _LoraCausalLM(nn.Module):
    """Frozen embeddings / head with trainable LoRA adapters on two projections."""

    def __init__(self, vocab: int = 64, d: int = 16):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].q_proj = _Lora(d, d)
        self.model.layers[0].v_proj = _Lora(d, d)
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        for module in (self.model.embed_tokens, self.model.norm, self.lm_head):
            module.requires_grad_(False)

    def get_input_embeddings(self):
        return self.model.embed_tokens


def _graph_lm():
    """``GraphConditionedCausalLM(fusion="both")`` over SweepEncoder + RoleQueryFormer, graph policy full."""
    pytest.importorskip("torch_geometric")
    from atpgllm.graph.gate_features import GateAttributeVocab
    from atpgllm.graph.retest_qformer import RoleQueryFormer
    from atpgllm.graph.sweep_encoder import SweepEncoder
    from atpgllm.multimodal.model import GraphConditionedCausalLM

    torch.manual_seed(0)
    vocab = GateAttributeVocab({"AND2X1": {"Y": "A&B"}, "INVX1": {"Y": "!A"}})
    encoder = SweepEncoder(vocab, node_dim=16, heads=2)
    former = RoleQueryFormer(d_node=16, hidden_dim=16, slots_per_role=2, num_layers=2, num_heads=2)
    model = GraphConditionedCausalLM(encoder, former, _LoraCausalLM(d=16), prefix_at="placeholder",
                                     freeze_graph_batchnorm=True, fusion="both")
    model.set_graph_policy("full")
    return model


def _split_by_kind(model: nn.Module, opt: torch.optim.Optimizer):
    """``(muon_names, adamw_names)`` of the optimizer's params, named from ``model``."""
    names = {id(p): n for n, p in model.named_parameters()}
    muon = {names[id(p)] for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    adamw = {names[id(p)] for g in opt.param_groups if not g["use_muon"] for p in g["params"]}
    assert not muon & adamw
    return muon, adamw


def _lr_of(opt: torch.optim.Optimizer, param: nn.Parameter) -> float:
    return next(g["lr"] for g in opt.param_groups if any(p is param for p in g["params"]))


_LORA = {f"llm.model.layers.0.{proj}.{ab}.default.weight"
         for proj in ("q_proj", "v_proj") for ab in ("lora_A", "lora_B")}
_GRAPH_HIDDEN = {"graph_encoder.fwd.q.weight", "graph_encoder.bwd.o.weight", "graph_encoder.fwd.cell.weight_ih",
                 "graph_encoder.out.0.weight", "q_former.graph_in_proj.weight", "q_former.fault_proj.0.weight"}


def _mt_args(optimizer: str) -> SimpleNamespace:
    return SimpleNamespace(optimizer=optimizer, lr=1e-4, graph_lr=1e-5, anchor_gate_lr=1e-2,
                           weight_decay=0.01, muon_lr=None, muon_momentum=0.95, rank=0)


def test_multimodal_training_optimizer_adamw_and_muon():
    pytest.importorskip("torch_geometric")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    mt = _load_train_script("multimodal_training")

    model = _graph_lm()
    assert isinstance(mt._optimizer(model, _mt_args("adamw")), torch.optim.AdamW)

    args = _mt_args("muon")
    opt = mt._optimizer(model, args)
    assert isinstance(opt, MuonWithAuxAdam)
    muon, adamw = _split_by_kind(model, opt)
    params = dict(model.named_parameters())
    trainable = {n for n, p in params.items() if p.requires_grad}
    assert muon | adamw == trainable
    assert not any(n.startswith(("llm.model.embed_tokens", "llm.lm_head", "llm.model.norm")) or "base_layer" in n
                   for n in muon | adamw)  # frozen LLM weights stay out

    # port_anchor.alpha: force_adamw, with its own gate rate.
    assert "port_anchor.alpha" in adamw
    assert _lr_of(opt, model.port_anchor.alpha) == args.anchor_gate_lr
    # New 2D matrices and LLM LoRA on Muon.
    assert {"graph_to_llm.0.weight", "graph_to_llm.2.weight", "port_anchor.proj.weight"} | _LORA <= muon
    assert _GRAPH_HIDDEN <= muon
    # Embeddings, norms, biases and the role / slot codes on AdamW.
    embeddings = {f"{n}.weight" for n, m in model.named_modules()
                  if isinstance(m, nn.Embedding) and m.weight.requires_grad}
    assert embeddings and embeddings <= adamw
    assert {n for n in trainable if params[n].ndim < 2} <= adamw
    assert {"q_former.role_emb", "q_former.slot_emb", "graph_to_llm.3.weight", "graph_to_llm.0.bias",
            "port_anchor.proj.bias"} <= adamw
    # The last group is the adapters', at args.lr (logged rate).
    assert opt.param_groups[-1]["lr"] == args.lr


def test_latent_alignment_optimizer_for_adamw_and_muon():
    pytest.importorskip("torch_geometric")
    la = _load_train_script("latent_alignment")

    def args(optimizer: str) -> SimpleNamespace:
        return SimpleNamespace(optimizer=optimizer, lr=1e-3, gate_lr=1e-2, graph_lr=1e-4, train="graph",
                               muon_lr=None, muon_momentum=0.95)

    model = _graph_lm()
    assert isinstance(la.optimizer_for(model, args("adamw")), torch.optim.AdamW)

    a = args("muon")
    opt = la.optimizer_for(model, a)
    assert isinstance(opt, MuonWithAuxAdam)
    muon, adamw = _split_by_kind(model, opt)
    assert "port_anchor.alpha" in adamw
    assert _lr_of(opt, model.port_anchor.alpha) == a.gate_lr
    assert {"graph_to_llm.0.weight", "graph_to_llm.2.weight", "port_anchor.proj.weight"} | _GRAPH_HIDDEN <= muon
    assert _lr_of(opt, model.graph_encoder.out[0].weight) == pytest.approx(a.graph_lr / 2)
    assert {"q_former.role_emb", "q_former.slot_emb", "graph_to_llm.3.weight"} <= adamw
    assert not any(n.startswith("llm.") for n in muon | adamw)  # the LLM is not trained here
