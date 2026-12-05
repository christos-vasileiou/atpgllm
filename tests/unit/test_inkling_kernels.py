"""Unit tests for Inkling2Loop FlexAttention + exact LSE sink gate and Liger FLCE."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from atpgllm.training.inkling_kernels import (
    apply_exact_lse_sink_gate,
    fused_linear_ce_loss,
    make_liger_flce_sft_trainer_class,
    patch_liger_fused_linear_ce,
    sync_each_batch_for_static_graph,
)


def _reference_eager_sink_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
    pad_mask_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact replica of transformers modeling_inkling2_loop eager_attention_forward."""
    bsz, n_q, q_len, _ = query.shape
    n_kv = key.shape[1]
    kv_len = key.shape[2]
    rel_extent = rel_logits.shape[-1]

    if n_q != n_kv:
        reps = n_q // n_kv
        key = key[:, :, None, :, :].expand(bsz, n_kv, reps, kv_len, -1).reshape(bsz, n_q, kv_len, -1)
        value = value[:, :, None, :, :].expand(bsz, n_kv, reps, kv_len, -1).reshape(bsz, n_q, kv_len, -1)

    q_pos = torch.arange(q_len, device=query.device)
    k_pos = torch.arange(kv_len, device=query.device)
    rel_dist = q_pos[:, None] - k_pos[None, :]
    gather_idx = rel_dist.clamp(0, rel_extent - 1).expand(bsz, n_q, -1, -1)
    pos_bias = rel_logits.gather(-1, gather_idx)
    pos_bias = pos_bias.masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)

    logits = torch.matmul(query, key.transpose(2, 3)) * scaling + pos_bias

    allowed = rel_dist >= 0
    if sliding_window is not None:
        allowed = allowed & (rel_dist < sliding_window)
    allowed = allowed.unsqueeze(0).unsqueeze(0).expand(bsz, 1, q_len, kv_len)
    if pad_mask_2d is not None:
        diag = (q_pos[:, None] == k_pos[None, :]).unsqueeze(0).unsqueeze(0)
        allowed = allowed & (pad_mask_2d[:, None, None, :].bool() | diag)

    logits = logits.masked_fill(~allowed, float("-inf"))
    combined = torch.cat([logits, sinks], dim=-1).float()
    weights = F.softmax(combined, dim=-1)[..., :-1].to(query.dtype)
    return torch.matmul(weights, value).transpose(1, 2).contiguous()


@pytest.mark.parametrize("sliding_window", [None, 8])
@pytest.mark.parametrize("with_padding", [False, True])
def test_exact_lse_sink_gate_matches_eager_forward_and_backward(sliding_window, with_padding):
    torch.manual_seed(0)
    bsz, n_q, n_kv, seq_len, head_dim, rel_extent = 2, 6, 2, 16, 16, 8
    scaling = head_dim ** -0.5

    q0 = torch.randn(bsz, n_q, seq_len, head_dim, dtype=torch.float32, requires_grad=True)
    k0 = torch.randn(bsz, n_kv, seq_len, head_dim, dtype=torch.float32, requires_grad=True)
    v0 = torch.randn(bsz, n_kv, seq_len, head_dim, dtype=torch.float32, requires_grad=True)
    r0 = torch.randn(bsz, n_q, seq_len, rel_extent, dtype=torch.float32, requires_grad=True)
    s0 = torch.randn(bsz, n_q, seq_len, 1, dtype=torch.float32, requires_grad=True)

    pad_mask = None
    if with_padding:
        pad_mask = torch.tensor(
            [[0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
             [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]],
            dtype=torch.bool,
        )

    ref_out = _reference_eager_sink_attention(
        q0, k0, v0, r0, s0, scaling, sliding_window=sliding_window, pad_mask_2d=pad_mask
    )

    # Now compute via pre-sink attention + logsumexp + apply_exact_lse_sink_gate.
    q1 = q0.detach().clone().requires_grad_(True)
    k1 = k0.detach().clone().requires_grad_(True)
    v1 = v0.detach().clone().requires_grad_(True)
    r1 = r0.detach().clone().requires_grad_(True)
    s1 = s0.detach().clone().requires_grad_(True)

    reps = n_q // n_kv
    k_rep = k1[:, :, None, :, :].expand(bsz, n_kv, reps, seq_len, -1).reshape(bsz, n_q, seq_len, -1)
    v_rep = v1[:, :, None, :, :].expand(bsz, n_kv, reps, seq_len, -1).reshape(bsz, n_q, seq_len, -1)

    q_pos = torch.arange(seq_len)
    k_pos = torch.arange(seq_len)
    rel_dist = q_pos[:, None] - k_pos[None, :]
    gather_idx = rel_dist.clamp(0, rel_extent - 1).expand(bsz, n_q, -1, -1)
    pos_bias = r1.gather(-1, gather_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)
    logits = torch.matmul(q1, k_rep.transpose(2, 3)) * scaling + pos_bias
    allowed = rel_dist >= 0
    if sliding_window is not None:
        allowed = allowed & (rel_dist < sliding_window)
    allowed = allowed.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len)
    if pad_mask is not None:
        diag = (q_pos[:, None] == k_pos[None, :]).unsqueeze(0).unsqueeze(0)
        allowed = allowed & (pad_mask[:, None, None, :] | diag)
    logits = logits.masked_fill(~allowed, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    pre_out = torch.matmul(F.softmax(logits, dim=-1), v_rep)
    lse_out = apply_exact_lse_sink_gate(pre_out, lse, s1).transpose(1, 2).contiguous()

    assert torch.allclose(ref_out, lse_out, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(ref_out)
    ref_grads = torch.autograd.grad(ref_out, (q0, k0, v0, r0, s0), grad_out)
    lse_grads = torch.autograd.grad(lse_out, (q1, k1, v1, r1, s1), grad_out)
    for rg, lg in zip(ref_grads, lse_grads, strict=True):
        assert torch.allclose(rg, lg, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("logits_scaling", [1.0, 2.5])
def test_fused_linear_ce_loss_matches_reference_forward_and_backward(reduction, softcap, logits_scaling):
    torch.manual_seed(7)
    n_tok, hidden, vocab = 20, 32, 97
    head_ref = nn.Linear(hidden, vocab, bias=False)
    head_tst = nn.Linear(hidden, vocab, bias=False)
    head_tst.load_state_dict(head_ref.state_dict())

    h_ref = torch.randn(n_tok, hidden, requires_grad=True)
    h_tst = h_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, vocab, (n_tok,))
    targets[:5] = -100

    logits = head_ref(h_ref).float() / logits_scaling
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    ref_loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction=reduction)

    tst_loss, tst_acc = fused_linear_ce_loss(
        h_tst,
        head_tst,
        targets,
        reduction=reduction,
        ignore_index=-100,
        softcap=softcap,
        logits_scaling=logits_scaling,
        return_token_accuracy=True,
        chunk_size=7,
    )

    assert torch.allclose(ref_loss, tst_loss, atol=1e-5, rtol=1e-5)
    valid = targets != -100
    expected_acc = (logits[valid].argmax(dim=-1) == targets[valid]).float().mean()
    assert torch.allclose(tst_acc, expected_acc, atol=1e-6)

    scalar_ref = ref_loss.sum() if reduction == "none" else ref_loss
    scalar_tst = tst_loss.sum() if reduction == "none" else tst_loss
    scalar_ref.backward()
    scalar_tst.backward()
    assert torch.allclose(h_ref.grad, h_tst.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(head_ref.weight.grad, head_tst.weight.grad, atol=1e-5, rtol=1e-5)


def test_liger_flce_sft_trainer_routes_through_ddp_wrapper_and_preserves_standard_forward():
    torch.manual_seed(3)
    vocab, hidden = 64, 16

    class _ToyVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                final_logit_softcapping=30.0,
                logits_scaling=1.0,
                get_text_config=lambda: SimpleNamespace(final_logit_softcapping=30.0, logits_scaling=1.0),
            )
            self.embed = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def get_decoder(self):
            parent = self

            class _Dec(nn.Module):
                def forward(self, input_ids=None, **kwargs):
                    return SimpleNamespace(last_hidden_state=parent.proj(parent.embed(input_ids)))

            return _Dec()

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids=None, labels=None, **kwargs):
            h = self.get_decoder()(input_ids=input_ids).last_hidden_state
            logits = torch.tanh(self.lm_head(h).float() / 30.0) * 30.0
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
            return SimpleNamespace(loss=loss, logits=logits)

    class _FakeDDP(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.ddp_forward_calls = 0

        def forward(self, *args, **kwargs):
            self.ddp_forward_calls += 1
            return self.module(*args, **kwargs)

    class _FakeBaseTrainer:
        def __init__(self, model):
            self.model = model
            self.args = SimpleNamespace(average_tokens_across_devices=False)
            self.accelerator = SimpleNamespace(
                num_processes=1,
                gather_for_metrics=lambda x: x.unsqueeze(0),
            )
            self._metrics = {"train": {"mean_token_accuracy": []}, "eval": {"mean_token_accuracy": []}}
            self._total_train_tokens = 0
            self._tp_size = 1

    base = _ToyVLM()
    ddp = _FakeDDP(base)
    TrainerCls = make_liger_flce_sft_trainer_class(_FakeBaseTrainer)
    trainer = TrainerCls(ddp)

    input_ids = torch.randint(0, vocab, (2, 10))
    labels = input_ids.clone()
    labels[:, :4] = -100
    attention_mask = torch.ones_like(input_ids)

    # Standard forward (outside compute_loss) still returns full logits untouched.
    ref_out = base(input_ids=input_ids, labels=labels)
    assert ref_out.logits is not None

    # Trainer compute_loss routes through _FakeDDP.forward and matches reference loss exactly.
    loss = trainer.compute_loss(ddp, {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
    assert ddp.ddp_forward_calls == 1
    assert base._active_liger_flce is False
    assert torch.allclose(loss, ref_out.loss, atol=1e-5, rtol=1e-5)
    assert len(trainer._metrics["train"]["mean_token_accuracy"]) == 1


_TOY_VOCAB, _TOY_HIDDEN = 32, 16


class Inkling2LoopTextModel(nn.Module):
    """Toy looped decoder. The static graph gate matches this class name."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(_TOY_VOCAB, _TOY_HIDDEN)
        self.loop_layer = nn.Linear(_TOY_HIDDEN, _TOY_HIDDEN)
        self.out_layer = nn.Linear(_TOY_HIDDEN, _TOY_HIDDEN)

    def forward(self, input_ids=None, **kwargs):
        from torch.utils.checkpoint import checkpoint as grad_checkpoint

        h = self.embed(input_ids)
        for _ in range(3):
            h = grad_checkpoint(lambda x: torch.relu(self.loop_layer(x)), h, use_reentrant=False)
        h = grad_checkpoint(lambda x: self.out_layer(x), h, use_reentrant=False)
        return SimpleNamespace(last_hidden_state=h)


class _ToyLoopedVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            final_logit_softcapping=30.0,
            logits_scaling=1.0,
            get_text_config=lambda: SimpleNamespace(final_logit_softcapping=30.0, logits_scaling=1.0),
        )
        self.model = Inkling2LoopTextModel()
        self.lm_head = nn.Linear(_TOY_HIDDEN, _TOY_VOCAB, bias=False)
        self.unused_proj = nn.Linear(_TOY_HIDDEN, _TOY_HIDDEN)

    def get_decoder(self):
        return self.model

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, labels=None, **kwargs):
        h = self.model(input_ids=input_ids).last_hidden_state
        logits = torch.tanh(self.lm_head(h).float() / 30.0) * 30.0
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, _TOY_VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class _FakeBaseTrainer:
    def __init__(self, model=None, args=None):
        self.model = model
        self.args = args if args is not None else SimpleNamespace(average_tokens_across_devices=False)
        self.accelerator = SimpleNamespace(
            num_processes=1,
            gather_for_metrics=lambda x: x.unsqueeze(0),
        )
        self._metrics = {"train": {"mean_token_accuracy": []}, "eval": {"mean_token_accuracy": []}}
        self._total_train_tokens = 0
        self._tp_size = 1


def _toy_batch():
    input_ids = torch.randint(0, _TOY_VOCAB, (2, 10))
    labels = input_ids.clone()
    labels[:, :4] = -100
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


@contextmanager
def _single_rank_gloo():
    import os
    import socket
    import torch.distributed as dist

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_liger_flce_real_ddp_find_unused_and_looped_checkpointing():
    """Reproduces the 555705 DDP failure (ModelOutput + looped checkpointed layers + find_unused_parameters=True)."""
    from torch.nn.parallel import DistributedDataParallel

    with _single_rank_gloo():
        torch.manual_seed(11)
        ddp = DistributedDataParallel(_ToyLoopedVLM(), find_unused_parameters=True)
        trainer = make_liger_flce_sft_trainer_class(_FakeBaseTrainer)(ddp)

        for _ in range(2):
            loss = trainer.compute_loss(ddp, _toy_batch())
            loss.backward()
            ddp.zero_grad()
        assert getattr(ddp, "_inkling_static_graph_set", False) is True


def test_static_graph_first_backward_under_no_sync_fails():
    """Pins the cause of juno job 555999.

    The first static graph backward inside ``no_sync`` (gradient accumulation) trips the
    DDP reducer assert. If a newer PyTorch makes this pass, sync_each_batch_for_static_graph
    may no longer be needed.
    """
    from torch.nn.parallel import DistributedDataParallel

    with _single_rank_gloo():
        torch.manual_seed(11)
        ddp = DistributedDataParallel(_ToyLoopedVLM(), find_unused_parameters=True)
        trainer = make_liger_flce_sft_trainer_class(_FakeBaseTrainer)(ddp)
        with ddp.no_sync():
            loss = trainer.compute_loss(ddp, _toy_batch())
            with pytest.raises(RuntimeError, match="expect_autograd_hooks_"):
                loss.backward()


def test_static_graph_with_every_micro_batch_synced_matches_plain_accumulation():
    """With sync_each_batch the Trainer never enters ``no_sync``: accumulated gradients stay exact."""
    import copy

    from torch.nn.parallel import DistributedDataParallel

    with _single_rank_gloo():
        torch.manual_seed(11)
        base = _ToyLoopedVLM()
        reference = copy.deepcopy(base)
        ddp = DistributedDataParallel(base, find_unused_parameters=True)
        TrainerCls = make_liger_flce_sft_trainer_class(_FakeBaseTrainer)
        trainer, ref_trainer = TrainerCls(ddp), TrainerCls(reference)

        for _ in range(2):  # two optimizer steps of two micro-batches each
            for _ in range(2):
                batch = _toy_batch()
                trainer.compute_loss(ddp, batch).backward()
                ref_trainer.compute_loss(reference, batch).backward()
            for (name, p), p_ref in zip(base.named_parameters(), reference.parameters()):
                assert (p.grad is None) == (p_ref.grad is None), name
                if p.grad is not None:
                    assert torch.allclose(p.grad, p_ref.grad, atol=1e-6), name
            ddp.zero_grad()
            reference.zero_grad()
        assert getattr(ddp, "_inkling_static_graph_set", False) is True


def test_liger_flce_trainer_sets_sync_each_batch_for_inkling(tmp_path):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), gradient_accumulation_steps=32, report_to=[], use_cpu=True)
    TrainerCls = make_liger_flce_sft_trainer_class(_FakeBaseTrainer)
    TrainerCls(model=_ToyLoopedVLM(), args=args)
    assert args.accelerator_config.gradient_accumulation_kwargs == {"sync_each_batch": True}

    # The Trainer adds num_steps=1 when it builds the Accelerator. A second trainer on the
    # same args must drop it, or transformers rejects num_steps with accumulation > 1.
    args.accelerator_config.gradient_accumulation_kwargs["num_steps"] = 1
    TrainerCls(model=_ToyLoopedVLM(), args=args)
    assert args.accelerator_config.gradient_accumulation_kwargs == {"sync_each_batch": True}


def test_sync_each_batch_only_for_inkling_with_accumulation(tmp_path):
    from transformers import TrainingArguments

    no_accumulation = TrainingArguments(output_dir=str(tmp_path), gradient_accumulation_steps=1, report_to=[], use_cpu=True)
    assert not sync_each_batch_for_static_graph(_ToyLoopedVLM(), no_accumulation)
    assert no_accumulation.accelerator_config.gradient_accumulation_kwargs is None

    accumulation = TrainingArguments(output_dir=str(tmp_path), gradient_accumulation_steps=32, report_to=[], use_cpu=True)
    assert not sync_each_batch_for_static_graph(nn.Linear(2, 2), accumulation)
    assert not sync_each_batch_for_static_graph("thinkingmachines/TML-d24-varloop-research", accumulation)
    assert accumulation.accelerator_config.gradient_accumulation_kwargs is None


def test_convert_inkling_lora_for_vllm(tmp_path):
    import json
    from safetensors.torch import load_file, save_file
    from atpgllm.training.inkling_kernels import convert_inkling_lora_for_vllm

    src = tmp_path / "hf_adapter"
    src.mkdir()
    weights = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": torch.randn(4, 16),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight": torch.randn(16, 4),
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.gate_proj.lora_A.weight": torch.randn(4, 16),
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.linear.lora_B.weight": torch.randn(16, 4),
    }
    save_file(weights, str(src / "adapter_model.safetensors"))
    (src / "adapter_config.json").write_text(
        json.dumps({"r": 4, "target_modules": ["q_proj.linear", "o_proj.linear", "o_proj.gate_proj"]})
    )

    dst = convert_inkling_lora_for_vllm(src, tmp_path / "vllm_adapter")
    out_w = load_file(str(dst / "adapter_model.safetensors"))
    out_cfg = json.loads((dst / "adapter_config.json").read_text())
    assert "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight" in out_w
    assert "base_model.model.model.llm.layers.0.attn.gate_attn.lora_A.weight" in out_w
    assert "base_model.model.model.llm.layers.0.attn.wo_ud.lora_B.weight" in out_w
    assert out_cfg["target_modules"] == ["wq_du", "wo_ud", "gate_attn"]


def _checkpoint(tmp_path, name, architectures):
    import json

    path = tmp_path / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"architectures": architectures}))
    return path


def test_is_inkling_checkpoint_reads_the_architecture(tmp_path, monkeypatch):
    from atpgllm.training.inkling_kernels import is_inkling_checkpoint

    assert is_inkling_checkpoint(_checkpoint(tmp_path, "tml", ["Inkling2LoopForConditionalGeneration"]))
    assert is_inkling_checkpoint(str(_checkpoint(tmp_path, "inkling2", ["Inkling2ForConditionalGeneration"])))
    assert not is_inkling_checkpoint(_checkpoint(tmp_path, "granite", ["GraniteForCausalLM"]))
    assert not is_inkling_checkpoint(tmp_path / "missing_dir_is_read_as_a_hub_id")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not is_inkling_checkpoint("nobody/not-a-cached-model")


def test_inkling_adapters_are_served_with_lora_not_merged(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "star"))
    sys.modules.pop("rationalize", None)
    import rationalize

    assert not rationalize.serve_merged_export(str(_checkpoint(tmp_path, "tml", ["Inkling2LoopForConditionalGeneration"])))
    assert rationalize.serve_merged_export(str(_checkpoint(tmp_path, "granite", ["GraniteForCausalLM"])))
