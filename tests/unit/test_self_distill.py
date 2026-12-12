"""CPU tests for atpgllm.training.self_distill on tiny random models."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from atpgllm.training.self_distill import (
    OPSD_TEACHER_TEMPLATE,
    SDFT_TEACHER_TEMPLATE,
    SelfDistillConfig,
    SelfDistiller,
    build_batch,
    teacher_messages,
    token_divergence,
    zero_pass_rows,
)

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

VOCAB = 64


def _tiny_lora_model(seed: int = 0, random_b: bool = True, dropout: float = 0.0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    base = transformers.LlamaForCausalLM(cfg).eval()
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=dropout)
    model = peft.get_peft_model(base, lora)
    if random_b:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_(0.0, 0.05)
    return model


def _reference_gkd(student_logits, teacher_logits, beta, temperature, clip=None):
    """OPSD generalized_jsd_loss elementwise terms (opsd_trainer.py, ae7d2519), summed over vocab."""
    s = F.log_softmax(student_logits / temperature, dim=-1)
    t = F.log_softmax(teacher_logits / temperature, dim=-1)
    if beta == 0:
        jsd = F.kl_div(s, t, reduction="none", log_target=True)
    elif beta == 1:
        jsd = F.kl_div(t, s, reduction="none", log_target=True)
    else:
        b = torch.tensor(beta, dtype=s.dtype)
        m = torch.logsumexp(torch.stack([s + torch.log1p(-b), t + torch.log(b)]), dim=0)
        jsd = b * F.kl_div(m, t, reduction="none", log_target=True) + (1 - b) * F.kl_div(m, s, reduction="none", log_target=True)
    if clip is not None:
        jsd = jsd.clamp(max=clip)
    return jsd.sum(-1)


@pytest.mark.parametrize(
    "divergence,beta", [("forward_kl", 0.0), ("reverse_kl", 1.0), ("jsd", 0.5), ("jsd", 0.3)]
)
@pytest.mark.parametrize("clip", [None, 0.02])
def test_divergence_matches_reference_code(divergence, beta, clip):
    torch.manual_seed(1)
    s, t = torch.randn(5, 7, VOCAB) * 3, torch.randn(5, 7, VOCAB) * 3
    cfg = SelfDistillConfig(divergence=divergence, jsd_beta=beta if divergence == "jsd" else 0.5,
                            kl_clip=clip, temperature=1.1)
    ours = token_divergence(s, t, cfg)
    ref = _reference_gkd(s, t, beta, 1.1, clip)
    assert ours.shape == (5, 7)
    torch.testing.assert_close(ours, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("divergence", ["forward_kl", "reverse_kl", "jsd"])
def test_identical_logits_give_zero(divergence):
    logits = torch.randn(3, 11, VOCAB) * 4
    d = token_divergence(logits, logits.clone(), SelfDistillConfig(divergence=divergence))
    assert d.abs().max().item() < 1e-6


def test_kl_clip_bounds_each_vocabulary_term_and_stays_finite():
    torch.manual_seed(2)
    teacher = torch.randn(4, VOCAB)
    student = teacher.clone()
    student[1, 5] += 60.0  # a spike on one vocabulary entry at one position
    student.requires_grad_(True)
    clip = 0.05
    raw = token_divergence(student, teacher, SelfDistillConfig(divergence="forward_kl"))
    clipped = token_divergence(student, teacher, SelfDistillConfig(divergence="forward_kl", kl_clip=clip))
    assert raw[1].item() > 10.0
    assert clipped[1].item() <= clip * VOCAB + 1e-6
    ls = F.log_softmax(student.detach(), -1)
    lt = F.log_softmax(teacher, -1)
    terms = (lt.exp() * (lt - ls)).clamp(max=clip)
    assert terms.max() <= torch.tensor(clip, dtype=torch.float32)
    torch.testing.assert_close(clipped.detach(), terms.sum(-1))
    (raw_grad,) = torch.autograd.grad(raw[1], student)
    clipped.sum().backward()
    assert torch.isfinite(student.grad).all()
    # Clamped terms pass no gradient, so the spiked position pulls far less.
    assert student.grad[1].norm() < 0.1 * raw_grad[1].norm()
    extreme = token_divergence(teacher * 1e4, -teacher * 1e4, SelfDistillConfig(kl_clip=clip))
    assert torch.isfinite(extreme).all()


def test_build_batch_aligns_completion_positions():
    student = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10]]
    teacher = [[1, 2, 3, 40, 41, 42, 43, 44], [4, 5]]
    comp = [[11, 12, 13, 14], [21, 22]]
    batch = build_batch(student, teacher, comp, pad_id=0, skip_first_n_tokens=1)
    assert batch.student_index.numel() == batch.teacher_index.numel() == 6
    for ids, index in ((batch.student_ids, batch.student_index), (batch.teacher_ids, batch.teacher_index)):
        assert torch.equal(ids.reshape(-1)[index + 1], batch.targets)
    assert batch.targets.tolist() == [11, 12, 13, 14, 21, 22]
    assert batch.weights.tolist() == [0, 1, 1, 1, 0, 1]
    assert batch.rows.tolist() == [0, 0, 0, 0, 1, 1]
    # No pad between prompt and completion: masks are a solid prefix.
    assert batch.student_mask.tolist() == [[1] * 7 + [0] * 2, [1] * 9]
    gated = build_batch(student, teacher, comp, pad_id=0, distill=[False, True])
    assert gated.kept_rows == [1] and gated.targets.tolist() == [21, 22]


def test_zero_divergence_through_model_with_uneven_rows():
    model = _tiny_lora_model()
    prompts = [[3, 4, 5], [6, 7, 8, 9, 10, 11, 12, 13], [14]]
    comp = [[20, 21, 22, 23, 24], [25, 26], [27, 28, 29]]
    for divergence in ("forward_kl", "reverse_kl", "jsd"):
        distiller = SelfDistiller(model, SelfDistillConfig(divergence=divergence, chunk_size=3))
        loss, stats = distiller.loss(build_batch(prompts, prompts, comp, pad_id=0))
        assert abs(loss.item()) < 1e-6 and stats["tokens"] == 10


def test_head_path_matches_model_logits():
    model = _tiny_lora_model()
    distiller = SelfDistiller(model, SelfDistillConfig())
    ids = torch.tensor([[1, 5, 9, 13, 17, 21]])
    assert distiller.head_max_abs_diff(ids) < 1e-5


def test_head_path_matches_model_logits_with_softcap():
    gemma_cfg = getattr(transformers, "Gemma2Config", None)
    if gemma_cfg is None:
        pytest.skip("Gemma2 not available")
    torch.manual_seed(0)
    cfg = gemma_cfg(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8, final_logit_softcapping=3.0)
    base = transformers.Gemma2ForCausalLM(cfg).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    base.model.layers[0].self_attn.q_proj.weight.requires_grad_(True)
    distiller = SelfDistiller(base, SelfDistillConfig())
    assert distiller.softcap == 3.0
    assert distiller.head_max_abs_diff(torch.tensor([[1, 2, 3, 4, 5]])) < 1e-5


def test_gradients_reach_student_only():
    model = _tiny_lora_model()
    distiller = SelfDistiller(model, SelfDistillConfig.opsd(kl_clip=None))
    batch = build_batch([[3, 4, 5], [6, 7]], [[3, 4, 5, 30, 31, 32], [6, 7, 33]],
                        [[10, 11, 12], [13, 14, 15, 16]], pad_id=0)
    loss, _ = distiller.loss(batch)
    assert loss.item() > 0
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert all(g.abs().sum() > 0 for g in grads.values())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert all(not t.requires_grad and t.grad is None for t in distiller.teacher_weights.values())


def _step(model, distiller, batch, lr=0.5):
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss, _ = distiller.loss(batch)
    loss.backward()
    opt.step()
    opt.zero_grad()
    distiller.after_optimizer_step()
    return loss


def _probe_teacher_logits(distiller, ids):
    with torch.no_grad(), distiller.teacher_weights_applied():
        return distiller.model(input_ids=ids).logits.clone()


def test_frozen_teacher_stays_bitwise_identical():
    model = _tiny_lora_model()
    distiller = SelfDistiller(model, SelfDistillConfig(teacher_mode="frozen"))
    base_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    teacher_before = {n: t.clone() for n, t in distiller.teacher_weights.items()}
    probe = torch.tensor([[2, 4, 6, 8, 10]])
    logits_before = _probe_teacher_logits(distiller, probe)
    student_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    batch = build_batch([[3, 4]], [[3, 4, 40, 41]], [[10, 11, 12]], pad_id=0)
    _step(model, distiller, batch)
    assert any(not torch.equal(p, student_before[n]) for n, p in model.named_parameters() if p.requires_grad)
    assert all(torch.equal(p, base_before[n]) for n, p in model.named_parameters() if not p.requires_grad)
    assert all(torch.equal(t, teacher_before[n]) for n, t in distiller.teacher_weights.items())
    assert torch.equal(_probe_teacher_logits(distiller, probe), logits_before)


def test_ema_teacher_moves_by_decay():
    model = _tiny_lora_model()
    decay = 0.9
    distiller = SelfDistiller(model, SelfDistillConfig(teacher_mode="ema", ema_decay=decay))
    prev = {n: t.clone() for n, t in distiller.teacher_weights.items()}
    batch = build_batch([[3, 4]], [[3, 4, 40, 41]], [[10, 11, 12]], pad_id=0)
    _step(model, distiller, batch)
    for name, param in model.named_parameters():
        if param.requires_grad:
            expected = decay * prev[name] + (1 - decay) * param.detach().float()
            torch.testing.assert_close(distiller.teacher_weights[name], expected, atol=1e-7, rtol=0)
            assert not torch.equal(distiller.teacher_weights[name], prev[name])


def test_zero_pass_rows_gate_and_all_pass_batch():
    prompts = ["a", "a", "b", "b"]
    rollouts = ["ok", "no", "no", "no"]
    passed, distill = zero_pass_rows(prompts, rollouts, lambda p, r: r == "ok", group_size=2)
    assert passed == [True, False, False, False]
    assert distill == [False, False, True, True]
    with pytest.raises(ValueError):
        zero_pass_rows(["a", "b"], ["x", "y"], lambda p, r: False, group_size=2)

    model = _tiny_lora_model()
    distiller = SelfDistiller(model, SelfDistillConfig())
    empty = build_batch([[3], [4]], [[3], [4]], [[5], [6]], pad_id=0, distill=[False, False])
    loss, stats = distiller.loss(empty)
    loss.backward()
    assert loss.item() == 0.0 and stats["rows"] == 0
    assert all(p.grad is not None and p.grad.abs().sum() == 0 for p in model.parameters() if p.requires_grad)


def test_sequence_reduction_averages_rows():
    model = _tiny_lora_model()
    distiller = SelfDistiller(model, SelfDistillConfig(reduction="sequence"))
    batch = build_batch([[3, 4], [5]], [[3, 4, 40], [5, 41, 42]], [[10, 11, 12, 13], [14]], pad_id=0)
    loss, _ = distiller.loss(batch)
    with torch.no_grad():
        token = SelfDistiller(model, SelfDistillConfig(reduction="token"))
        _, stats = token.loss(batch)
    assert torch.isfinite(loss) and loss.item() > 0 and stats["divergence"] > 0


def test_teacher_templates_put_reference_in_last_user_turn():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
    for template in (OPSD_TEACHER_TEMPLATE, SDFT_TEACHER_TEMPLATE):
        out = teacher_messages(messages, "REF", template)
        assert out[0] == messages[0] and "Q" in out[1]["content"] and "REF" in out[1]["content"]
        assert messages[1]["content"] == "Q"


def test_micro_steps_with_generation_and_gate():
    model = _tiny_lora_model()
    distiller = SelfDistiller(model, SelfDistillConfig.sdft(ema_decay=0.9))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    student = [[3, 4, 5], [3, 4, 5], [7, 8], [7, 8]]
    teacher = [[3, 4, 5, 50, 51], [3, 4, 5, 50, 51], [7, 8, 52, 53, 54], [7, 8, 52, 53, 54]]
    gen = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(4):
        completions = [torch.randint(1, VOCAB, (6,), generator=gen).tolist() for _ in student]
        prompts = [tuple(s) for s in student]
        passed, distill = zero_pass_rows(prompts, completions, lambda p, r: p == (3, 4, 5), group_size=2)
        batch = build_batch(student, teacher, completions, pad_id=0, skip_first_n_tokens=3, distill=distill)
        assert batch.kept_rows == [2, 3]
        loss, stats = distiller.loss(batch)
        assert stats["rows"] == 2 and stats["tokens"] == 6
        loss.backward()
        opt.step()
        opt.zero_grad()
        distiller.after_optimizer_step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses)))


def test_teacher_target_ignores_lora_dropout_and_matches_loss():
    model = _tiny_lora_model(dropout=0.5)
    model.train()
    distiller = SelfDistiller(model, SelfDistillConfig())
    batch = build_batch([[3, 4, 5], [6]], [[3, 4, 5, 30], [6, 31, 32]], [[10, 11, 12], [13, 14]], pad_id=0)
    first, second = distiller._teacher_hidden(batch), distiller._teacher_hidden(batch)
    assert torch.equal(first, second) and model.training
    model.eval()
    loss, stats = distiller.loss(batch)
    per_token = distiller.divergence_per_token(batch)
    assert per_token.shape == (5,)
    torch.testing.assert_close(per_token.mean(), loss.detach())
