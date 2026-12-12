#!/usr/bin/env python
"""Smoke tests of atpgllm.training.self_distill on a real checkpoint (TML-d24-varloop-research).

One GPU, LoRA on the attention projections, a 4-example toy dataset and a stub verifier.
Writes a JSON report and exits 1 when any check fails.

    python scripts/self_distill/smoke_tml.py --out runs/self_distill_smoke/report.json

Checks: (0) the module's head path reproduces model(...).logits, (1) student and teacher
positions align although their prompts differ in length, (2) gradients reach the student
LoRA only, (3) identical inputs and weights give zero divergence, (4) kl_clip bounds an
injected logit spike, (5) the frozen teacher stays bitwise fixed and the EMA teacher moves
by the decay, (6) a few training steps stay finite, do not grow memory, and the verifier
gate drops passing rollouts.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from atpgllm.training.self_distill import (
    SDFT_TEACHER_TEMPLATE,
    SelfDistillConfig,
    SelfDistiller,
    build_batch,
    chat_prompt_ids,
    teacher_messages,
    token_divergence,
    zero_pass_rows,
)

EXAMPLES = [
    ("What is 17 * 23? Reply with the number only.",
     "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391. The answer is 391."),
    ("Which two-input logic gate outputs 1 only when both inputs are 1? Reply with its name only.",
     "The AND gate outputs 1 only when both of its inputs are 1. The answer is AND."),
    ("A stuck-at-0 fault sits on net n. To which value must a test drive n? Reply with 0 or 1 only.",
     "The fault holds n at 0, so the good machine must drive n to 1 for the two machines to differ. The answer is 1."),
    ("What is 2 to the power of 10? Reply with the number only.",
     "2^10 = 1024. The answer is 1024."),
]
LORA_TARGETS = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"]


def _ids(out):
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return [int(t) for t in out]


def load(model_name: str, rank: int, alpha: int):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from atpgllm.training.inkling_kernels import patch_inkling_flex_attention
    from atpgllm.training.model_utils import _from_pretrained_safe_kernels, _resolve_auto_model_class

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    auto_cls, concrete_cls = _resolve_auto_model_class(model_name)
    kwargs = {"torch_dtype": torch.bfloat16, "trust_remote_code": True, "device_map": {"": 0}}
    if concrete_cls is not None and not getattr(concrete_cls, "_supports_sdpa", True):
        kwargs["attn_implementation"] = "eager"
    base = _from_pretrained_safe_kernels(auto_cls, model_name, kwargs)
    patch_inkling_flex_attention(base)
    for p in base.parameters():
        p.requires_grad_(False)
    lora = LoraConfig(r=rank, lora_alpha=alpha, target_modules=LORA_TARGETS, lora_dropout=0.0,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)
    model.eval()
    return tok, model


def eos_ids(tok, model) -> set[int]:
    ids = set()
    for src in (getattr(model.generation_config, "eos_token_id", None), tok.eos_token_id):
        if isinstance(src, int):
            ids.add(src)
        elif src:
            ids.update(int(x) for x in src)
    return ids


def generate(model, tok, prompts: list[list[int]], max_new_tokens: int, temperature: float, seed: int):
    """Sample one completion per prompt with HF generate. Completions end at the first EOS."""
    pad = tok.pad_token_id
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), do_sample=True,
                             temperature=temperature, top_p=0.95, max_new_tokens=max_new_tokens,
                             pad_token_id=pad)
    stops = eos_ids(tok, model)
    completions = []
    for row in out[:, width:].tolist():
        comp = []
        for t in row:
            comp.append(t)
            if t in stops:
                break
        while comp and comp[-1] == pad and pad not in stops:
            comp.pop()
        completions.append(comp)
    return completions


def mib(x: int) -> float:
    return round(x / 2**20, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="thinkingmachines/TML-d24-varloop-research")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args()

    report: dict = {"model": args.model, "checks": {}, "env": {
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}}
    import transformers
    report["env"]["transformers"] = transformers.__version__

    def record(name: str, passed: bool, **details):
        report["checks"][name] = {"passed": bool(passed), **details}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(details, default=str)}", flush=True)

    t0 = time.time()
    tok, model = load(args.model, args.lora_rank, args.lora_alpha)
    report["env"]["load_seconds"] = round(time.time() - t0, 1)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    report["env"]["trainable_params"] = sum(p.numel() for _, p in trainable)
    report["env"]["lora_dtype"] = str(trainable[0][1].dtype)
    pad = tok.pad_token_id

    student_msgs = [[{"role": "user", "content": q}] for q, _ in EXAMPLES]
    teacher_msgs = [teacher_messages(m, ref, SDFT_TEACHER_TEMPLATE) for m, (_, ref) in zip(student_msgs, EXAMPLES)]
    student = [chat_prompt_ids(tok, m) for m in student_msgs]
    teacher = [chat_prompt_ids(tok, m) for m in teacher_msgs]
    plain = [_ids(tok.apply_chat_template(m, add_generation_prompt=False, tokenize=True)) for m in student_msgs]
    header = student[0][len(plain[0]):] if student[0][:len(plain[0])] == plain[0] else []
    report["env"]["generation_header"] = tok.decode(header)
    report["env"]["student_prompt_tail"] = tok.decode(student[0][-24:])
    report["env"]["teacher_prompt_tail"] = tok.decode(teacher[0][-24:])

    completions = generate(model, tok, student, args.max_new_tokens, 1.0, seed=0)
    report["env"]["completion_lengths"] = [len(c) for c in completions]
    report["env"]["completion_0"] = tok.decode(completions[0])

    # 0. Head path: project(decoder hidden) against model(...).logits.
    base_distiller = SelfDistiller(model, SelfDistillConfig())
    probe = torch.tensor([student[0] + completions[0]], device="cuda")
    diff = base_distiller.head_max_abs_diff(probe)
    record("0_head_path", diff < 1e-3, max_abs_logit_diff=diff, softcap=base_distiller.softcap,
           logits_scaling=base_distiller.logits_scaling)

    # 1. Alignment across different prompt lengths.
    batch = build_batch(student, teacher, completions, pad)
    tok_ok = all(torch.equal(ids.reshape(-1)[index + 1], batch.targets)
                 for ids, index in ((batch.student_ids, batch.student_index),
                                    (batch.teacher_ids, batch.teacher_index)))
    # Both prompts must end at the same boundary: the generation header, or, for templates
    # without one (TML, where the model writes its own role token), the closing token of the user turn.
    boundary = header or student[0][-1:]
    header_ok = all(p[-len(boundary):] == boundary for p in student + teacher)
    longer = all(len(t) > len(s) for s, t in zip(student, teacher))
    # Each side's logits in the padded batch must match the same row run alone, up to bf16 and
    # MoE routing noise. A one-position shift must not, which shows the check can see a misalignment.
    fwd = SelfDistillConfig(divergence="forward_kl")

    def side_logits(b, side):
        with torch.no_grad():
            b = b.to("cuda")
            ids, mask, index = ((b.student_ids, b.student_mask, b.student_index) if side == "student"
                                else (b.teacher_ids, b.teacher_mask, b.teacher_index))
            return base_distiller.project(base_distiller._hidden(ids, mask, index))

    singles = [build_batch([student[i]], [teacher[i]], [completions[i]], pad) for i in range(len(student))]
    side_stats, shifted = {}, {}
    for side in ("student", "teacher"):
        packed = side_logits(batch, side)
        alone = torch.cat([side_logits(b, side) for b in singles])
        kl = token_divergence(packed, alone, fwd)  # KL(alone || packed) per position
        side_stats[side] = {"kl_max": float(kl.max()), "kl_mean": float(kl.mean()),
                            "argmax_agree": float((packed.argmax(-1) == alone.argmax(-1)).float().mean())}
        shifted[side] = float(token_divergence(packed[:-1], alone[1:], fwd).mean())
        del packed, alone
    per_token = base_distiller.divergence_per_token(batch).cpu()
    solo = torch.cat([base_distiller.divergence_per_token(b).cpu() for b in singles])
    gap = (per_token - solo).abs()
    worst = int(gap.argmax())
    aligned = all(s["kl_max"] < 0.15 and s["argmax_agree"] >= 0.9 for s in side_stats.values())
    control = all(v > 10 * side_stats[k]["kl_mean"] and v > 0.5 for k, v in shifted.items())
    record("1_alignment", tok_ok and header_ok and longer and aligned and control,
           targets_match=tok_ok, same_prompt_boundary=header_ok, teacher_prompts_longer=longer,
           student_prompt_lengths=[len(s) for s in student], teacher_prompt_lengths=[len(t) for t in teacher],
           positions=int(batch.targets.numel()), batch_vs_single=side_stats, shifted_by_one_kl_mean=shifted,
           mean_divergence=float(per_token.mean()),
           divergence_batch_vs_single={"max_abs_gap": float(gap.max()), "median_abs_gap": float(gap.median()),
                                       "at_worst_single": float(solo[worst]), "at_worst_batch": float(per_token[worst]),
                                       "corr": float(torch.corrcoef(torch.stack([per_token, solo]))[0, 1])})

    # 2. Gradient isolation.
    model.zero_grad(set_to_none=True)
    loss, stats = base_distiller.loss(batch)
    loss.backward()
    grads = [(n, p.grad) for n, p in trainable]
    finite = all(g is not None and bool(torch.isfinite(g).all()) for _, g in grads)
    b_nonzero = all(float(g.abs().sum()) > 0 for n, g in grads if "lora_B" in n)
    frozen_none = all(p.grad is None for p in model.parameters() if not p.requires_grad)
    teacher_clean = all(not t.requires_grad and t.grad is None for t in base_distiller.teacher_weights.values())
    record("2_gradient_isolation", finite and b_nonzero and frozen_none and teacher_clean,
           loss=float(loss), all_student_grads_finite=finite, lora_B_grads_nonzero=b_nonzero,
           frozen_grads_none=frozen_none, teacher_copy_has_no_grad=teacher_clean,
           grad_norm=float(torch.sqrt(sum((g.float() ** 2).sum() for _, g in grads))))
    model.zero_grad(set_to_none=True)
    del loss

    # 3. Zero divergence with identical inputs and weights.
    same = build_batch(student, student, completions, pad)
    values = {}
    for div in ("forward_kl", "reverse_kl", "jsd"):
        d = SelfDistiller(model, SelfDistillConfig(divergence=div))
        with torch.no_grad():
            value, _ = d.loss(same)
        values[div] = float(value)
        values[div + "_max_token"] = float(d.divergence_per_token(same).abs().max())
    record("3_zero_divergence", all(abs(values[k]) < 1e-5 for k in ("forward_kl", "reverse_kl", "jsd")), **values)

    # 4. Pointwise clipping of an injected spike on real TML logits.
    clip = 0.06
    with torch.no_grad():
        t_hidden = base_distiller._teacher_hidden(batch.to("cuda"))[:8]
        t_logits = base_distiller.project(t_hidden)
    s_logits = t_logits.clone()
    # Push the teacher's least likely token 30 above the row maximum, so the student puts nearly
    # all its mass where the teacher puts almost none.
    spike_token = int(t_logits[3].argmin())
    s_logits[3, spike_token] = t_logits[3].max() + 30.0
    s_logits.requires_grad_(True)
    raw = token_divergence(s_logits, t_logits, SelfDistillConfig(divergence="forward_kl"))
    clipped = token_divergence(s_logits, t_logits, SelfDistillConfig(divergence="forward_kl", kl_clip=clip))
    clipped.sum().backward()
    ls = torch.log_softmax(s_logits.detach(), -1)
    lt = torch.log_softmax(t_logits, -1)
    terms = (lt.exp() * (lt - ls)).clamp(max=clip)
    vocab = t_logits.shape[-1]
    record("4_kl_clip", bool(torch.isfinite(clipped).all()) and bool(torch.isfinite(s_logits.grad).all())
           and float(terms.max()) <= float(torch.tensor(clip)) and float(clipped[3]) <= clip * vocab
           and float(raw[3]) > 1.0 and float(clipped[3]) < float(raw[3]),
           raw_at_spike=float(raw[3]), clipped_at_spike=float(clipped[3]), clip=clip, vocab=vocab,
           max_term=float(terms.max()), grad_finite=bool(torch.isfinite(s_logits.grad).all()))
    del t_hidden, t_logits, s_logits, raw, clipped, terms, ls, lt

    # 5. Teacher update behaviour after real optimizer steps.
    frozen_sample = [(n, p) for n, p in model.named_parameters() if not p.requires_grad and p.numel() <= 20_000_000]
    frozen_sample = frozen_sample[:8] + frozen_sample[-8:]
    frozen_before = {n: p.detach().cpu().clone() for n, p in frozen_sample}
    frozen = SelfDistiller(model, SelfDistillConfig(teacher_mode="frozen"))
    copy_before = {n: t.clone() for n, t in frozen.teacher_weights.items()}
    probe_ids = torch.tensor([student[1] + completions[1]], device="cuda")

    def teacher_logits(dist):
        with torch.no_grad(), dist.teacher_weights_applied():
            return model(input_ids=probe_ids, use_cache=False).logits.float().clone()

    probe_before = teacher_logits(frozen)
    student_before = {n: p.detach().clone() for n, p in trainable}
    opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-3)
    loss, _ = frozen.loss(batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    frozen.after_optimizer_step()
    moved = any(not torch.equal(p, student_before[n]) for n, p in trainable)
    copy_same = all(torch.equal(t, copy_before[n]) for n, t in frozen.teacher_weights.items())
    base_same = all(torch.equal(p.detach().cpu(), frozen_before[n]) for n, p in frozen_sample)
    probe_same = torch.equal(teacher_logits(frozen), probe_before)

    decay = 0.99
    ema = SelfDistiller(model, SelfDistillConfig(teacher_mode="ema", ema_decay=decay))
    ema_prev = {n: t.clone() for n, t in ema.teacher_weights.items()}
    loss, _ = ema.loss(batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    ema.after_optimizer_step()
    ema_err = max(float((ema.teacher_weights[n] - (decay * ema_prev[n] + (1 - decay) * p.detach().float())).abs().max())
                  for n, p in trainable)
    ema_moved = any(not torch.equal(ema.teacher_weights[n], ema_prev[n]) for n, _ in trainable)
    record("5_teacher_update", moved and copy_same and base_same and probe_same and ema_err < 1e-6 and ema_moved,
           student_moved=moved, frozen_copy_bitwise_same=copy_same, frozen_base_sample_bitwise_same=base_same,
           frozen_teacher_probe_logits_bitwise_same=probe_same, ema_max_abs_error=ema_err, ema_moved=ema_moved,
           base_tensors_checked=len(frozen_sample))
    del opt, loss, frozen, ema, copy_before, ema_prev, student_before
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Micro training run with generation and the verifier gate, for both presets.
    for preset, cfg in (("sdft", SelfDistillConfig.sdft()), ("opsd", SelfDistillConfig.opsd())):
        dist = SelfDistiller(model, cfg)
        opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-4)
        steps, gate_ok = [], True
        for step in range(args.steps):
            i, j = (2 * step) % 4, (2 * step + 1) % 4
            rows = [i, i, j, j]
            s_prompts = [student[r] for r in rows]
            t_prompts = [teacher[r] for r in rows]
            rollouts = generate(model, tok, s_prompts, args.max_new_tokens, 1.0, seed=100 + step)
            # Stub verifier: the first prompt of each step passes, the second fails.
            passed, distill = zero_pass_rows([EXAMPLES[r][0] for r in rows], rollouts,
                                             lambda prompt, _r, ok=EXAMPLES[i][0]: prompt == ok, group_size=2)
            b = build_batch(s_prompts, t_prompts, rollouts, pad,
                            skip_first_n_tokens=cfg.skip_first_n_tokens, distill=distill)
            gate_ok &= b.kept_rows == [2, 3] and passed == [True, True, False, False]
            loss, stats = dist.loss(b)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            dist.after_optimizer_step()
            value = float(loss)
            del loss, b
            gc.collect()
            torch.cuda.empty_cache()
            steps.append({"loss": value, "rows": stats["rows"], "tokens": stats["tokens"],
                          "allocated_mib": mib(torch.cuda.memory_allocated()),
                          "peak_mib": mib(torch.cuda.max_memory_allocated())})
            print(f"  {preset} step {step}: {steps[-1]}", flush=True)
        finite = all(torch.isfinite(torch.tensor(s["loss"])) for s in steps)
        growth = max(s["allocated_mib"] for s in steps) - steps[0]["allocated_mib"]
        record(f"6_micro_steps_{preset}", finite and gate_ok and growth < 128.0,
               losses=[s["loss"] for s in steps], gate_masks_passing_rows=gate_ok,
               allocated_growth_mib=growth, steps=steps, config=cfg.__dict__)
        del opt, dist
        gc.collect()
        torch.cuda.empty_cache()

    report["passed"] = all(c["passed"] for c in report["checks"].values())
    report["seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"report: {out} passed={report['passed']}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
