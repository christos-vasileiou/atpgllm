# On-policy self-distillation (OPSD and SDFT)

This note records what the two reference implementations actually do, read from their code rather than their papers, and how `atpgllm/training/self_distill.py` maps onto them. Where a paper and its code disagree, the code wins, because the code produced the reported numbers.

| Method | Paper | Code read | Commit |
|---|---|---|---|
| OPSD | Zhao et al., *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models*, arXiv:2601.18734 | `github.com/siyan-zhao/OPSD` (`opsd_trainer.py`, `data_collator.py`, `opsd_train.py`, `scripts/run_opsd_*.sh`) | `ae7d2519`, 2026-09-04 |
| SDFT | Shenfeld et al., *Self-Distillation Enables Continual Learning*, arXiv:2601.19897 | `github.com/idanshen/Self-Distillation` (`distil_trainer.py`, `distil_config.py`, `main.py`), linked from `self-distillation.github.io` | `d7757321`, 2026-04-07 |

Both methods train one model as two policies. The student sees the prompt $x$ and samples a completion $\hat y$. The teacher is the same network conditioned on $x$ plus a privileged reference $y^\star$ (a reference solution in OPSD, a demonstration in SDFT). The loss compares the two next-token distributions at every position of the student's own completion, so there is no reward and no correctness filter.

## 1. Prompt and context formatting

**OPSD** (`data_collator.py`, default `reason_first=False`). The student gets one user turn,

```text
Problem: {problem}

Please reason step by step, and put your final answer within \boxed{}.
```

and the teacher gets one user turn,

```text
Problem: {problem}

Here is a reference solution to this problem:
=== Reference Solution Begin ===
{solution}
=== Reference Solution End ===

After reading the reference solution above, make sure you truly understand the reasoning behind each step — do not copy or paraphrase it. Now, using your own words and independent reasoning, derive the same final answer to the problem above. Think step by step, explore different approaches, and don't be afraid to backtrack or reconsider if something doesn't work out:

Please reason step by step, and put your final answer within \boxed{}.
```

Both go through `apply_chat_template(..., add_generation_prompt=True)`. The Qwen3 `enable_thinking` flag is set separately for each side: `student_thinking` defaults to False and `teacher_thinking` to True, and the non-thinking launch scripts set both to False. The reference appears only inside the user turn, so both prompts end in the same assistant header. A `reason_first` option lets the teacher first write an analysis of the reference and then appends it to the teacher prompt. It is off in every released script.

Layout: both prompt batches are padded on the right to the longest prompt in the batch, and the completion is concatenated after that padding. A shorter prompt therefore has pad tokens between its prompt and its completion. The attention mask zeroes those pads, and also any genuine token equal to `pad_token_id`. Logits are sliced at `[P_max - 1 : -1]`, where $P_{\max}$ is the batch maximum prompt length.

**SDFT** (`main.py`). The teacher prompt rewrites the last user turn with

```text

{original user content}

This is an example for a response to the question:
{demonstration}

Now answer with a response of your own, including the thinking process.
```

and keeps any earlier messages (the science set keeps its system turn). The student prompt is the original message list. Both use TRL's `maybe_apply_chat_template`. Prompts are padded on the left and completions on the right, so every completion starts at the same column, and the loss keeps the last $C$ logits, where $C$ is the padded completion length.

## 2. Teacher weights

| | OPSD | SDFT |
|---|---|---|
| Released setting | `--fixed_teacher`: PEFT `disable_adapter()`, so the teacher is the base model, which equals the initial policy because LoRA starts with $B = 0$ | separate full-weight copy of the model (`ref_model`), no LoRA |
| Update | none | `ref = (1 - a) * ref + a * model` with $a$ = `ref_model_mixup_alpha` = 0.01 at every optimizer step (`ref_model_sync_steps=1`), so the EMA decay is 0.99 |
| Other options | `use_ema_teacher`, decay 0.999, LoRA parameters only, updated after each optimizer step, initialized lazily from the weights after the first step (the teacher equals the live student until then), and a "dynamic" default where the teacher is the current student | none |
| Gradient | teacher forward under `torch.no_grad()` | teacher forward under `torch.no_grad()` |

## 3. Divergence and loss

Write $p_T$ and $p_S$ for the teacher and student next-token distributions at one completion position, both computed from logits divided by the sampling temperature $\tau$. Both repos use the generalized Jensen-Shannon form from GKD with the same `F.kl_div` conventions:

```math
D_{\beta}(p_T \,\|\, p_S) = \beta \, \mathrm{KL}(p_T \,\|\, m) + (1-\beta)\, \mathrm{KL}(p_S \,\|\, m), \qquad m = \beta p_T + (1-\beta) p_S .
```

Here $\beta = 0$ is coded as forward KL, $\mathrm{KL}(p_T \| p_S)$, and $\beta = 1$ as reverse KL, $\mathrm{KL}(p_S \| p_T)$.

**What the released code runs is forward KL in both methods.** The OPSD paper reports JSD with $\beta = 0.5$, but every OPSD launch script passes `--beta 0`. The SDFT README (2026-04-07 update) says all paper results used per-token forward KL, which is the repo default `alpha=0`.

| | OPSD | SDFT |
|---|---|---|
| Vocabulary | full vocabulary (an optional `top_k_loss` keeps the teacher's top $k$ entries and renormalizes, off by default) | full vocabulary |
| Temperature in the loss | logits divided by 1.1 (the sampling temperature) for both sides | logits divided by the sampling temperature, 1.0 |
| Stop gradient | teacher logits come from a `no_grad` forward | same |
| Masking | prompt and pad positions get label $-100$ | first `num_loss_tokens_to_skip` = 3 completion tokens are dropped from the loss, pads are masked |
| Reduction | sum over all kept tokens and vocabulary entries divided by the number of kept tokens | vocabulary sum per token, then mean per sequence, then mean over the batch, divided by gradient accumulation |
| Alternative | `use_tinker_loss`: sampled-token policy gradient with advantage $\log p_T(\hat y_t) - \log p_S(\hat y_t)$, detached | optional truncated importance sampling between vLLM and trainer log-probs (cap 2), applied as one weight per sequence, and an optional entropy quantile mask |

## 4. Stabilization

OPSD clips **each vocabulary term**, not each token. In `generalized_jsd_loss` the elementwise tensor of shape $[B, T, V]$ (batch, position, vocabulary) goes through `jsd.clamp(max=jsd_token_clip)` before the vocabulary sum. A clipped term contributes no gradient, and the divergence of one position can still reach $V$ times the clip value. The default is 0.05, the thinking 8B script uses 0.06, and the non-thinking scripts use $10^{-7}$. The README motivates it by style tokens such as "wait" and "think", whose KL is 6 to 15 times that of math tokens. These values were tuned for Qwen3's vocabulary of about 151k entries and do not carry over directly to TML's vocabulary of about 200k.

OPSD also trains with `max_grad_norm` 0.1, learning rate $5 \times 10^{-6}$, LoRA rank 64 and alpha 128 on every projection. SDFT has no clipping. It relies on the EMA teacher, gradient norm 1, a cosine schedule with 10% warmup, and its importance-sampling correction.

## 5. Rollouts and memory

| | OPSD | SDFT |
|---|---|---|
| Sampler | vLLM colocate (memory 0.6), one rollout per prompt | vLLM colocate (memory 0.3, sleep mode), `num_generations` 1 |
| Sampling | temperature 1.1, top $p$ 0.95, top $k$ 20, 1024 new tokens | temperature 1.0, top $p$ 1.0, 1024 prompt and 1024 completion tokens |
| Batch | 2 prompts per device, accumulation 2, 8 GPUs | 1 prompt per device, accumulation 32 |
| Logit memory | student logits sliced to the completion, teacher logits under `no_grad`, `torch.cuda.empty_cache()` between forwards, full vocabulary `log_softmax` in the logits dtype | `logits_to_keep` restricts logits to the completion, `log_softmax` over the full vocabulary for both models, one sample per forward |

Neither repo avoids the full $[T, V]$ log-probability tensors. For TML this matters: 26k completion tokens times 200k entries is about 10 GB per tensor in bf16.

## 6. This branch

`atpgllm/training/self_distill.py` keeps the loss and teacher semantics of both repos behind one config and changes only the mechanics that do not fit a 26B MoE trained with LoRA.

| Config field | Values | Source |
|---|---|---|
| `teacher_mode` | `"frozen"` (OPSD) or `"ema"` (SDFT) | both |
| `ema_decay` | default 0.99 | SDFT's $1 - a$ |
| `divergence` | `"forward_kl"`, `"reverse_kl"`, `"jsd"` (with `jsd_beta`) | both, same formulas as `F.kl_div` above |
| `kl_clip` | clamp on each vocabulary term before the vocabulary sum | OPSD `jsd_token_clip` |
| `skip_first_n_tokens` | completion positions removed from the loss | SDFT `num_loss_tokens_to_skip` |
| `temperature` | divides both logits | both |
| `reduction` | `"token"` (OPSD) or `"sequence"` (SDFT) | both |

`SelfDistillConfig.opsd()` and `SelfDistillConfig.sdft()` return the released settings above. Differences from the reference code, each for a stated reason:

1. **Teacher weights live in an fp32 copy of the trainable (LoRA) parameters**, created when the distiller is built, and swapped into the model only for the teacher forward. With `"frozen"` the copy never changes, so the teacher is the initial policy even when training starts from a nonzero adapter. With a fresh adapter this equals OPSD's `disable_adapter()`. With `"ema"` the copy follows `teacher = d * teacher + (1 - d) * student` after each optimizer step. It stays fp32 because a bf16 EMA with $d = 0.99$ stalls when $(1-d)x$ falls below bf16 resolution. SDFT's full second model does not fit next to a 26B student, so the EMA covers the LoRA parameters only.
2. **The teacher forward runs first**, under `no_grad` and in eval mode (so LoRA dropout cannot make the target random), and the swap is undone in a `finally` block before the student forward builds its graph.
3. **Rows are packed without padding in the middle.** Each row is prompt, completion, then pads, and the hidden state at position $P_i - 1 + j$ predicts completion token $j$ of row $i$. Student and teacher positions are gathered into the same flat order, so prompt lengths may differ freely.
4. **No full logits.** Only the decoder runs on the full sequence. The LM head, logit scaling, final softcap, temperature and fp32 `log_softmax` are applied in chunks of completion positions, and each student chunk is recomputed in backward (gradient checkpointing). Peak extra memory is one chunk of $[\text{chunk}, V]$ fp32 tensors instead of $[T, V]$. The decoder, head, softcap and scaling come from `inkling_kernels._resolve_backbone_for_flce`, the same path the Liger SFT loss uses. The LM head must be frozen, because both sides share it.
5. **Verifier gating.** `zero_pass_rows` calls `verifier_fn(prompt, rollout) -> bool` on every rollout and marks for distillation only the rollouts of prompts where all $k$ samples failed. Rollouts of prompts with at least one pass are left for verifier RL.
6. Left out on purpose: vLLM sampling, importance-sampling correction, teacher top $k$, `reason_first`, and entropy masks. None is needed for the loss itself, and each can be added where the module is wired into a trainer.

The module runs the decoder directly, outside any DDP wrapper, so it is single process as written. Wiring it into the multi-GPU GRPO trainers is separate work.

## 7. Tests

**CPU unit tests.** `tests/unit/test_self_distill.py` (24 tests) runs in a few seconds on a tiny Llama with LoRA and a tiny Gemma2 with a final softcap. It checks the three divergences and the clip against a copy of OPSD's `generalized_jsd_loss`, batch packing and target alignment, zero divergence through the model for all three divergences, the head path against `model(...).logits` with and without softcap, gradient isolation, the frozen and EMA teachers, the verifier gate, sequence reduction, the teacher templates, dropout in the teacher forward, and a few training steps with the gate.

```bash
PYTHONPATH=$PWD python -m pytest tests/unit/test_self_distill.py -q
```

**TML smoke test on juno.** `scripts/self_distill/smoke_tml.py` loads TML-d24-varloop-research in bf16 on one GPU and adds LoRA with r 32 and alpha 64 on `q_proj.linear`, `k_proj.linear`, `v_proj.linear`, `o_proj.linear` and `o_proj.gate_proj` (17.5M trainable parameters, fp32). The data are four toy prompts with references, two rollouts per prompt, and a stub verifier that passes one prompt per step. Job 578552 (H100 NVL, torch 2.11.0, transformers 5.25.0.dev0) passed all eight checks in 158 s after a 36 s load. Report: `runs/self_distill_smoke/report_578552.json`.

| Check | Result |
|---|---|
| 0. Head path | `project(decoder hidden)` equals `model(...).logits` exactly (max abs difference 0.0, softcap 30, scaling 1) |
| 1. Alignment | Prompts of 29 to 46 tokens (student) and 77 to 107 (teacher), 192 completion positions. Every gathered position predicts its target token. Each side's logits in the padded batch match the row run alone (KL at most 0.04 nats, argmax agreement 97 to 98%), while a one-position shift gives 17 to 19 nats |
| 2. Gradient isolation | All LoRA gradients finite, `lora_B` gradients nonzero, every frozen parameter and the teacher copy without gradient |
| 3. Zero divergence | Same prompt and weights on both sides: forward and reverse KL exactly 0, JSD $-8 \times 10^{-10}$ (largest position $6 \times 10^{-8}$) |
| 4. Clip | A student logit 30 above the row maximum on the teacher's least likely token: 30.0 nats unclipped, 0.068 clipped at 0.06, no term above 0.06, finite gradients |
| 5. Teacher update | After real AdamW steps the student moved, while the frozen teacher copy, a sample of 16 base tensors and the teacher's probe logits stayed bitwise identical. The EMA copy moved and matches $0.99 \cdot \text{old} + 0.01 \cdot \text{student}$ within $2 \times 10^{-9}$ |
| 6. Micro training | Four steps each with `SelfDistillConfig.sdft()` and `.opsd()`, rollouts sampled from the current policy. Losses finite (0.011 to 0.086), the gate kept only the two failing rollouts every step, allocated memory flat at 51.0 GB with a 65.2 GB peak |

Two things the smoke test showed about TML specifically.

- **No generation header.** TML's chat template ends the prompt at the user turn's `<|end_message|>`, and the model writes `<|message_model|><|content_thinking|>` itself. These role and channel tokens are therefore the first completion tokens, which is the case SDFT's `skip_first_n_tokens = 3` was written for.
- **Batch shape changes the logits slightly.** A row's logits change a little when it is packed with other rows, and also when the same row only gets extra trailing pads, with or without the flex attention patch. On each side the change stays within 0.04 nats. Forward KL weights student log probabilities by teacher mass, so at positions where the reference-aware teacher favours tokens the student finds very unlikely, the same change moves the divergence more. In the smoke batch the worst position read 9.0 nats packed and 11.0 alone, while the median gap was 0.002 and the correlation 0.997. A separate test (juno job 578564) shows that this is numerical and not a leak of later content. Replacing the second half of each completion with random tokens left every earlier logit bitwise identical (16 of 16 rows, flex and eager attention), while the replaced positions moved by 7 to 9 nats. Only the shape of the forward matters. The same row with 8 extra trailing pads gave bitwise identical logits when both runs took the flex path (rows of 128 tokens or more), and different ones on the eager path (mean KL at most 0.04 nats, 1.8 nats at the worst single position).

```bash
# on juno, from a copy of this tree that sits beside data_preprocessing
sbatch --mail-type=BEGIN,END,FAIL --mail-user="$JOB_MAIL_USER" scripts/self_distill/juno_smoke_tml.sbatch
```
