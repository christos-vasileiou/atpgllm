"""
training_code.py
===================

This module provides a robust starting point for fine‑tuning a quantized
large language model (LLM) using Low‑Rank Adaptation (LoRA).  It shows
how to perform classic supervised fine‑tuning (SFT) and illustrates how to
adapt the same setup for reinforcement learning with verifiable rewards
(e.g. Group Relative Policy Optimisation, GRPO).

UNDERSTANDING TOOL-CALLING IN THIS CONTEXT
==========================================

This code implements an "implicit tool-calling" pattern where the model learns
to generate structured outputs that YOUR CODE then verifies against real
simulations. Here's how it works:

1. TRAINING (SFT Phase):
   - Model sees examples with structured output (SNAPSHOT, INPUT_VECTOR, etc.)
   - Model learns to generate valid test vectors and predict simulation results
   - This is like teaching the model "how to call" a simulation tool

2. REINFORCEMENT (GRPO Phase):
   - Model generates test vectors (the "tool call arguments")
   - YOUR CODE runs ACTUAL fault simulation with model's predicted inputs
   - Rewards are based on whether the simulation confirms the model's predictions
   - Model improves at generating inputs that ACTUALLY detect faults

KEY INSIGHT: The model never runs simulations itself! It learns to:
   - Predict what inputs to use (like filling tool arguments)
   - Predict what the simulation will return (like anticipating tool results)
   - The reward function runs real simulations to verify predictions

This is functionally equivalent to HuggingFace's native tool-calling API
(with apply_chat_template(tools=[...])), but uses structured text tags
(SNAPSHOT:, INPUT_VECTOR:, etc.) instead of JSON tool_calls.

Dataset Structure
-----------------
The code assumes a dataset organised as an `IterableDatasetDict` with
records containing:

    * `system_content`: instructions or general system prompt for the model.
    * `user_content`: the user's query or problem description.
    * `reasoning_content`: an optional chain‑of‑thought describing how the
      assistant should reason before producing an answer.  It may include
      placeholder variables (e.g. `{fault}`) that will be resolved per example.
    * `answer_content`: the expected final answer.

Additionally, the dataset may include fields such as `fault`, `netlist`,
`input_vector`, `expected_output`, `snapshot` and `detected_faults`.  These
can be used to compute a reward during reinforcement learning via an
external verifier (e.g. `snapshot_verifier`).

The training routines here utilise the HuggingFace `transformers` and
`peft` libraries.  The base model is loaded in 4‑bit quantised form
(`BitsAndBytesConfig`) to reduce GPU memory, and LoRA adapters are
inserted into the attention and feed‑forward layers.  By default the
script uses gradient checkpointing, paged optimisers and gradient
accumulation to further reduce memory usage, following the QLoRA
guidelines.

Example usage (SFT):

```bash
python training_code.py \\
  --model_name meta-llama/Llama-3-8B-Instruct \\
  --train_split "path/to/your/dataset.jsonl" \\
  --output_dir ./finetuned_lora
```

Example usage (GRPO after SFT):

```bash
python training_code.py \\
  --method grpo \\
  --resume_from ./finetuned_lora \\
  --dataset "path/to/your/dataset.jsonl" \\
  --output_dir ./finetuned_grpo
```

The RL (GRPO) example uses a reward function that:
1. Parses the model's generated INPUT_VECTOR
2. Runs actual fault simulation using that input
3. Compares model's predicted SNAPSHOT with real simulation
4. Returns higher rewards for inputs that correctly detect faults

Version Requirements:
    - transformers == 4.57.3
    - trl == 0.26.1
    - peft == 0.13.2
    - bitsandbytes == 0.49.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Literal



# =====================================================================
# MIG (Multi-Instance GPU) visibility fix — MUST run before any
# torch / CUDA import so that each DDP rank sees exactly one device.
# =====================================================================
def _setup_mig_visibility() -> None:
    """Restrict each DDP rank to its own MIG instance.

    When ``CUDA_VISIBLE_DEVICES`` contains multiple MIG UUIDs, CUDA
    still exposes only **one** device per process (``cuda:0``).  Without
    this fix the process with ``LOCAL_RANK ≥ 1`` would try to open
    ``cuda:<LOCAL_RANK>`` and crash with *"invalid device ordinal"*.

    By slicing ``CUDA_VISIBLE_DEVICES`` **before** ``import torch`` we
    guarantee every rank sees a single, unique MIG instance as
    ``cuda:0``.

    We must also reset ``LOCAL_RANK`` to ``0`` because libraries like
    ``accelerate`` use it as a CUDA device index (e.g.
    ``torch.distributed.barrier(device_ids=[local_rank])``).  The global
    ``RANK`` and ``WORLD_SIZE`` are left untouched so distributed
    communication is unaffected.
    """
    local_rank = os.environ.get("LOCAL_RANK")
    cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if local_rank is not None and cuda_devices:
        uuids = [u.strip() for u in cuda_devices.split(",") if u.strip()]
        if any(u.startswith("MIG-") for u in uuids) and len(uuids) > 1:
            rank = int(local_rank)
            if rank < len(uuids):
                os.environ["CUDA_VISIBLE_DEVICES"] = uuids[rank]
                # Each process now sees exactly one device (cuda:0).
                # LOCAL_RANK must reflect this so that accelerate /
                # torch.distributed don't try to address cuda:1+.
                os.environ["LOCAL_RANK"] = "0"

_setup_mig_visibility()


from atpgllm.training._paths import DATA_PREPROCESSING, LIBATPGLLM_ROOT, ensure_data_preprocessing_on_path
ensure_data_preprocessing_on_path()

from datasets import load_dataset
from transformers import AutoTokenizer

from atpgllm.training.tools import TOOLS, fault_simulation_tool_handler
from atpgllm.training.reward_function_factory import RewardFunctionFactory
from atpgllm.llm.reward_funcs import active_reward_objectives
from atpgllm.training.callbacks import (
    BestCheckpointRetentionCallback,
    StopAfterStepCallback,
    ThroughputMetricsCallback,
    ContextLengthHistogramCallback,
    TrainingStateCheckpointCallback,
    patch_trainer_cpu_optimizer_resume,
    read_cumulative_skip_from_checkpoint,
    read_launch_skip_from_checkpoint,
    validate_training_state_checkpoint,
)
from atpgllm.training.git_utils import get_git_info
import wandb

# =====================================================================
# Re-export public names so that existing imports like
#     from training_code import ConversationExample, TrainingMode
# continue to work.
# =====================================================================
from atpgllm.training.conversation import ConversationExample                                # noqa: F401
from atpgllm.training.dataset_utils import (  # noqa: F401
    TrainingMode,
    buffer_streaming_dataset,
    filter_streaming_dataset_by_prompt_length,
    format_dataset_for_training,
)
from atpgllm.training.model_utils import (                                                   # noqa: F401
    load_quantised_model,
    get_lora_config,
    get_qwen_moe_lora_config,
    prepare_lora_model,
    smart_sync_model_config,
    load_model_from_adapter,
    patch_chat_template_for_assistant_mask,
)
from atpgllm.training.moe_utils import (
    ExpertLoadCallback,
    moe_layout,
    resolve_moe_lora_targets,
)


def _resolve_lora_config(
    lora_rank: int,
    lora_alpha: int,
    lora_target_modules: list[str] | None,
    qwen_moe: bool,
) -> "LoraConfig":
    if lora_target_modules is not None:
        return get_lora_config(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
        )
    if qwen_moe:
        return get_qwen_moe_lora_config(r=lora_rank, lora_alpha=lora_alpha)
    return get_lora_config(r=lora_rank, lora_alpha=lora_alpha)


def _apply_moe_lora_targets(model, lora_config, explicit_targets: bool) -> None:
    """Point LoRA at the MoE model's own projection names (``--moe``)."""
    tune_router = os.environ.get("TUNE_MOE_ROUTER", "0").lower() in ("1", "true", "yes")
    targets, fused = resolve_moe_lora_targets(model, tune_router=tune_router)
    if lora_config is not None and not explicit_targets:
        lora_config.target_modules = set(targets)
        print(f"[MoE] LoRA targets resolved from the model: {targets}")
    if fused:
        print(f"[MoE] WARNING: {len(fused)} fused expert parameters (e.g. {fused[0]}) are "
              "not nn.Linear, so LoRA does not reach the experts of this model.")
    if tune_router:
        # Adds the router load-balancing loss to outputs.loss (SFT only;
        # GRPO computes its loss from logits and ignores it).
        model.config.output_router_logits = True


def _expert_load_callback(model) -> list:
    layout = moe_layout(model.config)
    if layout is None:
        print("[MoE] WARNING: --moe set but the config names no expert count.")
        return []
    callback = ExpertLoadCallback(model, *layout)
    if not callback.handles:
        print("[MoE] Router is not an nn.Linear; expert-load logging is off.")
        return []
    print(f"[MoE] Logging expert load over {len(callback.handles)} routers "
          f"({layout[0]} experts, top-{layout[1]}).")
    return [callback]


# =====================================================================
# DDP helpers
# =====================================================================

def _get_device_map(use_ddp: bool) -> str | dict:
    """
    Return the appropriate ``device_map`` for model loading.

    * **DDP mode** (``use_ddp=True``): each ``accelerate`` / ``torchrun``
      process must load the full model on its *own* GPU.  We read the
      ``LOCAL_RANK`` environment variable (set automatically by the
      launcher) and pin to that device.
    * **Single-process mode** (``use_ddp=False``): fall back to
      ``"auto"`` which lets HuggingFace ``accelerate`` spread the model
      across all visible GPUs (useful when the model doesn't fit on one).

    On **MIG** nodes each DDP rank has already been restricted to a
    single MIG instance by :func:`_setup_mig_visibility`, so
    ``torch.cuda.device_count()`` returns 1 and we always use
    ``cuda:0``.
    """
    if not use_ddp:
        return "auto"
    import torch
    # On MIG (or any setup where each rank sees exactly one device),
    # LOCAL_RANK may be >0 but the only valid device is cuda:0.
    if torch.cuda.device_count() <= 1:
        return {"": "cuda:0"}
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    # Make "cuda" mean this rank's GPU. PEFT's load_adapter (Trainer
    # load_best_model_at_end) loads to the default device; without this every
    # rank loaded onto cuda:0 and ranks 1-3 ran out of memory after the last
    # step (reasoning_pilot/sft, W&B rft-training/go69rrkq, 2026-11-04).
    torch.cuda.set_device(local_rank)
    # set_device alone is not enough: PEFT loads adapters to infer_device() == "cuda",
    # which safetensors reads as cuda:0 on every rank (checked on eng-tamale2). Name
    # this rank's GPU instead.
    import peft.peft_model as peft_model
    peft_model.infer_device = lambda: f"cuda:{local_rank}"
    return {"": f"cuda:{local_rank}"}


# =====================================================================
# Training orchestration
# =====================================================================

def train_with_sft(
    model_name: str,
    dataset_path: str,
    output_dir: str,
    resume_from: str = None,
    resume_training_state: bool = False,
    skip_buffer_size: int = 0,
    skip_batch_size: int = 128,
    skip_num_workers: int | None = None,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 1,
    max_steps: int = -1,
    report_to: str = "wandb",
    max_model_len: int = 16384,
    max_prompt_length: int = 4096,
    use_ddp: bool = False,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_target_modules: list[str] | None = None,
    qwen_moe: bool = False,
    moe: bool = False,
    assistant_only_loss: bool = True,
    sft_circuit_validation: bool = False,
    sft_eval_steps: int = 10,
    sft_eval_per_circuit: int = 8,
    save_total_limit: int | None = None,
    sft_learning_rate: float = 2e-4,
    sft_extra_messages: str | None = None,
    sft_extra_fraction: float = 0.5,
    optimizer: str = "adamw",
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    muon_weight_decay: float | None = None,
    **kwargs,
) -> None:
    """
    Perform supervised fine‑tuning (SFT) on a quantised LLM using LoRA
    adapters.  The dataset must be an IterableDataset or JSONL file
    containing the necessary fields.  The resulting LoRA weights will be
    saved in *output_dir*.

    With ``sft_circuit_validation``, audit a repaired local dataset before loading
    weights, evaluate a fixed sample from entire held-out circuit groups at step
    zero and periodically, and save the checkpoint with the lowest validation
    loss. Validation loss measures teacher-forced prediction, not ATPG success.

    Parameters
    ----------
    model_name : str
        HuggingFace Hub identifier of the base model (e.g.
        ``"Qwen/Qwen2.5-72B-Instruct"``).
    dataset_path : str
        Path to a local JSONL file or dataset identifier.
    output_dir : str
        Directory where the LoRA adapter weights and training artefacts
        will be saved.
    resume_from : str, optional
        Path to a previously saved adapter directory to resume training
        from.  Loads the LoRA adapter weights only — training starts
        from step 0 with a fresh optimizer unless
        ``resume_training_state`` is also set.
    resume_training_state : bool
        When *True* **and** ``resume_from`` points to a Trainer
        checkpoint directory (one that contains ``trainer_state.json``,
        ``optimizer.pt``, ``scheduler.pt``, etc.), the full training
        state is restored: optimizer weights, LR schedule position,
        global step / epoch counters, and RNG seeds.  Training resumes
        exactly where it left off.

        Combine the two flags for crash recovery::

            python training_code.py \\
                --resume_from ./output_dir/checkpoint-50 \\
                --resume_training_state \\
                --output_dir ./output_dir ...

        Without ``--resume_training_state``, ``--resume_from`` loads
        only the adapter weights and starts a fresh training run.
    skip_buffer_size : int
        Skip this many training examples from the start of the streaming
        dataset (stream order, after gate filter, chat formatting, and
        ``max_prompt_length`` filtering when using ``messages`` format).
        Use with ``--resume_from`` when restarting SFT on
        the same dataset so already-seen samples are not trained again.
        Independent of ``--resume_training_state`` (which restores step
        counters but does not advance the data stream).
    skip_batch_size : int
        Raw rows per batch for the fast streaming skip/filter pipeline.
    skip_num_workers : int, optional
        Parallel workers for skip/filter/format batches (default: min(16, CPUs)).
    sft_circuit_validation : bool
        Require a local repaired dataset manifest and circuit-disjoint validation.
        Resumed adapters must have matching dataset provenance.
    sft_eval_steps, sft_eval_per_circuit : int
        Evaluation/save interval and maximum distinct faults per held-out circuit.
    max_model_len : int
        Maximum sequence length passed to ``SFTConfig(max_length=...)``.
    max_prompt_length : int
        For ``messages`` format (``assistant_only_loss=True``): drop
        examples whose system+user chat-template length is ``>=`` this
        value. Not applied in legacy ``text`` format.
    use_ddp : bool
        If *True*, use Distributed Data Parallel (DDP) mode.  Each
        ``accelerate`` / ``torchrun`` process loads the full model on its
        own GPU (via ``LOCAL_RANK``).  When *False* the model is loaded
        with ``device_map="auto"`` which spreads it across all visible
        GPUs (pipeline parallelism, no data parallelism).  DDP requires
        the model to fit on a single GPU in 4-bit (e.g. 72B ≈ 36 GB
        fits on H100 80 GB but not A100 40 GB).
    lora_rank, lora_alpha, lora_target_modules
        LoRA hyper-parameters (see :func:`model_utils.get_lora_config`).
        Ignored when ``resume_from`` loads an existing adapter (architecture
        comes from the checkpoint).
    """
    if use_ddp:
        # PartialState is shared: its first initialization fixes the actual
        # NCCL timeout. The validation cache and TRL's main_process_first
        # create it otherwise with the ten-minute default, while rank zero
        # alone re-reads the skipped stream prefix.
        from atpgllm.training.distributed_runtime import initialize_grpo_distributed
        initialize_grpo_distributed(int(kwargs.get("ddp_timeout") or 3600), use_ddp=True)

    data_manifest = dataset_fingerprint = None
    if sft_circuit_validation and (Path(dataset_path) / "program_manifest.json").is_file():
        raise ValueError("--sft_circuit_validation audits v4 single-fault datasets. Program datasets are "
                         "split by circuit at build time and evaluated with scripts/program/evaluate_program.py.")
    if sft_circuit_validation:
        from atpgllm.training.sft_validation import (
            cached_circuit_validation, check_sft_dataset, load_circuit_train,
            prepare_circuit_validation, sft_evaluation_config,
        )
        from atpgllm.training.conversation import grounded_text_enabled
        data_manifest, dataset_fingerprint = check_sft_dataset(dataset_path, resume_from)

    lora_config = _resolve_lora_config(
        lora_rank, lora_alpha, lora_target_modules, qwen_moe,
    )

    # Lazy-import SFTTrainer and SFTConfig
    from trl import SFTTrainer, SFTConfig
    import torch
    print(f"Available GPUs: {torch.cuda.is_available()}, Num GPUs: {torch.cuda.device_count()}")

    # -- Validate resume flags -----------------------------------------
    resume_checkpoint = None
    if resume_training_state:
        if not resume_from:
            raise ValueError(
                "--resume_training_state requires --resume_from to point "
                "to a Trainer checkpoint directory."
            )
        validate_training_state_checkpoint(resume_from)
        resume_checkpoint = resume_from
        print(f"[Resume] Will restore full training state from: {resume_from}")

    # Determine device_map: per-GPU for DDP, "auto" otherwise
    device_map = _get_device_map(use_ddp)
    if use_ddp:
        print(f"[DDP] Enabled – loading model with device_map={device_map}")

    # Load model and tokenizer — either from saved adapter or fresh
    if resume_from:
        print(f"Resuming training from: {resume_from}")
        model, tokenizer = load_model_from_adapter(resume_from, device_map=device_map)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if not tokenizer.eos_token:
            tokenizer.add_special_tokens({"eos_token": "</s>"})
        if not tokenizer.pad_token:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = load_quantised_model(model_name, device_map=device_map)
        if moe:
            _apply_moe_lora_targets(base_model, lora_config, lora_target_modules is not None)
        model = prepare_lora_model(base_model, lora_config)

    # Synchronize the model's config with the tokenizer's special token IDs
    model = smart_sync_model_config(model, tokenizer)

    from atpgllm.training.inkling_kernels import (
        _env_enabled as _kernel_env_enabled,
        liger_flce_available,
        make_liger_flce_sft_trainer_class,
        patch_inkling_flex_attention,
    )
    patch_inkling_flex_attention(model)

    # ------------------------------------------------------------------
    # Loss-mode selection: assistant-only (new, recommended) vs legacy LM.
    # ------------------------------------------------------------------
    if assistant_only_loss:
        # Patch the tokenizer's chat template so SFTTrainer can produce
        # assistant_masks. Qwen2/2.5/3, Granite 3.x/4.1 (start_of_role), and
        # Granite 4.2 (ChatML + XML tools) stock templates lack {% generation %}
        # markers; this injects them around assistant content. No-op for
        # templates that already mark assistant blocks (e.g. Llama-3.1+ Instruct).
        if patch_chat_template_for_assistant_mask(tokenizer):
            print("[SFT] Patched tokenizer chat_template with {% generation %} "
                  "markers for assistant_only_loss=True.")
        sft_format = "messages"
        print("[SFT] Loss mode: assistant-only (system / user / tool-response "
              "tokens are masked out).")
    else:
        sft_format = "text"
        print("[SFT] Loss mode: legacy language modeling (loss over ALL "
              "non-pad tokens, incl. system / user / tool-response).")

    # Load dataset (streaming for memory efficiency)
    data = (load_circuit_train(dataset_path) if sft_circuit_validation
            else load_dataset(dataset_path, split="train", streaming=True))
    eval_dataset = None
    if sft_circuit_validation:
        import hashlib
        # Built once on the main process; the other ranks load the cache.
        validation_key = {
            "dataset_sha256": dataset_fingerprint, "sft_format": sft_format,
            "max_prompt_length": max_prompt_length, "max_model_len": max_model_len,
            "per_circuit": sft_eval_per_circuit,
            "grounded_text": grounded_text_enabled(),
            "chat_template_sha256": hashlib.sha256(
                str(tokenizer.chat_template).encode()).hexdigest(),
        }
        eval_dataset, validation_report = cached_circuit_validation(
            Path(output_dir) / "sft_validation_examples.json", validation_key,
            lambda: prepare_circuit_validation(
                dataset_path, data_manifest, tokenizer, sft_format=sft_format,
                max_prompt_length=max_prompt_length, max_model_len=max_model_len,
                per_circuit=sft_eval_per_circuit,
            ),
        )
        if int(os.environ.get("RANK", "0")) == 0:
            import json
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / "sft_data_manifest.json").write_text(json.dumps({
                "dataset_sha256": dataset_fingerprint,
                "dataset_path": str(Path(dataset_path).resolve()),
                "validation": validation_report,
            }, indent=2) + "\n")
        print(f"[SFT] Fixed validation: {len(eval_dataset)} examples on "
              f"{len(validation_report['circuits'])} unseen circuit groups "
              f"({len(validation_report.get('skipped_circuits', {}))} skipped).")

    # Format dataset into the chosen SFT layout
    train_dataset = format_dataset_for_training(
        data,
        tokenizer,
        TrainingMode.SFT,
        sft_format=sft_format,
        max_prompt_length=max_prompt_length if sft_format == "messages" else None,
        skip_buffer_size=skip_buffer_size if sft_format == "messages" else 0,
        skip_batch_size=skip_batch_size,
        skip_num_workers=skip_num_workers,
        max_model_len=max_model_len if sft_format == "messages" else None,
    )

    pretokenized = False
    if sft_extra_messages:
        # Pre-built conversations (e.g. STaR rationalizations) mixed into the stream.
        if sft_format != "messages":
            raise ValueError("--sft_extra_messages needs assistant_only_loss (messages format)")
        from atpgllm.training.dataset_utils import load_messages_jsonl, mix_in_examples
        extra = load_messages_jsonl(sft_extra_messages)
        train_dataset = mix_in_examples(train_dataset, extra, sft_extra_fraction, seed=42)
        print(f"[SFT] Mixing {len(extra)} examples from {sft_extra_messages} as "
              f"{sft_extra_fraction:.0%} of the training stream.")
        masked = sum(1 for example in extra if example.get("assistant_train") is not None
                     and not all(example["assistant_train"]))
        if masked:
            # Retry examples: their failed first call is context, not a target.
            # Tokenize here so the per-turn masks reach the collator, which applies
            # assistant_masks whenever they are present. The validation set gets the
            # same tokenization (every assistant turn), so its loss is unchanged.
            from atpgllm.training.dataset_utils import (
                pretokenize_with_turn_masks, tokenize_with_turn_masks,
            )
            train_dataset = pretokenize_with_turn_masks(train_dataset, tokenizer)
            if eval_dataset is not None and "messages" in eval_dataset.column_names:
                from datasets import Dataset
                eval_dataset = Dataset.from_list(
                    [tokenize_with_turn_masks(example, tokenizer) for example in eval_dataset])
            pretokenized = True
            print(f"[SFT] {masked} extra examples mask some assistant turns; the stream is "
                  "tokenized with per-turn loss masks.")

    if eval_dataset is not None and "input_ids" in eval_dataset.column_names and not pretokenized:
        from atpgllm.training.dataset_utils import pretokenize_with_turn_masks
        train_dataset = pretokenize_with_turn_masks(train_dataset, tokenizer)
        pretokenized = True
        print("[SFT] Pre-tokenizing training stream with assistant_masks to match "
              "pre-tokenized validation set.")

    if resume_training_state and skip_buffer_size:
        print(
            "[SFT] Warning: --resume_training_state restores trainer step/checkpoint "
            "state; non-zero --skip_buffer_size also skips a dataset prefix. "
            "Combine only if intentional."
        )

    # ------------------------------------------------------------------
    # Build SFTConfig kwargs.  The base set is shared by both loss modes;
    # the loss-specific keys are injected below so the two paths are
    # explicit and easy to diff.
    # ------------------------------------------------------------------
    sft_kwargs: dict = dict(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        optim="paged_adamw_32bit",
        learning_rate=sft_learning_rate,
        lr_scheduler_type="cosine",
        max_steps=max_steps,
        logging_steps=5,
        save_steps=10,
        # Experts that receive no token in a micro-batch get no gradient.
        ddp_find_unused_parameters=bool(moe) if use_ddp else None,
        gradient_checkpointing=True,
        # DDP + gradient checkpointing + LoRA requires non-reentrant
        # checkpointing to avoid "parameter marked ready twice" errors.
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_ddp else None,
        bf16=True,
        report_to=report_to,
        max_length=max_model_len,
        # Enable token counting so ThroughputMetricsCallback can compute tokens/sec
        include_num_input_tokens_seen=True,
    )
    if sft_circuit_validation:
        sft_kwargs.update(sft_evaluation_config(sft_eval_steps))
    if save_total_limit:
        # The best checkpoint (load_best_model_at_end) is always kept as well.
        sft_kwargs["save_total_limit"] = save_total_limit
    if assistant_only_loss and pretokenized:
        # Already tokenized with assistant_masks (per-turn masks): TRL only
        # accepts its flag on conversational data, and its collator applies the
        # masks without it.
        sft_kwargs["assistant_only_loss"] = False
    elif assistant_only_loss:
        # SFTTrainer detects the conversational layout from the "messages"
        # column and applies the chat template internally with
        # return_assistant_tokens_mask=True.
        sft_kwargs["assistant_only_loss"] = True
    else:
        # Legacy: pre-rendered "text" column, full LM loss over the chat.
        sft_kwargs["dataset_text_field"] = "text"

    if use_ddp:
        # DDP with IterableDataset: each process must fetch its own batch
        # independently. The default dispatch_batches=True tries to
        # concatenate batches from all workers on the main process, which
        # fails when sequences have different lengths.
        sft_kwargs["accelerator_config"] = {"dispatch_batches": False}
        # Ranks build (and skip into) their streams independently before the
        # first collective, which can take longer than the 1800 s default.
        sft_kwargs["ddp_timeout"] = int(kwargs.get("ddp_timeout") or 3600)

    training_args = SFTConfig(**sft_kwargs)

    shared_callbacks = [
        ThroughputMetricsCallback(),
        ContextLengthHistogramCallback(pad_token_id=tokenizer.pad_token_id, tokenizer=tokenizer),
        TrainingStateCheckpointCallback(
            method="sft",
            launch_skip_buffer_size=skip_buffer_size,
        ),
        *(_expert_load_callback(model) if moe else []),
    ]
    
    trainer_cls = SFTTrainer
    if (
        _kernel_env_enabled("USE_LIGER_FLCE", default=True)
        and torch.cuda.is_available()
        and liger_flce_available()
    ):
        trainer_cls = make_liger_flce_sft_trainer_class(SFTTrainer)
        print("[InklingKernels] Using LigerFusedLinearCrossEntropyLoss in SFTTrainer.")
    if optimizer == "muon":
        from atpgllm.training.muon import make_muon_trainer_class
        trainer_cls = make_muon_trainer_class(
            trainer_cls, muon_lr=muon_lr, muon_momentum=muon_momentum,
            muon_weight_decay=muon_weight_decay,
        )

    trainer = trainer_cls(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        args=training_args,
        callbacks=shared_callbacks,
    )
    if resume_checkpoint:
        patch_trainer_cpu_optimizer_resume(trainer)
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model(output_dir)


def grpo_algorithm_settings(environ=None) -> dict:
    """GRPO loss settings from the environment (defaults chosen 2026-11-24).

    IMPORTANCE_SAMPLING_LEVEL token or sequence (default token), TOP_ENTROPY_QUANTILE in
    (0, 1] (default 0.2, 1 turns the mask off), NUM_ITERATIONS optimizer steps per
    generation batch (default 1), EPSILON and EPSILON_HIGH the clip range (defaults 0.2 and
    the same as EPSILON; DAPO's raised upper bound is 0.28).
    """
    env = os.environ if environ is None else environ
    level = env.get("IMPORTANCE_SAMPLING_LEVEL", "token").strip().lower()
    if level not in ("token", "sequence"):
        raise ValueError(f"IMPORTANCE_SAMPLING_LEVEL must be token or sequence, not {level!r}")
    quantile = float(env.get("TOP_ENTROPY_QUANTILE", "0.2"))
    if not 0.0 < quantile <= 1.0:
        raise ValueError("TOP_ENTROPY_QUANTILE must be in (0, 1]")
    iterations = int(env.get("NUM_ITERATIONS", "1"))
    if iterations < 1:
        raise ValueError("NUM_ITERATIONS must be at least 1")
    epsilon = float(env.get("EPSILON", "0.2"))
    high = env.get("EPSILON_HIGH", "").strip()
    return {"importance_sampling_level": level, "top_entropy_quantile": quantile,
            "num_iterations": iterations, "epsilon": epsilon,
            "epsilon_high": float(high) if high else None}


def _rolling_grpo_buffer(dataset_path, tokenizer, *, output_dir, resume_checkpoint, buffer_size,
                         max_prompt_length, netlist_diversity_strategy, held_out_examples,
                         prompts_per_step, max_steps, is_main_process, difficulty_weights=None,
                         buffer_seed=42):
    """GRPO prompts read from the whole train split, ``buffer_size`` at a time.

    See :mod:`atpgllm.training.stream_buffer`. Rows pass the same filters as
    the one-shot buffer (gate filter, prompt length, evaluation-circuit
    holdout); each chunk is reordered for netlist diversity. ``difficulty_weights``
    ({level: weight}) samples each row with probability proportional to its
    level's weight.
    """
    import hashlib
    import math
    from atpgllm.training.dataset_utils import (
        _gate_filter_passes, chat_template_uses_tools, format_grpo_record,
        interleave_for_field_diversity,
    )
    from atpgllm.training.fixed_eval import circuit_ids
    from atpgllm.training.stream_buffer import (
        LEDGER_NAME, RollingPromptBuffer, ShardPermutation, difficulty_keep_probability,
        ledger_checkpoint_callback,
    )

    directory = Path(dataset_path)
    if not (directory / "train").is_dir():
        raise ValueError(f"--buffer_rolling needs a local dataset with a train/ split: {dataset_path}")
    use_tools = chat_template_uses_tools(tokenizer)
    held_out = set().union(*(circuit_ids(row) for row in held_out_examples))

    def prepare(rows):
        kept = [None] * len(rows)
        candidates = []
        for i, row in enumerate(rows):
            if not _gate_filter_passes(row):
                continue
            example = format_grpo_record(dict(row), tokenizer, use_tools)
            if held_out and not circuit_ids(example).isdisjoint(held_out):
                continue
            candidates.append((i, example))
        if candidates:
            lengths = tokenizer([ex["prompt"] for _, ex in candidates], add_special_tokens=False,
                                truncation=False, return_attention_mask=False)["input_ids"]
            for (i, example), ids in zip(candidates, lengths):
                if len(ids) < max_prompt_length:
                    kept[i] = example
        return kept

    def sha256(text):
        return hashlib.sha256(str(text).encode()).hexdigest()

    manifest = directory / "split_manifest.json"
    settings = {
        "dataset": directory.name,
        "split_manifest_sha256": sha256(manifest.read_text()) if manifest.is_file() else None,
        "max_prompt_length": max_prompt_length,
        "chat_template_sha256": sha256(tokenizer.chat_template),
        "netlist_diversity_strategy": netlist_diversity_strategy,
        "holdout_sha256": sha256(sorted(held_out)),
    }
    if difficulty_weights:
        # Only when set, so ledgers of unweighted runs still resume.
        settings["difficulty_weights"] = dict(difficulty_weights)
    if buffer_seed != 42:
        # A later GDPO phase reads the split in its own order (not the first phase's prompts again).
        settings["buffer_seed"] = buffer_seed
    from atpgllm.training.kinds import dataset_kinds, interleave_by_kind
    mixed_kinds = len(dataset_kinds(dataset_path)) > 1
    if mixed_kinds:
        # v5: every optimizer step's consecutive prompts hold both circuit kinds.
        settings["kind_interleave"] = "even_spacing"

    def reorder(rows, k):
        rows = interleave_for_field_diversity(rows, "netlist", strategy=netlist_diversity_strategy, seed=buffer_seed + k)
        return interleave_by_kind(rows) if mixed_kinds else rows
    # Twice the prompts max_steps can consume: the sampler never wraps around.
    length = max(1, math.ceil(2 * max(max_steps, 1) * max(prompts_per_step, 1) / buffer_size)) * buffer_size
    resume_ledger = Path(resume_checkpoint) / LEDGER_NAME if resume_checkpoint else None
    buffer = RollingPromptBuffer(
        ShardPermutation(directory, "train", seed=buffer_seed), prepare,
        chunk_size=buffer_size, length=length, ledger_path=Path(output_dir) / LEDGER_NAME,
        settings=settings, writer=is_main_process, resume_ledger=resume_ledger,
        keep_probability=difficulty_keep_probability(difficulty_weights) if difficulty_weights else None,
        reorder=reorder,
    )
    print(f"[GRPO buffer] Rolling buffer: {buffer_size} prompts per chunk over "
          f"{buffer.source.total} train rows, {len(held_out)} held-out circuit ids, "
          f"virtual length {length} (~{prompts_per_step} prompts per optimizer step)"
          + (f", circuit kinds evenly spaced {dataset_kinds(dataset_path)}" if mixed_kinds else "")
          + (f", difficulty weights {difficulty_weights}." if difficulty_weights else "."))
    return buffer, ledger_checkpoint_callback(buffer)


def train_with_grpo(
    model_name: str,
    dataset_path: str,
    output_dir: str,
    resume_from: str = None,
    resume_training_state: bool = False,
    buffer_size: int = 10000,
    skip_buffer_size: int = 0,
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 1,
    max_steps: int = -1,
    report_to: str = "wandb",
    use_vllm: bool = False,
    vllm_mode: Optional[Literal["colocate", "server"]] = None,
    vllm_server_url: str = None,
    num_generations: int = 8,
    train_best_of_n: int = 0,
    steps_per_generation: int = 1,
    max_model_len: int = 8192,
    max_completion_length: int = 4096,
    max_prompt_length: int = 4096,
    use_dual_adapter: bool = True,
    use_ddp: bool = False,
    deepspeed: str | None = None,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_target_modules: list[str] | None = None,
    qwen_moe: bool = False,
    moe: bool = False,
    netlist_diversity_strategy: str = "even_spacing",
    disable_dropout: bool = True,
    vllm_importance_sampling_mode: str = "token_truncate",
    ddp_timeout: int = 3600,
    grpo_learning_rate: float = 5e-6,
    grpo_warmup_steps: int = 10,
    fixed_eval_size: int = 0,
    fixed_eval_split: str = "test",
    fixed_eval_manifest: str = None,
    fixed_eval_seed: int = 1729,
    fixed_eval_steps: int = 5,
    fixed_eval_generations: int = 1,
    fixed_eval_batch_size: int = 1,
    fixed_eval_selection: str = None,
    stop_after_step: int = 0,
    buffer_rolling: bool = False,
    keep_best_checkpoints: int = 0,
    difficulty_weights: str | None = None,
    grpo_buffer_seed: int = 42,
    optimizer: str = "adamw",
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    muon_weight_decay: float | None = None,
    **kwargs,
) -> None:
    """
    Group Relative Policy Optimisation (GRPO) training.

    GRPO is an online reinforcement learning algorithm that requires
    reward functions to evaluate generated responses.

    Parameters
    ----------
    model_name : str
        Identifier of the base model.
    dataset_path : str
        Path to the JSONL dataset used for exploration.
    output_dir : str
        Directory to store the resulting model.
    resume_from : str, optional
        Path to a previously saved adapter directory to resume from.
        Required for dual-adapter mode.  Loads adapter weights only —
        training starts from step 0 with a fresh optimizer unless
        ``resume_training_state`` is also set.
    resume_training_state : bool
        When *True* **and** ``resume_from`` points to a Trainer
        checkpoint directory (one that contains ``trainer_state.json``,
        ``optimizer.pt``, ``scheduler.pt``, etc.), the full training
        state is restored: optimizer weights, LR schedule position,
        global step / epoch counters, and RNG seeds.  Training resumes
        exactly where it left off.

        Combine the two flags for crash recovery::

            python training_code.py --method grpo \\
                --resume_from ./output_dir/checkpoint-20 \\
                --resume_training_state \\
                --output_dir ./output_dir ...

        Without ``--resume_training_state``, ``--resume_from`` loads
        only the adapter weights and starts a fresh training run.
    buffer_size : int
        Maximum examples to buffer from the streaming dataset into
        memory.  ``GRPOTrainer`` doesn't support streaming datasets.
    skip_buffer_size : int
        First advance the stream past this many **valid** examples (same
        dedupe / length rules as buffering). Then collect up to
        ``buffer_size`` examples for training. The two counts are independent:
        e.g. ``skip_buffer_size=5000`` and ``buffer_size=10000`` yields up to
        10000 buffered rows taken from positions 5000 onward (ignored when 0).
    per_device_train_batch_size : int
    gradient_accumulation_steps : int
    max_steps : int
    report_to : str
    use_vllm : bool
    vllm_mode : Optional[Literal["colocate", "server"]]
    vllm_server_url : str
    num_generations : int
    steps_per_generation : int
    max_model_len : int
        Maximum model length (default 8192).
    max_completion_length : int
        Maximum completion length (default 4096).
    max_prompt_length : int
        Maximum prompt length (default 4096).
    use_dual_adapter : bool
        If *True* (default), uses ``DualAdapterGRPOTrainer`` which keeps
        the SFT adapter isolated and avoids ``merge_and_unload``.
    use_ddp : bool
        If *True*, use Distributed Data Parallel (DDP) mode.  See
        :func:`train_with_sft` for details.
    deepspeed : str, optional
        DeepSpeed JSON config passed to ``GRPOConfig(deepspeed=...)``.
        Each rank still loads the 4-bit model on its own GPU, so this
        requires ``use_ddp``.
    lora_rank, lora_alpha, lora_target_modules
        LoRA hyper-parameters for new adapters / policy adapter
        (:func:`model_utils.get_lora_config`).  When loading from
        ``resume_from``, existing adapter shapes still apply where relevant.
    disable_dropout : bool
        Disable model and LoRA dropout during GRPO so copied policy/reference
        adapters produce deterministic, comparable log probabilities.
    vllm_importance_sampling_mode : str
        vLLM-to-training policy correction mode. Token-level truncation avoids
        exponentiating summed mismatch across long ATPG completions.
    ddp_timeout : int
        Collective timeout in seconds, including rank-zero vLLM generation.
        Applied before the first process group is initialized, not just to the
        later GRPOConfig; fixed evaluation also uses this group.
    grpo_learning_rate, grpo_warmup_steps
        Optimizer settings; the fixed-evaluation pilot uses 1e-6 and two steps.
    fixed_eval_size : int
        Zero disables evaluation. Otherwise freeze this many faults from
        fixed_eval_split, exclude their circuits from the training buffer, and
        evaluate before training and every fixed_eval_steps optimizer updates.
        See scripts/train/FIXED_EVALUATION.md for manifest and batch semantics.
    """
    # -- Validate resume flags -----------------------------------------
    resume_checkpoint = None
    if resume_training_state:
        if not resume_from:
            raise ValueError(
                "--resume_training_state requires --resume_from to point "
                "to a Trainer checkpoint directory."
            )
        validate_training_state_checkpoint(resume_from)
        resume_checkpoint = resume_from
        print(f"[Resume] Will restore full training state from: {resume_from}")

    # Direct Python launches also fail before model loading or dataset buffering.
    from atpgllm.training.simulator_provenance import SimulatorProvenanceCallback
    simulator_callback = SimulatorProvenanceCallback(resume_checkpoint)

    # Lazy-import GRPO trainers and GRPOConfig to avoid pulling in
    # trl.GRPOTrainer (and its vllm dependency) during SFT-only runs.
    from trl import GRPOConfig
    from atpgllm.training.tool_calling_grpo_trainer import ToolCallingGRPOTrainer
    from atpgllm.training.dual_adapter_grpo_trainer import (
        DualAdapterGRPOTrainer,
        is_dual_adapter_checkpoint,
        load_dual_adapter_checkpoint,
        resolve_base_model_name_from_checkpoint,
    )

    from atpgllm.training.best_of_n import validate_best_of_n
    validate_best_of_n(train_best_of_n, num_generations)
    if fixed_eval_size and fixed_eval_generations != 1:
        raise ValueError("Fixed evaluation is greedy; set FIXED_EVAL_GENERATIONS=1")

    if fixed_eval_size < 0 or fixed_eval_steps < 1:
        raise ValueError("fixed_eval_size must be nonnegative and fixed_eval_steps positive")
    if keep_best_checkpoints < 0 or (keep_best_checkpoints and not fixed_eval_size):
        raise ValueError("keep_best_checkpoints must be nonnegative and needs the fixed evaluation")
    if difficulty_weights:
        if not buffer_rolling:
            raise ValueError("--difficulty_weights needs --buffer_rolling")
        from atpgllm.training.stream_buffer import parse_difficulty_weights
        difficulty_weights = parse_difficulty_weights(difficulty_weights)
    if grpo_learning_rate <= 0 or grpo_warmup_steps < 0:
        raise ValueError("GRPO learning rate must be positive and warmup steps nonnegative")
    if fixed_eval_size and not (use_dual_adapter and use_vllm and vllm_mode == "server" and resume_from):
        raise ValueError("Fixed evaluation currently requires dual adapters, an SFT/GRPO checkpoint, and vLLM server mode")
    if deepspeed and not use_ddp:
        raise ValueError("--deepspeed requires --use_ddp (one 4-bit model copy per rank)")
    if optimizer == "muon" and deepspeed:
        raise ValueError("Muon optimizer is incompatible with DeepSpeed ZeRO parameter flattening; "
                         "unset DEEPSPEED_CONFIG (use plain DDP) or use --optimizer adamw.")

    # PartialState is shared: its first initialization fixes the actual NCCL
    # timeout. Do this before any model/dataset helper or fixed-eval setup.
    from atpgllm.training.distributed_runtime import initialize_grpo_distributed, pin_vllm_group_port
    distributed_state = initialize_grpo_distributed(ddp_timeout, use_ddp=use_ddp)
    if os.environ.get("VLLM_GROUP_PORT"):
        pin_vllm_group_port(int(os.environ["VLLM_GROUP_PORT"]))

    # Determine device_map: per-GPU for DDP, "auto" otherwise
    device_map = _get_device_map(use_ddp)
    if use_ddp:
        print(f"[DDP] Enabled – loading model with device_map={device_map}")

    # Define LoRA config — needed for both fresh start and resume
    lora_config = _resolve_lora_config(
        lora_rank, lora_alpha, lora_target_modules, qwen_moe,
    )

    # Load model and tokenizer
    if resume_from:
        # GRPO → GRPO resume: the checkpoint already contains BOTH the frozen
        # SFT reference adapter AND the trained policy adapter.  Detect that
        # layout and reload both so the DualAdapterGRPOTrainer can pick up
        # where it left off without re-initialising the policy from the
        # reference (which would discard all GRPO progress).
        is_grpo_ckpt = is_dual_adapter_checkpoint(resume_from)
        if is_grpo_ckpt and not use_dual_adapter:
            print(
                "[GRPO] WARNING: resume_from is a dual-adapter checkpoint but "
                "--use_dual_adapter was disabled. Forcing dual-adapter mode so "
                "reference/ + policy/ weights are not silently dropped."
            )
            use_dual_adapter = True
        if is_grpo_ckpt:
            print(f"Resuming GRPO training from dual-adapter checkpoint: {resume_from}")
            print("  - Reference (frozen SFT) adapter: loaded from reference/")
            print("  - Policy (trainable) adapter: loaded from policy/")
            if resume_training_state:
                print("  - Trainer state: will restore optimizer / step / RNG")
            else:
                print(
                    "  - Trainer state: fresh optimizer (adapter weights only). "
                    "Pass --resume_training_state for crash recovery."
                )
            if not model_name:
                derived = resolve_base_model_name_from_checkpoint(resume_from)
                if derived:
                    model_name = derived
                    print(f"  - Derived base model_name for logging/vLLM: {model_name}")
            model, tokenizer = load_dual_adapter_checkpoint(resume_from, device_map=device_map)
            peft_config_for_trainer = None
            # Signal to DualAdapterGRPOTrainer: adapters are already set up.
            policy_lora_config = None
        else:
            # Transition SFT → GRPO: only a single (SFT) adapter is on disk.
            print(f"Resuming GRPO training from SFT checkpoint: {resume_from}")
            model, tokenizer = load_model_from_adapter(resume_from, device_map=device_map)

            if use_dual_adapter:
                print("Using dual-adapter mode (DualAdapterGRPOTrainer)")
                print("  - SFT adapter will be kept isolated (no merging)")
                print("  - Reference model: SFT adapter only")
                print("  - Policy model: new policy adapter")
                peft_config_for_trainer = None
                policy_lora_config = lora_config
            else:
                print("Using standard mode (GRPOTrainer with merge_and_unload)")
                print("  - WARNING: SFT adapter will be merged into base weights")
                print("  - This may cause precision loss with 4-bit quantization")
                peft_config_for_trainer = lora_config
                policy_lora_config = None
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if not tokenizer.eos_token:
            tokenizer.add_special_tokens({"eos_token": "</s>"})
        if not tokenizer.pad_token:
            tokenizer.pad_token = tokenizer.eos_token
        model = load_quantised_model(model_name, device_map=device_map)
        peft_config_for_trainer = lora_config

        if use_dual_adapter:
            print("Note: Dual-adapter mode requires --resume_from with an SFT checkpoint")
            print("  Falling back to standard mode for fresh start")
        policy_lora_config = None
        use_dual_adapter = False

    # Synchronize model config with tokenizer special tokens
    model = smart_sync_model_config(model, tokenizer)

    # Inkling2Loop ships only eager attention, which builds (B, heads, L, L) score,
    # bias and fp32 softmax tensors per layer and runs out of memory at ~20k tokens
    # in the log-prob forward. Patch every load branch the same way SFT does; the
    # call is idempotent and a no-op for other model families.
    from atpgllm.training.inkling_kernels import patch_inkling_flex_attention
    patch_inkling_flex_attention(model)

    if moe:
        # lora_config is the object passed on as policy_lora_config or peft_config.
        _apply_moe_lora_targets(model, lora_config, lora_target_modules is not None)

    # Load and format dataset
    print(f"Loading dataset from: {dataset_path}")
    from atpgllm.training.kinds import dataset_kinds
    if len(dataset_kinds(dataset_path)) > 1 and not buffer_rolling:
        # The streaming path reads shards in file order (every combinational
        # shard before any sequential one); only the rolling buffer mixes kinds.
        raise ValueError("A dataset with several circuit kinds (v5) needs --buffer_rolling for GRPO")
    if buffer_rolling:
        # Built after the evaluation holdout is known (see below).
        if skip_buffer_size:
            print(f"[GRPO buffer] Ignoring skip_buffer_size={skip_buffer_size}: the rolling "
                  "buffer resumes from its ledger.")
        skip_buffer_size = 0
    else:
        data = load_dataset(dataset_path, split="train", streaming=True)
        formatted_data = format_dataset_for_training(data, tokenizer, TrainingMode.GRPO)

    if not buffer_rolling:
        print("Buffering streaming dataset (GRPOTrainer requires non-streaming Dataset)...")
    if not buffer_rolling and resume_training_state and skip_buffer_size:
        print(
            "[GRPO] Warning: --resume_training_state restores trainer step/checkpoint state; "
            "non-zero --skip_buffer_size also skips a dataset prefix. Combine only if intentional."
        )
    if skip_buffer_size:
        print(
            f"[GRPO] Stream: skip first {skip_buffer_size} valid example(s), "
            f"then buffer up to {buffer_size} (independent quotas; skip does not shrink the buffer cap)."
        )
    train_dataset = None if buffer_rolling else buffer_streaming_dataset(
        formatted_data,
        buffer_size=buffer_size,
        shuffle=True,
        seed=42,
        tokenizer=tokenizer,
        max_prompt_length=max_prompt_length,
        skip_buffer_size=skip_buffer_size,
        # Spread each netlist's faults across the epoch so every effective batch
        # sees as many distinct netlists as possible (mitigates reward hacking /
        # policy collapse from netlist-homogeneous batches). Requires
        # shuffle_dataset=False below so the sampler preserves this order.
        # Strategy is selectable via --netlist_diversity_strategy.
        maximize_diversity_by="netlist",
        diversity_strategy=netlist_diversity_strategy,
    )

    eval_dataset = None
    fixed_manifest = None
    eval_records = []
    eval_data_state = None
    if fixed_eval_size:
        from datasets import Dataset
        from atpgllm.training.fixed_eval import (
            digest, fixed_eval_protocol, load_or_create_manifest, training_indices_without_holdout,
            validate_eval_layout, checkpoint_manifest, circuit_ids,
            training_buffer_state, validate_resume_buffer,
        )
        state = distributed_state
        validate_eval_layout(fixed_eval_size, fixed_eval_generations,
                             fixed_eval_batch_size, state.num_processes)
        saved_manifest = checkpoint_manifest(resume_checkpoint)
        # Introducing evaluation must not move a legacy checkpoint's sampler
        # cursor by deleting training rows. Select unseen circuits instead.
        holdout_policy = (
            saved_manifest["protocol"]["training_holdout_policy"] if saved_manifest else
            "exclude_evaluation_circuits" if buffer_rolling or not resume_checkpoint
            else "preserve_training_buffer"
        )
        if buffer_rolling and holdout_policy != "exclude_evaluation_circuits":
            raise ValueError("The rolling GRPO buffer excludes evaluation circuits while it "
                             f"loads each chunk; checkpoint manifest asks for {holdout_policy!r}")
        training_circuits = (
            set().union(*(circuit_ids(row) for row in train_dataset))
            if holdout_policy == "preserve_training_buffer" else set()
        )
        protocol = fixed_eval_protocol(
            dataset=dataset_path, split=fixed_eval_split, size=fixed_eval_size, seed=fixed_eval_seed,
            tokenizer=tokenizer, max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length, max_model_len=max_model_len,
            generations=fixed_eval_generations, per_device_batch_size=fixed_eval_batch_size,
            world_size=state.num_processes, holdout_policy=holdout_policy,
            rolling_buffer=buffer_rolling, selection=fixed_eval_selection,
        )

        def eval_candidates():
            if fixed_eval_selection:
                raise ValueError(f"A {fixed_eval_selection} manifest is built by scripts/rft/build_eval_manifest.py; "
                                 "none was found at the manifest path")
            raw = load_dataset(dataset_path, split=fixed_eval_split, streaming=True)
            formatted = format_dataset_for_training(raw, tokenizer, TrainingMode.GRPO)
            if training_circuits:
                formatted = formatted.filter(
                    lambda row: circuit_ids(row).isdisjoint(training_circuits)
                )
            return buffer_streaming_dataset(
                formatted, buffer_size=fixed_eval_size * 8, shuffle=False,
                tokenizer=tokenizer, max_prompt_length=max_prompt_length,
            )

        manifest_path = fixed_eval_manifest or str(Path(output_dir) / "fixed_eval_manifest.json")
        with state.main_process_first():
            fixed_manifest = load_or_create_manifest(
                manifest_path, protocol, eval_candidates, resume_checkpoint=resume_checkpoint
            )
        eval_dataset = Dataset.from_list(fixed_manifest["examples"])
        if buffer_rolling:
            print(f"[Fixed eval] {len(eval_dataset)} frozen faults; their circuits are excluded "
                  f"from every rolling-buffer chunk; manifest={manifest_path}, "
                  f"sha256={fixed_manifest['examples_sha256']}")
    if fixed_eval_size and not buffer_rolling:
        indices = training_indices_without_holdout(train_dataset, fixed_manifest["examples"])
        if holdout_policy == "preserve_training_buffer" and len(indices) != len(train_dataset):
            raise ValueError("Evaluation circuits overlap a resumed training buffer; "
                             "refusing to change its saved sampler position")
        print(f"[Fixed eval] {len(eval_dataset)} frozen faults; excluded "
              f"{len(train_dataset) - len(indices)} training rows by circuit identity; "
              f"manifest={manifest_path}, sha256={fixed_manifest['examples_sha256']}")
        train_dataset = train_dataset.select(indices)
        eval_data_state = training_buffer_state(train_dataset)
        validate_resume_buffer(resume_checkpoint, eval_data_state)

    ledger_callback = None
    if buffer_rolling:
        train_dataset, ledger_callback = _rolling_grpo_buffer(
            dataset_path, tokenizer, output_dir=output_dir, resume_checkpoint=resume_checkpoint,
            buffer_size=buffer_size, max_prompt_length=max_prompt_length,
            netlist_diversity_strategy=netlist_diversity_strategy,
            held_out_examples=fixed_manifest["examples"] if fixed_manifest else [],
            prompts_per_step=(per_device_train_batch_size * distributed_state.num_processes
                              * gradient_accumulation_steps // max(num_generations, 2)),
            max_steps=max_steps, is_main_process=distributed_state.is_main_process,
            difficulty_weights=difficulty_weights or None,
            buffer_seed=int(grpo_buffer_seed),
        )

    # =========================================================================
    # REWARD FUNCTION SETUP
    # =========================================================================
    program_task = os.environ.get("TMAX_REWARD_PROFILE") == "program"
    if program_task:
        # Complete test programs: single-turn rollouts, the reward simulates the
        # program of each completion and writes the next states for the following
        # phase (docs/proposals/TEST_PROGRAM_GENERATION.md, Section 6.4).
        if fixed_eval_size:
            raise ValueError("The program task evaluates with scripts/program/evaluate_program.py; "
                             "set --fixed_eval_size 0")
        from atpgllm.program.reward import ProgramReward
        from atpgllm.program.task import PROGRAM_TOOLS
        from fault_sim import fault_sim_backend
        if fault_sim_backend() != "tetramax":
            raise ValueError("TMAX_REWARD_PROFILE=program needs FAULT_SIM_BACKEND=tetramax, which also makes a "
                             "simulator failure on one rank stop every rank before the update")
        print("Initializing the program reward (TetraMAX, two views per program)...")
        reward_fn = ProgramReward(dataset_path, push_dir=Path(output_dir) / "pushed_states")
        trainer_tools, trainer_tool_functions = PROGRAM_TOOLS, {}
    else:
        print("Initializing reward function factory...")
        reward_factory = RewardFunctionFactory(config_path='sim_config.json')
        reward_fn = reward_factory.create_reward_function(return_component_dicts=True)
        trainer_tools = TOOLS
        trainer_tool_functions = {'fault_simulation_tool': fault_simulation_tool_handler}
    if fixed_eval_size:
        from atpgllm.training.fixed_eval import capture_rewards
        reward_fn = capture_rewards(reward_fn, eval_records)
    gdpo_priorities = dict(zip(*active_reward_objectives(), strict=True))
    print(f"[GDPO] normalize-then-sum objectives: {gdpo_priorities}")
    
    # Set up training arguments using GRPOConfig.  RL typically requires more
    # exploration, so use a smaller learning rate and more steps.
    # Note: batch_size must be divisible by num_generations (default=8)
    #
    # IMPORTANT: steps_per_generation controls how many accumulation steps worth of
    # samples are generated at once. Default is gradient_accumulation_steps, which
    # can cause OOM for large models. Set it to 1 to generate only per_device_train_batch_size
    # samples at a time, trading off generation throughput for memory efficiency.
    #
    # Example with per_device_train_batch_size=2, gradient_accumulation_steps=64:
    #   - steps_per_generation=64 (default): generates 2*64=128 samples at once (OOM!)
    #   - steps_per_generation=1: generates 2*1=2 samples at a time (memory efficient)
    grpo_algo = grpo_algorithm_settings()
    print(f"[GRPO] algorithm: {grpo_algo}")
    training_args = GRPOConfig(
        output_dir=output_dir,
        ddp_timeout=ddp_timeout,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=grpo_learning_rate,
        max_steps=max_steps,
        logging_steps=1,
        save_steps=1,
        logging_first_step=True,
        bf16=True,
        deepspeed=deepspeed,
        # Experts that receive no token in a micro-batch get no gradient.
        ddp_find_unused_parameters=True if (moe and use_ddp) else None,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=report_to,
        lr_scheduler_type="cosine",
        lr_scheduler_kwargs={'num_cycles': 0.4},
        warmup_steps=grpo_warmup_steps,
        eval_strategy="steps" if fixed_eval_size else "no",
        # A resumed chunk has already scored this checkpoint.
        eval_on_start=bool(fixed_eval_size) and not resume_training_state,
        eval_steps=fixed_eval_steps if fixed_eval_size else None,
        per_device_eval_batch_size=fixed_eval_batch_size,
        num_generations_eval=fixed_eval_generations if fixed_eval_size else None,
        beta=0.03,                # Keep the frozen SFT reference across resumes.
        temperature=1.0,
        # Train only the top 20% of completion tokens by entropy (the forking tokens of
        # "Beyond the 80/20 rule"), user 2026-11-24. With token-level ratios the mask picks
        # the tokens that learn. Under sequence-level ratios it only scaled whole completions.
        top_entropy_quantile=grpo_algo["top_entropy_quantile"],
        # GRPO-specific options
        # dapo: token losses summed over the generation batch and divided by its token
        # count (no length bias), kept on 2026-11-24 like the GDPO advantage scaling.
        loss_type="dapo", # "grpo", "dr_grpo", "dapo", "bnpo", "cispo", default is "dapo"
        # Each generation batch is used for num_iterations optimizer steps. With 1 the
        # policy ratio is exactly 1 at its only update and clipping never acts (clip_ratio
        # 0.0 on every step of GDPO v4 job 521449). With 2 the second update is off-policy,
        # so the clip range [1 - epsilon, 1 + epsilon_high] bounds it.
        num_iterations=grpo_algo["num_iterations"],
        epsilon=grpo_algo["epsilon"],
        epsilon_high=grpo_algo["epsilon_high"],
        num_generations=max(num_generations, 2),
        steps_per_generation=steps_per_generation,
        max_completion_length=max_completion_length,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
        vllm_server_base_url=vllm_server_url,
        disable_dropout=disable_dropout,
        vllm_importance_sampling_mode=vllm_importance_sampling_mode,
        # "token" (2026-11-24): one ratio per token, so the entropy mask and the per-token
        # vLLM correction act on single tokens. "sequence" (GSPO) averages the log ratios of
        # a completion into one ratio; it helps when several updates per batch let ratios
        # drift (or with MoE models), and it turns per-token weights into one per completion.
        importance_sampling_level=grpo_algo["importance_sampling_level"],
        # GDPO already applies two scaling stages: first, each reward objective
        # is normalized within its generation group; second, the combined
        # advantage is normalized across the global batch. Setting this to True
        # does not add a supported third scaling pass: the custom trainers raise
        # an error to prevent TRL from re-scaling the completed GDPO advantage.
        # TODO: Add an explicit legacy-GRPO mode that bypasses GDPO and allows
        # TRL's scale_rewards setting to be configured normally.
        scale_rewards=False,
        # Preserve the netlist-diversity-maximising order produced by
        # buffer_streaming_dataset(maximize_diversity_by="netlist"): the
        # RepeatSampler only keeps dataset order when shuffle_dataset is False
        # (otherwise it re-randomises and destroys the per-batch diversity).
        shuffle_dataset=False,
        # Logging options
        log_completions=True,
        num_completions_to_print=10,
        log_unique_prompts=True,
    )

    shared_callbacks = [
        simulator_callback,
        *([ledger_callback] if ledger_callback else []),
        ThroughputMetricsCallback(),
        ContextLengthHistogramCallback(pad_token_id=tokenizer.pad_token_id, tokenizer=tokenizer),
        TrainingStateCheckpointCallback(
            method="grpo",
            launch_skip_buffer_size=skip_buffer_size,
            buffer_size=buffer_size,
            num_generations=max(num_generations, 2),
            rolling_buffer=buffer_rolling,
        ),
        *(_expert_load_callback(model) if moe else []),
        # After TrainingStateCheckpointCallback, which marks the new checkpoint resumable.
        *([BestCheckpointRetentionCallback(keep_best_checkpoints)] if keep_best_checkpoints else []),
        *([StopAfterStepCallback(stop_after_step)] if stop_after_step else []),
    ]

    if use_dual_adapter:
        trainer_class = DualAdapterGRPOTrainer
        if fixed_eval_size:
            from atpgllm.training.fixed_eval import FixedEvaluationMixin

            class FixedEvalGRPOTrainer(FixedEvaluationMixin, DualAdapterGRPOTrainer):
                pass

            trainer_class = FixedEvalGRPOTrainer
        if optimizer == "muon":
            from atpgllm.training.muon import make_muon_trainer_class
            trainer_class = make_muon_trainer_class(
                trainer_class, muon_lr=muon_lr, muon_momentum=muon_momentum,
                muon_weight_decay=muon_weight_decay,
            )
        trainer = trainer_class(
            model=model,
            reward_funcs=[reward_fn],
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            policy_lora_config=policy_lora_config,
            tool_functions=trainer_tool_functions,
            callbacks=shared_callbacks,
            tools=trainer_tools,
            vllm_max_model_len=max_model_len if use_vllm else None,
        )
        if fixed_eval_size:
            trainer.configure_fixed_evaluation(
                fixed_manifest, eval_records, output_dir, resume_from, eval_data_state
            )
    else:
        single_trainer_class = ToolCallingGRPOTrainer
        if optimizer == "muon":
            from atpgllm.training.muon import make_muon_trainer_class
            single_trainer_class = make_muon_trainer_class(
                single_trainer_class, muon_lr=muon_lr, muon_momentum=muon_momentum,
                muon_weight_decay=muon_weight_decay,
            )
        trainer = single_trainer_class(
            model=model,
            reward_funcs=[reward_fn],
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            peft_config=peft_config_for_trainer,  # Triggers merge_and_unload if model is PeftModel
            tool_functions=trainer_tool_functions,
            # The trainer re-renders reverted prompts with these schemas, so the
            # program task must pass its own tool (the default is the v4 tool).
            tools=trainer_tools,
            callbacks=shared_callbacks,
        )

    trainer.train_best_of_n = train_best_of_n
    print(f"[Training sampling] candidates={train_best_of_n or num_generations}, retained={num_generations}, "
          f"selection={'pods max-variance' if train_best_of_n > num_generations else 'none'}, temperature=1.0")
    if resume_checkpoint:
        patch_trainer_cpu_optimizer_resume(trainer)
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model(output_dir)


# =====================================================================
# CLI helpers (environment variable defaults)
# =====================================================================

def _env(key: str, default: str =None):
    return os.environ.get(key, default)


# Keys uploaded to wandb: shared by SFT and GRPO, plus GRPO-only tuning knobs.
_WANDB_CONFIG_KEYS_SFT = frozenset({
    "model_name",
    "dataset_path",
    "output_dir",
    "resume_from",
    "resume_training_state",
    "skip_buffer_size",
    "auto_skip_from_resume",
    "skip_batch_size",
    "skip_num_workers",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_steps",
    "report_to",
    "max_model_len",
    "max_prompt_length",
    "use_ddp",
    "lora_rank",
    "lora_alpha",
    "lora_target_modules",
    "qwen_moe",
    "moe",
    "assistant_only_loss",
    "sft_circuit_validation",
    "sft_eval_steps",
    "sft_eval_per_circuit", "sft_learning_rate", "sft_extra_messages", "sft_extra_fraction",
    "save_total_limit",
    "optimizer", "muon_lr", "muon_momentum", "muon_weight_decay",
})
_WANDB_CONFIG_KEYS_GRPO_ONLY = frozenset({
    "buffer_size",
    "num_generations",
    "train_best_of_n",
    "netlist_diversity_strategy",
    "steps_per_generation",
    "max_completion_length",
    "use_dual_adapter",
    "deepspeed",
    "use_vllm",
    "vllm_mode",
    "vllm_server_url",
    "disable_dropout",
    "vllm_importance_sampling_mode",
    "ddp_timeout",
    "grpo_learning_rate", "grpo_warmup_steps",
    "fixed_eval_size", "fixed_eval_split", "fixed_eval_manifest", "fixed_eval_seed",
    "fixed_eval_steps", "fixed_eval_generations", "fixed_eval_batch_size", "fixed_eval_selection", "stop_after_step",
    "buffer_rolling", "keep_best_checkpoints", "difficulty_weights", "grpo_buffer_seed",
})


def _load_launch_config_snapshot(path: str | None) -> dict[str, str]:
    """Parse launcher snapshot (KEY=value lines + # metadata comments)."""
    if not path or not os.path.isfile(path):
        return {}
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                meta = line.lstrip("#").strip()
                if "=" in meta:
                    key, _, val = meta.partition("=")
                    out[f"_{key.strip()}"] = val.strip()
                continue
            key, sep, val = line.partition("=")
            if sep:
                out[key.strip()] = val
    return out


def _code_provenance() -> dict:
    """Branch/commit/dirty state of the libatpgllm and data_preprocessing checkouts in use."""
    return {**get_git_info(LIBATPGLLM_ROOT), **get_git_info(DATA_PREPROCESSING, prefix="dp_git_"),
            "dp_root": str(DATA_PREPROCESSING)}


def _wandb_run_identity(output_dir: str, resume_training_state: bool) -> tuple[str, str]:
    """``(run id, resume mode)`` for this job's single W&B run (call on rank 0 only).

    The id is kept in ``<output_dir>/wandb_run_id``. A launch that resumes the
    training state continues that run, so a restart after a reboot extends the
    same curves; any other launch (a fresh start, or new weights from another
    run's checkpoint) gets a new id.
    """
    path = Path(output_dir) / "wandb_run_id"
    if resume_training_state and path.is_file() and path.read_text().strip():
        return path.read_text().strip(), "allow"
    import secrets
    gen_id = getattr(getattr(wandb, "util", None), "generate_id", None)
    run_id = gen_id() if callable(gen_id) else secrets.token_hex(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run_id + "\n")
    return run_id, "allow"


def _init_wandb(method: str, args_dict: dict, run_config: dict, default_name: str):
    """Start this job's single W&B run.

    Only global rank 0 reports. The trainers reduce their metrics across ranks
    before logging, and the HF WandbCallback logs from rank 0 only, so the
    other ranks get a disabled run (every wandb call on them is a no-op)
    instead of a run of their own.
    """
    reporting = int(os.environ.get("RANK", "0")) == 0
    run_id, resume = (_wandb_run_identity(args_dict["output_dir"], args_dict.get("resume_training_state"))
                      if reporting else (None, None))
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", f"{method}-training"),
        config=run_config,
        name=os.environ.get("WANDB_NAME") or default_name,
        id=run_id,
        resume=resume,
        mode=None if reporting else "disabled",
        settings=wandb.Settings(console="wrap"),  # Forces capture of Python stdout/stderr
    )


def _record_code_provenance(output_dir: str, provenance: dict) -> None:
    """Append this launch's code provenance to <output_dir>/code_provenance.jsonl (rank 0 only)."""
    if os.environ.get("RANK", "0") != "0":
        return
    os.makedirs(output_dir, exist_ok=True)
    record = {"launched_at": datetime.now().isoformat(timespec="seconds"),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **provenance}
    with open(os.path.join(output_dir, "code_provenance.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"[code_provenance] {record}")


def _wandb_run_config(
    method: str,
    args_dict: dict,
    git_info: dict,
    launch_config: dict[str, str] | None = None,
) -> dict:
    """Subset of CLI args that actually tune the active training path (SFT vs GRPO)."""
    keys = _WANDB_CONFIG_KEYS_SFT | (
        _WANDB_CONFIG_KEYS_GRPO_ONLY if method == "grpo" else frozenset()
    )
    body = {k: args_dict[k] for k in sorted(keys) if k in args_dict}
    if launch_config:
        body["launch_config"] = launch_config
    return {"method": method, **body, **git_info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine‑tune an LLM with quantised LoRA")
    parser.add_argument("--model_name", type=str, default=_env('MODEL', None),
                        help="Base model name on the HF hub (not required if --resume_from is provided)")
    parser.add_argument("--dataset", type=str, default=_env('TRAIN_DATASET', None),
                        help="Path to JSONL dataset with training records")
    parser.add_argument("--output_dir", type=str, default=_env('OUTPUT_DIR', "./finetuned_model"),
                        help="Output directory")
    parser.add_argument("--method", type=str, default=_env('METHOD', "sft"), choices=["sft", "grpo"],
                        help="Training method: sft or grpo")
    parser.add_argument("--resume_from", type=str, default=_env('RESUME_FROM', None),
                        help="Path to a saved adapter directory to resume training from. "
                             "Loads LoRA adapter weights only (training starts from step 0 "
                             "with a fresh optimizer). Combine with --resume_training_state "
                             "to also restore optimizer, LR schedule, step counter, and RNG "
                             "seeds for full crash recovery.")
    parser.add_argument("--resume_training_state", action="store_true",
                        default=_env('RESUME_TRAINING_STATE', '0').lower() in ('1', 'true', 'yes'),
                        help="Restore the full training state (optimizer weights, LR schedule, "
                             "step/epoch counters, RNG seeds) from the checkpoint specified by "
                             "--resume_from. Without this flag, --resume_from only loads adapter "
                             "weights. Requires --resume_from to point to a Trainer checkpoint "
                             "directory (e.g., output_dir/checkpoint-50/) containing "
                             "trainer_state.json and optimizer state files.")
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=_env('BUFFER_SIZE', 10000),
        help="GRPO: max examples to collect **after** any --skip_buffer_size offset (skip does not "
             "reduce this count). Env: BUFFER_SIZE",
    )
    parser.add_argument(
        "--skip_buffer_size",
        type=int,
        default=_env("SKIP_BUFFER_SIZE", 0),
        help="Skip this many training examples from the start of the stream (after "
             "formatting). SFT: skips formatted rows in stream order. GRPO: skips "
             "valid buffered rows (dedupe/length filters) before collecting "
             "--buffer_size rows — the two GRPO limits are independent. "
             "Env: SKIP_BUFFER_SIZE (default: 0)",
    )
    parser.add_argument(
        "--auto_skip_from_resume",
        action=argparse.BooleanOptionalAction,
        default=_env("AUTO_SKIP_FROM_RESUME", "1").lower() in ("1", "true", "yes"),
        help="Default ON. When --resume_from is set and --skip_buffer_size is left "
             "at 0, auto-load it from the checkpoint's training_state_summary.json: "
             "(a) without --resume_training_state -> use cumulative_skip_buffer_size "
             "(fresh run on new data, advances past everything the previous run consumed); "
             "(b) with --resume_training_state -> use launch_skip_buffer_size (crash "
             "recovery, matches the stream offset the optimizer was trained against). "
             "An explicit non-zero --skip_buffer_size always wins. Disable with "
             "--no-auto_skip_from_resume. Env: AUTO_SKIP_FROM_RESUME (1/0).",
    )
    parser.add_argument(
        "--skip_batch_size",
        type=int,
        default=_env("SKIP_BATCH_SIZE", 256),
        help="SFT streaming: raw rows per batch for fast skip/filter/format. "
             "Env: SKIP_BATCH_SIZE (default: 128)",
    )
    parser.add_argument(
        "--skip_num_workers",
        type=int,
        default=_env("SKIP_NUM_WORKERS", None),
        help="SFT streaming: parallel workers for skip/filter batches "
             "(default: min(16, CPU count)). Env: SKIP_NUM_WORKERS",
    )
    parser.add_argument("--sft_circuit_validation", action="store_true",
                        help="Audit repaired local circuit splits and enable fixed SFT validation")
    parser.add_argument("--sft_eval_steps", type=int, default=10)
    parser.add_argument("--sft_eval_per_circuit", type=int, default=8)
    parser.add_argument("--sft_learning_rate", type=float, default=_env("SFT_LEARNING_RATE", 2e-4),
                        help="SFT peak learning rate (cosine). Env: SFT_LEARNING_RATE (default 2e-4)")
    parser.add_argument("--sft_extra_messages", default=_env("SFT_EXTRA_MESSAGES", None),
                        help="SFT: JSONL of pre-built {messages, tools} examples to mix into the "
                             "training stream. Env: SFT_EXTRA_MESSAGES")
    parser.add_argument("--sft_extra_fraction", type=float, default=_env("SFT_EXTRA_FRACTION", 0.5),
                        help="Share of training examples drawn from --sft_extra_messages. "
                             "Env: SFT_EXTRA_FRACTION (default 0.5)")
    parser.add_argument("--save_total_limit", type=int, default=_env("SAVE_TOTAL_LIMIT", None),
                        help="SFT: keep at most this many checkpoints (the best one is always kept). "
                             "Env: SAVE_TOTAL_LIMIT (default: keep all)")
    parser.add_argument(
        "--grpo_buffer_seed", type=int, default=int(_env("GRPO_BUFFER_SEED", "42")),
        help="GRPO rolling buffer: seed of the split order (and of each chunk's netlist interleave). "
             "A later GDPO phase sets its own so it does not replay the first phase's prompts. "
             "Env: GRPO_BUFFER_SEED (default 42)")
    parser.add_argument(
        "--difficulty_weights", default=_env("DIFFICULTY_WEIGHTS", None),
        help="GRPO rolling buffer: relative sampling weight per difficulty level, e.g. "
             "easy=1,medium=2,hard=3,very_hard=4,random_never_detects=5. Unset samples "
             "rows uniformly. Env: DIFFICULTY_WEIGHTS")
    parser.add_argument(
        "--buffer_rolling",
        action=argparse.BooleanOptionalAction,
        default=_env("BUFFER_ROLLING", "0").lower() in ("1", "true", "yes"),
        help="GRPO: read the local train split in a seeded order across all circuits, "
             "BUFFER_SIZE prompts at a time, loading the next chunk when training reaches "
             "it; a ledger in OUTPUT_DIR (copied into checkpoints) resumes the exact chunk "
             "after an interruption. Off: one buffer filled once from the stream. "
             "Env: BUFFER_ROLLING")
    parser.add_argument("--max_steps", type=int, default=_env('MAX_STEPS', 1),
                        help="Maximum number of training steps")
    parser.add_argument("--per_device_train_batch_size", type=int, default=_env('PER_DEVICE_TRAIN_BATCH_SIZE', 1),
                        help="Per device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=_env('GRADIENT_ACCUMULATION_STEPS', 2),
                        help="Gradient accumulation steps")
    parser.add_argument("--report_to", type=str, default=_env('REPORT_TO', "wandb"),
                        help="Report to: wandb or none")
    parser.add_argument("--use_vllm", action="store_true", default=_env('USE_VLLM', '0').lower() in ('1', 'true', 'yes'),
                        help="Use VLLM for faster inference. Ideal for GRPO training. It can be used for SFT training as well. Requires: pip install vllm")
    parser.add_argument("--vllm_server_url", type=str, default=_env('VLLM_SERVER_URL', None),
                        help="URL of a running vLLM server for SFT eval generation "
                             "(e.g. http://localhost:8000). Used when --use_vllm is set.")
    parser.add_argument("--vllm_mode", type=str, default=_env('VLLM_MODE', "server"), choices=["colocate", "server"],
                        help="VLLM mode")
    parser.add_argument(
        "--vllm_importance_sampling_mode",
        type=str,
        default=_env("VLLM_IMPORTANCE_SAMPLING_MODE", "token_truncate"),
        choices=["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"],
        help="GRPO vLLM correction mode. Token truncation is the safe default for long completions.",
    )
    parser.add_argument(
        "--disable_dropout",
        action=argparse.BooleanOptionalAction,
        default=_env("DISABLE_DROPOUT", "1").lower() in ("1", "true", "yes"),
        help="GRPO: disable model/LoRA dropout for stable policy-reference log-probabilities.",
    )
    parser.add_argument("--num_generations", type=int, default=_env('NUM_GENERATIONS', 8),
                        help="Number of generations per prompt to sample.")
    parser.add_argument("--train_best_of_n", type=int, default=_env("TRAIN_BEST_OF_N", 0),
                        help="Training candidates per prompt; keep the NUM_GENERATIONS with maximal simulator-reward variance (PODS max-variance down-sampling). 0 disables; otherwise a multiple of NUM_GENERATIONS.")
    parser.add_argument("--grpo_learning_rate", type=float, default=_env("GRPO_LEARNING_RATE", 5e-6))
    parser.add_argument("--grpo_warmup_steps", type=int, default=_env("GRPO_WARMUP_STEPS", 10))
    parser.add_argument("--ddp_timeout", type=int, default=_env("DDP_TIMEOUT", 3600),
                        help="DDP collective timeout in seconds for SFT and GRPO, including vLLM generation waits (default: 3600)")
    parser.add_argument("--fixed_eval_size", type=int, default=_env("FIXED_EVAL_SIZE", 0),
                        help="Frozen held-out faults; 0 disables the in-training evaluation pilot.")
    parser.add_argument("--fixed_eval_split", default=_env("FIXED_EVAL_SPLIT", "test"))
    parser.add_argument("--fixed_eval_manifest", default=_env("FIXED_EVAL_MANIFEST", None))
    parser.add_argument("--fixed_eval_seed", type=int, default=_env("FIXED_EVAL_SEED", 1729))
    parser.add_argument("--fixed_eval_steps", type=int, default=_env("FIXED_EVAL_STEPS", 5))
    parser.add_argument("--fixed_eval_generations", type=int, default=_env("FIXED_EVAL_GENERATIONS", 1))
    parser.add_argument("--fixed_eval_batch_size", type=int, default=_env("FIXED_EVAL_BATCH_SIZE", 1))
    parser.add_argument("--fixed_eval_selection", default=_env("FIXED_EVAL_SELECTION", None),
                        help="Selection named in the manifest protocol; unset for the original prefix selection")
    parser.add_argument("--stop_after_step", type=int, default=_env("STOP_AFTER_STEP", 0),
                        help="GRPO: save and exit after this global step; max_steps and the LR schedule stay the same")
    parser.add_argument("--keep_best_checkpoints", type=int, default=_env("KEEP_BEST_CHECKPOINTS", 0),
                        help="GRPO: keep this many checkpoints ranked by fixed-eval detection, then total "
                             "reward, plus the latest; 0 keeps all (env: KEEP_BEST_CHECKPOINTS).")
    parser.add_argument(
        "--netlist_diversity_strategy",
        type=str,
        default=_env("NETLIST_DIVERSITY_STRATEGY", "even_spacing"),
        choices=["random", "round_robin", "even_spacing"],
        help="GRPO: buffer ordering that controls netlist diversity per effective "
             "batch (env: NETLIST_DIVERSITY_STRATEGY). 'even_spacing' (default, "
             "recommended) spreads each netlist's faults uniformly across the epoch; "
             "'round_robin' cycles netlist groups (clusters a dominant netlist's "
             "tail); 'random' = plain shuffle baseline.",
    )
    parser.add_argument("--steps_per_generation", type=int, default=_env('STEPS_PER_GENERATION', 2),
                        help="Steps per generation")
    parser.add_argument("--max_model_len", type=int, default=_env('MAX_MODEL_LEN', 8192),
                        help="Maximum model length")
    parser.add_argument("--max_completion_length", type=int, default=_env('MAX_COMPLETION_LENGTH', 4096),
                        help="Maximum completion length")
    parser.add_argument("--max_prompt_length", type=int, default=_env('MAX_PROMPT_LENGTH', 4096),
                        help="Max system+user prompt tokens (chat template). SFT messages: "
                             "drop longer examples. GRPO: drop during buffering. "
                             "Ignored for SFT legacy text format.")
    parser.add_argument("--use_dual_adapter", action="store_true", default=_env('USE_DUAL_ADAPTER', '1').lower() in ('1', 'true', 'yes'),
                        help="Use dual-adapter mode (keeps SFT adapter isolated, avoids merge). Default: True")
    parser.add_argument("--use_ddp", action="store_true", default=_env('USE_DDP', '0').lower() in ('1', 'true', 'yes'),
                        help="Use Distributed Data Parallelization. It's recommended for SFT training.")
    parser.add_argument("--deepspeed", type=str, default=_env('DEEPSPEED_CONFIG', None) or None,
                        help="GRPO: DeepSpeed JSON config (e.g. configs/ds_zero2.json). Requires --use_ddp. "
                             "Env: DEEPSPEED_CONFIG")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default=_env("OPTIMIZER", "adamw"),
                        help="adamw (default) or muon (MuonWithAuxAdam; not with DeepSpeed). Env: OPTIMIZER")
    parser.add_argument("--muon_lr", type=float,
                        default=float(_env("MUON_LR")) if _env("MUON_LR") else None,
                        help="Muon LR for 2D matrices (default: the AdamW LR). Env: MUON_LR")
    parser.add_argument("--muon_momentum", type=float, default=float(_env("MUON_MOMENTUM", "0.95")),
                        help="Muon momentum. Env: MUON_MOMENTUM (default 0.95)")
    parser.add_argument("--muon_weight_decay", type=float,
                        default=float(_env("MUON_WEIGHT_DECAY")) if _env("MUON_WEIGHT_DECAY") else None,
                        help="Muon weight decay (default: --weight_decay). Env: MUON_WEIGHT_DECAY")
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=int(_env("LORA_RANK", "8")),
        help="LoRA rank (env: LORA_RANK, default: 8)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=int(_env("LORA_ALPHA", "16")),
        help="LoRA alpha (env: LORA_ALPHA, default: 16)",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default=_env("LORA_TARGET_MODULES", "") or "",
        help="Comma-separated module names (e.g. q_proj,v_proj). Empty = default attention+MLP set. Env: LORA_TARGET_MODULES",
    )
    parser.add_argument(
        "--qwen_moe",
        action=argparse.BooleanOptionalAction,
        default=_env("QWEN_MOE", "0").lower() in ("1", "true", "yes"),
        help="Use Qwen-style MoE LoRA targets (attention + expert MLP; optional "
             "router via TUNE_MOE_ROUTER=1). Env: QWEN_MOE",
    )
    parser.add_argument(
        "--moe",
        action=argparse.BooleanOptionalAction,
        default=_env("MOE", "0").lower() in ("1", "true", "yes"),
        help="Mixture-of-experts model (OLMoE, Qwen-MoE, Mixtral, Nemotron-H): resolve "
             "LoRA targets from the loaded model, let DDP skip experts that got no "
             "token, and log expert load. Router via TUNE_MOE_ROUTER=1. Env: MOE",
    )
    parser.add_argument(
        "--assistant_only_loss",
        action=argparse.BooleanOptionalAction,
        default=_env("ASSISTANT_ONLY_LOSS", "1").lower() in ("1", "true", "yes"),
        help="SFT only. If set (default), compute loss only on assistant tokens "
             "(content + tool-call JSON or Granite 4.2 XML); system / user / "
             "tool-response tokens are masked out. The dataset is emitted as "
             "`messages` + `tools` and the Qwen2/2.5/3 or Granite chat template "
             "is patched in-place to add "
             "{%% generation %%} markers required by TRL. Use --no-assistant_only_loss "
             "to revert to the "
             "legacy behavior (pre-rendered `text` field, language-modeling loss over "
             "every non-pad token). Env: ASSISTANT_ONLY_LOSS (1/0).",
    )
    args = parser.parse_args()

    _ltm = (args.lora_target_modules or "").strip()
    args.lora_target_modules = (
        [m.strip() for m in _ltm.split(",") if m.strip()] if _ltm else None
    )

    # Validate integer arguments
    if args.skip_num_workers is not None:
        args.skip_num_workers = int(args.skip_num_workers)

    for field in ('buffer_size', 'skip_buffer_size', 'skip_batch_size',
                  'per_device_train_batch_size',
                  'gradient_accumulation_steps', 'max_steps',
                  'num_generations', 'steps_per_generation',
                  'max_model_len', 'max_completion_length', 'max_prompt_length',
                  'lora_rank', 'lora_alpha'):
        try:
            setattr(args, field, int(getattr(args, field)))
        except ValueError:
            parser.error(f"Invalid {field}: {getattr(args, field)}")

    if args.skip_buffer_size < 0:
        parser.error("skip_buffer_size must be >= 0")

    if args.dataset and Path(args.dataset).is_dir():
        from atpgllm.training.kinds import prompt_window_notice
        window, notice = prompt_window_notice(args.dataset, args.max_prompt_length)
        if notice:
            print(notice, flush=True)
        args.max_prompt_length = window
        budget = args.max_prompt_length + (args.max_completion_length if args.method.upper() != "SFT" else 0)
        if args.max_model_len and args.max_model_len < budget:
            print(f"[v5] WARNING: max_model_len {args.max_model_len} is below the prompt window "
                  f"{args.max_prompt_length}" + (f" plus the completion budget {args.max_completion_length}"
                                                 if args.method.upper() != "SFT" else "")
                  + "; the longest prompts will be dropped as too long.", flush=True)

    # ------------------------------------------------------------------
    # Auto-derive --skip_buffer_size from a resumed checkpoint.
    #
    # Triggered when:
    #   * --auto_skip_from_resume is on (default), AND
    #   * --resume_from points at a checkpoint, AND
    #   * --skip_buffer_size was left at the default 0 (any non-zero
    #     value is treated as an explicit override and respected).
    #
    # Which field we read depends on --resume_training_state:
    #   * off (fresh run on new data) -> cumulative_skip_buffer_size
    #     (advance past everything consumed by the previous run).
    #   * on  (crash recovery)        -> launch_skip_buffer_size
    #     (same stream offset the checkpoint optimizer was trained on,
    #     so HF Trainer's built-in step-resume skip lands on the right rows).
    # ------------------------------------------------------------------
    if (
        args.auto_skip_from_resume
        and args.resume_from
        and args.skip_buffer_size == 0
    ):
        if args.resume_training_state:
            derive_kind = "launch_skip_buffer_size"
            derived = read_launch_skip_from_checkpoint(args.resume_from)
            mode_label = "crash recovery, matches checkpoint optimizer state"
        else:
            derive_kind = "cumulative_skip_buffer_size"
            derived = read_cumulative_skip_from_checkpoint(args.resume_from)
            mode_label = "fresh run on new data, advances past consumed rows"

        if derived is not None:
            print(
                f"[auto_skip_from_resume] Derived --skip_buffer_size {derived} "
                f"({derive_kind}; {mode_label}) from "
                f"{args.resume_from}/training_state_summary.json. "
                f"Override with --skip_buffer_size <N> or disable with "
                f"--no-auto_skip_from_resume."
            )
            args.skip_buffer_size = derived
        else:
            print(
                f"[auto_skip_from_resume] No {derive_kind} found in "
                f"{args.resume_from}/training_state_summary.json — keeping "
                f"--skip_buffer_size 0. (Expected for checkpoints saved before "
                f"this feature was added; pass --skip_buffer_size <N> manually "
                f"or disable with --no-auto_skip_from_resume.)"
            )
    elif (
        args.auto_skip_from_resume
        and args.resume_from
        and args.skip_buffer_size != 0
    ):
        print(
            f"[auto_skip_from_resume] Explicit --skip_buffer_size "
            f"{args.skip_buffer_size} provided; not auto-deriving."
        )

    # Convert args to dict and fix parameter naming
    args_dict = vars(args)
    args_dict['dataset_path'] = args_dict.pop('dataset')
    method = args_dict.pop('method')
    # auto_skip_from_resume is a launch-time concern; train_with_* absorb it via **kwargs.

    # name wandb run according to the output directory and lora rank and alpha
    wandb_name = f"r{args_dict.get('lora_rank', 8)}-alpha{args_dict.get('lora_alpha', 16)}" 
    if method in args_dict.get('output_dir'):
        wandb_name = f"{args_dict.get('output_dir', 'run')}-{wandb_name}" 
    else:
        wandb_name = f"{method}-{args_dict.get('output_dir', 'run')}-{wandb_name}" 

    # 1. Wandb config: CLI hyperparameters + git metadata + launcher config snapshot
    launch_snapshot_path = os.environ.get("LAUNCH_CONFIG_SNAPSHOT")
    launch_config = _load_launch_config_snapshot(launch_snapshot_path)
    code_provenance = _code_provenance()
    _record_code_provenance(args_dict['output_dir'], code_provenance)
    run_config = _wandb_run_config(method, args_dict, code_provenance, launch_config)

    # 2. Initialize wandb explicitly to capture everything from this point forward
    _init_wandb(method, args_dict, run_config, wandb_name)
    # Transformers rewrites eval_fixed/* to eval/fixed/* for W&B. Use the
    # restored optimizer step, not W&B's per-process/profiling event counter.
    wandb.define_metric("eval/fixed/global_step")
    wandb.define_metric("eval/fixed/*", step_metric="eval/fixed/global_step")

    # W&B file uploads: resolve symlinks so the path shares os.getcwd()'s
    # canonical namespace (getcwd() resolves symlinks, abspath() does not),
    # fall back to the file's own dir when it lives outside the run cwd, and
    # never let a logging convenience abort training.
    def _wandb_save_file(path, policy=None):
        if not path:
            return
        real_path = os.path.realpath(path)
        if not os.path.isfile(real_path):
            return
        try:
            cwd = os.path.realpath(os.getcwd())
            base = cwd if os.path.commonpath([real_path, cwd]) == cwd \
                else os.path.dirname(real_path)
            if policy is None:
                wandb.save(real_path, base_path=base)
            else:
                wandb.save(real_path, base_path=base, policy=policy)
        except Exception as exc:
            print(f"[wandb.save] skipped {real_path!r}: {exc}")

    _wandb_save_file(launch_snapshot_path)
    _wandb_save_file(os.environ.get("LAUNCH_CONFIG_FROZEN_FILE"))

    # 3. Live-stream the Slurm bash log file to the cloud as Slurm writes it.
    _wandb_save_file(os.environ.get("SLURM_LOG_FILE"), policy="live")
    
    # 4. Live-stream the Slurm error file to the cloud as Slurm writes it.
    _wandb_save_file(os.environ.get("SLURM_ERROR_FILE"), policy="live")
    # -----------------------

    if method == "sft":
        train_with_sft(**args_dict)
    elif method == "grpo":
        train_with_grpo(**args_dict)
    else:
        raise ValueError(f"Unknown training method: {method}")


if __name__ == "__main__":
    main()
