"""
dual_adapter_grpo_trainer.py
============================

A custom GRPOTrainer that keeps the SFT adapter isolated (without merging) and uses
a dual-adapter approach for reference model computation.

The Problem:
------------
Standard GRPOTrainer with PEFT uses `merge_and_unload()` when you pass a PeftModel
with a peft_config. This permanently fuses LoRA weights into the base model, which
causes precision loss with 4-bit quantization:
  - Before merge: Base (4-bit) + LoRA (higher precision) computed separately
  - After merge: Combined weights re-quantized to 4-bit → loss of fidelity

The Solution:
-------------
Use PEFT's multi-adapter capability:
  1. Keep SFT adapter as "sft" (frozen, never merged)
  2. Add policy adapter as "policy" (trainable, stacked on SFT)
  3. For reference computation: switch to "sft" adapter only
  4. For policy computation: use both "sft" + "policy" adapters

This preserves the SFT adapter's full-precision behavior while allowing GRPO training.

Usage:
------
```python
from atpgllm.training.dual_adapter_grpo_trainer import DualAdapterGRPOTrainer

# Load your SFT model (already has LoRA adapter)
model, tokenizer = load_model_from_adapter("./sft_checkpoint")

# Create trainer - it will handle adapter setup automatically
trainer = DualAdapterGRPOTrainer(
    model=model,
    reward_funcs=[reward_fn],
    args=training_args,
    train_dataset=train_dataset,
    processing_class=tokenizer,
    # Pass policy_lora_config instead of peft_config
    policy_lora_config=LoraConfig(r=8, lora_alpha=16, ...),
)
```
"""

from __future__ import annotations

import asyncio
import contextlib
import atexit
import hashlib
import json
import os
import shutil
import time
import threading
import warnings
from pathlib import Path
from typing import Any, Callable, List, Optional, Union
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.data_utils import is_conversational, apply_chat_template
import torch
from torch import nn
from peft import LoraConfig, PeftModel
from peft.tuners.lora import LoraLayer
from trl import GRPOTrainer, GRPOConfig
import copy
from atpgllm.training.tools import TOOLS, ToolHelper, ToolTrace
from atpgllm.training.revert_template import (
    decode_skip_special_tokens,
    is_inkling_template,
    parse_tool_call as parse_tool_call_text,
    revert_assistant_completion,
    revert_generation_prompt,
    restore_generation_prefix,
    stringify_tool_arguments_for_template,
)
from atpgllm.llm.reward_funcs import REWARD_LOGONLY_SUFFIX
from atpgllm.training.gdpo import (
    compute_gdpo_advantages,
    expand_turn_advantages_to_tokens,
    reward_output_to_tensors,
    select_objective_columns,
)
from atpgllm.training.grpo_loss import GenerationBatchLossMixin
from atpgllm.training.best_of_n import BestOfNTrainingMixin
from atpgllm.training.trl_compat import (
    build_vllm_generate_sampling_params,
    flatten_vllm_logprobs,
    is_trl_v1,
    normalize_logged_completions_for_wandb,
    prepare_train_dataset_for_trl_init,
    sync_trl_v1_trainer_attrs,
    vllm_lora_server_init_context,
)

# Adapter name constants
REFERENCE_ADAPTER_NAME = "reference"
POLICY_ADAPTER_NAME = "policy"

from contextlib import nullcontext
from accelerate.utils import broadcast_object_list, gather, gather_object
try:
    from trl.data_utils import prepare_multimodal_messages_vllm
except ImportError:
    from trl.data_utils import prepare_multimodal_messages as prepare_multimodal_messages_vllm
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from trl.models import unwrap_model_for_generation
try:
    from vllm import SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
except ImportError:
    SamplingParams = None
    GuidedDecodingParams = None

def _to_full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Gather a PyTorch DTensor (FSDP2) onto a local tensor, or detach a regular tensor."""
    if hasattr(tensor, "full_tensor"):
        return tensor.full_tensor().detach()
    return tensor.detach()


def export_combined_dual_adapter(
    model: nn.Module,
    output_dir: Union[str, Path],
    adapter_names: Optional[List[str]] = None,
    *,
    write_files: bool = True,
) -> dict[str, Any]:
    """Combine stacked PEFT LoRA adapters (e.g. ``reference`` + ``policy``) into
    a single exact equivalent rank-summed LoRA adapter directory.

    For each LoRA module with active adapters ``i = 1..k``,
    ``B_comb = cat([B_i], dim=1)`` and ``A_comb = cat([s_i * A_i], dim=0)`` with
    ``lora_alpha = r_comb`` gives ``(alpha / r) * B_comb @ A_comb = sum_i s_i B_i A_i``
    exactly, with zero merge approximation and FSDP2 ``DTensor`` support.
    """
    from safetensors.torch import save_file

    unwrapped = model.module if hasattr(model, "module") else model
    peft_configs = getattr(unwrapped, "peft_config", {}) or {}
    if adapter_names is None:
        active = getattr(unwrapped, "active_adapters", None)
        if isinstance(active, str):
            active = [active]
        if active:
            adapter_names = [n for n in active if n in peft_configs]
        if not adapter_names:
            adapter_names = [POLICY_ADAPTER_NAME] if POLICY_ADAPTER_NAME in peft_configs else list(peft_configs.keys())

    state_dict: dict[str, torch.Tensor] = {}
    ranks_seen: set[int] = set()
    target_modules: set[str] = set()
    base_model_name = None
    task_type = None

    for name in adapter_names:
        cfg = peft_configs.get(name)
        if cfg is not None:
            if base_model_name is None:
                base_model_name = getattr(cfg, "base_model_name_or_path", None)
            if getattr(cfg, "task_type", None):
                task_type = str(cfg.task_type).split(".")[-1]

    with torch.no_grad():
        for mod_name, module in unwrapped.named_modules():
            if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
                continue
            present = [a for a in adapter_names if a in module.lora_A and a in module.lora_B]
            if not present:
                continue
            a_parts = []
            b_parts = []
            for a_name in present:
                a_w = _to_full_tensor(module.lora_A[a_name].weight).to(torch.bfloat16).cpu()
                b_w = _to_full_tensor(module.lora_B[a_name].weight).to(torch.bfloat16).cpu()
                scale = float(module.scaling[a_name])
                a_parts.append(a_w * scale)
                b_parts.append(b_w)
            a_comb = torch.cat(a_parts, dim=0).contiguous()
            b_comb = torch.cat(b_parts, dim=1).contiguous()
            ranks_seen.add(int(a_comb.shape[0]))
            prefix = mod_name if mod_name.startswith("base_model.model.") else f"base_model.model.{mod_name}"
            state_dict[f"{prefix}.lora_A.weight"] = a_comb
            state_dict[f"{prefix}.lora_B.weight"] = b_comb
            target_modules.add(mod_name.split(".")[-1])

    if not state_dict:
        raise ValueError("No LoRA adapters found to combine")

    r_comb = max(ranks_seen)
    first_cfg = peft_configs.get(adapter_names[0]) if adapter_names else None
    cfg_targets = getattr(first_cfg, "target_modules", None) if first_cfg is not None else None
    if isinstance(cfg_targets, (list, tuple, set)):
        export_targets = sorted(str(t) for t in cfg_targets)
    elif isinstance(cfg_targets, str):
        export_targets = cfg_targets
    else:
        export_targets = sorted(target_modules)

    adapter_cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name,
        "task_type": task_type,
        "inference_mode": True,
        "r": r_comb,
        "lora_alpha": r_comb,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": export_targets,
    }

    if write_files:
        out_path = Path(output_dir)
        tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
        if tmp_path.exists():
            shutil.rmtree(tmp_path)
        tmp_path.mkdir(parents=True, exist_ok=True)
        save_file(state_dict, str(tmp_path / "adapter_model.safetensors"))
        (tmp_path / "adapter_config.json").write_text(
            json.dumps(adapter_cfg, indent=2), encoding="utf-8"
        )
        if out_path.exists():
            shutil.rmtree(out_path)
        os.replace(tmp_path, out_path)

    return {"state_dict": state_dict, "adapter_config": adapter_cfg, "r": r_comb}


class DualAdapterGRPOTrainer(BestOfNTrainingMixin, GenerationBatchLossMixin, GRPOTrainer):
    """
    GRPOTrainer variant that uses a dual-adapter (LoRA-on-LoRA) approach.

    Standard GRPOTrainer calls merge_and_unload() when given a PeftModel,
    permanently fusing the SFT LoRA into the 4-bit base weights.  This causes
    precision loss because the merged result gets re-quantised to 4-bit.

    Instead we keep *two* LoRA adapters side by side:
      - "reference"  (frozen SFT adapter)  — acts as the reference model
      - "policy"     (trainable adapter)    — updated by GRPO

    During forward:
      policy logps    = base + reference + policy   (both adapters active)
      reference logps = base + reference            (only SFT adapter active)

    This avoids any merge and preserves the SFT adapter's full-precision
    contribution throughout training.

    Multi-turn tool calling:
      After the initial generation, completions are scanned for <tool_call> tags.
      Matched tool calls are executed, results appended to the conversation, and
      the model is asked to continue.  This loop repeats until no tool calls
      remain or the context window is exhausted.  The loop is DDP-safe: all
      ranks synchronise before each vLLM generation call so collective ops
      never deadlock.
    """
    
    def __init__(
        self,
        model: PeftModel,
        reward_funcs: Union[Callable, List[Callable]],
        args: GRPOConfig = None,
        train_dataset: Optional[Any] = None,
        processing_class: Optional[Any] = None,
        policy_lora_config: Optional[LoraConfig] = None,
        ref_adapter_name: str = None,
        tools: list[Callable] | None = None,
        tool_functions: dict = None,
        vllm_max_model_len: int = None,
        **kwargs,
    ):
        """
        Initialize the DualAdapterGRPOTrainer.
        
        Parameters
        ----------
        model : PeftModel
            A PeftModel with the SFT adapter already loaded. This adapter will be
            preserved (not merged) and used as the reference model.
        policy_lora_config : LoraConfig, optional
            Configuration for the policy adapter. If None, will use the same
            configuration as the SFT adapter.
        ref_adapter_name : str, optional
            Name of the existing SFT adapter. If None, will use the active adapter
            name or default to "default".
        tool_functions: dict, optional
            Dictionary of tool functions to use for the tool calling. Key is the tool name, value is the tool function.
        **kwargs
            Additional arguments passed to GRPOTrainer.
        """
        # ── Validate input ──
        if not isinstance(model, PeftModel):
            raise ValueError(
                "DualAdapterGRPOTrainer requires a PeftModel with an existing adapter. "
                "If you're starting from scratch, use the standard GRPOTrainer instead."
            )

        # ── Fast path: model already has BOTH reference + policy adapters ──
        # This happens when resuming a GRPO training run: the checkpoint
        # loader has already attached both adapters, so we must NOT re-create
        # the policy adapter (which would wipe its trained weights).
        already_dual = (
            REFERENCE_ADAPTER_NAME in model.peft_config
            and POLICY_ADAPTER_NAME in model.peft_config
        )

        if already_dual:
            print(
                "[DualAdapterGRPOTrainer] Detected existing dual-adapter model "
                f"(adapters: {list(model.peft_config.keys())}). "
                "Skipping adapter setup — resuming previous GRPO state."
            )
            self._ref_adapter_name = REFERENCE_ADAPTER_NAME
            self._policy_adapter_name = POLICY_ADAPTER_NAME
            # Make sure trainable flags and active adapter are still correct.
            self._setup_adapter_training(model)
            print(f"Active adapters: {model.active_adapter}")
            model.print_trainable_parameters()
        else:
            # ── Phase 1: Resolve the SFT (reference) adapter name ──
            # The model already has an SFT adapter loaded.  Figure out its
            # name and normalise it to REFERENCE_ADAPTER_NAME for clarity.
            if ref_adapter_name is None:
                ref_adapter_name = model.active_adapter
                if isinstance(ref_adapter_name, list):
                    ref_adapter_name = ref_adapter_name[0]

            self._ref_adapter_name = ref_adapter_name
            self._policy_adapter_name = POLICY_ADAPTER_NAME

            if ref_adapter_name == "default" and REFERENCE_ADAPTER_NAME != "default":
                print(f"Renaming SFT adapter from 'default' to '{REFERENCE_ADAPTER_NAME}'")
                self._rename_adapter(model, "default", REFERENCE_ADAPTER_NAME)
                self._ref_adapter_name = REFERENCE_ADAPTER_NAME

            # ── Phase 2: Create the policy adapter ──
            # A second LoRA adapter is added alongside the frozen SFT one.
            # Its weights are initialised as a copy of the SFT adapter (tau=1)
            # so training starts from the SFT checkpoint.
            if policy_lora_config is None:
                policy_lora_config = self._get_adapter_config(model, self._ref_adapter_name)
                print(f"Using SFT adapter config for policy adapter: r={policy_lora_config.r}")

            print(f"Adding policy adapter '{self._policy_adapter_name}' next to SFT adapter '{self._ref_adapter_name}'")
            model.add_adapter(adapter_name=self._policy_adapter_name, peft_config=policy_lora_config)

            self._update_adapter_weights(
                model=model,
                source_adapter_name=self._ref_adapter_name,
                target_adapter_name=self._policy_adapter_name,
                tau=1.,
            )

            # ── Phase 3: Freeze SFT, make policy trainable ──
            self._setup_adapter_training(model)
            print(f"Active adapters: {model.active_adapter}")
            model.print_trainable_parameters()

        # ── Phase 4: Initialise the GRPOTrainer base class ──
        # peft_config=None prevents the parent from calling merge_and_unload().
        # tools=None because TRL's built-in tool support is incompatible with
        # our custom multi-turn tool loop; we handle tools ourselves below.
        # TRL 1.x tries to clone model.peft_config["default"] into a third "ref"
        # adapter whenever is_peft_model(model) and args.beta != 0.0. We already
        # manage frozen "reference" + trainable "policy" adapters (switching via
        # _patch_disable_adapter), so hide beta during super().__init__ and
        # restore it immediately afterward.
        orig_beta = getattr(args, "beta", 0.0) if args is not None else 0.0
        suppress_trl_ref_clone = is_trl_v1() and args is not None and orig_beta != 0.0
        init_train_dataset, restore_train_dataset = prepare_train_dataset_for_trl_init(train_dataset)
        if suppress_trl_ref_clone:
            args.beta = 0.0
        try:
            with vllm_lora_server_init_context(args):
                super().__init__(
                    model=model,
                    reward_funcs=reward_funcs,
                    args=args,
                    train_dataset=init_train_dataset,
                    processing_class=processing_class,
                    tools=None,        # CRITICAL: Don't pass tools! Current transformers and trl versions don't support it.
                    peft_config=None,  # CRITICAL: Don't pass peft_config to prevent merge!
                    **kwargs,
                )
        finally:
            if suppress_trl_ref_clone:
                args.beta = orig_beta
        if suppress_trl_ref_clone:
            self.beta = orig_beta
        if restore_train_dataset:
            self.train_dataset = train_dataset
        sync_trl_v1_trainer_attrs(self)

        # ── Phase 5: Set up async reward infrastructure & tool state ──
        # If any reward function is an async coroutine, spin up a dedicated
        # daemon event loop so they can run concurrently via asyncio.gather().
        self._has_async_reward_funcs = any(asyncio.iscoroutinefunction(func) for func in self.reward_funcs)
        if self._has_async_reward_funcs:
            self.async_reward_loop_thread, self.async_reward_loop, self.async_reward_loop_ready_event = (
                start_event_loop_in_daemon(name="GRPOTrainer-AsyncRewardLoop")
            )
            self.async_reward_loop_ready_event.wait()
            atexit.register(shutdown_event_loop_in_daemon, self.async_reward_loop_thread, self.async_reward_loop)
        
        self.tools = tools
        self.tool_functions = tool_functions
        self._vllm_max_model_len = vllm_max_model_len
        # We use adapter switching for ref logps — no separate ref_model needed.
        self.ref_model = None
        self.print = False

        # ── Netlist-diversity diagnostics state ──
        # One optimizer step consumes this many *unique* prompts (the "effective
        # batch"); netlist diversity is measured over rolling windows of this size.
        world = getattr(self.accelerator, "num_processes", 1) or 1
        self._prompts_per_effective_batch = max(
            1,
            (self.args.per_device_train_batch_size * world * self.args.gradient_accumulation_steps)
            // max(1, int(getattr(self, "num_generations", 1) or 1)),
        )
        self._netlist_seen: set = set()
        self._eff_batch_netlist_window: list = []
        
    def _update_adapter_weights(self, model: PeftModel, source_adapter_name: str, target_adapter_name: str, tau: float = 1.):
        """
        Performs an exponential moving average (EMA) update of the reference adapter weights.
        The reference adapter is updated using the weights from the GRPO adapter.
        
        Formula: new_target_weights = tau * source_weights + (1 - tau) * old_target_weights
        
        Args:
            model: The model containing both adapters
            source_adapter_name: Name of the source GRPO adapter
            target_adapter_name: Name of the reference adapter to update
            tau: The EMA decay rate (default: 1.)
        """
        # Process parameters layer by layer to minimize memory usage
        # Map source parameter names to their corresponding target parameter names
        param_mapping = {}
        
        # Build the mapping between Policy and Reference adapters
        for name, _ in model.named_parameters():
            if target_adapter_name in name:
                source_name = name.replace(target_adapter_name, source_adapter_name)
                param_mapping[name] = source_name
        
        # Update parameters one by one without storing in memory
        for target_name, source_name in param_mapping.items():
            # Get parameters by name to avoid storing all parameters in memory
            target_param = dict(model.named_parameters())[target_name]
            source_param = dict(model.named_parameters())[source_name]
            
            # Apply EMA update directly: ref = (1-tau)*ref + tau*policy
            target_param.data.mul_(1 - tau).add_(source_param.data, alpha=tau)
    
    def _rename_adapter(self, model: PeftModel, old_name: str, new_name: str):
        """Rename an adapter across *all* of PEFT's per-adapter containers.

        PEFT scatters per-adapter state over several dicts on each LoRA layer:
        ``lora_A``/``lora_B`` and embeddings (``adapter_layer_names``);
        ``r``/``lora_alpha``/``scaling``/``lora_dropout`` (``other_param_names``);
        plus ``use_dora``, ``lora_magnitude_vector`` and (newer PEFT)
        ``lora_bias``. Renaming only a subset leaves stale keys under
        ``old_name``; the missing one bites the first time ``new_name`` is
        actually activated in a forward pass. In particular a missing
        ``use_dora[new_name]`` raises ``KeyError: '<new_name>'`` inside the bnb
        LoRA ``forward`` — which only happens once the reference adapter runs a
        forward pass (i.e. ``beta > 0`` / a KL term), so the bug is dormant at
        ``beta == 0``.
        """
        if old_name not in model.peft_config:
            raise ValueError(f"Adapter '{old_name}' not found. Available: {list(model.peft_config.keys())}")

        # Top-level config registry.
        model.peft_config[new_name] = model.peft_config.pop(old_name)

        # Every per-adapter container on each LoRA layer. dict / nn.ModuleDict /
        # nn.ParameterDict all support ``in``, ``pop`` and item assignment.
        for module in model.modules():
            if not isinstance(module, LoraLayer):
                continue
            container_names = (
                list(getattr(module, "adapter_layer_names", ()))
                + list(getattr(module, "other_param_names", ()))
                + ["use_dora", "lora_magnitude_vector", "lora_bias"]
            )
            for attr in container_names:
                container = getattr(module, attr, None)
                if container is not None and old_name in container:
                    container[new_name] = container.pop(old_name)

        model.set_adapter(new_name)
    
    def _get_adapter_config(self, model: PeftModel, adapter_name: str) -> LoraConfig:
        """Get the LoraConfig for an existing adapter."""
        if adapter_name not in model.peft_config:
            raise ValueError(f"Adapter '{adapter_name}' not found. Available: {list(model.peft_config.keys())}")
        return model.peft_config[adapter_name]
    
    def _setup_adapter_training(self, model: PeftModel):
        """
        Configure which adapters are active and trainable.
        
        Strategy:
        - Both SFT and policy adapters are active (their effects are combined)
        - Only policy adapter parameters require gradients
        - SFT adapter parameters are frozen
        """
        # Set both adapters as active - their effects combine additively
        model.set_adapter(self._policy_adapter_name)
        
        # Freeze SFT adapter, make policy adapter trainable
        for name, param in model.named_parameters():
            if self._ref_adapter_name in name and 'lora' in name.lower():
                param.requires_grad = False
            elif self._policy_adapter_name in name and 'lora' in name.lower():
                param.requires_grad = True
    
    @contextlib.contextmanager
    def _use_sft_adapter_only(self, model: PeftModel):
        """
        Context manager to temporarily use only the SFT adapter (for reference computation).
        
        This replaces the standard `disable_adapter()` which would disable ALL adapters.
        Instead, we only disable the policy adapter while keeping SFT active.
        """
        # Store current active adapters
        original_adapter = model.active_adapter
        
        try:
            # Switch to SFT adapter only
            model.set_adapter(self._ref_adapter_name)
            yield
        finally:
            # Restore original adapter configuration
            model.set_adapter(original_adapter)
    
    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        **kwargs,
        ):
        """
        Get per-token log probabilities and entropies.

        Called for both policy and reference forward passes.  The active adapter
        at call time determines which set of logps we compute.

        DDP bypass: when computing reference logps the policy adapter is
        disabled, so no policy LoRA parameters participate in the forward pass.
        DDP expects ALL parameters that require gradients to be used, and would
        hang waiting for gradient buckets that never arrive.  Bypassing the DDP
        wrapper for the reference pass avoids this.
        """
        unwrapped_model = self.accelerator.unwrap_model(model)
        active = getattr(unwrapped_model, "active_adapter", "")
        active_list = [active] if isinstance(active, str) else (active if isinstance(active, list) else [])
        
        if self._policy_adapter_name not in active_list:
            model_to_use = unwrapped_model
        else:
            model_to_use = model

        return super()._get_per_token_logps_and_entropies(
            model=model_to_use,
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
            batch_size=batch_size,
            compute_entropy=compute_entropy,
            **kwargs,
        )
    
    def _compute_reference_logps(
        self, 
        prompt_completion_ids, 
        attention_mask, 
        logits_to_keep,
        **forward_kwargs
    ):
        """
        Compute reference model log probabilities using SFT adapter only.
        
        This is the key override - instead of disable_adapter(), we use
        _use_sft_adapter_only() to keep the SFT behavior intact.
        """
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        
        with self._use_sft_adapter_only(unwrapped_model):
            ref_per_token_logps = self._get_per_token_logps_and_entropies(
                self.model,
                prompt_completion_ids,
                attention_mask,
                logits_to_keep,
                **forward_kwargs,
            )[0]
        
        return ref_per_token_logps

    def _generate_and_score_completions(
        self,
        inputs
    ):
        """
        Override to use our custom reference computation.
        
        This method orchestrates generation and scoring. We intercept it to
        ensure reference log-probs use the SFT adapter instead of disabling all adapters.
        """
        # The parent's _generate_and_score_completions has a section like:
        #   with self.accelerator.unwrap_model(self.model).disable_adapter():
        #       ref_per_token_logps, _ = ...
        #
        # We need to override this behavior. The cleanest way is to override
        # the method and replace the context manager.
        
        # For now, we call the parent and let the monkey-patching handle it
        # A cleaner solution would be to override the full method, but that's
        # maintenance-heavy as TRL updates frequently.
        
        self._pending_turn_gdpo_local = None
        output = super()._generate_and_score_completions(inputs)
        pending = getattr(self, "_pending_turn_gdpo_local", None)
        self._pending_turn_gdpo_local = None
        if pending is not None and isinstance(output, dict) and "completion_mask" in output:
            local_tool_advs, local_final_advs, local_turn_ids = pending
            output["advantages"] = expand_turn_advantages_to_tokens(
                local_tool_advs,
                local_final_advs,
                output["completion_mask"],
                output.get("tool_mask"),
                turn_ids=local_turn_ids,
            )
        return output

    def _patch_disable_adapter(self):
        """
        Monkey-patch model.disable_adapter() for the duration of training.

        The parent GRPOTrainer computes reference logps inside a
        ``with model.disable_adapter():`` block, which would disable BOTH
        adapters (SFT + policy).  We need it to keep the SFT adapter active.

        Rather than copy-pasting the entire parent method just to change one
        context manager, we swap disable_adapter with a version that switches
        to the SFT-only adapter instead of disabling everything.
        """
        model = self.accelerator.unwrap_model(self.model)
        original_disable_adapter = model.disable_adapter
        
        @contextlib.contextmanager
        def patched_disable_adapter():
            with self._use_sft_adapter_only(model):
                yield
        
        model.disable_adapter = patched_disable_adapter
        return original_disable_adapter
    
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """Reload Trainer state, then re-assert dual-adapter trainability.

        HuggingFace ``Trainer._load_from_checkpoint`` reloads ``reference/`` and
        ``policy/`` via ``PeftModel.load_adapter`` and then ``set_adapter``.
        That can leave ``requires_grad`` / active-adapter flags inconsistent
        with dual-adapter GRPO (frozen reference, trainable policy).  Re-apply
        our setup after the stock reload so quantization + LoRA resume stays
        correct under DDP and single-process runs.
        """
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        target = self.accelerator.unwrap_model(model if model is not None else self.model)
        if isinstance(target, PeftModel):
            missing = [
                name for name in (self._ref_adapter_name, self._policy_adapter_name)
                if name not in target.peft_config
            ]
            if missing:
                raise RuntimeError(
                    f"Dual-adapter resume from '{resume_from_checkpoint}' is missing "
                    f"adapter(s) {missing}. Available: {list(target.peft_config.keys())}. "
                    f"Expected both '{self._ref_adapter_name}' and "
                    f"'{self._policy_adapter_name}' (see DualAdapterGRPOTrainer.save_model)."
                )
            self._setup_adapter_training(target)
            print(
                "[DualAdapterGRPOTrainer] Re-applied dual-adapter trainability after "
                f"checkpoint reload (active={target.active_adapter})."
            )

    def train(self, *args, **kwargs):
        """Install the disable_adapter patch before training, restore after."""
        model = self.accelerator.unwrap_model(self.model)
        original_disable_adapter = self._patch_disable_adapter()

        resume_from = kwargs.get("resume_from_checkpoint")
        if resume_from:
            self._warn_if_world_size_mismatch(resume_from)

        try:
            return super().train(*args, **kwargs)
        finally:
            model.disable_adapter = original_disable_adapter

    def _warn_if_world_size_mismatch(self, resume_from_checkpoint: str) -> None:
        """HF RNG / optimizer shards are per-rank; world_size must match the save."""
        summary_path = os.path.join(resume_from_checkpoint, "training_state_summary.json")
        if not os.path.isfile(summary_path):
            return
        try:
            with open(summary_path) as f:
                summary = json.load(f)
            saved = summary.get("world_size")
            if saved is None:
                return
            current = int(getattr(self.accelerator, "num_processes", 1) or 1)
            if int(saved) != current:
                warnings.warn(
                    f"Resuming dual-adapter GRPO from '{resume_from_checkpoint}' "
                    f"saved with world_size={saved}, but this launch has "
                    f"world_size={current}. Optimizer/RNG resume may fail or "
                    f"diverge. Use the same train-GPU count as the original run "
                    f"(e.g. grpo_h100_4gpu.conf → 3 train GPUs).",
                    UserWarning,
                    stacklevel=2,
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"[DualAdapterGRPOTrainer] Could not check world_size for resume: {exc}")

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        if getattr(self, "log_completions", False) and self.accelerator.is_main_process:
            normalize_logged_completions_for_wandb(getattr(self, "_logs", None))
        return super().log(logs, start_time)

    @profiling_decorator
    def _move_model_to_vllm(self):
        """
        Sync the combined (base + SFT + policy) weights to the vLLM server.

        Supports two modes controlled by ``VLLM_SYNC_MODE``:
        - ``"lora"``: gather only the small ``reference`` and ``policy`` LoRA
          tensors (FSDP2-safe), combine them into one exact rank-summed adapter
          on disk, and hot-reload it on the vLLM server via
          ``/v1/load_lora_adapter`` (keeps NVFP4/MXFP8 base weights on vLLM).
        - ``"full"`` (default): fold active LoRAs into the base weight in
          bfloat16 (FSDP2-safe) and push via ``vllm_client.update_named_param``.
        """
        import os

        def _full(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.full_tensor().detach() if hasattr(tensor, "full_tensor") else tensor.detach()

        sync_mode = os.environ.get("VLLM_SYNC_MODE", "full").strip().lower()
        if sync_mode == "lora":
            from pathlib import Path
            import json
            sync_dir = Path(
                os.environ.get(
                    "VLLM_LORA_SYNC_DIR",
                    str(Path(self.args.output_dir) / "_vllm_lora_sync"),
                )
            )
            lora_name = os.environ.get("VLLM_LORA_ADAPTER_NAME", "atpg_policy")
            # Only the policy adapter is active on the trainer (initialized as a copy
            # of reference with tau=1.0 and selected via model.set_adapter("policy")).
            # Summing [reference, policy] doubles the SFT delta (2x LoRA weights).
            export_combined_dual_adapter(
                self.model,
                sync_dir,
                adapter_names=[self._policy_adapter_name],
                write_files=self.accelerator.is_main_process,
            )
            if self.accelerator.is_main_process:
                from atpgllm.training.inkling_kernels import convert_inkling_lora_for_vllm
                convert_inkling_lora_for_vllm(sync_dir, sync_dir)
            self.accelerator.wait_for_everyone()
            if self.vllm_mode == "server" and self.accelerator.is_main_process:
                base_url = getattr(self.vllm_client, "base_url", None) or os.environ.get("VLLM_SERVER_URL", "")
                if base_url:
                    import urllib.request
                    # When vLLM runs in a separate venv, local is_vllm_available() is False
                    # on the trainer; detect the live server version for the right wire parser.
                    try:
                        import trl.generation.vllm_client as _vc_mod
                        with urllib.request.urlopen(f"{base_url.rstrip('/')}/version", timeout=10) as vresp:
                            ver_str = json.loads(vresp.read().decode("utf-8")).get("version", "")
                        if ver_str:
                            from packaging.version import Version
                            sv = Version(ver_str.split("+")[0])
                            _vc_mod._HAS_GENERATE_LOGPROBS = sv >= Version("0.32.0")
                            _vc_mod._HAS_RESET_PREFIX_CACHE_SUCCESS = sv >= Version("0.26.0")
                    except Exception:
                        pass
                    payload = json.dumps({
                        "lora_name": lora_name,
                        "lora_path": str(sync_dir),
                        "load_inplace": True,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        f"{base_url.rstrip('/')}/v1/load_lora_adapter",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        resp.read()
                    if hasattr(self, "vllm_client") and self.vllm_client is not None:
                        self.vllm_client.model = lora_name
                if hasattr(self, "vllm_client") and self.vllm_client is not None:
                    self.vllm_client.reset_prefix_cache()
            self.accelerator.wait_for_everyone()
            return

        with torch.no_grad():
            for name, module in self.model.named_modules():
                if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
                    base_layer = module.base_layer

                    # Step 1: dequantise base weight (gathering FSDP2 DTensor if needed)
                    if hasattr(base_layer.weight, "quant_state"):
                        import bitsandbytes as bnb
                        merged_weight = bnb.functional.dequantize_4bit(
                            base_layer.weight.data, 
                            base_layer.weight.quant_state
                        ).to(torch.bfloat16)
                    else:
                        merged_weight = _full(base_layer.weight).clone().to(torch.bfloat16)

                    # Step 2: fold in each active LoRA  (W' = W + Σ B_i · A_i · s_i)
                    for adapter_name in module.active_adapters:
                        if adapter_name in module.lora_A:
                            lora_A = _full(module.lora_A[adapter_name].weight).to(torch.bfloat16)
                            lora_B = _full(module.lora_B[adapter_name].weight).to(torch.bfloat16)
                            scaling = module.scaling[adapter_name]
                            merged_weight += (lora_B @ lora_A) * scaling

                    # Steps 3-5: rename, move to cuda:0, push to vLLM server
                    vllm_name = name.replace("base_model.model.", "") + ".weight"
                    merged_weight = merged_weight.to("cuda:0")
                    if hasattr(self, "vllm_client") and self.vllm_client is not None:
                        self.vllm_client.update_named_param(vllm_name, merged_weight)

        # Cached attention states belong to the previous weights. This override
        # must preserve the cache invalidation performed by TRL's base method.
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        self.accelerator.wait_for_everyone()
    
    def save_model(self, output_dir: str = None, _internal_call: bool = False, **kwargs):
        """
        Save a checkpoint that is fully resumable for GRPO → GRPO continuation.

        Layout produced
        ---------------
        ``output_dir/``

          * ``reference/``               — full frozen SFT adapter
              * ``adapter_config.json``
              * ``adapter_model.safetensors``

          * ``policy/``                  — trainable GRPO adapter
              * ``adapter_config.json``
              * ``adapter_model.safetensors``

          * ``adapter_config.json``      — **top-level copy of policy**
          * ``adapter_model.safetensors``  (required by the HuggingFace Trainer's
                                           ``_load_from_checkpoint`` when the
                                           user passes ``resume_from_checkpoint``)

          * ``tokenizer*``               — tokenizer files
          * ``adapter_info.json``        — names & active-adapter metadata

          * ``combined/``                — backward-compat mirror of
                                           ``reference/`` + ``policy/`` (only
                                           emitted on the final user-invoked
                                           save, not on every checkpoint) —
                                           kept so existing evaluation
                                           pipelines (``evaluate_model.py``)
                                           keep working unchanged.

        Rationale
        ---------
        * The top-level policy copy lets ``Trainer.train(resume_from_checkpoint=...)``
          reload adapter weights via its standard ``model.load_adapter()`` call.
        * The ``reference/`` + ``policy/`` subdirs carry both adapters so the
          full dual-adapter state can be reconstructed via
          :func:`load_dual_adapter_checkpoint`.
        """
        if output_dir is None:
            output_dir = self.args.output_dir

        os.makedirs(output_dir, exist_ok=True)
        model = self.accelerator.unwrap_model(self.model)

        # 1) Save both adapters into subdirectories ``reference/`` and ``policy/``.
        #    PEFT places a non-"default" adapter into <save_dir>/<adapter_name>/.
        model.save_pretrained(
            output_dir,
            selected_adapters=[self._ref_adapter_name, self._policy_adapter_name],
            safe_serialization=True,
        )

        # 2) Copy the policy adapter files to the top level of the checkpoint.
        #    The HuggingFace Trainer's ``_load_from_checkpoint`` looks for
        #    ``adapter_model.safetensors`` / ``adapter_config.json`` at the root
        #    of the resume-from directory.  Without this copy, resuming with
        #    ``--resume_training_state`` would silently skip weight reloading.
        policy_subdir = os.path.join(output_dir, self._policy_adapter_name)
        for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            src = os.path.join(policy_subdir, fname)
            dst = os.path.join(output_dir, fname)
            if os.path.exists(src):
                shutil.copyfile(src, dst)

        # 3) Save tokenizer at the top level.
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)

        # 4) Save adapter-name metadata.
        adapter_info = {
            "ref_adapter_name": self._ref_adapter_name,
            "policy_adapter_name": self._policy_adapter_name,
            "active_adapters": (
                list(model.active_adapter)
                if isinstance(model.active_adapter, (list, tuple))
                else [model.active_adapter]
            ),
        }
        with open(os.path.join(output_dir, "adapter_info.json"), "w") as f:
            json.dump(adapter_info, f, indent=2)

        # 5) Backward-compat: on the **final** user-invoked save (not on each
        #    periodic checkpoint), also emit the legacy ``combined/`` bundle
        #    so existing consumers (e.g. ``evaluate_model.py``) still work.
        if not _internal_call:
            combined_dir = os.path.join(output_dir, "combined")
            os.makedirs(combined_dir, exist_ok=True)
            print(f"Saving combined model (SFT + policy) to: {combined_dir}")
            model.save_pretrained(
                combined_dir,
                selected_adapters=[self._ref_adapter_name, self._policy_adapter_name],
                safe_serialization=True,
            )

    def _reward_output_to_scalars_and_components(
        self, output_reward_func: list, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[str] | None]:
        """
        Convert reward output into a temporary scalar diagnostic and an optional
        per-row component matrix. For ATPG component dictionaries, the matrix is
        subsequently converted to GDPO advantages; the temporary sum is not used
        by the policy loss.

        Supports:
          - list[float] / list of numeric scalars (legacy)
          - list[dict[str, float]] from :func:`test_generation_grpo_reward` (via factory)
        """
        from atpgllm.llm.reward_funcs import using_native_simulator
        if using_native_simulator():
            from atpgllm.training.tools import abort_on_simulator_failure
            abort_on_simulator_failure(self, any(
                isinstance(row, dict) and row.get("simulator_error_logonly", 0)
                for row in output_reward_func
            ))
        return reward_output_to_tensors(
            output_reward_func,
            device,
            logonly_suffix=REWARD_LOGONLY_SUFFIX,
        )

    def _log_gdpo_diagnostics(self, result, objective_keys: list[str]) -> None:
        """Log objective activity and final global advantage scale."""
        metrics_root = getattr(self, "_metrics", None)
        if metrics_root is None:
            return
        mode = "train" if self.model.training else "eval"
        bucket = metrics_root.setdefault(mode, {})
        for idx, key in enumerate(objective_keys):
            active = result.active_group_objectives[:, idx].float().mean().item()
            bucket.setdefault(f"gdpo/objective_active_fraction/{key}", []).append(active)
        valid_advantages = result.advantages[result.valid_rows]
        mean = valid_advantages.mean().item() if valid_advantages.numel() else 0.0
        std = (
            valid_advantages.std(unbiased=True).item()
            if valid_advantages.numel() > 1
            else 0.0
        )
        bucket.setdefault("gdpo/advantage_mean", []).append(mean)
        bucket.setdefault("gdpo/advantage_std", []).append(std)
        bucket.setdefault("gdpo/missing_row_fraction", []).append(
            (~result.valid_rows).float().mean().item()
        )

    def _log_reward_component_means(
        self, comp_mat: torch.Tensor, keys: list[str], reward_func_name: str
    ) -> None:
        """
        Append global (DDP-gathered) component means to ``self._metrics`` for WandB / logs.

        Keys ending with ``REWARD_LOGONLY_SUFFIX`` are logged under the same name with that
        suffix removed so dashboards stay aligned with historical run keys.
        """
        if getattr(self, "_ranking_candidates", False):
            return
        if comp_mat is None or not keys:
            return
        metrics_root = getattr(self, "_metrics", None)
        if metrics_root is None:
            return
        mode = "train" if self.model.training else "eval"
        bucket = metrics_root.setdefault(mode, {})
        gathered = gather(comp_mat)
        means = torch.nanmean(gathered, dim=0)
        for j, key in enumerate(keys):
            # Strip ``_logonly`` for W&B paths so charts match pre-refactor metric names.
            log_key = key[: -len(REWARD_LOGONLY_SUFFIX)] if str(key).endswith(REWARD_LOGONLY_SUFFIX) else key
            sub = f"rewards/{reward_func_name}/component_mean/{log_key}"
            bucket.setdefault(sub, [])
            bucket[sub].append(float(means[j].item()))

    def _log_group_sampling_diagnostics(
        self,
        scalars: torch.Tensor,
        comp_mat: torch.Tensor | None,
        comp_keys: list[str] | None,
        reward_func_name: str,
    ) -> None:
        """
        Phase-0 GRPO sampling diagnostic (inline; logged to W&B via ``self._metrics``).

        Quantifies whether retained group sampling is starving GRPO of
        gradient. A group (the ``num_generations`` completions for one prompt) is
        *degenerate* when all its completions receive the same training scalar, so
        the within-group advantage is zero and the prompt contributes no gradient.

        Logged per generation step under ``diagnostics/group_sampling/<reward>/``:
          * ``degenerate_fraction``        — groups with zero scalar spread.
          * ``all_fail_fraction``          — groups with 0 fault detections (hard regime).
          * ``all_pass_fraction``          — groups where every sample detects (too easy).
          * ``solved_fraction_pass_at_k``  — groups with >=1 detection (pass@k, k=G).
          * ``pass_at_1``                  — per-sample detection rate.
          * ``mean_detected_per_group``    — i.i.d. coverage count (0..G).
          * ``scalar_std_mean`` / ``scalar_range_mean`` — within-group reward spread.
          * ``rescuable_all_fail_fraction``— among all-fail groups, the share where a
            *graded* reward component still differs across samples (Phase-2 headroom:
            a dense sub-goal signal could rescue groups binary detection marks dead).

        Gathered in rank order before grouping, so groups split across ranks
        during evaluation and global training statistics are both correct.
        """
        if getattr(self, "_ranking_candidates", False):
            return
        if comp_mat is None or not comp_keys:
            return
        detect_key = "fault_detected_by_pred_input_vector_acc_logonly"
        if detect_key not in comp_keys:
            return  # only the test-generation reward carries fault detection
        G = int(self.num_generations if self.model.training else self.num_generations_eval)
        if G < 2:
            return
        metrics_root = getattr(self, "_metrics", None)
        if metrics_root is None:
            return

        scal = gather(scalars.detach().float())
        comp = gather(comp_mat.detach().float())
        n = scal.shape[0]
        if n == 0 or n % G != 0:
            return  # only score when rows tile cleanly into complete groups

        num_groups = n // G
        key_idx = {k: j for j, k in enumerate(comp_keys)}

        scal_g = torch.nan_to_num(scal, nan=0.0).reshape(num_groups, G)
        detect_g = torch.nan_to_num(
            comp[:, key_idx[detect_key]], nan=0.0
        ).reshape(num_groups, G)
        detect_bin = (detect_g >= 1.0).float()

        scalar_std = scal_g.std(dim=1, unbiased=False)
        scalar_range = scal_g.max(dim=1).values - scal_g.min(dim=1).values
        degenerate = scalar_range <= 1e-8

        detected_per_group = detect_bin.sum(dim=1)
        all_fail = detected_per_group == 0
        all_pass = detected_per_group == G
        solved = detected_per_group >= 1

        rescuable_frac = None
        graded_cols = [
            key_idx[k]
            for k in ("activation", "fidelity", "format")
            if k in key_idx
        ]
        n_all_fail = int(all_fail.sum().item())
        if graded_cols and n_all_fail > 0:
            graded = torch.nan_to_num(comp[:, graded_cols], nan=0.0).reshape(
                num_groups, G, len(graded_cols)
            )
            graded_range = graded.max(dim=1).values - graded.min(dim=1).values
            graded_varies = (graded_range > 1e-8).any(dim=1)
            rescuable_frac = float((graded_varies & all_fail).sum().item()) / n_all_fail

        mode = "train" if self.model.training else "eval"
        bucket = metrics_root.setdefault(mode, {})
        prefix = f"diagnostics/group_sampling/{reward_func_name}"

        def _append(name: str, value: float) -> None:
            bucket.setdefault(f"{prefix}/{name}", []).append(float(value))

        _append("degenerate_fraction", degenerate.float().mean().item())
        _append("all_fail_fraction", all_fail.float().mean().item())
        _append("all_pass_fraction", all_pass.float().mean().item())
        _append("solved_fraction_pass_at_k", solved.float().mean().item())
        _append("pass_at_1", detect_bin.mean().item())
        _append("mean_detected_per_group", detected_per_group.mean().item())
        _append("scalar_std_mean", scalar_std.mean().item())
        _append("scalar_range_mean", scalar_range.mean().item())
        if rescuable_frac is not None:
            _append("rescuable_all_fail_fraction", rescuable_frac)

    @staticmethod
    def _netlist_identity(netlist_field) -> str:
        """Stable per-netlist id.

        Prefers the dataset ``doc_id`` carried in the formatted ``netlist``
        payload (``{"doc_id": ..., "netlist": ...}``); falls back to a hash of
        the raw netlist string so distinct structures never collide.
        """
        if isinstance(netlist_field, dict):
            doc_id = netlist_field.get("doc_id") or netlist_field.get("id")
            if doc_id:
                return str(doc_id)
            raw = netlist_field.get("netlist", "")
            netlist_field = raw if isinstance(raw, str) else str(raw)
        if not isinstance(netlist_field, str):
            netlist_field = str(netlist_field)
        return hashlib.sha256(netlist_field.encode("utf-8")).hexdigest()[:16]

    def _log_netlist_diversity_diagnostics(self, inputs: list) -> None:
        """Track netlist diversity per effective batch + cumulative coverage.

        Motivation: if an effective batch is dominated by 1–3 netlists, GRPO
        advantages are normalised over near-homogeneous structure, which makes
        proxy/reward hacking and policy collapse far easier. These metrics make
        that visible.

        Logged under ``diagnostics/netlist_diversity/`` (train only, global rows):
          * ``unique_in_generation_batch``      — distinct netlists in this gen batch.
          * ``effective_batch_unique_count``    — distinct netlists over a rolling
            window of ``prompts_per_effective_batch`` unique prompts (= one
            optimizer step's worth of prompts).
          * ``effective_batch_unique_fraction`` — same, normalised to ``[0, 1]``
            (1.0 = every prompt in the step is a different netlist).
          * ``cumulative_unique_seen``          — distinct netlists seen so far.

        All ranks enter this method once per generation batch. Rank-ordered
        gathering makes the rolling window match the global effective batch.
        """
        if getattr(self, "_ranking_candidates", False):
            return
        if not self.model.training or not inputs:
            return
        metrics_root = getattr(self, "_metrics", None)
        if metrics_root is None:
            return

        G = max(1, int(getattr(self, "num_generations", 1) or 1))
        ids = gather_object([self._netlist_identity(ex.get("netlist")) for ex in inputs])
        # Collapse the G completions per prompt down to one id per unique prompt.
        prompt_ids = ids[::G] if len(ids) % G == 0 else list(dict.fromkeys(ids))

        bucket = metrics_root.setdefault("train", {})

        def _append(name: str, value: float) -> None:
            bucket.setdefault(f"diagnostics/netlist_diversity/{name}", []).append(float(value))

        _append("unique_in_generation_batch", len(set(prompt_ids)))

        # Cumulative coverage: overwrite with the exact current count (don't
        # average it away over the logging window — mirrors num_tokens logging).
        self._netlist_seen.update(prompt_ids)
        bucket["diagnostics/netlist_diversity/cumulative_unique_seen"] = [
            float(len(self._netlist_seen))
        ]

        # Rolling effective-batch window.
        W = int(self._prompts_per_effective_batch)
        self._eff_batch_netlist_window.extend(prompt_ids)
        while len(self._eff_batch_netlist_window) >= W:
            window = self._eff_batch_netlist_window[:W]
            self._eff_batch_netlist_window = self._eff_batch_netlist_window[W:]
            uniq = len(set(window))
            _append("effective_batch_unique_count", uniq)
            _append("effective_batch_unique_fraction", uniq / W)

    @profiling_decorator
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        """
        Score every (prompt, completion) pair with all registered reward functions.

        Three kinds of reward function are supported, processed in order:
          1. nn.Module  — a learned reward model; gets tokenised text, returns logits
          2. async def  — collected first, then run concurrently via asyncio.gather
                          on a dedicated daemon event loop
          3. regular def — called synchronously one by one

        Returns a (B*G, num_reward_funcs) tensor gathered across all DDP ranks.
        """
        device = self.accelerator.device
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)

        # Netlist-diversity diagnostics (independent of reward values).
        self._log_netlist_diversity_diagnostics(inputs)

        # Build kwargs dict from all non-standard input columns for custom reward fns
        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
        local_turn_ids = reward_kwargs.pop("turn_ids", None)
        reward_kwargs["trainer_state"] = self.state

        async_funcs_info = []
        gdpo_payload = None
        local_turn_rewards = None
        
        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names, strict=True)
        ):
            # Path 1: Neural reward model — tokenise, forward, take logits[:,0]
            if isinstance(reward_func, nn.Module):
                with profiling_context(self, reward_func_name):
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions, strict=True)]
                        texts = [
                            apply_chat_template(x, reward_processing_class, tools=self.tools, **self.chat_template_kwargs)["text"]
                            for x in messages
                        ]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions, strict=True)]
                    reward_inputs = reward_processing_class(
                        text=texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    reward_inputs = super()._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]

            # Path 2: Async function — defer to batch execution below
            elif asyncio.iscoroutinefunction(reward_func):
                async_funcs_info.append((i, reward_func, reward_func_name))

            # Path 3: Synchronous callable
            else:
                with profiling_context(self, reward_func_name):
                    from atpgllm.training.revert_template import decode_skip_special_tokens
                    completions = self.processing_class.batch_decode(
                        completion_ids_list,
                        skip_special_tokens=decode_skip_special_tokens(self.processing_class),
                    )
                    output_reward_func = reward_func(
                        prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
                    )
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
                    scalars, comp_mat, comp_keys = self._reward_output_to_scalars_and_components(
                        output_reward_func, device=device
                    )
                    rewards_per_func[:, i] = scalars
                    if comp_mat is not None and comp_keys is not None:
                        self._log_reward_component_means(comp_mat, comp_keys, reward_func_name)
                        objective_keys = getattr(
                            reward_func, "gdpo_objective_keys", None
                        )
                        objective_weights = getattr(
                            reward_func, "gdpo_objective_weights", None
                        )
                        if objective_keys and objective_weights:
                            if len(self.reward_funcs) != 1:
                                raise ValueError(
                                    "ATPG GDPO component rewards must be the only reward function"
                                )
                            selected_objectives = select_objective_columns(
                                comp_mat, comp_keys, objective_keys
                            )
                            scalars = selected_objectives @ torch.as_tensor(
                                objective_weights,
                                dtype=torch.float32,
                                device=device,
                            )
                            rewards_per_func[:, i] = scalars
                            gdpo_payload = (
                                i,
                                selected_objectives,
                                list(objective_keys),
                                list(objective_weights),
                            )
                            raw_turns = [
                                row.get("_turn_rewards") if isinstance(row, dict) else None
                                for row in output_reward_func
                            ]
                            if any(tr is not None for tr in raw_turns):
                                local_turn_rewards = raw_turns
                        self._log_group_sampling_diagnostics(
                            scalars, comp_mat, comp_keys, reward_func_name
                        )

        if self.print:
            for prompt, completion in zip(prompts, completions):
                print(prompt)
                print(completion)
                print("-" * 100)
                self.print = False

        # Run all async reward functions concurrently on the daemon event loop
        if async_funcs_info:
            from atpgllm.training.revert_template import decode_skip_special_tokens
            completions = self.processing_class.batch_decode(
                completion_ids_list,
                skip_special_tokens=decode_skip_special_tokens(self.processing_class),
            )
            async def _invoke_async_reward(index, func, func_name):
                with profiling_context(self, func_name):
                    output = await func(
                        prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
                    )
                    output = [r if r is not None else torch.nan for r in output]
                    return index, output

            async def _run_async_funcs():
                coros = [_invoke_async_reward(i, func, func_name) for (i, func, func_name) in async_funcs_info]
                return await asyncio.gather(*coros)

            async_results = asyncio.run_coroutine_threadsafe(_run_async_funcs(), self.async_reward_loop).result()
            idx_to_reward_name = {i: name for i, _, name in async_funcs_info}
            for idx, output_reward_func in async_results:
                scalars, comp_mat, comp_keys = self._reward_output_to_scalars_and_components(
                    output_reward_func, device=device
                )
                rewards_per_func[:, idx] = scalars
                if comp_mat is not None and comp_keys is not None:
                    reward_func_name = idx_to_reward_name.get(idx, str(idx))
                    self._log_reward_component_means(
                        comp_mat, comp_keys, reward_func_name
                    )
                    reward_func = self.reward_funcs[idx]
                    objective_keys = getattr(
                        reward_func, "gdpo_objective_keys", None
                    )
                    objective_weights = getattr(
                        reward_func, "gdpo_objective_weights", None
                    )
                    if objective_keys and objective_weights:
                        if len(self.reward_funcs) != 1:
                            raise ValueError(
                                "ATPG GDPO component rewards must be the only reward function"
                            )
                        selected_objectives = select_objective_columns(
                            comp_mat, comp_keys, objective_keys
                        )
                        scalars = selected_objectives @ torch.as_tensor(
                            objective_weights,
                            dtype=torch.float32,
                            device=device,
                        )
                        rewards_per_func[:, idx] = scalars
                        gdpo_payload = (
                            idx,
                            selected_objectives,
                            list(objective_keys),
                            list(objective_weights),
                        )
                        raw_turns = [
                            row.get("_turn_rewards") if isinstance(row, dict) else None
                            for row in output_reward_func
                        ]
                        if any(tr is not None for tr in raw_turns):
                            local_turn_rewards = raw_turns
                    self._log_group_sampling_diagnostics(
                        scalars, comp_mat, comp_keys, reward_func_name
                    )

        # Warn if every reward function returned None for any sample
        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_idx] for key, value in reward_kwargs.items() if key != "trainer_state"
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            print(
                f"All reward functions returned None for the following kwargs:\n{row_reward_kwargs}\n"
                "Please ensure that at least one reward function returns a valid reward."
            )

        # Gather across DDP ranks — rewards must be global for per-group normalisation
        rewards_per_func = gather(rewards_per_func)
        if getattr(self, "_ranking_candidates", False):
            return rewards_per_func
        mode = "train" if self.model.training else "eval"
        for index, name in enumerate(self.reward_func_names):
            self._metrics[mode].setdefault(f"rewards/{name}/raw_mean", []).append(
                float(torch.nanmean(rewards_per_func[:, index]).item())
            )
        if gdpo_payload is not None:
            if self.scale_rewards not in (False, "none"):
                raise ValueError(
                    "ATPG GDPO performs both normalization stages; set scale_rewards=False"
                )
            reward_index, local_objectives, objective_keys, objective_weights = (
                gdpo_payload
            )
            global_objectives = gather(local_objectives)
            num_generations = (
                self.num_generations
                if self.model.training
                else self.num_generations_eval
            )
            gdpo_result = compute_gdpo_advantages(
                global_objectives,
                num_generations,
                objective_weights,
            )
            rewards_per_func[:, reward_index] = gdpo_result.advantages
            self._log_gdpo_diagnostics(gdpo_result, objective_keys)
            if local_turn_rewards is not None:
                from accelerate.utils import gather_object as _gather_object
                from atpgllm.training.gdpo import compute_turn_level_gdpo_advantages as _compute_turn_gdpo
                global_turn_rewards = [
                    item for rank_rows in _gather_object([local_turn_rewards]) for item in rank_rows
                ]
                turn_gdpo = _compute_turn_gdpo(
                    gdpo_result,
                    global_turn_rewards,
                    num_generations,
                    objective_keys,
                )
                local_n = len(prompts)
                start = self.accelerator.process_index * local_n
                end = start + local_n
                self._pending_turn_gdpo_local = (
                    turn_gdpo.tool_advantages[start:end],
                    turn_gdpo.final_advantages[start:end],
                    local_turn_ids,
                )
                all_turn_advs = [
                    val
                    for row_idx, row in enumerate(turn_gdpo.tool_advantages)
                    if bool(turn_gdpo.valid_rows[row_idx].item())
                    for val in row
                ]
                all_step_zs = [
                    val
                    for row_idx, row in enumerate(turn_gdpo.tool_step_zscores)
                    if bool(turn_gdpo.valid_rows[row_idx].item())
                    for val in row
                ]
                if all_turn_advs:
                    t_tensor = torch.tensor(all_turn_advs, dtype=torch.float32)
                    self._metrics[mode].setdefault("gdpo/turn_adv_mean", []).append(float(t_tensor.mean().item()))
                    self._metrics[mode].setdefault("gdpo/turn_adv_std", []).append(
                        float(t_tensor.std(unbiased=True).item()) if t_tensor.numel() > 1 else 0.0
                    )
                if all_step_zs:
                    z_tensor = torch.tensor(all_step_zs, dtype=torch.float32)
                    self._metrics[mode].setdefault("gdpo/tool_step_z_std", []).append(
                        float(z_tensor.std(unbiased=True).item()) if z_tensor.numel() > 1 else 0.0
                    )
        return rewards_per_func

    def _generate(self, prompts: list):
        """
        Full generation pipeline: initial completion → tool loop → metrics.

        Called once per training step by _generate_and_score_completions.
        All DDP ranks enter and exit this method together.

        Pipeline:
          1. _generate_single_turn  — produce initial completions via vLLM
          2. Decode token IDs → text / message dicts
          3. _custom_tool_call_loop — parse tool calls, execute tools,
             re-generate; repeat until no more tool calls or context full
          4. Gather global metrics across DDP ranks (prompt/completion
             lengths, truncation ratios, tool call counts, throughput)

        Returns the tuple expected by the parent class:
          (prompt_ids, completion_ids, tool_mask, completions,
           total_completion_tokens, logprobs, extra_fields)
        """
        if getattr(self, "_best_of_inputs", None) is not None and not getattr(self, "_ranking_candidates", False):
            return self._generate_best_of_n(prompts)

        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        generation_start_time = time.perf_counter()
        
        prompts = [
            revert_generation_prompt(prompt, tokenizer=self.processing_class)
            for prompt in prompts
        ]
        prompts = copy.deepcopy(prompts)
        
        original_padding_side = self.processing_class.padding_side
        self.processing_class.padding_side = "left"
        
        try:
            # ── Step 1: Initial single-turn generation via vLLM ──
            prompt_ids, completion_ids, logprobs, extra_fields = self._generate_single_turn(prompts)

            # ── Step 2: Decode raw token IDs into text / message dicts ──
            skip_special = decode_skip_special_tokens(self.processing_class)
            if is_conversational({"prompt": prompts[0]}):
                contents = self.processing_class.batch_decode(
                    completion_ids, skip_special_tokens=skip_special
                )
                if is_inkling_template(self.processing_class):
                    completions = [
                        revert_assistant_completion(content, tokenizer=self.processing_class)
                        or [{"role": "assistant", "content": content}]
                        for content in contents
                    ]
                else:
                    completions = [[{"role": "assistant", "content": restore_generation_prefix(
                        content, self.processing_class, self.chat_template_kwargs
                    )}] for content in contents]
            else:
                completions = self.processing_class.batch_decode(
                    completion_ids, skip_special_tokens=skip_special
                )
                completions = [
                    revert_assistant_completion(
                        completion, tokenizer=self.processing_class
                    )
                    for completion in completions
                ]

            # ── Step 3: Multi-turn tool calling loop ──
            # Scans completions for <tool_call> tags, executes matched tools,
            # appends results to the conversation, and re-generates.  Modifies
            # completion_ids/completions/logprobs in place and returns a
            # tool_mask (1=model token, 0=injected tool-result token).
            tool_mask, completions, completion_ids, logprobs, tool_call_count, tool_failure_count = self._custom_tool_call_loop(
                prompts, prompt_ids, completion_ids, completions, logprobs,
            )
            # The reward reads each trajectory's turns and executed calls from here
            # (per completion, so best-of-n selection keeps them aligned).
            extra_fields = {
                **(extra_fields or {}),
                "tool_trace": self._tool_trace,
                "turn_ids": self._turn_ids,
            }

            # ── Step 4: Aggregate metrics across DDP ranks ──
            prompt_lengths = torch.tensor([len(ids) for ids in prompt_ids], device=device)
            if tool_mask is not None:
                completion_lengths = torch.tensor([sum(mask) for mask in tool_mask], device=device)
            else:
                completion_lengths = torch.tensor([len(ids) for ids in completion_ids], device=device)
            
            agg_prompt_lengths = self.accelerator.gather(prompt_lengths)
            agg_completion_lengths = self.accelerator.gather(completion_lengths)
            total_prompt_tokens = agg_prompt_lengths.sum()
            total_completion_tokens = agg_completion_lengths.sum()

            if mode == "train":
                self.state.num_input_tokens_seen += (agg_prompt_lengths.sum() + total_completion_tokens).item()
            self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

            self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
            self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
            self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

            eos_and_pad = [*(getattr(self, "eos_token_ids", None) or [self.eos_token_id]), self.pad_token_id]
            is_truncated = torch.tensor([ids[-1] not in eos_and_pad for ids in completion_ids], device=device)
            agg_is_truncated = self.accelerator.gather(is_truncated)
            self._metrics[mode]["completions/clipped_ratio"].append(agg_is_truncated.float().mean().item())
            term_completion_lengths = agg_completion_lengths[~agg_is_truncated]
            if len(term_completion_lengths) == 0:
                term_completion_lengths = torch.zeros(1, device=device)
            self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
            self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
            self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())
            
            if self.tool_functions:
                agg_tool_call_count = self.accelerator.gather(torch.tensor(tool_call_count, device=device)).sum()
                tool_call_frequency = (agg_tool_call_count / len(agg_prompt_lengths)).item()
                self._metrics[mode]["tools/call_frequency"].append(tool_call_frequency)
                agg_tool_failure_count = self.accelerator.gather(torch.tensor(tool_failure_count, device=device)).sum()
                failure_frequency = (
                    (agg_tool_failure_count / agg_tool_call_count).item() if agg_tool_call_count > 0 else 0.0
                )
                self._metrics[mode]["tools/failure_frequency"].append(failure_frequency)
                # Totals over ranks (each rank runs the tool loop on its own slice).
                agg_tool_reused_count = self.accelerator.gather(
                    torch.tensor(getattr(self, "_tool_reused_count", 0), device=device)).sum()
                agg_tool_capped_count = self.accelerator.gather(
                    torch.tensor(getattr(self, "_tool_capped_count", 0), device=device)).sum()
                if agg_tool_call_count > 0:
                    self._metrics[mode]["tools/call_count"].append(agg_tool_call_count.item())
                    self._metrics[mode]["tools/failure_count"].append(agg_tool_failure_count.item())
                    self._metrics[mode]["tools/reused_count"].append(agg_tool_reused_count.item())
                    self._metrics[mode]["tools/capped_count"].append(agg_tool_capped_count.item())
                    self._metrics[mode]["tools/failure_rate"].append(failure_frequency)

            generation_elapsed = time.perf_counter() - generation_start_time
            if generation_elapsed > 0 and total_completion_tokens.item() > 0:
                gen_tokens_per_sec = total_completion_tokens.item() / generation_elapsed
                self._metrics[mode]["generation/tokens_per_sec"].append(round(gen_tokens_per_sec, 2))
                self._metrics[mode]["generation/total_time_sec"].append(round(generation_elapsed, 3))

            if is_trl_v1():
                return (
                    prompt_ids,
                    completion_ids,
                    tool_mask,
                    completions,
                    logprobs,
                    None,
                    extra_fields,
                    None,
                    [],
                )
            return (
                prompt_ids,
                completion_ids,
                tool_mask,
                completions,
                total_completion_tokens,
                logprobs,
                extra_fields,
            )
        finally:
            self.processing_class.padding_side = original_padding_side

    def _custom_tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs):
        """
        Multi-turn tool calling loop for custom <tool_call>...</tool_call> format.
        
        This method:
        1. Parses tool calls from model completions (using <tool_call>{...}</tool_call> tags)
        2. Executes the tools (supports both sync and async functions)
        3. Appends tool results to the conversation
        4. Regenerates completions after tool execution
        5. Repeats until no more tool calls or max length exceeded
        
        Modifies completion_ids, completions, and logprobs in-place.
        
        Returns:
            tool_mask: list of lists where 1 = model token, 0 = tool result token
                       Returns None if no tool calling was performed
        """
        # Ensure left-padding for decoder-only models during generation
        original_padding_side = self.processing_class.padding_side
        self.processing_class.padding_side = "left"
        
        try:
            return self._custom_tool_call_loop_impl(prompts, prompt_ids, completion_ids, completions, logprobs)
        finally:
            # Restore original padding side
            self.processing_class.padding_side = original_padding_side
    
    def _custom_tool_call_loop_impl(self, prompts, prompt_ids, completion_ids, completions, logprobs):
        """
        Core tool-call loop.  Iterates until no rank has pending tool calls.

        Each iteration has four DDP-safe phases:

        Phase 1 (local per rank):
            Build the full conversation (prompt + completion + tool result) for
            each sample that contains a <tool_call>.  Execute the matched tool
            function and append the result.  Tokenise the conversation and drop
            samples that now exceed max_model_len (overlong check).

        Phase 2 (DDP collective):
            All ranks vote on whether *any* rank still has prompts that need a
            continuation.  If no rank has work, the loop exits.

        Phase 3 (DDP collective):
            _generate_tool_continuation sends prompts to vLLM with n=1 (one
            completion per unique prompt, no deduplication) and
            max_tokens=max_completion_length.  vLLM internally caps each
            completion to min(max_tokens, max_model_len - prompt_length),
            so short prompts get the full budget while long prompts are
            naturally limited.  Handles variable prompt counts per rank
            via gather/broadcast.

        Phase 4 (local per rank):
            Stitch the new completion onto the existing token sequence.  Update
            tool_mask (1=model token, 0=tool-injected token), completion_ids,
            and logprobs.  Parse the new completion for further tool calls —
            if found, the loop repeats.
        """
        skip_special = decode_skip_special_tokens(self.processing_class)
        tool_mask = [[1] * len(ids) for ids in completion_ids]
        turn_ids = [[0] * len(ids) for ids in completion_ids]
        next_turn_id = [1] * len(completion_ids)
        trace = ToolTrace(self.processing_class.batch_decode(completion_ids, skip_special_tokens=skip_special))
        self._tool_trace = trace.traces
        self._turn_ids = turn_ids
        tool_call_count = 0
        tool_failure_count = 0
        
        device = self.accelerator.device

        tool_calls = [self._parse_tool_call(completion) for completion in completions]
        idxs_with_tool = [idx for idx, tc in enumerate(tool_calls) if tc is not None]
        tool_calls = [tool_calls[idx] for idx in idxs_with_tool]

        # Determine the hard context-window limit.  For vLLM server mode this
        # is the server's --max-model-len (not the model's max_position_embeddings).
        if self._vllm_max_model_len is not None:
            max_model_len = self._vllm_max_model_len
        elif self.use_vllm and self.vllm_mode == "colocate":
            max_model_len = getattr(self.llm.llm_engine.model_config, 'max_model_len', 4096)
        else:
            max_model_len = getattr(self.model.config, 'max_position_embeddings', 4096)

        from atpgllm.training.tools import (
            ToolScheduler, abort_on_simulator_failure, max_tool_calls, may_call_again,
        )
        call_cap = max_tool_calls()
        capped_calls = 0
        with ToolScheduler(self.tool_functions) as scheduler:
            while True:
                # ==================================================================
                # Phase 1 (local): execute tools, check overlong
                # ==================================================================
                prompts_for_gen = []
                local_max_tokens = self.max_completion_length

                tool_calls, idxs_with_tool, batch_outcomes = scheduler.take(
                    self, tool_calls, idxs_with_tool, prompts
                )
                abort_on_simulator_failure(self, any(failed for _, failed in batch_outcomes))
                trace.called(idxs_with_tool, tool_calls, batch_outcomes)

                if idxs_with_tool:
                    prompt_completion_tools = []
                    for i, idx in enumerate(idxs_with_tool):
                        if is_conversational({"prompt": prompts[idx]}):
                            conv = copy.deepcopy(prompts[idx])
                        else:
                            conv = [{"role": "user", "content": prompts[idx]}]

                        if isinstance(completions[idx], list):
                            for msg in completions[idx]:
                                conv.append(msg)
                        else:
                            conv.append({"role": "assistant", "content": completions[idx]})

                        prompt_completion_tools.append(conv)

                    for i, idx in enumerate(idxs_with_tool):
                        tool_name = tool_calls[i].get("name")
                        result, _ = batch_outcomes[i]
                        tool_call_count += 1
                        tool_failure_count += int(result.startswith("Tool execution failed:"))
                        tool_message = {"role": "tool", "name": tool_name, "content": result}
                        prompt_completion_tools[i].append(tool_message)
                        if isinstance(completions[idx], list):
                            completions[idx].append(tool_message)
                        else:
                            completions[idx] = [
                                {'role': 'assistant', 'content': completions[idx]}, tool_message
                            ]

                    tokenized_convs = [
                        self.processing_class.apply_chat_template(
                            conv, tokenize=True, tools=self.tools, add_generation_prompt=True,
                        )
                        for conv in prompt_completion_tools
                    ]
                    pct_ids = [t if isinstance(t, list) else t["input_ids"] for t in tokenized_convs]

                    overlong = [len(pct) >= max_model_len for pct in pct_ids]

                    for i, idx in enumerate(idxs_with_tool):
                        if overlong[i]:
                            prompt_length = len(prompt_ids[idx])
                            ct = pct_ids[i][prompt_length : prompt_length + self.max_completion_length]
                            completion_ids[idx] = ct
                            current_mask_len = len(tool_mask[idx])
                            if len(ct) > current_mask_len:
                                tool_mask[idx] += [0] * (len(ct) - current_mask_len)
                                turn_ids[idx] += [-1] * (len(ct) - current_mask_len)
                            elif len(ct) < current_mask_len:
                                tool_mask[idx] = tool_mask[idx][: len(ct)]
                                turn_ids[idx] = turn_ids[idx][: len(ct)]
                            if logprobs is not None:
                                current_logprobs_len = len(logprobs[idx])
                                if len(ct) > current_logprobs_len:
                                    logprobs[idx] += [0.0] * (len(ct) - current_logprobs_len)
                                elif len(ct) < current_logprobs_len:
                                    logprobs[idx] = logprobs[idx][: len(ct)]

                    surviving_indices = [i for i, o in enumerate(overlong) if not o]
                    idxs_with_tool = [idxs_with_tool[i] for i in surviving_indices]
                    prompt_completion_tools = [prompt_completion_tools[i] for i in surviving_indices]
                    pct_ids = [pct_ids[i] for i in surviving_indices]

                    if idxs_with_tool:
                        prompts_for_gen = prompt_completion_tools

                # ==================================================================
                # Phase 2 (DDP sync): decide whether to continue
                # ==================================================================
                # All ranks vote: does *any* rank still have prompts needing a
                # continuation?  If not, every rank breaks out together.
                local_has_gen = len(prompts_for_gen) > 0
                if self.accelerator.num_processes > 1:
                    sync_tensor = torch.tensor([1 if local_has_gen else 0], device=device)
                    any_has_gen = self.accelerator.gather(sync_tensor).sum().item() > 0
                else:
                    any_has_gen = local_has_gen

                if not any_has_gen:
                    pending = torch.tensor([bool(scheduler.pending)], device=device)
                    if self.accelerator.num_processes > 1:
                        pending = self.accelerator.gather(pending)
                    if pending.any().item():
                        tool_calls, idxs_with_tool = [], []
                        continue
                    break

                # ==================================================================
                # Phase 3 (DDP collective): generate tool-call continuations
                # ==================================================================
                # All ranks enter _generate_tool_continuation together (even those
                # with empty prompt lists) so the internal gather/broadcast ops
                # don't deadlock.
                #
                # max_tokens is set to max_completion_length for all prompts.
                # vLLM internally caps each completion to
                # min(max_tokens, max_model_len - prompt_length), so short prompts
                # get the full budget while long prompts are naturally limited.
                # Phase 1's overlong check already removed prompts that exceed
                # max_model_len, so no request can cause a vLLM rejection.
                prompt_completion_tool_ids, post_tool_ids, post_tool_logprobs, _ = (
                    self._generate_tool_continuation(prompts_for_gen)
                )

                # ==================================================================
                # Phase 4 (local): stitch results, parse next tool calls
                # ==================================================================
                # Ranks that had no prompts in this iteration skip straight to the
                # top of the loop (their idxs_with_tool stays empty for the next
                # Phase 2 vote).
                if not idxs_with_tool:
                    continue

                # 4a. Sanity check: the re-tokenised conversation should still
                #     start with the original prompt tokens (prefix-preserving).
                for i, idx in enumerate(idxs_with_tool):
                    pct = prompt_completion_tool_ids[i]
                    orig_prompt = prompt_ids[idx]
                    if pct[:len(orig_prompt)] != orig_prompt:
                        warnings.warn(
                            "The chat template may not be prefix-preserving. This could affect training quality."
                        )
                        break

                # 4b. Truncate if (old_completion + tool_result + new_completion)
                #     exceeds max_completion_length.  Trim from the tail of the
                #     new model output first, then the tool-result prefix.
                for i, idx in enumerate(idxs_with_tool):
                    prompt_len = len(prompt_ids[idx])
                    completion_tool_ids = prompt_completion_tool_ids[i][prompt_len:]
                    excess_length = len(completion_tool_ids) + len(post_tool_ids[i]) - self.max_completion_length

                    if excess_length > 0:
                        if len(post_tool_ids[i]) > excess_length:
                            post_tool_ids[i] = post_tool_ids[i][:-excess_length]
                            if post_tool_logprobs is not None and post_tool_logprobs[i]:
                                post_tool_logprobs[i] = post_tool_logprobs[i][:-excess_length]
                        else:
                            remaining_excess = excess_length - len(post_tool_ids[i])
                            post_tool_ids[i] = []
                            if post_tool_logprobs is not None:
                                post_tool_logprobs[i] = []
                            if remaining_excess > 0:
                                prompt_completion_tool_ids[i] = prompt_completion_tool_ids[i][:-remaining_excess]

                # 4c. Stitch: concatenate old_completion + tool_tokens + new_output
                #     and update tool_mask / logprobs to match.
                #     tool_mask: 0 for injected tool-result tokens, 1 for model tokens.
                #     logprobs:  0.0 placeholders for non-model tokens.
                for i, idx in enumerate(idxs_with_tool):
                    prompt_length = len(prompt_ids[idx])
                    old_completion_length = len(completion_ids[idx])

                    new_completion = prompt_completion_tool_ids[i][prompt_length:] + post_tool_ids[i]

                    pct_completion_len = len(prompt_completion_tool_ids[i]) - prompt_length
                    tool_result_length = pct_completion_len - old_completion_length
                    post_tool_length = len(post_tool_ids[i])

                    tool_mask[idx] = tool_mask[idx] + [0] * tool_result_length + [1] * post_tool_length
                    turn_ids[idx] = turn_ids[idx] + [-1] * tool_result_length + [next_turn_id[idx]] * post_tool_length
                    next_turn_id[idx] += 1
                    completion_ids[idx] = new_completion

                    if logprobs is not None:
                        logprobs[idx] = logprobs[idx] + [0.0] * tool_result_length
                        if post_tool_logprobs is not None and post_tool_logprobs[i]:
                            logprobs[idx] = logprobs[idx] + post_tool_logprobs[i]
                        else:
                            logprobs[idx] = logprobs[idx] + [0.0] * post_tool_length

                # 4d. Decode the new model output and check for further tool calls.
                post_tool_texts = self.processing_class.batch_decode(
                    post_tool_ids, skip_special_tokens=skip_special
                )
                trace.continued(idxs_with_tool, post_tool_texts)

                for i, idx in enumerate(idxs_with_tool):
                    if post_tool_texts[i]:
                        post_tool_msg = revert_assistant_completion(
                            restore_generation_prefix(post_tool_texts[i], self.processing_class,
                                                      self.chat_template_kwargs),
                            tokenizer=self.processing_class
                        )
                        if isinstance(completions[idx], list):
                            if isinstance(post_tool_msg, list) and isinstance(post_tool_msg[0], dict):
                                completions[idx] += post_tool_msg
                            elif isinstance(post_tool_msg, dict):
                                completions[idx].append(post_tool_msg)
                        else:
                            completions[idx] = [
                                {"role": "assistant", "content": completions[idx]},
                                post_tool_msg,
                            ]

                new_tool_calls = [self._parse_tool_call(text) for text in post_tool_texts]
                new_idxs_with_tool = []
                new_tool_calls_filtered = []
                for i, idx in enumerate(idxs_with_tool):
                    if new_tool_calls[i] is None:
                        continue
                    if not may_call_again(completions[idx], call_cap):
                        # GRPO_MAX_TOOL_CALLS reached: the completion ends with
                        # this call unexecuted (no final answer, so no detection).
                        capped_calls += 1
                        continue
                    new_idxs_with_tool.append(idx)
                    new_tool_calls_filtered.append(new_tool_calls[i])

                idxs_with_tool = new_idxs_with_tool
                tool_calls = new_tool_calls_filtered
            
            # Log tool call metrics
        # Repeated calls answered from an earlier observation, not simulated.
        # The counts are this rank's; _generate logs them summed over ranks.
        self._tool_reused_count = scheduler.reused
        self._tool_capped_count = capped_calls

        # Ensure tool_mask, logprobs, and completion_ids all have identical lengths per sequence.
        # Mismatches cause shape errors when these are padded into tensors downstream.
        for i in range(len(tool_mask)):
            ids_len = len(completion_ids[i])

            if len(tool_mask[i]) != ids_len:
                if len(tool_mask[i]) > ids_len:
                    tool_mask[i] = tool_mask[i][:ids_len]
                else:
                    tool_mask[i] = tool_mask[i] + [1] * (ids_len - len(tool_mask[i]))

            if len(turn_ids[i]) != ids_len:
                if len(turn_ids[i]) > ids_len:
                    turn_ids[i] = turn_ids[i][:ids_len]
                else:
                    pad_turn = turn_ids[i][-1] if turn_ids[i] else 0
                    turn_ids[i] = turn_ids[i] + [pad_turn] * (ids_len - len(turn_ids[i]))

            if logprobs is not None and len(logprobs[i]) != ids_len:
                if len(logprobs[i]) > ids_len:
                    logprobs[i] = logprobs[i][:ids_len]
                else:
                    logprobs[i] = logprobs[i] + [0.0] * (ids_len - len(logprobs[i]))

        # Return tool_mask (indicates which tokens are from model vs tool results)
        return tool_mask, completions, completion_ids, logprobs, tool_call_count, tool_failure_count

    def _parse_tool_call(self, completion):
        """
        Parse a tool call from model completion.

        Accepts structured ``tool_calls`` dicts (e.g. reverted Inkling turns),
        JSON ``<tool_call>{...}</tool_call>``, Granite 4.2 XML, and Inkling
        ``<|content_invoke_tool_json|>{...}<|end_message|>``.
        """
        msg = None
        if isinstance(completion, list):
            msg = completion[-1] if completion else None
            text = msg.get("content", "") if isinstance(msg, dict) else str(msg or "")
        elif isinstance(completion, dict):
            msg = completion
            text = completion.get("content", "")
        else:
            text = str(completion)

        if isinstance(msg, dict) and msg.get("tool_calls"):
            first = msg["tool_calls"][0]
            fn = first.get("function", {}) if isinstance(first, dict) else {}
            if isinstance(fn, dict) and fn.get("name"):
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            args = parsed
                    except json.JSONDecodeError:
                        pass
                return {"name": fn["name"], "arguments": args if isinstance(args, dict) else {}}

        return parse_tool_call_text(text)
    
    def _generate_tool_continuation(self, prompts: list, max_tokens_override: int = None):
        """
        Generate continuations for the tool-call loop.

        Unlike _generate_single_turn, this method:
        - Uses n=1 (each prompt gets exactly one completion, no deduplication)
        - Handles DDP with variable-length prompt lists per rank
        - Does not sync model weights (already done by the initial generation)

        All ranks MUST call this together even if some have empty prompt lists,
        because it uses DDP collective operations internally.
        """
        device = self.accelerator.device
        effective_max_tokens = max_tokens_override or self.max_completion_length

        if not (self.use_vllm and self.vllm_mode == "server"):
            if not prompts:
                return [], [], [], {}
            return self._generate_single_turn(prompts, max_tokens_override=max_tokens_override)

        local_count = len(prompts)

        counts_tensor = torch.tensor([local_count], device=device)
        all_counts = self.accelerator.gather(counts_tensor)

        all_prompts = gather_object(prompts)

        if self.accelerator.is_main_process and all_prompts:
            for prompt in all_prompts:
                if is_conversational({"prompt": prompt}):
                    stringify_tool_arguments_for_template(
                        prompt,
                        getattr(self.processing_class, "chat_template", None),
                    )

            if is_conversational({"prompt": all_prompts[0]}):
                formatted_prompts = [
                    self.processing_class.apply_chat_template(
                        conversation=conv,
                        tools=self.tools,
                        chat_template=self.chat_template,
                        add_generation_prompt=True,
                        tokenize=False,
                        **(self.chat_template_kwargs or {}),
                    )
                    for conv in all_prompts
                ]
            else:
                formatted_prompts = all_prompts

            sampling_params = build_vllm_generate_sampling_params(
                self, n=1, max_tokens=effective_max_tokens
            )
            output = self.vllm_client.generate(
                prompts=formatted_prompts, **sampling_params
            )
            payload = (
                output["prompt_ids"],
                output["completion_ids"],
                flatten_vllm_logprobs(output["logprobs"]),
            )
        elif self.accelerator.is_main_process:
            payload = ([], [], [])
        else:
            payload = None

        obj_list = [payload]
        broadcast_object_list(obj_list, from_process=0)
        all_prompt_ids, all_completion_ids, all_logprobs = obj_list[0]

        counts = [int(c) for c in all_counts.tolist()]
        offset = sum(counts[: self.accelerator.process_index])
        prompt_ids = all_prompt_ids[offset : offset + local_count]
        completion_ids = all_completion_ids[offset : offset + local_count]
        logprobs_out = all_logprobs[offset : offset + local_count]

        return prompt_ids, completion_ids, logprobs_out, {}

    def _generate_single_turn(self, prompts: list, max_tokens_override: int = None):
        """
        Produce completions for the *initial* generation (one turn, no tools).

        Used only by _generate() for the first round.  Tool-call continuations
        use _generate_tool_continuation() instead, which avoids the n=num_generations
        deduplication and handles variable prompt counts across DDP ranks.

        Three backend paths:
          1. vLLM server  — gather prompts to rank 0, generate via HTTP,
                            broadcast results back, slice per rank.
          2. vLLM colocate — each GPU runs its own vLLM engine locally.
          3. Transformers  — standard HF generate() or generate_batch().
        """
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        
        if self.use_vllm:
            # Wake colocated vLLM if it was sleeping to free memory
            if self.vllm_mode == "colocate" and self.args.vllm_enable_sleep_mode:
                torch.cuda.empty_cache()
                self.llm.wake_up(tags=["weights"])
                self.llm.collective_rpc("reload_weights")

            # Push the latest merged weights to the vLLM server (once per step)
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            if is_conversational({"prompt": prompts[0]}):
                prompts = [prepare_multimodal_messages_vllm(prompt) for prompt in prompts]

            # vLLM / Qwen templates want JSON strings; Granite 4.2 needs dicts.
            for prompt in prompts:
                if is_conversational({"prompt": prompt}):
                    stringify_tool_arguments_for_template(
                        prompt,
                        getattr(self.processing_class, "chat_template", None),
                    )

            # ── Path 1: vLLM server mode (DDP collective) ──
            # Prompts arrive duplicated num_generations times.  We deduplicate,
            # generate n=num_generations completions per unique prompt on rank 0,
            # then broadcast and slice results back to each rank.
            if self.vllm_mode == "server":
                all_prompts = gather_object(prompts)
                num_generations = self.num_generations if mode == "train" else self.num_generations_eval

                if self.accelerator.is_main_process:
                    # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and generate
                    # num_generations outputs for each one. This is faster than generating outputs for each duplicate
                    # prompt individually.
                    ordered_set_of_prompts = all_prompts[::num_generations]

                    effective_max_tokens = max_tokens_override if max_tokens_override is not None else self.max_completion_length
                    sampling_params = build_vllm_generate_sampling_params(
                        self, n=num_generations, max_tokens=effective_max_tokens
                    )
                    with profiling_context(self, "vLLM.generate"):
                        if self.rollout_func is not None:
                            rollout_prompts = ordered_set_of_prompts
                            if rollout_prompts and is_conversational({"prompt": rollout_prompts[0]}):
                                rollout_prompts = [
                                    apply_chat_template(
                                        {"prompt": p}, self.processing_class, **self.chat_template_kwargs
                                    )["prompt"]
                                    for p in rollout_prompts
                                ]
                            output = self.rollout_func(rollout_prompts, self)
                        else:
                            if is_conversational({"prompt": ordered_set_of_prompts[0]}):
                                # ==============================================================
                                # FIX STARTS HERE: Bypass vllm_client.chat() tool limitation
                                # ==============================================================
                                # We manually render the conversational messages (and tool schemas) 
                                # into a raw string using the tokenizer, then use .generate() instead of .chat()
                                formatted_prompts = [
                                    self.processing_class.apply_chat_template(
                                        conversation=conv,
                                        tools=self.tools,
                                        chat_template=self.chat_template,
                                        add_generation_prompt=True,
                                        tokenize=False,
                                        **(self.chat_template_kwargs if self.chat_template_kwargs else {})
                                    ) for conv in ordered_set_of_prompts
                                ]
                                output = self.vllm_client.generate(prompts=formatted_prompts, **sampling_params)
                                # ==============================================================
                            else:
                                output = self.vllm_client.generate(prompts=ordered_set_of_prompts, **sampling_params)
                        # Extract required fields and collect any extra fields for reward functions
                        required_keys = {
                            "prompt_ids",
                            "completion_ids",
                            "logprobs",
                            "logprob_token_ids",
                            "sampling_mask",
                        }
                        extra_fields = {k: v for k, v in output.items() if k not in required_keys}
                        payload = (
                            output["prompt_ids"],
                            output["completion_ids"],
                            flatten_vllm_logprobs(output["logprobs"]),
                            extra_fields,
                        )
                else:
                    payload = None

                # Broadcast the completions from the main process to all processes, ensuring each process receives its corresponding slice.
                obj_list = [payload]
                broadcast_object_list(obj_list, from_process=0)
                all_prompt_ids, all_completion_ids, all_logprobs, all_extra_fields = obj_list[0]

                # At this point, we only get 1 copy of each prompt, so we need to repeat them num_generations times
                all_prompt_ids = [ids for ids in all_prompt_ids for _ in range(num_generations)]

                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                prompt_ids = all_prompt_ids[process_slice]
                completion_ids = all_completion_ids[process_slice]
                logprobs = all_logprobs[process_slice]

                # Slice extra fields dict-of-lists per process (extra fields are per-completion, like completion_ids)
                extra_fields = {}
                for key, values in all_extra_fields.items():
                    if isinstance(values, list):
                        extra_fields[key] = values[process_slice]
                    else:
                        extra_fields[key] = values

            # ── Path 2: vLLM colocate mode (local per GPU) ──
            # Each GPU has its own vLLM engine and generates locally with n=1.
            # No cross-rank communication needed for generation itself.
            elif self.vllm_mode == "colocate":
                if self.rollout_func is not None:
                    rollout_prompts = prompts
                    if rollout_prompts and is_conversational({"prompt": rollout_prompts[0]}):
                        rollout_prompts = [
                            apply_chat_template(
                                {"prompt": prompt}, self.processing_class, **self.chat_template_kwargs
                            )["prompt"]
                            for prompt in rollout_prompts
                        ]
                    output = self.rollout_func(rollout_prompts, self)
                    required_keys = {"prompt_ids", "completion_ids", "logprobs"}
                    extra_fields = {k: v for k, v in output.items() if k not in required_keys}
                    prompt_ids = output["prompt_ids"]
                    completion_ids = output["completion_ids"]
                    logprobs = output["logprobs"]
                else:
                    if self.guided_decoding_regex:
                        guided_decoding = GuidedDecodingParams(regex=self.guided_decoding_regex)
                    else:
                        guided_decoding = None

                    effective_max_tokens = max_tokens_override if max_tokens_override is not None else self.max_completion_length
                    generation_kwargs = {
                        "n": 1,  # vLLM on each GPU generates only 1 in colocate mode
                        "repetition_penalty": self.repetition_penalty,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "top_k": -1 if self.top_k is None else self.top_k,
                        "min_p": 0.0 if self.min_p is None else self.min_p,
                        "max_tokens": effective_max_tokens,
                        "guided_decoding": guided_decoding,
                        "logprobs": 0,  # enable returning log probabilities; 0 means for the sampled tokens only
                    }
                    if self.args.generation_kwargs is not None:
                        generation_kwargs.update(self.args.generation_kwargs)
                    sampling_params = SamplingParams(**generation_kwargs)

                    if self.vllm_tensor_parallel_size > 1:
                        # Gather prompts from all ranks in the TP group and flatten.
                        # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                        orig_size = len(prompts)
                        gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                        torch.distributed.all_gather_object(gathered_prompts, prompts, group=self.tp_group)
                        all_prompts = [p for sublist in gathered_prompts for p in sublist]
                    else:
                        all_prompts = prompts

                    if self.args.vllm_enable_sleep_mode:
                        self.llm.wake_up(tags=["kv_cache"])

                    with profiling_context(self, "vLLM.generate"):
                        if is_conversational({"prompt": prompts[0]}):
                            # ==============================================================
                            # FIX STARTS HERE: Bulletproof colocate mode against strict tools
                            # ==============================================================
                            formatted_prompts = [
                                self.processing_class.apply_chat_template(
                                    conversation=conv,
                                    tools=self.tools,
                                    chat_template=self.chat_template,
                                    add_generation_prompt=True,
                                    tokenize=False,
                                    **(self.chat_template_kwargs if self.chat_template_kwargs else {})
                                ) for conv in all_prompts
                            ]
                            all_outputs = self.llm.generate(
                                formatted_prompts, sampling_params=sampling_params, use_tqdm=False
                            )
                            # ==============================================================
                        else:
                            all_outputs = self.llm.generate(
                                all_prompts, sampling_params=sampling_params, use_tqdm=False
                            )

                    all_prompt_ids = [output.prompt_token_ids for output in all_outputs]
                    all_completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
                    all_logprobs = [
                        [next(iter(lp.values())).logprob for lp in output.logprobs]
                        for outputs in all_outputs
                        for output in outputs.outputs
                    ]

                    if self.vllm_tensor_parallel_size > 1:
                        # Slice completions for this rank within its TP group.
                        # Each rank generates all outputs — we keep only our share.
                        local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                        tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                        prompt_ids = all_prompt_ids[tp_slice]
                        completion_ids = all_completion_ids[tp_slice]
                        logprobs = all_logprobs[tp_slice]
                    else:
                        prompt_ids = all_prompt_ids
                        completion_ids = all_completion_ids
                        logprobs = all_logprobs

                    extra_fields = {}  # No extra fields for colocate mode

                    if self.args.vllm_enable_sleep_mode:
                        self.llm.sleep(level=2)

        # ── Path 3a: Transformers paged / continuous batching ──
        elif self.use_transformers_paged:
            if is_conversational({"prompt": prompts[0]}):
                processor_outputs = self.processing_class.apply_chat_template(
                    conversation=prompts,
                    tools=self.tools,
                    chat_template=self.chat_template,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    **self.chat_template_kwargs,
                )
            else:
                processor_outputs = self.processing_class(text=prompts)

            with (
                profiling_context(self, "transformers.generate_batch"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                # Cast to the appropriate dtype based on training configuration
                if self.args.bf16:
                    unwrapped_model.to(torch.bfloat16)
                elif self.args.fp16:
                    unwrapped_model.to(torch.float16)
                if self.args.cast_lm_head_to_fp32:
                    unwrapped_model.lm_head.to(torch.float32)
                with torch.inference_mode():
                    # Continuous batching API expects 'inputs' arg only
                    all_outputs = unwrapped_model.generate_batch(
                        processor_outputs["input_ids"], generation_config=self.generation_config, progress_bar=False
                    )
                    unwrapped_model.train()  # restore training mode, as generate_batch forces eval mode
            completion_ids = [output.generated_tokens for output in all_outputs.values()]
            prompt_ids = processor_outputs["input_ids"]
            logprobs = None  # not used in this case
            extra_fields = {}  # No extra fields for paged mode

        # ── Path 3b: Transformers standard generate() ──
        else:
            if is_conversational({"prompt": prompts[0]}):
                generate_inputs = self.processing_class.apply_chat_template(
                    conversation=prompts,
                    tools=self.tools,
                    chat_template=self.chat_template,
                    add_generation_prompt=True,
                    tokenize=True,
                    padding=True,
                    padding_side="left",
                    return_tensors="pt",
                    return_dict=True,
                    **self.chat_template_kwargs,
                )
            else:
                generate_inputs = self.processing_class(
                    text=prompts, padding=True, padding_side="left", return_tensors="pt"
                )
            generate_inputs = super(GRPOTrainer, self)._prepare_inputs(generate_inputs)
            with (
                profiling_context(self, "transformers.generate"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                prompt_completion_ids = unwrapped_model.generate(
                    **generate_inputs, generation_config=self.generation_config, disable_compile=True
                )
            # Compute prompt length and extract completion ids
            prompt_ids, prompt_mask = generate_inputs["input_ids"], generate_inputs["attention_mask"]
            prompt_length = prompt_ids.size(1)
            completion_ids = prompt_completion_ids[:, prompt_length:]

            # Mask everything after the first EOS token
            is_eos = completion_ids == self.eos_token_id
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
            completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
            prompt_ids = [p[m].tolist() for p, m in zip(prompt_ids, prompt_mask.bool(), strict=True)]
            completion_ids = [c[m].tolist() for c, m in zip(completion_ids, completion_mask.bool(), strict=True)]
            logprobs = None  # not used in this case
            extra_fields = {}  # No extra fields for non-rollout_func paths

        return prompt_ids, completion_ids, logprobs, extra_fields

# ──────────────────────────────────────────────────────────────────────────
# Utility: load a checkpoint saved by DualAdapterGRPOTrainer
# ──────────────────────────────────────────────────────────────────────────

_NON_PEFT_ADAPTER_KEYS = frozenset({"max_model_length", "max_position_embeddings"})


def _sanitize_adapter_config_file(adapter_config_path: Path) -> None:
    """Strip non-PEFT keys that older callbacks may have injected into adapter_config.json."""
    if not adapter_config_path.is_file():
        return
    try:
        with open(adapter_config_path) as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    removed = {k: cfg.pop(k) for k in _NON_PEFT_ADAPTER_KEYS if k in cfg}
    if not removed:
        return
    try:
        with open(adapter_config_path, "w") as f:
            json.dump(cfg, f, indent=2)
        print(
            f"[load_dual_adapter_checkpoint] Removed non-PEFT keys from "
            f"{adapter_config_path}: {list(removed.keys())}"
        )
    except OSError as exc:
        print(
            f"[load_dual_adapter_checkpoint] Warning: could not sanitize "
            f"{adapter_config_path}: {exc}"
        )


def resolve_base_model_name_from_checkpoint(checkpoint_dir: str | Path) -> str | None:
    """Return ``base_model_name_or_path`` from a dual-adapter or single-adapter checkpoint."""
    resolved = _resolve_dual_adapter_dirs(checkpoint_dir)
    candidates: list[Path] = []
    if resolved is not None:
        ref_dir, policy_dir, _ = resolved
        candidates.extend(
            [ref_dir / "adapter_config.json", policy_dir / "adapter_config.json"]
        )
    p = Path(checkpoint_dir)
    candidates.append(p / "adapter_config.json")
    for cfg_path in candidates:
        if not cfg_path.is_file():
            continue
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
            name = cfg.get("base_model_name_or_path")
            if name:
                return name
        except (OSError, json.JSONDecodeError):
            continue
    return None


def _resolve_dual_adapter_dirs(
    checkpoint_dir: str | Path,
) -> tuple[Path, Path, str] | None:
    """Locate the reference/ and policy/ adapter directories inside a checkpoint.

    Supports two layouts:

    * **New** (produced by the current :meth:`DualAdapterGRPOTrainer.save_model`)
      ::

          checkpoint-N/reference/
          checkpoint-N/policy/

    * **Legacy** (produced by earlier versions that only wrote ``combined/``)
      ::

          checkpoint-N/combined/reference/
          checkpoint-N/combined/policy/

    Returns
    -------
    ``(ref_dir, policy_dir, layout)`` where ``layout`` is ``"new"`` or
    ``"legacy"``, or *None* if no dual-adapter layout is found.
    """
    p = Path(checkpoint_dir)
    candidates: list[tuple[Path, Path, str]] = [
        (p / REFERENCE_ADAPTER_NAME, p / POLICY_ADAPTER_NAME, "new"),
        (
            p / "combined" / REFERENCE_ADAPTER_NAME,
            p / "combined" / POLICY_ADAPTER_NAME,
            "legacy",
        ),
    ]
    for ref_dir, policy_dir, layout in candidates:
        if (
            (ref_dir / "adapter_config.json").exists()
            and (policy_dir / "adapter_config.json").exists()
        ):
            return ref_dir, policy_dir, layout
    return None


def is_dual_adapter_checkpoint(checkpoint_dir: str | Path) -> bool:
    """Return *True* iff *checkpoint_dir* looks like a dual-adapter GRPO save.

    Recognises both the current layout (``reference/`` + ``policy/`` at the top
    level) and the legacy layout (``combined/reference/`` + ``combined/policy/``).
    See :func:`_resolve_dual_adapter_dirs` for details.
    """
    return _resolve_dual_adapter_dirs(checkpoint_dir) is not None


def load_dual_adapter_checkpoint(
    checkpoint_dir: str | Path,
    device_map: str | dict = "auto",
):
    """Load a GRPO checkpoint back as a training-ready dual-adapter model.

    Intended for crash recovery (``--resume_from <grpo_ckpt> --resume_training_state``):
    rebuilds a :class:`PeftModel` with both the frozen ``reference`` (SFT) adapter
    and the trainable ``policy`` adapter named and configured exactly as they
    were at save time, so :class:`DualAdapterGRPOTrainer.__init__` detects the
    already-dual state and skips re-creating the policy.

    Parameters
    ----------
    checkpoint_dir : str | Path
        Directory produced by :meth:`DualAdapterGRPOTrainer.save_model`
        (e.g. ``output_dir/checkpoint-20/``).  Must contain
        ``reference/`` and ``policy/`` subdirectories — use
        :func:`is_dual_adapter_checkpoint` to check first.
    device_map : str | dict
        Forwarded to :func:`model_utils.load_quantised_model`.

    Returns
    -------
    (PeftModel, AutoTokenizer)
        Model has both adapters loaded; active adapter is ``policy``.
    """
    from transformers import AutoTokenizer
    from peft import prepare_model_for_kbit_training
    from atpgllm.training.model_utils import load_quantised_model

    checkpoint_dir = Path(checkpoint_dir)
    resolved = _resolve_dual_adapter_dirs(checkpoint_dir)
    if resolved is None:
        raise FileNotFoundError(
            f"'{checkpoint_dir}' is not a dual-adapter checkpoint. "
            f"Expected either top-level '{REFERENCE_ADAPTER_NAME}/' + "
            f"'{POLICY_ADAPTER_NAME}/' subdirectories (new layout) or "
            f"'combined/{REFERENCE_ADAPTER_NAME}/' + 'combined/{POLICY_ADAPTER_NAME}/' "
            f"(legacy layout), each with adapter_config.json."
        )
    ref_dir, policy_dir, layout = resolved
    print(
        f"[load_dual_adapter_checkpoint] Detected '{layout}' dual-adapter layout "
        f"(reference: {ref_dir}, policy: {policy_dir})"
    )

    # Sanitize configs before PEFT reads them (same non-PEFT keys as
    # model_utils.load_model_from_adapter).
    _sanitize_adapter_config_file(ref_dir / "adapter_config.json")
    _sanitize_adapter_config_file(policy_dir / "adapter_config.json")

    # ------------------------------------------------------------------
    # Ensure top-level policy adapter files exist for HF Trainer resume.
    # ``Trainer._load_from_checkpoint`` prefers adapter *subdirs* when present
    # (reference/ + policy/), but also needs a valid PEFT root for some paths
    # and for tools that expect adapter_config.json at the checkpoint root.
    # One-shot, idempotent, safe to run every time.
    # ------------------------------------------------------------------
    is_distributed = (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    )
    is_main = not is_distributed or torch.distributed.get_rank() == 0
    if is_main:
        for fname in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
        ):
            src = policy_dir / fname
            dst = checkpoint_dir / fname
            if src.exists() and not dst.exists():
                try:
                    shutil.copyfile(src, dst)
                    print(
                        f"[load_dual_adapter_checkpoint] Copied {fname} to "
                        f"top-level checkpoint dir (for HF Trainer compat)."
                    )
                except OSError as exc:
                    print(
                        f"[load_dual_adapter_checkpoint] Warning: could not "
                        f"copy {fname} to top level: {exc}. HF Trainer may "
                        f"fail to auto-reload the adapter — weights are still "
                        f"correct because they were loaded manually below."
                    )
            elif src.exists() and dst.exists() and fname == "adapter_config.json":
                _sanitize_adapter_config_file(dst)
    if is_distributed:
        torch.distributed.barrier()

    with open(ref_dir / "adapter_config.json", "r") as f:
        adapter_config = json.load(f)
    base_model_name = adapter_config.get("base_model_name_or_path")
    if not base_model_name:
        raise ValueError(
            f"base_model_name_or_path missing from {ref_dir / 'adapter_config.json'}"
        )

    print(f"[load_dual_adapter_checkpoint] Base model: {base_model_name}")
    # Prefer tokenizer files saved with the checkpoint (chat template, etc.).
    if (checkpoint_dir / "tokenizer_config.json").exists():
        print(f"[load_dual_adapter_checkpoint] Loading tokenizer from: {checkpoint_dir}")
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_dir.as_posix(), trust_remote_code=True
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if not tokenizer.eos_token:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    # Always reload the 4-bit base + both adapters. Never merge_and_unload.
    base_model = load_quantised_model(base_model_name, device_map=device_map)
    base_model = prepare_model_for_kbit_training(
        base_model, use_gradient_checkpointing=True,
    )

    print(f"[load_dual_adapter_checkpoint] Loading frozen reference adapter from: {ref_dir}")
    model = PeftModel.from_pretrained(
        base_model,
        ref_dir.as_posix(),
        adapter_name=REFERENCE_ADAPTER_NAME,
        is_trainable=False,
    )
    print(f"[load_dual_adapter_checkpoint] Loading trainable policy adapter from: {policy_dir}")
    model.load_adapter(
        policy_dir.as_posix(),
        adapter_name=POLICY_ADAPTER_NAME,
        is_trainable=True,
    )
    # set_adapter marks the active adapter trainable; then freeze reference.
    model.set_adapter(POLICY_ADAPTER_NAME)
    for name, param in model.named_parameters():
        if REFERENCE_ADAPTER_NAME in name and "lora" in name.lower():
            param.requires_grad = False
        elif POLICY_ADAPTER_NAME in name and "lora" in name.lower():
            param.requires_grad = True

    n_ref = sum(p.numel() for n, p in model.named_parameters() if REFERENCE_ADAPTER_NAME in n)
    n_pol = sum(p.numel() for n, p in model.named_parameters() if POLICY_ADAPTER_NAME in n)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[load_dual_adapter_checkpoint] Adapters ready "
        f"(reference params={n_ref:,}, policy params={n_pol:,}, "
        f"trainable={n_train:,}, active={model.active_adapter})"
    )
    if n_train <= 0:
        raise RuntimeError(
            "Dual-adapter resume loaded zero trainable parameters. "
            "Policy adapter must be trainable for GRPO continuation."
        )
    from atpgllm.training.inkling_kernels import patch_inkling_flex_attention
    patch_inkling_flex_attention(model)
    return model, tokenizer


def load_dual_adapter_model(
    adapter: Path,
    device_map: str = "auto",
    load_in_4bit: Optional[bool] = None,
) -> PeftModel:
    """
    Load a model with dual adapters (SFT + policy), supporting both QLoRA and bf16 LoRA
    for CausalLM and ImageTextToText (e.g. Inkling2Loop) architectures.
    """
    from transformers import AutoConfig, BitsAndBytesConfig
    from atpgllm.training.model_utils import _resolve_auto_model_class

    with open(adapter / "adapter_config.json", "r") as f:
        adapter_config = json.load(f)
    base_model_name = adapter_config["base_model_name_or_path"]

    cfg = AutoConfig.from_pretrained(base_model_name, trust_remote_code=True)
    auto_cls, concrete_cls = _resolve_auto_model_class(base_model_name)
    has_native_quant = bool(getattr(cfg, "quantization_config", None))
    if load_in_4bit is None:
        load_in_4bit = not has_native_quant

    load_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }
    if concrete_cls is not None and not getattr(concrete_cls, "_supports_sdpa", True):
        load_kwargs["attn_implementation"] = "eager"
    if load_in_4bit:
        qcfg = getattr(cfg, "quantization_config", None)
        if isinstance(qcfg, dict) and qcfg.get("quant_method") == "modelopt":
            cfg.quantization_config = None
            load_kwargs["config"] = cfg
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    from atpgllm.training.model_utils import _from_pretrained_safe_kernels
    base_model = _from_pretrained_safe_kernels(auto_cls, base_model_name, load_kwargs)

    # Load SFT adapter
    model = PeftModel.from_pretrained(base_model, adapter.as_posix(), adapter_name=REFERENCE_ADAPTER_NAME)

    toggle_map = {POLICY_ADAPTER_NAME: REFERENCE_ADAPTER_NAME, REFERENCE_ADAPTER_NAME: POLICY_ADAPTER_NAME}
    adapter_name = adapter.stem
    if adapter_name in toggle_map:
        toggled_adapter_name = toggle_map[adapter_name]
        model.load_adapter(adapter.parent / toggled_adapter_name, adapter_name=toggled_adapter_name)

    from atpgllm.training.inkling_kernels import patch_inkling_flex_attention
    patch_inkling_flex_attention(model)
    return model


def start_event_loop_in_daemon(
    name: str | None = None,
) -> tuple[threading.Thread, asyncio.AbstractEventLoop, threading.Event]:
    """
    This function creates a new daemon thread that runs the provided event loop.

    Args:
        name (`str`, *optional*):
            Name of the thread. If `None`, the default thread naming will be used.

    Returns:
        `threading.Thread`:
            The thread running the event loop.
        `asyncio.AbstractEventLoop`:
            The event loop being run in the thread.
        `threading.Event`:
            An event that is set when the loop is ready.
    """
    loop = asyncio.new_event_loop()
    loop_ready_event = threading.Event()

    def run_loop():
        asyncio.set_event_loop(loop)
        loop_ready_event.set()
        loop.run_forever()

    thread = threading.Thread(target=run_loop, name=name, daemon=True)
    thread.start()
    return thread, loop, loop_ready_event


def shutdown_event_loop_in_daemon(
    thread: threading.Thread | None,
    loop: asyncio.AbstractEventLoop | None,
) -> None:
    """
    Shutdown an asyncio event loop running in a separate thread.

    This function stops the event loop and waits for the associated thread to finish execution.

    Args:
        thread (`threading.Thread`):
            The thread running the event loop.
        loop (`asyncio.AbstractEventLoop`):
            The asyncio event loop to shut down.
    """
    if loop is None or thread is None:
        return
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
