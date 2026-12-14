"""
tool_calling_grpo_trainer.py
============================

Custom GRPOTrainer with multi-turn tool calling and the same generation / vLLM /
reward paths as ``dual_adapter_grpo_trainer.py``, but **without** the dual-adapter
(reference + policy LoRA) setup.

``DualAdapterGRPOTrainer`` keeps two LoRA adapters (frozen SFT as reference,
trainable policy) and switches adapters for reference log-probs. This module
uses the standard ``GRPOTrainer`` model lifecycle (whatever you pass in
``**kwargs``—including optional ``peft_config`` / separate ``ref_model``) and
only adds the tool-calling pipeline on top.

For tool execution details and DDP-safe phases, see ``DualAdapterGRPOTrainer``.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import copy
import json
import os
import threading
import time
import warnings
from typing import Any, Callable, List, Optional, Union

import torch
from accelerate.utils import broadcast_object_list, gather, gather_object
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from trl import GRPOTrainer
from trl.data_utils import apply_chat_template, is_conversational
try:
    from trl.data_utils import prepare_multimodal_messages_vllm
except ImportError:
    from trl.data_utils import prepare_multimodal_messages as prepare_multimodal_messages_vllm
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.models import unwrap_model_for_generation
try:
    from vllm import SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
except ImportError:
    SamplingParams = None
    GuidedDecodingParams = None

from contextlib import nullcontext

from atpgllm.training.revert_template import (
    decode_skip_special_tokens,
    is_inkling_template,
    parse_tool_call as parse_tool_call_text,
    revert_assistant_completion,
    revert_generation_prompt,
    restore_generation_prefix,
    stringify_tool_arguments_for_template,
)
from atpgllm.training.tools import TOOLS, ToolHelper, ToolTrace
from atpgllm.llm.reward_funcs import REWARD_LOGONLY_SUFFIX
from atpgllm.training.gdpo import (
    compute_gdpo_advantages,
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


class ToolCallingGRPOTrainer(BestOfNTrainingMixin, GenerationBatchLossMixin, GRPOTrainer):
    """
    GRPOTrainer with multi-turn ``<tool_call>...</tool_call>`` support.

    Same generation stack as ``DualAdapterGRPOTrainer`` (vLLM server/colocate,
    Transformers paths, DDP-safe tool continuations, optional async rewards) but
    **no** dual-adapter reference/policy split—use the parent class for PEFT and
    reference modeling.
    """

    def __init__(
        self,
        model,
        reward_funcs: Union[Callable, List[Callable]],
        args=None,
        train_dataset: Optional[Any] = None,
        processing_class: Optional[Any] = None,
        tools: list[Callable] | None = None,
        tool_functions: dict | list | None = None,
        vllm_max_model_len: int | None = None,
        **kwargs,
    ):
        """
        Parameters
        ----------
        tool_functions : dict or list of callables, optional
            If a list, it is mapped ``{fn.__name__: fn}``. Executed by name from
            parsed tool calls.
        tools : optional
            Passed to chat templates / vLLM (schemas), same as dual trainer.
        vllm_max_model_len : int, optional
            Hard context limit for the tool loop when using vLLM server.
        **kwargs
            Forwarded to ``GRPOTrainer`` (``model``, ``peft_config``, ``ref_model``, etc.).
        """
        if tool_functions is not None and not isinstance(tool_functions, dict):
            tool_functions = {
                fn.__name__: fn for fn in tool_functions
            }

        init_train_dataset, restore_train_dataset = prepare_train_dataset_for_trl_init(train_dataset)
        with vllm_lora_server_init_context(args):
            super().__init__(
                model=model,
                reward_funcs=reward_funcs,
                args=args,
                train_dataset=init_train_dataset,
                processing_class=processing_class,
                tools=None,
                **kwargs,
            )
        if restore_train_dataset:
            self.train_dataset = train_dataset
        sync_trl_v1_trainer_attrs(self)

        self._has_async_reward_funcs = any(
            asyncio.iscoroutinefunction(func) for func in self.reward_funcs
        )
        if self._has_async_reward_funcs:
            (
                self.async_reward_loop_thread,
                self.async_reward_loop,
                self.async_reward_loop_ready_event,
            ) = start_event_loop_in_daemon(name="ToolCallingGRPOTrainer-AsyncRewardLoop")
            self.async_reward_loop_ready_event.wait()
            atexit.register(
                shutdown_event_loop_in_daemon,
                self.async_reward_loop_thread,
                self.async_reward_loop,
            )

        self.tools = tools if tools is not None else TOOLS
        self.tool_functions = tool_functions or {}
        self._vllm_max_model_len = vllm_max_model_len
        self.print = False

    def _reward_output_to_scalars_and_components(
        self, output_reward_func: list, device: torch.device
    ):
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

    def _log_reward_component_means(
        self, comp_mat: torch.Tensor, keys: list[str], reward_func_name: str
    ) -> None:
        if getattr(self, "_ranking_candidates", False):
            return
        metrics_root = getattr(self, "_metrics", None)
        if metrics_root is None:
            return
        mode = "train" if self.model.training else "eval"
        bucket = metrics_root.setdefault(mode, {})
        means = torch.nanmean(gather(comp_mat), dim=0)
        for idx, key in enumerate(keys):
            log_key = (
                key[: -len(REWARD_LOGONLY_SUFFIX)]
                if key.endswith(REWARD_LOGONLY_SUFFIX)
                else key
            )
            metric = f"rewards/{reward_func_name}/component_mean/{log_key}"
            bucket.setdefault(metric, []).append(float(means[idx].item()))

    def _log_gdpo_diagnostics(self, result, objective_keys: list[str]) -> None:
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

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        if getattr(self, "log_completions", False) and self.accelerator.is_main_process:
            normalize_logged_completions_for_wandb(getattr(self, "_logs", None))
        return super().log(logs, start_time)

    @profiling_decorator
    def _move_model_to_vllm(self):
        """
        Sync merged (base + active LoRA) weights to the vLLM server.

        Same per-layer merge as ``DualAdapterGRPOTrainer``; with a single active
        adapter, only that adapter is folded in.
        """
        import bitsandbytes as bnb

        with torch.no_grad():
            for name, module in self.model.named_modules():
                if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
                    base_layer = module.base_layer

                    if hasattr(base_layer.weight, "quant_state"):
                        merged_weight = bnb.functional.dequantize_4bit(
                            base_layer.weight.data,
                            base_layer.weight.quant_state,
                        ).to(torch.bfloat16)
                    else:
                        merged_weight = base_layer.weight.data.clone().to(torch.bfloat16)

                    for adapter_name in module.active_adapters:
                        if adapter_name in module.lora_A:
                            lora_A = module.lora_A[adapter_name].weight.to(torch.bfloat16)
                            lora_B = module.lora_B[adapter_name].weight.to(torch.bfloat16)
                            scaling = module.scaling[adapter_name]
                            merged_weight += (lora_B @ lora_A) * scaling

                    vllm_name = name.replace("base_model.model.", "") + ".weight"
                    merged_weight = merged_weight.to("cuda:0")
                    if hasattr(self, "vllm_client") and self.vllm_client is not None:
                        self.vllm_client.update_named_param(vllm_name, merged_weight)

    @profiling_decorator
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        device = self.accelerator.device
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)

        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
        reward_kwargs["trainer_state"] = self.state

        async_funcs_info = []
        gdpo_payload = None

        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names, strict=True)
        ):
            if isinstance(reward_func, nn.Module):
                with profiling_context(self, reward_func_name):
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions, strict=True)]
                        texts = [
                            apply_chat_template(
                                x, reward_processing_class, tools=self.tools, **self.chat_template_kwargs
                            )["text"]
                            for x in messages
                        ]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions, strict=True)]
                    reward_inputs = reward_processing_class(
                        text=texts,
                        return_tensors="pt",
                        padding=True,
                        padding_side="right",
                        add_special_tokens=False,
                    )
                    reward_inputs = super(GRPOTrainer, self)._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]

            elif asyncio.iscoroutinefunction(reward_func):
                async_funcs_info.append((i, reward_func, reward_func_name))

            else:
                with profiling_context(self, reward_func_name):
                    from atpgllm.training.revert_template import decode_skip_special_tokens
                    completions_decoded = self.processing_class.batch_decode(
                        completion_ids_list,
                        skip_special_tokens=decode_skip_special_tokens(self.processing_class),
                    )
                    output_reward_func = reward_func(
                        prompts=prompts,
                        completions=completions_decoded,
                        completion_ids=completion_ids_list,
                        **reward_kwargs,
                    )
                    output_reward_func = [
                        reward if reward is not None else torch.nan for reward in output_reward_func
                    ]
                    scalars, comp_mat, comp_keys = (
                        self._reward_output_to_scalars_and_components(
                            output_reward_func, device
                        )
                    )
                    rewards_per_func[:, i] = scalars
                    if comp_mat is not None and comp_keys is not None:
                        self._log_reward_component_means(
                            comp_mat, comp_keys, reward_func_name
                        )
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

        if self.print:
            for prompt, completion in zip(prompts, completions):
                print(prompt)
                print(completion)
                print("-" * 100)
                self.print = False

        if async_funcs_info:
            from atpgllm.training.revert_template import decode_skip_special_tokens
            completions_decoded = self.processing_class.batch_decode(
                completion_ids_list,
                skip_special_tokens=decode_skip_special_tokens(self.processing_class),
            )

            async def _invoke_async_reward(index, func, func_name):
                with profiling_context(self, func_name):
                    output = await func(
                        prompts=prompts,
                        completions=completions_decoded,
                        completion_ids=completion_ids_list,
                        **reward_kwargs,
                    )
                    output = [r if r is not None else torch.nan for r in output]
                    return index, output

            async def _run_async_funcs():
                coros = [
                    _invoke_async_reward(i, func, func_name)
                    for (i, func, func_name) in async_funcs_info
                ]
                return await asyncio.gather(*coros)

            async_results = asyncio.run_coroutine_threadsafe(
                _run_async_funcs(), self.async_reward_loop
            ).result()
            for idx, output_reward_func in async_results:
                scalars, comp_mat, comp_keys = (
                    self._reward_output_to_scalars_and_components(
                        output_reward_func, device
                    )
                )
                rewards_per_func[:, idx] = scalars
                if comp_mat is not None and comp_keys is not None:
                    reward_func = self.reward_funcs[idx]
                    reward_func_name = self.reward_func_names[idx]
                    self._log_reward_component_means(
                        comp_mat, comp_keys, reward_func_name
                    )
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

        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_idx]
                for key, value in reward_kwargs.items()
                if key != "trainer_state"
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            print(
                f"All reward functions returned None for the following kwargs:\n{row_reward_kwargs}\n"
                "Please ensure that at least one reward function returns a valid reward."
            )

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
        return rewards_per_func

    @profiling_decorator
    def _generate(self, prompts: list):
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
            prompt_ids, completion_ids, logprobs, extra_fields = self._generate_single_turn(prompts)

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

            tool_mask, completions, completion_ids, logprobs, tool_call_count, tool_failure_count = (
                self._custom_tool_call_loop(prompts, prompt_ids, completion_ids, completions, logprobs)
            )
            # The reward reads each trajectory's turns and executed calls from here
            # (per completion, so best-of-n selection keeps them aligned).
            extra_fields = {**(extra_fields or {}), "tool_trace": self._tool_trace}

            prompt_lengths = torch.tensor([len(ids) for ids in prompt_ids], device=device)
            if tool_mask is not None:
                completion_lengths = torch.tensor([sum(mask) for mask in tool_mask], device=device)
            else:
                completion_lengths = torch.tensor([len(ids) for ids in completion_ids], device=device)

            agg_prompt_lengths = self.accelerator.gather(prompt_lengths)
            agg_completion_lengths = self.accelerator.gather(completion_lengths)
            total_completion_tokens = agg_completion_lengths.sum()

            if mode == "train":
                self.state.num_input_tokens_seen += (
                    agg_prompt_lengths.sum() + total_completion_tokens
                ).item()
            self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

            self._metrics[mode]["completions/mean_length"].append(
                agg_completion_lengths.float().mean().item()
            )
            self._metrics[mode]["completions/min_length"].append(
                agg_completion_lengths.float().min().item()
            )
            self._metrics[mode]["completions/max_length"].append(
                agg_completion_lengths.float().max().item()
            )

            eos_and_pad = [*(getattr(self, "eos_token_ids", None) or [self.eos_token_id]), self.pad_token_id]
            is_truncated = torch.tensor(
                [ids[-1] not in eos_and_pad for ids in completion_ids], device=device
            )
            agg_is_truncated = self.accelerator.gather(is_truncated)
            self._metrics[mode]["completions/clipped_ratio"].append(
                agg_is_truncated.float().mean().item()
            )
            term_completion_lengths = agg_completion_lengths[~agg_is_truncated]
            if len(term_completion_lengths) == 0:
                term_completion_lengths = torch.zeros(1, device=device)
            self._metrics[mode]["completions/mean_terminated_length"].append(
                term_completion_lengths.float().mean().item()
            )
            self._metrics[mode]["completions/min_terminated_length"].append(
                term_completion_lengths.float().min().item()
            )
            self._metrics[mode]["completions/max_terminated_length"].append(
                term_completion_lengths.float().max().item()
            )

            if self.tool_functions:
                agg_tool_call_count = self.accelerator.gather(
                    torch.tensor(tool_call_count, device=device)
                ).sum()
                tool_call_frequency = (agg_tool_call_count / len(agg_prompt_lengths)).item()
                self._metrics[mode]["tools/call_frequency"].append(tool_call_frequency)
                agg_tool_failure_count = self.accelerator.gather(
                    torch.tensor(tool_failure_count, device=device)
                ).sum()
                failure_frequency = (
                    (agg_tool_failure_count / agg_tool_call_count).item()
                    if agg_tool_call_count > 0
                    else 0.0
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
        original_padding_side = self.processing_class.padding_side
        self.processing_class.padding_side = "left"
        try:
            return self._custom_tool_call_loop_impl(
                prompts, prompt_ids, completion_ids, completions, logprobs
            )
        finally:
            self.processing_class.padding_side = original_padding_side

    def _custom_tool_call_loop_impl(self, prompts, prompt_ids, completion_ids, completions, logprobs):
        skip_special = decode_skip_special_tokens(self.processing_class)
        tool_mask = [[1] * len(ids) for ids in completion_ids]
        trace = ToolTrace(self.processing_class.batch_decode(completion_ids, skip_special_tokens=skip_special))
        self._tool_trace = trace.traces
        tool_call_count = 0
        tool_failure_count = 0

        device = self.accelerator.device

        tool_calls = [self._parse_tool_call(completion) for completion in completions]
        idxs_with_tool = [idx for idx, tc in enumerate(tool_calls) if tc is not None]
        tool_calls = [tool_calls[idx] for idx in idxs_with_tool]

        if self._vllm_max_model_len is not None:
            max_model_len = self._vllm_max_model_len
        elif self.use_vllm and self.vllm_mode == "colocate":
            max_model_len = getattr(self.llm.llm_engine.model_config, "max_model_len", 4096)
        else:
            max_model_len = getattr(self.model.config, "max_position_embeddings", 4096)

        from atpgllm.training.tools import (
            ToolScheduler, abort_on_simulator_failure, max_tool_calls, may_call_again,
        )
        call_cap = max_tool_calls()
        capped_calls = 0
        with ToolScheduler(self.tool_functions) as scheduler:
            while True:
                prompts_for_gen = []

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
                            conv,
                            tokenize=True,
                            tools=self.tools,
                            add_generation_prompt=True,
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
                            elif len(ct) < current_mask_len:
                                tool_mask[idx] = tool_mask[idx][: len(ct)]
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

                prompt_completion_tool_ids, post_tool_ids, post_tool_logprobs, _ = (
                    self._generate_tool_continuation(prompts_for_gen)
                )

                if not idxs_with_tool:
                    continue

                for i, idx in enumerate(idxs_with_tool):
                    pct = prompt_completion_tool_ids[i]
                    orig_prompt = prompt_ids[idx]
                    if pct[: len(orig_prompt)] != orig_prompt:
                        warnings.warn(
                            "The chat template may not be prefix-preserving. "
                            "This could affect training quality."
                        )
                        break

                for i, idx in enumerate(idxs_with_tool):
                    prompt_len = len(prompt_ids[idx])
                    completion_tool_ids = prompt_completion_tool_ids[i][prompt_len:]
                    excess_length = (
                        len(completion_tool_ids) + len(post_tool_ids[i]) - self.max_completion_length
                    )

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
                                prompt_completion_tool_ids[i] = prompt_completion_tool_ids[i][
                                    :-remaining_excess
                                ]

                for i, idx in enumerate(idxs_with_tool):
                    prompt_length = len(prompt_ids[idx])
                    old_completion_length = len(completion_ids[idx])

                    new_completion = prompt_completion_tool_ids[i][prompt_length:] + post_tool_ids[i]

                    pct_completion_len = len(prompt_completion_tool_ids[i]) - prompt_length
                    tool_result_length = pct_completion_len - old_completion_length
                    post_tool_length = len(post_tool_ids[i])

                    tool_mask[idx] = (
                        tool_mask[idx] + [0] * tool_result_length + [1] * post_tool_length
                    )
                    completion_ids[idx] = new_completion

                    if logprobs is not None:
                        logprobs[idx] = logprobs[idx] + [0.0] * tool_result_length
                        if post_tool_logprobs is not None and post_tool_logprobs[i]:
                            logprobs[idx] = logprobs[idx] + post_tool_logprobs[i]
                        else:
                            logprobs[idx] = logprobs[idx] + [0.0] * post_tool_length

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

        # Repeated calls answered from an earlier observation, not simulated.
        # The counts are this rank's; _generate logs them summed over ranks.
        self._tool_reused_count = scheduler.reused
        self._tool_capped_count = capped_calls

        for i in range(len(tool_mask)):
            ids_len = len(completion_ids[i])

            if len(tool_mask[i]) != ids_len:
                if len(tool_mask[i]) > ids_len:
                    tool_mask[i] = tool_mask[i][:ids_len]
                else:
                    tool_mask[i] = tool_mask[i] + [1] * (ids_len - len(tool_mask[i]))

            if logprobs is not None and len(logprobs[i]) != ids_len:
                if len(logprobs[i]) > ids_len:
                    logprobs[i] = logprobs[i][:ids_len]
                else:
                    logprobs[i] = logprobs[i] + [0.0] * (ids_len - len(logprobs[i]))

        return tool_mask, completions, completion_ids, logprobs, tool_call_count, tool_failure_count

    def _parse_tool_call(self, completion):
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
            output = self.vllm_client.generate(prompts=formatted_prompts, **sampling_params)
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

    @profiling_decorator
    def _generate_single_turn(self, prompts: list, max_tokens_override: int = None):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        if self.use_vllm:
            if self.vllm_mode == "colocate" and self.args.vllm_enable_sleep_mode:
                torch.cuda.empty_cache()
                self.llm.wake_up(tags=["weights"])
                self.llm.collective_rpc("reload_weights")

            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            if is_conversational({"prompt": prompts[0]}):
                prompts = [prepare_multimodal_messages_vllm(prompt) for prompt in prompts]

            for prompt in prompts:
                if is_conversational({"prompt": prompt}):
                    stringify_tool_arguments_for_template(
                        prompt,
                        getattr(self.processing_class, "chat_template", None),
                    )

            if self.vllm_mode == "server":
                all_prompts = gather_object(prompts)
                num_generations = self.num_generations if mode == "train" else self.num_generations_eval

                if self.accelerator.is_main_process:
                    ordered_set_of_prompts = all_prompts[::num_generations]

                    effective_max_tokens = (
                        max_tokens_override
                        if max_tokens_override is not None
                        else self.max_completion_length
                    )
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
                                formatted_prompts = [
                                    self.processing_class.apply_chat_template(
                                        conversation=conv,
                                        tools=self.tools,
                                        chat_template=self.chat_template,
                                        add_generation_prompt=True,
                                        tokenize=False,
                                        **(self.chat_template_kwargs if self.chat_template_kwargs else {}),
                                    )
                                    for conv in ordered_set_of_prompts
                                ]
                                output = self.vllm_client.generate(
                                    prompts=formatted_prompts, **sampling_params
                                )
                            else:
                                output = self.vllm_client.generate(
                                    prompts=ordered_set_of_prompts, **sampling_params
                                )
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

                obj_list = [payload]
                broadcast_object_list(obj_list, from_process=0)
                all_prompt_ids, all_completion_ids, all_logprobs, all_extra_fields = obj_list[0]

                all_prompt_ids = [ids for ids in all_prompt_ids for _ in range(num_generations)]

                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                prompt_ids = all_prompt_ids[process_slice]
                completion_ids = all_completion_ids[process_slice]
                logprobs = all_logprobs[process_slice]

                extra_fields = {}
                for key, values in all_extra_fields.items():
                    if isinstance(values, list):
                        extra_fields[key] = values[process_slice]
                    else:
                        extra_fields[key] = values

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

                    effective_max_tokens = (
                        max_tokens_override
                        if max_tokens_override is not None
                        else self.max_completion_length
                    )
                    generation_kwargs = {
                        "n": 1,
                        "repetition_penalty": self.repetition_penalty,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "top_k": -1 if self.top_k is None else self.top_k,
                        "min_p": 0.0 if self.min_p is None else self.min_p,
                        "max_tokens": effective_max_tokens,
                        "guided_decoding": guided_decoding,
                        "logprobs": 0,
                    }
                    if self.args.generation_kwargs is not None:
                        generation_kwargs.update(self.args.generation_kwargs)
                    sampling_params = SamplingParams(**generation_kwargs)

                    if self.vllm_tensor_parallel_size > 1:
                        orig_size = len(prompts)
                        gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                        torch.distributed.all_gather_object(
                            gathered_prompts, prompts, group=self.tp_group
                        )
                        all_prompts = [p for sublist in gathered_prompts for p in sublist]
                    else:
                        all_prompts = prompts

                    if self.args.vllm_enable_sleep_mode:
                        self.llm.wake_up(tags=["kv_cache"])

                    with profiling_context(self, "vLLM.generate"):
                        if is_conversational({"prompt": prompts[0]}):
                            formatted_prompts = [
                                self.processing_class.apply_chat_template(
                                    conversation=conv,
                                    tools=self.tools,
                                    chat_template=self.chat_template,
                                    add_generation_prompt=True,
                                    tokenize=False,
                                    **(self.chat_template_kwargs if self.chat_template_kwargs else {}),
                                )
                                for conv in all_prompts
                            ]
                            all_outputs = self.llm.generate(
                                formatted_prompts, sampling_params=sampling_params, use_tqdm=False
                            )
                        else:
                            all_outputs = self.llm.generate(
                                all_prompts, sampling_params=sampling_params, use_tqdm=False
                            )

                    all_prompt_ids = [output.prompt_token_ids for output in all_outputs]
                    all_completion_ids = [
                        output.token_ids
                        for outputs in all_outputs
                        for output in outputs.outputs
                    ]
                    all_logprobs = [
                        [next(iter(lp.values())).logprob for lp in output.logprobs]
                        for outputs in all_outputs
                        for output in outputs.outputs
                    ]

                    if self.vllm_tensor_parallel_size > 1:
                        local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                        tp_slice = slice(
                            local_rank_in_group * orig_size,
                            (local_rank_in_group + 1) * orig_size,
                        )
                        prompt_ids = all_prompt_ids[tp_slice]
                        completion_ids = all_completion_ids[tp_slice]
                        logprobs = all_logprobs[tp_slice]
                    else:
                        prompt_ids = all_prompt_ids
                        completion_ids = all_completion_ids
                        logprobs = all_logprobs

                    extra_fields = {}

                    if self.args.vllm_enable_sleep_mode:
                        self.llm.sleep(level=2)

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
                    self.model_wrapped,
                    self.accelerator,
                    gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False)
                if self.is_fsdp_enabled
                else nullcontext(),
            ):
                if self.args.bf16:
                    unwrapped_model.to(torch.bfloat16)
                elif self.args.fp16:
                    unwrapped_model.to(torch.float16)
                if self.args.cast_lm_head_to_fp32:
                    unwrapped_model.lm_head.to(torch.float32)
                with torch.inference_mode():
                    all_outputs = unwrapped_model.generate_batch(
                        processor_outputs["input_ids"],
                        generation_config=self.generation_config,
                        progress_bar=False,
                    )
                    unwrapped_model.train()
            completion_ids = [output.generated_tokens for output in all_outputs.values()]
            prompt_ids = processor_outputs["input_ids"]
            logprobs = None
            extra_fields = {}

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
                    self.model_wrapped,
                    self.accelerator,
                    gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False)
                if self.is_fsdp_enabled
                else nullcontext(),
            ):
                prompt_completion_ids = unwrapped_model.generate(
                    **generate_inputs,
                    generation_config=self.generation_config,
                    disable_compile=True,
                )
            prompt_ids, prompt_mask = generate_inputs["input_ids"], generate_inputs["attention_mask"]
            prompt_length = prompt_ids.size(1)
            completion_ids = prompt_completion_ids[:, prompt_length:]

            is_eos = completion_ids == self.eos_token_id
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
            completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
            prompt_ids = [p[m].tolist() for p, m in zip(prompt_ids, prompt_mask.bool(), strict=True)]
            completion_ids = [
                c[m].tolist() for c, m in zip(completion_ids, completion_mask.bool(), strict=True)
            ]
            logprobs = None
            extra_fields = {}

        return prompt_ids, completion_ids, logprobs, extra_fields


def start_event_loop_in_daemon(
    name: str | None = None,
) -> tuple[threading.Thread, asyncio.AbstractEventLoop, threading.Event]:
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
    if loop is None or thread is None:
        return
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
