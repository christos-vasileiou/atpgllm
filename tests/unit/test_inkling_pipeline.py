"""Unit tests for Inkling2Loop + ChatML dual-protocol parsing, async tools, rewards, and dual-adapter LoRA sync."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from atpgllm.llm.reward_funcs import (
    Trajectory,
    _reasoned,
    _thinking_closed,
    _tool_calls_in,
    extract_json_tool_response_and_convert_to_df,
)
from atpgllm.training.dual_adapter_grpo_trainer import (
    POLICY_ADAPTER_NAME,
    REFERENCE_ADAPTER_NAME,
    export_combined_dual_adapter,
)
from atpgllm.training.model_utils import patch_chat_template_for_assistant_mask
from atpgllm.training.revert_template import (
    INKLING_END_SAMPLING,
    adapt_messages_for_template,
    count_tool_call_openings,
    decode_skip_special_tokens,
    find_tool_call_spans,
    get_generation_prompt_suffix,
    is_inkling_template,
    parse_tool_call,
    revert_assistant_completion,
    revert_chat_template,
    revert_generation_prompt,
    stringify_tool_arguments_for_template,
    tool_stop_strings,
)
from atpgllm.training.reward_function_factory import RewardFunctionFactory
from atpgllm.training.tools import (
    _SIM_MODEL_CACHE,
    fault_simulation_tool_handler,
    simulation_model,
)


_INKLING_TEMPLATE_STUB = (
    '{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", '
    '"system": "<|message_system|>", "tool": "<|message_tool|>"} -%}'
    '{{- "<|content_invoke_tool_json|>" -}}'
    '{%- if message.role == "assistant" -%}{%- generation -%}{{- rendered -}}{%- endgeneration -%}{%- endif -%}'
)

_CHATML_TEMPLATE_STUB = (
    '{%- for message in messages -%}'
    '{{- "<|im_start|>" + message.role + "\\n" + message.content + "<|im_end|>\\n" -}}'
    '{%- endfor -%}'
)

_SAMPLE_NETLIST = (
    "module c_and ( a, b, y );\n"
    "  input a, b;\n"
    "  output y;\n"
    "  AND2x2_ASAP7_75t_R U1 ( .A(a), .B(b), .Y(y) );\n"
    "endmodule\n"
)


class _DummyTok:
    def __init__(self, chat_template: str):
        self.chat_template = chat_template


def test_inkling_and_chatml_tool_call_parsing():
    chatml_call = (
        '<think>Drive a=1, b=1 to excite sa0 y.</think>\n'
        '<tool_call>\n{"name": "fault_simulation_tool", "arguments": {"input_vector": {"a": 1, "b": 1}, '
        '"output_vector": {"y": 1}, "fault": "sa0 y", "doc_id": "abc123"}}\n</tool_call>'
    )
    inkling_call = (
        '<|message_model|><|content_thinking|>Drive a=1, b=1 to excite sa0 y.<|end_message|>'
        '<|message_model|><|content_invoke_tool_json|>'
        '{"name":"fault_simulation_tool","args":{"doc_id":"abc123","fault":"sa0 y",'
        '"input_vector":{"a":1,"b":1},"output_vector":{"y":1}}}<|end_message|>'
        '<|content_model_end_sampling|>'
    )

    p_chatml = parse_tool_call(chatml_call)
    p_inkling = parse_tool_call(inkling_call)
    assert p_chatml == p_inkling
    assert p_inkling["name"] == "fault_simulation_tool"
    assert p_inkling["arguments"]["input_vector"] == {"a": 1, "b": 1}

    assert len(find_tool_call_spans(chatml_call)) == 1
    assert len(find_tool_call_spans(inkling_call)) == 1
    assert count_tool_call_openings(chatml_call) == 1
    assert count_tool_call_openings(inkling_call) == 1


def test_inkling_round_trip_revert_and_special_tokens():
    tok = _DummyTok(_INKLING_TEMPLATE_STUB)
    assert is_inkling_template(tok)
    assert decode_skip_special_tokens(tok) is False
    assert INKLING_END_SAMPLING in tool_stop_strings(tok)
    assert get_generation_prompt_suffix(tok) == ""
    assert patch_chat_template_for_assistant_mask(tok) is False

    chatml_tok = _DummyTok(_CHATML_TEMPLATE_STUB)
    assert not is_inkling_template(chatml_tok)
    assert decode_skip_special_tokens(chatml_tok) is True
    assert tool_stop_strings(chatml_tok) == ["</tool_call>"]

    rendered = (
        '<|message_system|>tool_declare<|content_xml|>[{"name":"fault_simulation_tool"}]<|end_message|>'
        '<|message_system|><|content_text|>You are an ATPG assistant.<|end_message|>'
        '<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>'
        '<|message_user|><|content_text|>Find a vector for sa0 y.<|end_message|>'
        '<|message_model|><|content_thinking|>Set a=1, b=1.<|end_message|>'
        '<|message_model|><|content_invoke_tool_json|>'
        '{"name":"fault_simulation_tool","args":{"doc_id":"d1","fault":"sa0 y",'
        '"input_vector":{"a":1,"b":1},"output_vector":{"y":1}}}<|end_message|>'
        '<|content_model_end_sampling|>'
        '<|message_tool|>fault_simulation_tool<|content_text|>{"Good Machine":{"y":1},"Bad Machine":{"y":0}}<|end_message|>'
        '<|message_model|><|content_thinking|>Primary output y differs.<|end_message|>'
        '<|message_model|><|content_text|>To sum up:\nINPUT_VECTOR: "a:1, b:1"\nEXPECTED_OUTPUT: "y:1"\nDETECTED_FAULTS: "sa0 y"<|end_message|>'
        '<|content_model_end_sampling|>'
    )
    msgs = revert_generation_prompt(rendered, tokenizer=tok)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[0]["content"] == "You are an ATPG assistant."
    assert msgs[2]["reasoning_content"] == "Set a=1, b=1."
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "fault_simulation_tool"
    assert isinstance(msgs[2]["tool_calls"][0]["function"]["arguments"], dict)
    assert msgs[3]["name"] == "fault_simulation_tool"
    assert msgs[4]["reasoning_content"] == "Primary output y differs."
    assert 'INPUT_VECTOR: "a:1, b:1"' in msgs[4]["content"]

    single = revert_assistant_completion(
        '<|message_model|><|content_thinking|>step 1<|end_message|>'
        '<|message_model|><|content_invoke_tool_json|>{"name":"fault_simulation_tool","args":{"fault":"sa0 y"}}<|end_message|>'
        '<|content_model_end_sampling|>',
        tokenizer=tok,
    )
    assert len(single) == 1
    assert single[0]["reasoning_content"] == "step 1"
    assert single[0]["tool_calls"][0]["function"]["arguments"] == {"fault": "sa0 y"}


def test_adapt_and_stringify_respects_both_protocols():
    base = [
        {"role": "user", "content": "test"},
        {
            "role": "assistant",
            "content": "<think>Analyze cone</think>\n\n",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "fault_simulation_tool",
                        "arguments": {"fault": "sa0 y"},
                    },
                }
            ],
        },
    ]

    ink_msgs = copy.deepcopy(base)
    stringify_tool_arguments_for_template(ink_msgs, _INKLING_TEMPLATE_STUB)
    assert ink_msgs[1]["reasoning_content"] == "Analyze cone"
    assert ink_msgs[1]["content"] == ""
    assert isinstance(ink_msgs[1]["tool_calls"][0]["function"]["arguments"], dict)

    # String arguments must also be parsed back to dict for Inkling
    ink_str_args = copy.deepcopy(base)
    ink_str_args[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"fault": "sa0 y"})
    adapt_messages_for_template(ink_str_args, _INKLING_TEMPLATE_STUB)
    assert ink_str_args[1]["tool_calls"][0]["function"]["arguments"] == {"fault": "sa0 y"}

    # ChatML keeps <think> in content and stringifies arguments
    chatml_msgs = copy.deepcopy(base)
    stringify_tool_arguments_for_template(chatml_msgs, _CHATML_TEMPLATE_STUB)
    assert "reasoning_content" not in chatml_msgs[1]
    assert chatml_msgs[1]["content"].startswith("<think>")
    assert isinstance(chatml_msgs[1]["tool_calls"][0]["function"]["arguments"], str)


def test_reward_funcs_and_factory_dual_protocol_and_async():
    sim_json = json.dumps({"Good Machine": {"a": 1, "b": 1, "y": 1}, "Bad Machine": {"a": 1, "b": 1, "y": 0}})

    chatml_completion = (
        '<think>Set a=1, b=1 to excite sa0 y.</think>\n'
        '<tool_call>{"name":"fault_simulation_tool","arguments":{"input_vector":{"a":1,"b":1},'
        '"output_vector":{"y":1},"fault":"sa0 y","doc_id":"doc_and_1"}}</tool_call>\n'
        f'<tool_response>\n{sim_json}\n</tool_response>\n'
        '<think>Good y=1, Bad y=0, so sa0 y is detected.</think>\n'
        'To sum up:\nINPUT_VECTOR: "a:1, b:1"\nEXPECTED_OUTPUT: "y:1"\nDETECTED_FAULTS: "sa0 y"'
    )
    inkling_completion = (
        '<|message_model|><|content_thinking|>Set a=1, b=1 to excite sa0 y.<|end_message|>'
        '<|message_model|><|content_invoke_tool_json|>{"name":"fault_simulation_tool","args":'
        '{"input_vector":{"a":1,"b":1},"output_vector":{"y":1},"fault":"sa0 y","doc_id":"doc_and_1"}}<|end_message|>'
        '<|content_model_end_sampling|>'
        f'<|message_tool|>fault_simulation_tool<|content_text|>{sim_json}<|end_message|>'
        '<|message_model|><|content_thinking|>Good y=1, Bad y=0, so sa0 y is detected.<|end_message|>'
        '<|message_model|><|content_text|>To sum up:\nINPUT_VECTOR: "a:1, b:1"\nEXPECTED_OUTPUT: "y:1"\nDETECTED_FAULTS: "sa0 y"<|end_message|>'
        '<|content_model_end_sampling|>'
    )

    for text in (chatml_completion, inkling_completion):
        df = extract_json_tool_response_and_convert_to_df(text)
        assert df is not None and int(df.loc["y", "Good Machine"]) == 1
        traj = Trajectory.from_text(text)
        assert len(traj.calls) == 1
        assert traj.calls[0]["arguments"]["fault"] == "sa0 y"
        assert _reasoned(traj.turns[0], opened_by_template=False)
        assert _thinking_closed(traj.turns[0], opened_by_template=False)
        assert len(_tool_calls_in(traj.turns[0])) == 1
        assert _reasoned(traj.final_turn, opened_by_template=False)

    prompt = (
        "Generate a test pattern for sa0 y.\n"
        + repr({"doc_id": "doc_and_1", "netlist": _SAMPLE_NETLIST})
    )
    factory = RewardFunctionFactory()
    sync_fn = factory.create_reward_function(return_component_dicts=True, async_mode=False)
    async_fn = factory.create_reward_function(return_component_dicts=True, async_mode=True)

    assert asyncio.iscoroutinefunction(async_fn)
    assert async_fn.gdpo_objective_keys == sync_fn.gdpo_objective_keys
    assert async_fn.gdpo_objective_weights == sync_fn.gdpo_objective_weights

    netlist_payload = {"doc_id": "doc_and_1", "netlist": _SAMPLE_NETLIST}
    sync_out = sync_fn(
        prompts=[prompt, prompt],
        completions=[chatml_completion, inkling_completion],
        netlist=[netlist_payload, netlist_payload],
        fault=["sa0 y", "sa0 y"],
    )
    async_out = asyncio.run(
        async_fn(
            prompts=[prompt, prompt],
            completions=[chatml_completion, inkling_completion],
            netlist=[netlist_payload, netlist_payload],
            fault=["sa0 y", "sa0 y"],
        )
    )
    for key in sync_fn.gdpo_objective_keys:
        assert sync_out[0][key] == pytest.approx(sync_out[1][key], abs=1e-6), f"Mismatch on {key}"
        assert async_out[1][key] == pytest.approx(sync_out[1][key], abs=1e-6), f"Async mismatch on {key}"
        assert sync_out[1][key] > 0.0, f"Expected positive reward on {key}"


def test_async_fault_sim_handler_and_model_cache():
    _SIM_MODEL_CACHE.clear()
    first = simulation_model(_SAMPLE_NETLIST)
    second = simulation_model(_SAMPLE_NETLIST)
    assert first is second

    async def _run_batch():
        coros = [
            fault_simulation_tool_handler(
                input_vector={"a": 1, "b": 1},
                output_vector={"y": 1},
                fault="sa0 y",
                doc_id="doc_and_1",
                netlist=_SAMPLE_NETLIST,
                expected_doc_id="doc_and_1",
                expected_fault="sa0 y",
            )
            for _ in range(8)
        ]
        return await asyncio.gather(*coros)

    results = asyncio.run(_run_batch())
    assert len(results) == 8
    for res in results:
        parsed = json.loads(res)
        assert parsed["Good Machine"]["y"] == 1
        assert parsed["Bad Machine"]["y"] == 0


def test_export_combined_dual_adapter_exact_equivalence(tmp_path: Path):
    torch.manual_seed(0)

    class _ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(16, 16, bias=False)
            self.o_proj = torch.nn.Linear(16, 16, bias=False)

        def forward(self, x):
            return self.o_proj(self.q_proj(x))

    base = _ToyModel().to(torch.bfloat16)
    base_copy = copy.deepcopy(base)

    ref_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "o_proj"], lora_dropout=0.0)
    pol_cfg = LoraConfig(r=8, lora_alpha=32, target_modules=["q_proj", "o_proj"], lora_dropout=0.0)

    peft_model = get_peft_model(base, ref_cfg, adapter_name=REFERENCE_ADAPTER_NAME)
    peft_model.add_adapter(POLICY_ADAPTER_NAME, pol_cfg)
    peft_model.base_model.set_adapter([REFERENCE_ADAPTER_NAME, POLICY_ADAPTER_NAME])

    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.copy_(torch.randn_like(param) * 0.1)

    x = torch.randn(2, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        stacked_out = peft_model(x)

    out_dir = tmp_path / "combined_lora"
    meta = export_combined_dual_adapter(
        peft_model,
        out_dir,
        adapter_names=[REFERENCE_ADAPTER_NAME, POLICY_ADAPTER_NAME],
    )
    assert meta["r"] == 12
    assert (out_dir / "adapter_model.safetensors").exists()
    assert (out_dir / "adapter_config.json").exists()

    reloaded = PeftModel.from_pretrained(base_copy, str(out_dir))
    with torch.no_grad():
        combined_out = reloaded(x)

    max_diff = (stacked_out - combined_out).abs().max().item()
    assert max_diff < 5e-3, f"Expected exact match, got max_diff={max_diff}"
