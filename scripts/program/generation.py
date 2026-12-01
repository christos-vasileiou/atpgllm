"""vLLM generation for program prompts: ``generate(prompts, n) -> [[text] * n]``.

``model`` is an SFT or GDPO adapter directory (adapter_config.json inside),
served merged in bf16 when the export works and with LoRA otherwise, or a base
model id or path (zero shot baselines, teacher gate).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
for sub in ('scripts/eval', 'scripts/star'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def load_hf_generator(model, *, max_tokens=1024, temperature=0.0, top_p=1.0, seed=1729, device='cpu'):
    """Hugging Face generation with the same interface (debugging, CPU smoke runs).

    An adapter directory is loaded with PEFT on its base model. Requests are run
    one at a time with seed + running index, as in :func:`load_generator`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = Path(model)
    adapter = (path / 'adapter_config.json').is_file()
    base = json.loads((path / 'adapter_config.json').read_text())['base_model_name_or_path'] if adapter else str(model)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    net = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32 if device == 'cpu' else torch.bfloat16,
                                               trust_remote_code=True).to(device)
    if adapter:
        from peft import PeftModel
        net = PeftModel.from_pretrained(net, str(path)).to(device)
    net.eval()
    calls = [0]

    def generate(prompts, n=1):
        out = []
        for i, prompt in enumerate(prompts):
            ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(device)
            texts = []
            for k in range(n):
                torch.manual_seed(seed + calls[0] + i * n + k)
                with torch.no_grad():
                    gen = net.generate(**ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                       temperature=temperature if temperature > 0 else None,
                                       top_p=top_p if temperature > 0 else None,
                                       pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                text = tokenizer.decode(gen[0, ids['input_ids'].shape[1]:], skip_special_tokens=True)
                texts.append(text.split('</tool_call>')[0] + '</tool_call>' if '</tool_call>' in text else text)
            out.append(texts)
        calls[0] += len(prompts) * n
        return out

    return generate, tokenizer, {'model': str(model), 'base': base, 'serving': f'hf_{device}',
                                 'temperature': temperature, 'max_tokens': max_tokens, 'seed': seed}


def load_generator(model, *, max_model_len=32768, max_tokens=16384, temperature=0.0, top_p=1.0, seed=1729,
                   tp_size=1, gpu_memory_utilization=0.9, merge=True, backend='vllm', skip_special_tokens=True):
    if backend == 'hf':
        return load_hf_generator(model, max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed,
                                 device='cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from rationalize import local_model

    path = Path(model)
    lora, serving = None, 'base'
    if (path / 'adapter_config.json').is_file():
        base = local_model(json.loads((path / 'adapter_config.json').read_text())['base_model_name_or_path'])
        serving = 'lora'
        weights = base
        if merge:
            try:
                from evaluate_model import resolve_merged_bf16_dir
                weights, serving = str(resolve_merged_bf16_dir(path.resolve())), 'merged_bf16'
            except Exception as exc:  # the export runs in its own CUDA subprocess
                print(f'[program] merged export failed ({exc}); serving with LoRA', flush=True)
        if serving == 'lora':
            rank = json.loads((path / 'adapter_config.json').read_text()).get('r', 8)
            llm = LLM(model=base, tensor_parallel_size=tp_size, enable_lora=True, max_lora_rank=rank,
                      gpu_memory_utilization=gpu_memory_utilization, dtype='bfloat16',
                      max_model_len=max_model_len, trust_remote_code=True, seed=seed)
            lora = LoRARequest('active_adapter', 1, str(path.resolve()))
        else:
            llm = LLM(model=weights, tokenizer=base, tensor_parallel_size=tp_size,
                      gpu_memory_utilization=gpu_memory_utilization, dtype='bfloat16',
                      max_model_len=max_model_len, trust_remote_code=True, seed=seed)
    else:
        base = local_model(model)
        llm = LLM(model=base, tensor_parallel_size=tp_size, gpu_memory_utilization=gpu_memory_utilization,
                  dtype='bfloat16', max_model_len=max_model_len, trust_remote_code=True, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)

    calls = [0]  # requests served so far: every request gets its own seed

    def generate(prompts, n=1):
        """Each request is seeded with seed + its running index, so k identical
        prompts (k samples of one start state) give k different completions,
        and a rerun with the same seed repeats them."""
        stop_ids = [t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None]
        ids = [{'prompt_token_ids': tokenizer.encode(p, add_special_tokens=False)} for p in prompts]
        too_long = [len(x['prompt_token_ids']) + 1 >= max_model_len for x in ids]
        keep, params = [], []
        for i, (x, long) in enumerate(zip(ids, too_long)):
            if long:
                continue
            keep.append(x)
            params.append(SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                                         seed=seed + calls[0] + i, stop=['</tool_call>'],
                                         include_stop_str_in_output=True, stop_token_ids=stop_ids,
                                         skip_special_tokens=skip_special_tokens))
        calls[0] += len(prompts)
        outputs = iter(llm.generate(keep, sampling_params=params, lora_request=lora, use_tqdm=False) if keep else [])
        return [[''] * n if long else [o.text for o in next(outputs).outputs] for long in too_long]

    return generate, tokenizer, {'model': str(model), 'base': base, 'serving': serving,
                                 'temperature': temperature, 'top_p': top_p, 'max_tokens': max_tokens,
                                 'max_model_len': max_model_len, 'seed': seed}
