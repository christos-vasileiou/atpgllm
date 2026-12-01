#!/usr/bin/env python
"""Generate from a prompts.jsonl with vLLM only (no atpgllm, no TetraMAX), for hosts like juno.

    python vllm_generate.py --model openai/gpt-oss-120b --prompts prompts.jsonl --out generations.jsonl \
        [--tp_size 1] [--max_model_len 32768] [--max_tokens 24576] [--temperature 0.6] [--seed 0]

Each line of prompts.jsonl is {"key": ..., "prompt": <rendered chat text>}; each output line is
{"key", "prompt", "text"} with special tokens kept, so the gpt-oss channels can be parsed. Request i
is seeded with seed + i, as scripts/program/generation.py does. A rerun skips keys already written.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tp_size', type=int, default=1)
    ap.add_argument('--max_model_len', type=int, default=32768)
    ap.add_argument('--max_tokens', type=int, default=24576)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=64, help='prompts per generate call; output is appended per chunk')
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    items = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    out = Path(args.out)
    done = {json.dumps(json.loads(line)['key']) for line in out.read_text().splitlines() if line.strip()} if out.exists() else set()
    llm = LLM(model=args.model, tensor_parallel_size=args.tp_size, max_model_len=args.max_model_len, seed=args.seed)
    tok = llm.get_tokenizer()
    todo = [(i, it) for i, it in enumerate(items) if json.dumps(it['key']) not in done]
    print(f'[vllm_generate] {len(todo)} of {len(items)} prompts to generate', flush=True)
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start:start + args.chunk]
        ids = [{'prompt_token_ids': tok.encode(it['prompt'], add_special_tokens=False)} for _, it in chunk]
        params = [SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed + i,
                                 skip_special_tokens=False) for i, _ in chunk]
        results = llm.generate(ids, sampling_params=params, use_tqdm=False)
        with out.open('a') as f:
            for (_, it), r in zip(chunk, results):
                f.write(json.dumps({'key': it['key'], 'prompt': it['prompt'], 'text': r.outputs[0].text}) + '\n')
        print(f'[vllm_generate] {min(start + args.chunk, len(todo))}/{len(todo)}', flush=True)


if __name__ == '__main__':
    main()
