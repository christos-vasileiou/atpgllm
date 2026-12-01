"""One CPU GDPO step: ToolCallingGRPOTrainer + ProgramReward (TetraMAX) on program prompts."""
import sys, os, json
from pathlib import Path
import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel
from trl import GRPOConfig
from atpgllm.training.dataset_utils import format_grpo_record
from atpgllm.training.tool_calling_grpo_trainer import ToolCallingGRPOTrainer
from atpgllm.program.reward import ProgramReward
data, adapter, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
base = snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_files_only=True)
tok = AutoTokenizer.from_pretrained(base)
rows = [r for f in sorted((data / 'train').glob('*.parquet')) for r in pq.read_table(f).to_pylist()]
rows = [r for r in rows if r['row_kind'] in ('direct', 'state')][:2]
examples = [format_grpo_record(dict(r), tok, True) for r in rows]
keep = ['prompt', 'doc_id', 'netlist', 'inputs', 'outputs', 'module_name', 'round', 'c_sa_before', 'c_tf_before',
        'system_content', 'user_content', 'circuit_id', 'program_before', 'row_kind', 'program_after']
ds = Dataset.from_list([{k: (e.get(k) if e.get(k) is not None else ('' if k not in ('round', 'c_sa_before', 'c_tf_before') else 0))
                         for k in keep} for e in examples])
import torch; print('dtype check later'); print('prompts', len(ds), [r['row_kind'] for r in rows])
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype='float32'), adapter).merge_and_unload()
reward = ProgramReward(str(data), push_dir=Path(out) / 'pushed_states')
_call = reward.__call__
def dump(prompts, completions, **cols):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'completions.json').write_text(json.dumps({'prompts': [str(p)[-300:] for p in prompts], 'completions': [str(c) for c in completions]}))
    return _call(prompts, completions, **cols)
class Wrapped:
    __name__ = 'program_reward'
    gdpo_objective_keys, gdpo_objective_weights = reward.gdpo_objective_keys, reward.gdpo_objective_weights
    def __call__(self, *a, **k): return dump(*a, **k)
reward_w = Wrapped()
print('gdpo objectives', reward.gdpo_objective_keys, reward.gdpo_objective_weights)
args = GRPOConfig(output_dir=out, use_cpu=True, bf16=False, per_device_train_batch_size=2, gradient_accumulation_steps=1,
                  num_generations=2, max_steps=1, max_completion_length=1000, logging_steps=1, report_to=[],
                  temperature=0.05, beta=0.0, scale_rewards=False, loss_type='dapo', learning_rate=1e-5, save_steps=1,
                  shuffle_dataset=False, generation_kwargs={'do_sample': False})
trainer = ToolCallingGRPOTrainer(model=model, reward_funcs=[reward_w], args=args, train_dataset=ds,
                                 processing_class=tok, tool_functions={}, tools=__import__('atpgllm.program.task', fromlist=['x']).PROGRAM_TOOLS,
                                 peft_config=LoraConfig(r=8, lora_alpha=16, target_modules='all-linear', task_type='CAUSAL_LM'))
print('model dtype', next(model.parameters()).dtype)
trainer.train()
logs = trainer.state.log_history
print(json.dumps({k: v for k, v in logs[0].items() if 'reward' in k or 'loss' in k or 'objective' in k or 'gdpo' in k}, indent=1)[:2500])
print('pushed:', [p.name for p in (Path(out) / 'pushed_states').glob('*')])
