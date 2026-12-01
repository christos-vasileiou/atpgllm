# CPU smoke run of the program task (no GPU, no vLLM)

Run from the libatpgllm root, paired with the data_preprocessing branch, on a host with TetraMAX.
`DS` is a small program dataset (for example `program_dataset.py build --only 1001_mux`, then `assemble`):

    export DATA_PREPROCESSING_ROOT=../data_preprocessing_test-program PYTHONPATH=$PWD
    export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12
    python scripts/program/smoke/sft_cpu.py $DS out/adapter 40                  # SFT through format_dataset_for_training
    python scripts/program/evaluate_program.py model --backend hf --model out/adapter --dataset $DS \
        --split train --rounds 2 --samples 1 --temperature 0 --max_tokens 900 --checks --out out/eval
    python scripts/program/rft_round.py --backend hf --model out/adapter --dataset $DS --out out/rft/data \
        --circuits 1 --rounds 2 --self_samples 1 --temperature 0 --max_tokens 900
    python scripts/program/build_phase_dataset.py --base $DS --states out/rft/data/states.jsonl --out out/phase
    TMAX_REWARD_PROFILE=program FAULT_SIM_BACKEND=tetramax \
        python scripts/program/smoke/grpo_cpu.py out/phase out/adapter out/grpo   # one GDPO step, repo trainer

The model is Qwen2.5-0.5B-Instruct. It proves the wiring, not the method: such a small model
reproduces a memorized program greedily but loops when sampled.
