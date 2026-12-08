#!/usr/bin/env python
"""Rejection sampling fine tuning rounds with STaR rationalization, then GDPO.

    python scripts/rft/run_rft.py --plan scripts/rft/configs/rft_v4_a100.json

Each round r samples the current model on fresh train faults, keeps what
TetraMAX verifies, fine tunes, and evaluates:

1. ``select``: ``per_level`` problems per difficulty level, none of them
   sampled by an earlier round.
2. ``generate``: ``num_samples`` unhinted attempts per problem on every GPU
   (``rationalize.py --escalate``). Problems all of them fail get hinted
   attempts, the least revealing hint (path) first, then partial. With
   ``sample.max_hours`` the problems go in chunks of ``batch_problems`` and
   no chunk starts after that many hours, so ``per_level`` is an upper bound.
3. ``build``: per problem, unhinted successes when there are any, otherwise
   rationalizations with the hint removed (``build_sft.py``).
4. ``sft``: ``epochs`` passes over those examples as ``extra_fraction`` of an
   SFT stream whose other part is unseen ordinary v4 rows, starting from the
   previous round's checkpoint.
5. ``eval``: greedy detection on the GDPO fixed evaluation (72 faults) and
   on a stratified validation set, scored the same way for every round.

Rounds stop at ``rounds``, when the validation score has not risen above the
best earlier score for ``patience`` consecutive rounds, or when the next round would
end after ``deadline_hours`` (measured from the first launch). Each round
continues from the previous one, whatever its score. GDPO then starts from the
best checkpoint (round 0 is the starting SFT checkpoint) and runs to the end
of its config.

Every stage writes a marker when it finishes, so a rerun (after a reboot or a
crash) skips finished stages and continues an interrupted one where it
stopped. A stage that fails ``max_failures`` times halts the driver.
``scripts/rft/watchdog.sh`` reruns it from cron. The plan is copied to
``<run_dir>/plan.json`` at the first launch, and that copy is read before
every stage, so it can be edited while the run goes on.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
VLLM_PYTHON = (
    str(Path(os.environ["VLLM_PYTHON_VENV"]) / "bin" / "python")
    if os.environ.get("VLLM_PYTHON_VENV")
    else PYTHON
)
TERMINATING = False
CHILD = None


class Halt(Exception):
    """A stage failed too often; the watchdog must not restart the driver."""


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message):
    print(f"[rft {now()}] {message}", flush=True)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


class Run:
    def __init__(self, plan_path, run_dir=None):
        plan = json.loads(Path(plan_path).read_text())
        self.dir = Path(run_dir or plan["run_dir"])
        if not self.dir.is_absolute():
            self.dir = REPO / self.dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        if not (self.dir / "plan.json").exists():
            write_json(self.dir / "plan.json", plan)
        self.state_path = self.dir / "state.json"
        state = read_json(self.state_path, {})
        state.setdefault("started", time.time())
        state.setdefault("failures", {})
        state.setdefault("done", {})
        state.setdefault("durations", {})
        self.state = state
        self.save()

    @property
    def plan(self):
        return read_json(self.dir / "plan.json")

    def save(self):
        write_json(self.state_path, self.state)

    def path(self, *parts):
        return self.dir.joinpath(*parts)

    def stage(self, name, function, *args, **kwargs):
        """Run ``function`` once; skip it when it already finished."""
        if name in self.state["done"]:
            return self.state["done"][name].get("result")
        failures = self.state["failures"].get(name, 0)
        if failures >= self.plan.get("max_failures", 3):
            raise Halt(f"stage {name} failed {failures} times; fix it and reset state.json failures")
        log(f"stage {name} starts (earlier failures: {failures})")
        start = time.time()
        try:
            result = function(*args, **kwargs)
        except Exception as exc:
            if TERMINATING:
                log(f"stage {name} interrupted by shutdown")
                raise SystemExit(143)
            self.state["failures"][name] = failures + 1
            exc.rft_stage_failure = True  # capped here, not as a driver crash
            self.save()
            log(f"stage {name} FAILED: {exc}")
            raise
        self.state["done"][name] = {"at": now(), "seconds": time.time() - start, "result": result}
        self.state["failures"].pop(name, None)
        self.save()
        log(f"stage {name} done in {(time.time() - start) / 3600:.2f} h")
        return result

    def optional(self, name, function, *args, **kwargs):
        """Like :meth:`stage`, but a failure is logged and training goes on.

        For measurements: reporting must never stop or halt a run. A failed
        stage is tried again when the driver next passes it, up to ``max_failures``.
        """
        if name in self.state["done"]:
            return self.state["done"][name].get("result")
        failures = self.state["failures"].get(name, 0)
        if failures >= self.plan.get("max_failures", 3):
            return None
        log(f"stage {name} starts (optional, earlier failures: {failures})")
        start = time.time()
        try:
            result = function(*args, **kwargs)
        except Exception as exc:
            if TERMINATING:
                log(f"stage {name} interrupted by shutdown")
                raise SystemExit(143)
            self.state["failures"][name] = failures + 1
            self.save()
            log(f"stage {name} FAILED, continuing: {exc}")
            return None
        self.state["done"][name] = {"at": now(), "seconds": time.time() - start, "result": result}
        self.state["failures"].pop(name, None)
        self.save()
        log(f"stage {name} done in {(time.time() - start) / 3600:.2f} h")
        return result


def run(cmd, logfile, env=None, cwd=REPO):
    """Run ``cmd`` in its own process group, appending its output to ``logfile``."""
    global CHILD
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(part) for part in cmd]
    with open(logfile, "a") as sink:
        sink.write(f"\n=== {now()} {' '.join(cmd)}\n")
        sink.flush()
        CHILD = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=sink,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        code = CHILD.wait()
        CHILD = None
    if code != 0:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[:4])} ... (log {logfile})")


def on_signal(signum, _):
    global TERMINATING
    TERMINATING = True
    if CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid, signal.SIGTERM)


def wait_for_free_gpus(plan):
    """Block until no compute process holds a planned GPU (another run, a stale server)."""
    gpus = plan["gpus"]
    waited = 0
    while True:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        if not out:
            return
        # A launcher that did not clean up leaves its vLLM server holding the GPUs.
        level = "ERROR, a stale server may hold them: " if waited >= 6 else ""
        log(f"{level}waiting for GPUs {gpus} to be free: {out.splitlines()[:4]}")
        waited += 1
        time.sleep(300)


def gpu_list(plan):
    return ",".join(str(g) for g in plan["gpus"])


# ------------------------------------------------------------------ stages


def selection_args(plan, kind_shares=None):
    """Prompt budget and circuit-kind split shared by every selection (v5 sets both)."""
    extra = []
    if plan["sample"].get("max_prompt_length"):
        extra += ["--max_prompt_length", plan["sample"]["max_prompt_length"]]
    if kind_shares:
        extra += ["--kind_shares", kind_shares]
    return extra


def select_validation(r):
    plan = r.plan
    target = r.path("eval", "val_problems.parquet")
    target.parent.mkdir(exist_ok=True)
    run([PYTHON, "scripts/star/rationalize.py", "--adapter", plan["start_adapter"], "--dataset", plan["dataset"],
         "--split", "validation", "--per_level", plan["eval"]["val_per_level"], "--seed", plan["seed"],
         *selection_args(plan, plan["eval"].get("val_kind_shares")),
         "--select_only", "--write_problems", target, "--out", r.path("eval", "val_select")],
        r.path("logs", "select_validation.log"))
    return str(target)


def inkling_adapter(adapter):
    """True when the adapter's base is an Inkling2 checkpoint, which is served with LoRA, never merged."""
    config = Path(adapter) / "adapter_config.json"
    if not config.is_file():
        return False
    base = json.loads(config.read_text()).get("base_model_name_or_path")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from atpgllm.training.inkling_kernels import is_inkling_checkpoint
    return bool(base) and is_inkling_checkpoint(base)


def merge_export(r, adapter, name):
    if inkling_adapter(adapter):
        log(f"{name}: Inkling base, served with LoRA on the original checkpoint; no merged export")
        return None
    # One export per model before the shards start; four at once would race.
    code = ("import sys; from pathlib import Path; sys.path.insert(0, 'scripts/eval'); "
            "from evaluate_model import resolve_merged_bf16_dir; "
            f"print(resolve_merged_bf16_dir(Path({str(adapter)!r})))")
    wait_for_free_gpus(r.plan)
    run([PYTHON, "-c", code], r.path("logs", f"{name}.log"),
        env={"CUDA_VISIBLE_DEVICES": str(r.plan["gpus"][0]), "PYTHONPATH": str(REPO)})
    return str(Path(adapter).parent / f"{Path(adapter).name}_merged_bf16")


def evaluate(r, adapter, out, *, manifest=None, problems=None, extra=(), profile=None):
    plan = r.plan
    out = Path(out)
    what = ["--manifest", manifest] if manifest else ["--problems_file", problems]
    wait_for_free_gpus(plan)
    run(["bash", "scripts/rft/with_tetramax.sh", PYTHON, "scripts/rft/fanout.py", "--gpus", gpu_list(plan),
         "--log_dir", out / "logs", "--", VLLM_PYTHON, "scripts/rft/evaluate.py", "--adapter", adapter, *what,
         "--out", out, "--shard", "{shard}", "--num_shards", "{num_shards}",
         "--max_tool_rounds", plan["eval"]["max_tool_rounds"],
         *(["--limit", plan["eval"]["limit"]] if plan["eval"].get("limit") else []), *extra],
        r.path("logs", f"eval_{out.parent.name}_{out.name}.log"),
        env={"PYTHONPATH": str(REPO), **({"TMAX_REWARD_PROFILE": profile} if profile else {})})
    run([PYTHON, "scripts/rft/evaluate.py", "--out", out, "--summarize"],
        r.path("logs", f"eval_{out.parent.name}_{out.name}.log"))
    return read_json(out / "metrics.json")


def evaluate_model(r, tag, adapter):
    plan = r.plan
    r.stage(f"{tag}/export", merge_export, r, adapter, f"{tag.replace('/', '_')}_export")
    # The benchmark replaces the old fixed evaluation.
    fixed = (None if plan["eval"].get("bench") else
             r.stage(f"{tag}/eval_fixed", evaluate, r, adapter, r.path(tag, "eval_fixed"),
                     manifest=plan["eval"]["fixed_manifest"]))
    val = r.stage(f"{tag}/eval_val", evaluate, r, adapter, r.path(tag, "eval_val"),
                  problems=str(r.path("eval", "val_problems.parquet")))
    result = {"adapter": str(adapter), "fixed": fixed["all"]["detection"] if fixed else None,
              "val": val["level_mean_detection"],
              "val_by_level": {k: v["detection"] for k, v in val["by_level"].items()}}
    if "kind_level_mean_detection" in val:
        # v5: each kind weighs the same in the score that ranks rounds.
        result["val"] = val["kind_level_mean_detection"]
        result["val_level_mean"] = val["level_mean_detection"]
        result["val_by_kind"] = {k: v["level_mean_detection"] for k, v in val["by_kind"].items()}
    if plan["eval"].get("reading"):
        # Does the model read the tool answer and call again after a miss? Same slots, CPU only.
        try:
            sys.path.insert(0, str(REPO / "scripts" / "retry"))
            from gate_report import scalars
            result["reading"] = scalars(r.path(tag, "eval_val"), int(plan["eval"]["max_tool_rounds"]))
        except Exception as exc:  # a report failure never stops the rounds
            log(f"{tag}: reading metrics failed: {exc!r}")
    return result


def run_benchmark(r, adapter, out):
    """Direct sampling on the frozen benchmark manifest, on every GPU."""
    bench = r.plan["eval"]["bench"]
    metrics = evaluate(r, adapter, out, manifest=bench["manifest"], profile=bench.get("reward_profile"),
                       extra=["--num_samples", bench.get("num_samples", 16),
                              "--temperature", bench.get("temperature", 0.7), "--top_p", bench.get("top_p", 0.95),
                              "--max_tool_rounds", bench.get("max_tool_rounds", 5),
                              "--max_generated_tokens", bench.get("max_generated_tokens", 16384),
                              "--batch_problems", bench.get("batch_problems", 16)])
    result = {"robust": metrics["all"]["detection"], "level_mean": metrics["level_mean_detection"]}
    if "kind_level_mean_detection" in metrics:
        result["kind_level_mean"] = metrics["kind_level_mean_detection"]
        result["by_kind"] = {k: v["level_mean_detection"] for k, v in metrics["by_kind"].items()}
    return result


def write_report(r, tag, directory):
    """Tables and figures of one benchmark, read by the W&B mirror. CPU only."""
    bench = r.plan["eval"]["bench"]
    run([PYTHON, "scripts/rft/report_eval.py", "--run_dir", r.dir, "--tag", tag, "--eval_dir", directory,
         "--reference", str(bench["manifest"]) + ".reference.json"],
        r.path("logs", f"report_{tag.replace('/', '_')}.log"),
        env={"PYTHONPATH": str(REPO), "FAULT_SIM_BACKEND": "fast"})
    return True


def benchmark_model(r, tag, adapter, directory, report_tag):
    """The benchmark and its report; failures are logged and never stop training."""
    result = r.optional(f"{tag}/bench", run_benchmark, r, adapter, directory)
    if result:
        r.optional(f"{tag}/report", write_report, r, report_tag, directory)
    return result


def rank_key(result):
    """Validation score, then the benchmark, which rounds before it do not have."""
    return (result["val"], result.get("robust") or 0.0)


def attempted_problems(r, n):
    """Write the problems finished round ``n`` sampled, for ``--exclude_problems``.

    A time-boxed round samples only part of its selection; the rest stays
    available to later rounds, since the hard levels hold few problems.
    """
    target = r.path(f"round_{n}", "attempted.parquet")
    if not target.exists() and not r.path(f"round_{n}").is_dir():
        # A round directory removed to free disk takes its sampled problems
        # with it, so those problems become eligible again.
        log(f"round_{n} is gone; its sampled problems are not excluded")
        return None
    if not target.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq
        keys = set()
        for path in r.path(f"round_{n}", "gen").glob("slots*.jsonl"):
            with open(path) as handle:
                keys.update(tuple(json.loads(line)["problem"]) for line in handle if line.endswith("\n"))
        keys = sorted(keys)
        table = pa.table({"netlist_id": pa.array([k[0] for k in keys], pa.string()),
                          "fault": pa.array([k[1] for k in keys], pa.string())})
        tmp = target.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp)
        os.replace(tmp, target)
    return str(target)


def select_round(r, n):
    plan = r.plan
    target = r.path(f"round_{n}", "problems.parquet")
    target.parent.mkdir(exist_ok=True)
    earlier = [p for p in (attempted_problems(r, i) for i in range(1, n)) if p]
    # Problems an earlier phase of the schedule sampled (run_schedule.py fills this in).
    earlier += [p for p in plan.get("exclude_problems", []) if Path(p).exists()]
    run([PYTHON, "scripts/star/rationalize.py", "--adapter", plan["start_adapter"], "--dataset", plan["dataset"],
         "--per_level", plan["per_level"], "--seed", plan["seed"] + n, "--select_only",
         *selection_args(plan, plan.get("kind_shares")),
         "--write_problems", target, "--exclude_problems", ",".join(earlier),
         "--hint_modes", plan["sample"]["hint_modes"], "--out", r.path(f"round_{n}", "gen")],
        r.path("logs", f"round_{n}_select.log"))
    return str(target)


def generate(r, n, adapter):
    plan, sample = r.plan, r.plan["sample"]
    out = r.path(f"round_{n}", "gen")
    wait_for_free_gpus(plan)
    # The deadline is fixed when the stage first starts, so a restart keeps it.
    deadline = []
    if sample.get("max_hours"):
        at = r.state.setdefault("generate_deadline", {}).setdefault(str(n), time.time() + sample["max_hours"] * 3600)
        r.save()
        deadline = ["--chunk_problems", sample["batch_problems"], "--deadline", at]
    run(["bash", "scripts/rft/with_tetramax.sh", PYTHON, "scripts/rft/fanout.py", "--gpus", gpu_list(plan),
         "--log_dir", out / "logs", "--", VLLM_PYTHON, "scripts/star/rationalize.py", "--adapter", adapter,
         "--dataset", plan["dataset"], "--problems_file", r.path(f"round_{n}", "problems.parquet"),
         "--hint_modes", sample["hint_modes"], "--escalate", "--num_samples", sample["num_samples"],
         "--seed", plan["seed"] + n, "--temperature", sample["temperature"],
         "--max_tool_rounds", sample["max_tool_rounds"], "--max_model_len", sample["max_model_len"],
         "--max_generated_tokens", sample["max_generated_tokens"], *selection_args(plan),
         "--batch_problems", sample["batch_problems"], "--out", out, *deadline,
         "--shard", "{shard}", "--num_shards", "{num_shards}"],
        r.path("logs", f"round_{n}_generate.log"), env={"PYTHONPATH": str(REPO)})
    return str(out)


def build(r, n):
    plan = r.plan
    out = r.path(f"round_{n}", "gen")
    run([PYTHON, "scripts/star/build_sft.py", out, "--max_per_problem", plan["build"]["max_per_problem"],
         "--max_model_len", plan["sft"]["max_model_len"]], r.path("logs", f"round_{n}_build.log"),
        env={"PYTHONPATH": str(REPO)})
    report = read_json(out / "report.json")
    if report["sft_examples"] < plan["build"].get("min_examples", 1):
        raise RuntimeError(f"only {report['sft_examples']} SFT examples")
    summary = {"sft_examples": report["sft_examples"], "by_level_and_mode": report["sft_examples_by_level_and_mode"],
               "by_kind": report.get("sft_examples_by_kind"),
               "dropped_over_max_model_len_by_kind": report.get("dropped_over_max_model_len_by_kind")}
    if plan["build"].get("retry"):
        summary["retry"] = build_retry(r, n, plan["build"]["retry"])
        summary["sft_examples"] = summary["retry"]["examples"]
    return summary


def build_retry(r, n, retry):
    """Retry examples from this round's own failed calls, mixed into sft.jsonl.

    scripts/retry/build_retry_sft.py takes the round's unhinted one-call
    failures, finds fewest-flip repairs, simulates every call again through
    GDPO's tool handler and writes conversations that read each answer and call
    again until one detects (the failed call masked from the loss). The kept
    single-call rows are rewritten without the two stock lines. sft.jsonl then
    holds both; build_sft's own file stays as sft_single.jsonl.

    With ``stops_per_level`` the round also gets honest stops (stops.jsonl):
    trajectories that used every allowed call without a detection, ending in
    NOT_DETECTED. None found is a warning, not a failure: the round's policy may
    rarely spend all its calls.
    """
    out = r.path(f"round_{n}", "gen")
    single = out / "sft_single.jsonl"
    if not single.exists():
        shutil.copyfile(out / "sft.jsonl", single)
    target = out / "retry"
    stops_per_level = int(retry.get("stops_per_level", 0))
    # Count tokens with the round's own base model, as build_sft does (the builder's default is Granite).
    base_model = read_json(out / "run.json")["base_model"]
    run(["bash", "scripts/rft/with_tetramax.sh", PYTHON, "scripts/retry/build_retry_sft.py",
         "--slots", str(out / "slots*.jsonl"), "--kept", str(single), "--out", str(target),
         "--tokenizer", base_model,
         "--per_level", retry.get("per_level", 600), "--max_per_problem", retry.get("max_per_problem", 2),
         "--max_steps", retry.get("max_steps", 4), "--max_model_len", r.plan["sft"]["max_model_len"],
         "--max_calls", r.plan["sample"].get("max_tool_rounds", 8),
         "--stops_per_level", stops_per_level,
         "--workers", retry.get("workers", 30), "--tool_workers", retry.get("tool_workers", 16)],
        r.path("logs", f"round_{n}_retry.log"), env={"PYTHONPATH": str(REPO)})
    report = read_json(target / "report.json")
    examples = 0
    names = ["kept_grounded.jsonl", "retry.jsonl"] + (["stops.jsonl"] if stops_per_level else [])
    with open(out / "sft.jsonl", "w") as sink:
        for name in names:
            if not (target / name).exists():
                continue
            for line in open(target / name):
                sink.write(line)
                examples += 1
    stops = (report.get("stops") or {}).get("examples", 0)
    if stops_per_level and not stops:
        print(f"[round {n}] WARNING: no honest stop examples (stops asked {stops_per_level} per level): "
              f"{(report.get('stops') or {}).get('selection')}", flush=True)
    return {"examples": examples, "retry_examples": report["retry_examples"],
            "kept_grounded": (report.get("kept") or {}).get("examples"), "steps": report.get("steps"),
            "search": report.get("search"), "confirm": report.get("confirm"),
            "stop_examples": stops, "stops": report.get("stops")}


def sft_steps(plan, examples):
    sft = plan["sft"]
    per_step = sft["gpus"] * sft.get("gradient_accumulation_steps", 256)
    steps = math.ceil(sft["epochs"] * examples / (sft["extra_fraction"] * per_step))
    steps = min(max(steps, sft.get("min_steps", 10)), sft.get("max_steps", 60))
    return int(math.ceil(steps / 10) * 10)  # SFT saves every 10 steps


def complete_checkpoint(directory, step):
    summary = Path(directory) / f"checkpoint-{step}" / "training_state_summary.json"
    return summary.exists() and read_json(summary).get("global_step") == step


def train(r, n, start_adapter, examples):
    plan, sft = r.plan, r.plan["sft"]
    out = r.path(f"round_{n}", "sft")
    steps = r.state.setdefault("sft_steps", {}).setdefault(str(n), sft_steps(plan, examples))
    r.save()
    if complete_checkpoint(out, steps):
        return str(out / f"checkpoint-{steps}")
    has_checkpoint = subprocess.run([PYTHON, "atpgllm/training/checkpoints.py", str(out)], cwd=REPO,
                                    capture_output=True).returncode == 0 if out.exists() else False
    skip = {}
    summary = Path(start_adapter) / "training_state_summary.json"
    if not has_checkpoint and sft.get("skip_from") and not summary.exists():
        # A GDPO policy has no SFT stream offset; continue the earlier phase's stream
        # instead of starting it over (the config reads SKIP_BUFFER_SIZE from the environment).
        offset = read_json(Path(sft["skip_from"]) / "training_state_summary.json", {}).get("cumulative_skip_buffer_size")
        if offset:
            skip = {"SKIP_BUFFER_SIZE": str(int(offset))}
    env = {"OUTPUT_DIR": str(out), "MAX_STEPS": str(steps), **skip,
           "SFT_EXTRA_MESSAGES": str(r.path(f"round_{n}", "gen", "sft.jsonl")),
           "SFT_EXTRA_FRACTION": str(sft["extra_fraction"]), "SFT_LEARNING_RATE": str(sft["learning_rate"]),
           "GRADIENT_ACCUMULATION_STEPS": str(sft.get("gradient_accumulation_steps", 256)),
           "SFT_CIRCUIT_VALIDATION": str(sft.get("circuit_validation", True)),
           "RESUME_FROM": "latest" if has_checkpoint else str(start_adapter),
           "RESUME_TRAINING_STATE": "True" if has_checkpoint else "False"}
    wait_for_free_gpus(plan)
    log(f"round {n} SFT: {examples} examples, {steps} steps, from {env['RESUME_FROM']}")
    run(["bash", "scripts/train/run_training_code.sh", sft["conf"]], r.path("logs", f"round_{n}_sft.log"), env=env)
    if not complete_checkpoint(out, steps):
        raise RuntimeError(f"SFT ended without checkpoint-{steps}")
    return str(out / f"checkpoint-{steps}")


def gdpo(r, adapter):
    plan, g = r.plan, r.plan["gdpo"]
    out = Path(g["output_dir"])
    out = out if out.is_absolute() else REPO / out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "fixed_eval_manifest.json"
    bench = plan["eval"].get("bench")
    if not manifest.exists():
        shutil.copy2(bench["manifest"] if bench else plan["eval"]["fixed_manifest"], manifest)
    every = g.get("eval_every") if bench else None
    while True:
        latest = latest_gdpo_step(out)
        target = None
        if every:
            if latest is not None and latest >= g["max_steps"]:
                break
            target = min(g["max_steps"], ((latest or 0) // every + 1) * every)
        env = {"OUTPUT_DIR": str(out), "RESUME_FROM": "latest" if latest is not None else str(adapter),
               "RESUME_TRAINING_STATE": "True" if latest is not None else "False",
               # Per-phase settings, e.g. GRPO_BUFFER_SEED so phase 2 reads other prompts.
               **{k: str(v) for k, v in g.get("env", {}).items()}}
        if target:
            env["STOP_AFTER_STEP"] = str(target)
        wait_for_free_gpus(plan)
        log(f"GDPO from {env['RESUME_FROM']} into {out}" + (f" until step {target}" if target else ""))
        run(["bash", "scripts/train/run_training_code.sh", g["conf"]], r.path("logs", "gdpo.log"), env=env)
        if not every:
            break
        step = latest_gdpo_step(out)
        if step is None or step < target:
            raise RuntimeError(f"GDPO stopped at step {step}, expected {target}")
        # The launcher has exited, so its GPUs are free for the shards.
        policy = out / f"checkpoint-{step}" / "policy"
        tag = f"gdpo_{step}"
        r.optional(f"{tag}/export", merge_export, r, policy, f"{tag}_export")
        benchmark_model(r, tag, policy, r.path(tag, "eval_bench"), tag)
    return str(out)


def bench_score(result):
    """The benchmark score that ranks GDPO checkpoints: the kind x level mean on v5, else the level mean."""
    return result.get("kind_level_mean", result["level_mean"])


def best_gdpo(r):
    """The best benchmarked GDPO checkpoint that still exists, earliest on ties; None without any.

    Written to ``state["gdpo_best"]`` and ``gdpo_best.json``; the schedule
    (``run_schedule.py``) starts the next RFT phase from its policy.
    """
    g = r.plan["gdpo"]
    out = Path(g["output_dir"])
    out = out if out.is_absolute() else REPO / out
    scored = []
    for name, done in r.state["done"].items():
        if name.startswith("gdpo_") and name.endswith("/bench") and done.get("result"):
            step = int(name.split("/")[0].split("_")[1])
            policy = out / f"checkpoint-{step}" / "policy"
            if policy.is_dir():
                scored.append((-bench_score(done["result"]), step, str(policy), done["result"]))
    if not scored:
        return None
    _, step, policy, result = min(scored)
    best = {"step": step, "policy": policy, "score": bench_score(result), "bench": result}
    r.state["gdpo_best"] = best
    r.save()
    write_json(r.path("gdpo_best.json"), best)
    log(f"best GDPO checkpoint: step {step} (score {best['score']:.3f}) {policy}")
    return best


def latest_gdpo_step(out):
    """The step of the newest complete GDPO checkpoint, or None before the first."""
    found = subprocess.run([PYTHON, "atpgllm/training/checkpoints.py", str(out)], cwd=REPO,
                           capture_output=True, text=True)
    if found.returncode != 0 or not found.stdout.strip():
        return None
    return int(Path(found.stdout.strip().splitlines()[-1]).name.split("-")[1])


def last_trained(r):
    """``(round, adapter)`` of the last round whose SFT finished; ``(None, start adapter)`` before any.

    Read from the finished ``round_<n>/sft`` stages, not from ``results``: a
    round whose job ended between its SFT and its evaluation still trained.
    """
    done = r.state["done"]
    trained = [int(name.split("/")[0].split("_")[1]) for name, value in done.items()
               if name.startswith("round_") and name.endswith("/sft") and value.get("result")]
    if not trained:
        return None, r.plan["start_adapter"]
    n = max(trained)
    return n, done[f"round_{n}/sft"]["result"]


def gdpo_gate(r, n, adapter):
    """GDPO starts only from a round that reads the tool answer and calls again (``gdpo.gate``).

    v4 GDPO 521449 (2026-11-23) sharpened a model that never made a second
    call and stayed flat. ``gate`` maps reading metrics of the start round's
    evaluation (``result["reading"]``, gate_report scalars) to the lowest value
    each must reach, e.g. ``{"retry_after_miss": 0.5, "reading_miss_recall": 0.5}``.
    The round is evaluated first when its job ended before its evaluation. A
    missing metric fails. On a failure the driver records ``gdpo_blocked`` and
    exits 3, so a chained GDPO job ends at once instead of training.
    """
    gate = (r.plan.get("gdpo") or {}).get("gate")
    if not gate:
        return
    results = r.state.setdefault("results", {})
    key = "0" if n is None else str(n)
    if key not in results:
        results[key] = r.stage(f"round_{key}/evaluate", evaluate_model, r, f"round_{key}", adapter)
        r.save()
    reading = results[key].get("reading") or {}
    checks = {name: {"value": reading.get(name), "min": low,
                     "ok": reading.get(name) is not None and reading.get(name) >= low}
              for name, low in gate.items()}
    if all(c["ok"] for c in checks.values()):
        log(f"GDPO gate passed on round {key}: {checks}")
        r.state.pop("gdpo_blocked", None)
        r.save()
        return
    r.state["gdpo_blocked"] = {"round": key, "adapter": str(adapter), "checks": checks, "at": now()}
    r.save()
    log(f"GDPO gate FAILED on round {key}: {checks}; GDPO does not start")
    raise SystemExit(3)


def gdpo_from_last(r):
    """GDPO from the last trained round, for chains that give RFT a fixed number of jobs.

    The first launch ends the rounds and records where GDPO starts
    (``state["gdpo_start"]``); a later launch resumes the GDPO already started.
    """
    start = r.state.get("gdpo_start")
    if not start:
        n, adapter = last_trained(r)
        gdpo_gate(r, n, adapter)
        r.state.setdefault("rounds_stopped", f"{now()} GDPO started after round {n} (--gdpo_from_last)")
        r.state["gdpo_start"] = start = {"round": n, "adapter": adapter, "at": now()}
        r.save()
        if n is None:
            log(f"no RFT round finished its SFT; GDPO starts from the start adapter {adapter}")
        else:
            log(f"GDPO starts from the last trained round {n}: {adapter}")
    r.stage("gdpo", gdpo, r, start["adapter"])
    best_gdpo(r)


def wait_while_held(r):
    """Rounds are over, and GDPO starts only when the plan's ``gdpo.hold`` is cleared."""
    announced = False
    while (r.plan.get("gdpo") or {}).get("hold"):
        if TERMINATING:
            raise SystemExit(143)
        if not announced:
            log("rounds finished; GDPO is on hold until plan.json clears gdpo.hold")
            announced = True
        time.sleep(60)


# ------------------------------------------------------------------ driver


def stalled_rounds(results, n):
    """Consecutive rounds up to ``n`` whose validation score did not rise above the best before them.

    A plateau rule: a round that improves on the round before it but stays at
    or below the best earlier score still counts as stalled.
    """
    # Rounded: equal detection counts can differ in the last float bits across levels.
    best = round(results["0"]["val"], 9)
    stalled = 0
    for k in range(1, n + 1):
        val = round(results[str(k)]["val"], 9)
        if val > best:
            best, stalled = val, 0
        else:
            stalled += 1
    return stalled


def rounds(r):
    plan = r.plan
    r.stage("eval/select_validation", select_validation, r)
    results = r.state.setdefault("results", {})
    results["0"] = r.stage("round_0/evaluate", evaluate_model, r, "round_0", plan["start_adapter"])
    r.save()
    for tag, adapter in plan["eval"].get("references", {}).items():
        r.state.setdefault("references", {})[tag] = r.stage(f"{tag}/evaluate", evaluate_model, r, tag, adapter)
        r.save()
    best = max(results, key=lambda k: rank_key(results[k]))
    for n in range(1, plan["rounds"] + 1):
        if r.state.get("rounds_stopped"):
            break
        if f"round_{n}/evaluate" not in r.state["done"]:
            spent = time.time() - r.state["started"]
            previous = [v for k, v in r.state["durations"].items()]
            estimate = previous[-1] if previous else plan["round_hours_estimate"] * 3600
            if spent + estimate > plan["deadline_hours"] * 3600:
                log(f"round {n} would end after the {plan['deadline_hours']} h deadline; stopping rounds")
                r.state["rounds_stopped"] = f"deadline before round {n}"
                break
        started = r.state.setdefault("round_started", {}).setdefault(str(n), time.time())
        r.save()
        model = results[str(n - 1)]["adapter"]
        r.stage(f"round_{n}/select", select_round, r, n)
        r.stage(f"round_{n}/export_policy", merge_export, r, model, f"round_{n}_export_policy")
        r.stage(f"round_{n}/generate", generate, r, n, model)
        built = r.stage(f"round_{n}/build", build, r, n)
        adapter = r.stage(f"round_{n}/sft", train, r, n, model, built["sft_examples"])
        results[str(n)] = r.stage(f"round_{n}/evaluate", evaluate_model, r, f"round_{n}", adapter)
        r.state["durations"].setdefault(str(n), time.time() - started)
        r.save()
        # Earlier rounds stay as they are: the driver replays them at every restart.
        bench = r.plan["eval"].get("bench")
        if bench and n >= bench.get("from_round", 0):
            scored = benchmark_model(r, f"round_{n}", adapter, r.path(f"round_{n}", "eval_bench"), f"round_{n}")
            if scored:
                results[str(n)]["robust"] = scored["robust"]
                r.save()
        log(f"round {n}: val {results[str(n)]['val']:.3f} "
            f"(best so far round {best}: val {results[best]['val']:.3f})")
        stalled = stalled_rounds(results, n)
        if stalled >= plan.get("patience", 1):
            r.state["rounds_stopped"] = f"val did not rise for {stalled} consecutive rounds, ending at round {n}"
            r.save()
            break
        best = max(results, key=lambda k: rank_key(results[k]))
    best = max(results, key=lambda k: rank_key(results[k]))
    r.state["best"] = {"round": best, **results[best]}
    r.save()
    write_json(r.path("best.json"), r.state["best"])
    log(f"best: round {best} {results[best]}")
    return results[best]["adapter"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default=str(REPO / "scripts/rft/configs/rft_v4_a100.json"))
    parser.add_argument("--run_dir", default=None, help="Overrides the plan's run_dir")
    parser.add_argument("--no_gdpo", action="store_true", help="Stop after choosing the best round")
    parser.add_argument("--rounds_only", action="store_true",
                        help="Run (or resume) the RFT rounds and exit without GDPO; the plan stays unfinished")
    parser.add_argument("--gdpo_from_last", action="store_true",
                        help="End the rounds and run GDPO from the last trained round, or resume the GDPO already started")
    args = parser.parse_args()
    if args.rounds_only and args.gdpo_from_last:
        parser.error("--rounds_only and --gdpo_from_last exclude each other")
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    os.chdir(REPO)
    r = Run(args.plan, args.run_dir)
    (r.path("driver.pid")).write_text(f"{os.getpid()}\n")
    log(f"driver pid {os.getpid()} in {r.dir}")
    try:
        if args.gdpo_from_last:
            gdpo_from_last(r)
            r.state["finished"] = now()
            r.save()
            log("GDPO finished; the plan is complete")
            return
        best = rounds(r)
        if args.rounds_only:
            log("rounds finished (--rounds_only); GDPO is left for a --gdpo_from_last launch")
            return
        if args.no_gdpo or not r.plan.get("gdpo"):
            r.state["finished"] = now()
            r.save()
            return
        wait_while_held(r)
        if "gdpo" not in r.state["done"]:
            gdpo_gate(r, (r.state.get("best") or {}).get("round"), best)
        r.stage("gdpo", gdpo, r, best)
        best_gdpo(r)
        r.state["finished"] = now()
        r.save()
        log("GDPO finished; the plan is complete")
    except Halt as exc:
        r.state["halted"] = f"{now()} {exc}"
        r.save()
        log(f"HALTED: {exc}")
        sys.exit(3)
    except SystemExit:
        raise
    except Exception as exc:
        if TERMINATING:
            raise SystemExit(143)
        # Stage failures are capped per stage; anything else is capped here.
        if not getattr(exc, "rft_stage_failure", False):
            r.state["driver_crashes"] = r.state.get("driver_crashes", 0) + 1
        if r.state.get("driver_crashes", 0) >= 2 * r.plan.get("max_failures", 3):
            r.state["halted"] = f"{now()} driver crashed {r.state['driver_crashes']} times: {exc}"
        r.save()
        raise


if __name__ == "__main__":
    main()
