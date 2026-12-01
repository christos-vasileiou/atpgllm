#!/usr/bin/env python
"""SFT warm start, then alternating RFT rounds and GDPO phases for test programs.

    python scripts/program/run_schedule.py --plan scripts/program/configs/program_v1_a100.json
    python scripts/program/run_schedule.py --plan ... --dry_run    # print the commands only

Stages (design Sections 6.2 to 6.6), each finished stage leaves a marker in
``<run_dir>/state.json`` so a rerun continues where the last one stopped:

1. ``sft_0``: SFT from the base weights on the dataset; ``eval_sft_0``.
2. For cycle c = 1, 2, ...:
   ``rft_c`` samples the best checkpoint on train circuits and builds the
   round's rows (imitation and self), ``sft_c`` fine tunes the best
   checkpoint on that round's rows only (stage-conditioned SFT),
   ``eval_sft_c``; ``gdpo_c`` trains on the base prompts plus the states the
   RFT round selected and the states the previous GDPO phase pushed, from the
   better of the two last checkpoints; ``eval_gdpo_c``.
3. A checkpoint is better when its validation coverage (mean of the best
   program's stuck-at and transition coverage) is higher, or, in the compact
   stage, when it keeps coverage within ``compact_tolerance`` and uses fewer
   test cycles. After ``patience`` evaluations without improvement the grow
   stage switches to the compact stage (``TMAX_PROGRAM_STAGE=compact``) and
   patience restarts, and the compact stage ends the schedule.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
# An RFT fine tune starts from the best adapter on a new, small dataset. Without this the trainer
# skips the parent checkpoint's stream offset (38,400 rows after the 150-step warm start), the
# 435-row round dataset comes up empty and TRL raises StopIteration (2026-11-12).
NEW_DATA = {'AUTO_SKIP_FROM_RESUME': 'False'}


def plan_netlist(plan):
    return plan.get('netlist_only', True)


def log(message):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}', flush=True)


DEFAULT_TOKENS = 16384   # evaluate_program and rft_round default --max_tokens


def lengths(section):
    """--max_tokens and --max_model_len from a plan section, when it sets them."""
    return [arg for key in ('max_tokens', 'max_model_len') if section.get(key)
            for arg in (f'--{key}', section[key])]


def eval_tokens(section):
    return int(section.get('max_tokens') or DEFAULT_TOKENS)


def strict_metrics(metrics):
    """Selection metrics over all evaluated circuits, an invalid program counting as zero.

    episode.summarize averages coverage and pass over valid programs only, so a checkpoint that
    makes more programs valid (mostly larger circuits) could score lower. Until 2026-11-20 the
    schedule selected on those valid-only means (sft_0: 0.736 over 50 of 178 circuits, 0.207 over
    all). The valid-only values stay in the result as coverage_valid and pass_rate_valid.
    ``cycles`` is still the valid-only mean, guarded by the strict coverage tolerance.
    """
    share = metrics['valid_episodes'] / max(1, metrics['episodes'])
    coverage_valid = 0.5 * ((metrics['best_c_sa'] or 0.0) + (metrics['best_c_tf'] or 0.0))
    return {'coverage': coverage_valid * share, 'coverage_valid': coverage_valid,
            'cycles': metrics['best_cycles'] or 0.0,
            'pass_rate': (metrics['pass_rate'] or 0.0) * share, 'pass_rate_valid': metrics['pass_rate'],
            'invalid_rate': metrics['invalid_rate'],
            'valid_episodes': metrics['valid_episodes'], 'episodes': metrics['episodes']}


class Schedule:
    def __init__(self, plan_path, dry_run=False):
        self.plan_path = Path(plan_path).resolve()
        self.plan = json.loads(Path(plan_path).read_text())
        self.dry_run = dry_run
        self.run_dir = Path(self.plan['run_dir'])
        if not self.run_dir.is_absolute():
            self.run_dir = REPO / self.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / 'logs').mkdir(exist_ok=True)
        self.state_path = self.run_dir / 'state.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            'done': {}, 'stage': 'grow', 'best': None, 'stalls': 0, 'history': []}
        if not (self.run_dir / 'plan.json').exists():
            (self.run_dir / 'plan.json').write_text(json.dumps(self.plan, indent=1) + '\n')

    def save(self):
        if not self.dry_run:
            tmp = self.state_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.state, indent=1) + '\n')
            tmp.replace(self.state_path)

    def path(self, *parts) -> Path:
        return self.run_dir.joinpath(*parts)

    def run(self, name, cmd, env=None):
        line = ' '.join(f'{k}={shlex.quote(str(v))}' for k, v in (env or {}).items()) + ' ' + shlex.join(map(str, cmd))
        log(f'{name}: {line}')
        if self.dry_run:
            return
        with open(self.path('logs', f'{name}.log'), 'a') as sink:
            code = subprocess.run(list(map(str, cmd)), cwd=REPO, env={**os.environ, **{k: str(v) for k, v in (env or {}).items()}},
                                  stdout=sink, stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f'{name} failed with exit code {code}; see {self.path("logs", name + ".log")}')

    def report(self):
        """Send evaluations not yet logged to the W&B evaluations run (scripts/program/eval_progress.py).

        A separate process with a time limit, so W&B state never reaches the training subprocesses
        and a W&B outage never stops the schedule. Plan key ``wandb_evaluations`` false turns it off.
        """
        if self.dry_run or not self.plan.get('wandb_evaluations', True):
            return
        try:
            with open(self.path('logs', 'eval_progress.log'), 'a') as sink:
                code = subprocess.run([PYTHON, 'scripts/program/eval_progress.py', '--run_dir', str(self.run_dir),
                                       '--plan', str(self.plan_path)], cwd=REPO, stdout=sink,
                                      stderr=subprocess.STDOUT, timeout=900).returncode
            if code:
                log(f'eval_progress exited with {code}; see {self.path("logs", "eval_progress.log")}')
        except (OSError, subprocess.SubprocessError) as exc:
            log(f'eval_progress failed: {exc!r}')

    def stage(self, name, function, *args):
        if name in self.state['done']:
            return self.state['done'][name]
        value = function(*args)
        if not self.dry_run:
            self.state['done'][name] = value
            self.save()
        return value

    # -- stages ----------------------------------------------------------------
    def train(self, name, conf, dataset, out, resume, max_steps, extra=None):
        env = {'TRAIN_DATASET': dataset, 'OUTPUT_DIR': out, 'MAX_STEPS': max_steps,
               'RESUME_FROM': resume or '', 'RESUME_TRAINING_STATE': 'False', 'WANDB_NAME': f'{self.run_dir.name}/{name}',
               'TMAX_PROGRAM_STAGE': self.state['stage'], **(extra or {})}
        latest = self.latest_checkpoint(out)
        if latest:  # an interrupted stage continues from its own checkpoint
            env.update({'RESUME_FROM': 'latest', 'RESUME_TRAINING_STATE': 'True'})
        self.run(name, ['bash', 'scripts/train/run_training_code.sh', conf], env)
        checkpoint = self.latest_checkpoint(out)
        if checkpoint is None and not self.dry_run:
            raise RuntimeError(f'{name} ended without a checkpoint in {out}')
        return checkpoint or f'{out}/checkpoint-{max_steps}'

    @staticmethod
    def latest_checkpoint(out):
        if not Path(out).exists():
            return None
        found = subprocess.run([PYTHON, 'atpgllm/training/checkpoints.py', str(out)], cwd=REPO,
                               capture_output=True, text=True)
        return (found.stdout.strip() or None) if found.returncode == 0 else None

    def policy(self, checkpoint):
        """The adapter to serve: a GDPO checkpoint keeps it in policy/."""
        p = Path(checkpoint)
        return str(p / 'policy') if (p / 'policy' / 'adapter_config.json').exists() else str(p)

    def evaluate(self, name, checkpoint):
        e = self.plan['eval']
        out = self.path(name)
        cmd = [PYTHON, 'scripts/program/evaluate_program.py', 'model', '--model', self.policy(checkpoint),
               '--dataset', self.plan['dataset'], '--split', e.get('split', 'validation'), '--out', out,
               '--rounds', e.get('rounds', 1 if plan_netlist(self.plan) else 3), '--samples', e.get('samples', 1),
               '--tp_size', e.get('tp_size', 1)]
        if e.get('limit'):
            cmd += ['--limit', e['limit']]
        self.run(name, cmd + lengths(e))
        if self.dry_run:
            return {'checkpoint': checkpoint, 'coverage': 0.0, 'cycles': 0.0, 'max_tokens': eval_tokens(e)}
        metrics = json.loads((out / 'metrics.json').read_text())[f'rounds_{e.get("rounds", 3)}']
        return {'checkpoint': checkpoint, **strict_metrics(metrics), 'max_tokens': eval_tokens(e)}

    def rebaseline(self):
        """Re-measure the best checkpoint when the evaluation token limit changed.

        A longer limit lets more programs finish, so a later round would look better for that reason
        alone. The juno plan doubles the limit (2026-11-21), so the best checkpoint is evaluated once
        under the new limit and that result becomes the reference. Results stored before this change
        have no max_tokens and were measured at the evaluation default of 16,384.
        """
        best, want = self.state.get('best'), eval_tokens(self.plan['eval'])
        if not best or best.get('max_tokens', DEFAULT_TOKENS) == want:
            return
        name = f'eval_rebase_{want}'
        result = self.stage(name, self.evaluate, name, best['checkpoint'])
        if self.dry_run:
            return
        if name not in [h['name'] for h in self.state['history']]:
            self.state['history'].append({'name': name, 'stage': self.state['stage'], 'improved': False,
                                          'rebaseline_of': best, **result})
        self.state['best'] = result
        self.save()
        self.report()
        log(f'{name}: best checkpoint re-measured at {want} tokens, coverage {result["coverage"]:.3f} '
            f'(was {best["coverage"]:.3f} at {best.get("max_tokens", DEFAULT_TOKENS)})')

    def better(self, result, best) -> bool:
        if best is None:
            return True
        if self.state['stage'] == 'grow':
            return result['coverage'] > best['coverage'] + 1e-9
        tol = self.plan.get('compact_tolerance', 0.005)
        return (result['coverage'] > best['coverage'] + tol
                or (result['coverage'] >= best['coverage'] - tol and result['cycles'] < best['cycles']))

    def record(self, name, result):
        """Patience bookkeeping; returns False when the schedule ends."""
        if name in [h['name'] for h in self.state['history']]:
            return True
        improved = self.better(result, self.state['best'])
        self.state['history'].append({'name': name, 'stage': self.state['stage'], 'improved': improved, **result})
        if improved:
            self.state['best'], self.state['stalls'] = result, 0
        else:
            self.state['stalls'] += 1
        self.save()
        self.report()
        if self.state['stalls'] >= self.plan.get('patience', 2):
            if self.state['stage'] == 'grow':
                log(f'Coverage plateaued after {name}: switching to the compact stage')
                self.state['stage'], self.state['stalls'] = 'compact', 0
                self.save()
            else:
                log(f'Compact stage plateaued after {name}: schedule finished')
                return False
        return True

    def main(self):
        plan = self.plan
        if self.state.get('finished') and not self.dry_run:
            log(f'schedule already finished (best {self.state.get("best")}); nothing to do')
            return
        hold = self.run_dir / 'HOLD'
        while hold.exists() and not self.dry_run:
            # A reason is written in the file; delete it to let the schedule start.
            log(f'held by {hold}: {hold.read_text().strip()[:200]}')
            time.sleep(600)
        self.report()   # evaluations a previous job finished (or an older driver never logged)
        sft = plan['sft']
        # The warm start may use its own rows (the teacher's STaR rows); RFT, GDPO and evaluation use plan['dataset'].
        first = self.stage('sft_0', self.train, 'sft_0', sft['conf'], plan.get('sft_dataset', plan['dataset']),
                           str(self.path('sft_0')),
                           sft.get('resume_from', ''), sft['max_steps'])
        self.record('eval_sft_0', self.stage('eval_sft_0', self.evaluate, 'eval_sft_0', first))
        self.rebaseline()
        if plan.get('phases'):
            self.run_phases(first)
            return self.finish()
        for c in range(1, plan.get('cycles', 6) + 1):
            best = self.state['best']['checkpoint'] if self.state['best'] else first
            rft, data = plan['rft'], self.path(f'rft_{c}', 'data')
            self.stage(f'rft_{c}', self.run, f'rft_{c}', [
                PYTHON, 'scripts/program/rft_round.py', '--model', self.policy(best), '--dataset', plan['dataset'],
                '--out', data, '--circuits', rft.get('circuits', 400), '--self_samples', rft.get('self_samples', 4),
                '--stage', self.state['stage'], '--seed', c, '--tp_size', rft.get('tp_size', 1),
                '--hint_modes', rft.get('hint_modes', 'none'),
                '--add_derivation_rows' if rft.get('add_derivation_rows', True) else '--no-add_derivation_rows',
                *lengths(rft)])
            rows = 1 if self.dry_run else json.loads((data / 'program_manifest.json').read_text())['rows'].get('train', 0)
            if rows == 0:
                # Every selected state already passed the keep rule's bar: nothing to fine tune on.
                log(f'rft_{c} kept no rows; sft_{c} is skipped and GDPO starts from {best}')
                ckpt = best
            else:
                ckpt = self.stage(f'sft_{c}', self.train, f'sft_{c}', rft['conf'], str(data),
                                  str(self.path(f'sft_{c}')), self.policy(best), rft.get('max_steps', 60),
                                  {'SFT_LEARNING_RATE': rft.get('learning_rate', 5e-5), **NEW_DATA})
            if rows and not self.record(f'eval_sft_{c}', self.stage(f'eval_sft_{c}', self.evaluate, f'eval_sft_{c}', ckpt)):
                break
            g = plan['gdpo']
            if plan.get('netlist_only', True):
                phase_data = Path(plan['dataset'])   # netlist prompts only, never a state with a program
            else:
                phase_data = self.path(f'gdpo_{c}', 'data')
                states = [str(data / 'states.jsonl')]
                if c > 1:
                    states.append(str(self.path(f'gdpo_{c - 1}', 'out', 'pushed_states')))
                self.stage(f'gdpo_{c}_data', self.run, f'gdpo_{c}_data', [
                    PYTHON, 'scripts/program/build_phase_dataset.py', '--base', plan['dataset'], '--states', *states,
                    '--out', phase_data, '--seed', c])
            start = self.state['best']['checkpoint']
            extra = {'TMAX_PROGRAM_COMPACT_WEIGHT': plan.get('compact_weight', 0.5)}
            gckpt = self.stage(f'gdpo_{c}', self.train, f'gdpo_{c}', g['conf'], str(phase_data),
                               str(self.path(f'gdpo_{c}', 'out')), self.policy(start), g.get('max_steps', 30), extra)
            if not self.record(f'eval_gdpo_{c}', self.stage(f'eval_gdpo_{c}', self.evaluate, f'eval_gdpo_{c}', gckpt)):
                break
        self.finish()

    def finish(self):
        log(f'Best checkpoint: {self.state["best"]}')
        if not self.dry_run:
            # A restart after a reboot (runs/program_v1_tamale2/watchdog.sh) must not run the schedule again.
            self.state['finished'] = True
            self.save()

    # -- phases (plan["phases"], user schedule of 2026-11-11) --------------------
    def judge(self, name, result) -> bool:
        """Record an evaluation and return whether it improved on the best checkpoint so far."""
        for h in self.state['history']:
            if h['name'] == name:
                return h['improved']
        improved = self.better(result, self.state['best'])
        self.state['history'].append({'name': name, 'stage': self.state['stage'], 'improved': improved, **result})
        if improved:
            self.state['best'] = result
        self.save()
        self.report()
        return improved

    def rft_round(self, tag, seed, best):
        """One RFT round: sample the best checkpoint, build rows, fine tune on them. Returns the new checkpoint or None."""
        plan, rft = self.plan, self.plan['rft']
        data = self.path(f'rft_{tag}', 'data')
        self.stage(f'rft_{tag}', self.run, f'rft_{tag}', [
            PYTHON, 'scripts/program/rft_round.py', '--model', self.policy(best), '--dataset', plan['dataset'],
            '--out', data, '--circuits', rft.get('circuits', 400), '--self_samples', rft.get('self_samples', 4),
            '--stage', self.state['stage'], '--seed', seed, '--tp_size', rft.get('tp_size', 1),
            '--hint_modes', rft.get('hint_modes', 'none'),
            '--add_derivation_rows' if rft.get('add_derivation_rows', True) else '--no-add_derivation_rows',
            *lengths(rft)])
        rows = 1 if self.dry_run else json.loads((data / 'program_manifest.json').read_text())['rows'].get('train', 0)
        if rows == 0:
            log(f'rft_{tag} kept no rows; nothing to fine tune')
            return None
        return self.stage(f'sft_{tag}', self.train, f'sft_{tag}', rft['conf'], str(data),
                          str(self.path(f'sft_{tag}')), self.policy(best), rft.get('max_steps', 10),
                          {'SFT_LEARNING_RATE': rft.get('learning_rate', 5e-5), **NEW_DATA})

    def run_phases(self, first):
        """Phases in plan order, for example ["rft", "gdpo", "rft", "gdpo"].

        An RFT phase runs rounds of ``rft.max_steps`` SFT steps each, every round starting from the best
        checkpoint so far, until ``rft.patience`` rounds in a row do not improve the validation score (or
        ``rft.max_rounds`` rounds). A GDPO phase trains ``gdpo.max_steps`` steps from the best checkpoint.
        ``stages`` gives the reward stage of each phase (grow or compact).
        """
        plan = self.plan
        stages = plan.get('stages') or ['grow'] * len(plan['phases'])
        for p, kind in enumerate(plan['phases'], start=1):
            if self.state['stage'] != stages[p - 1]:
                log(f'phase {p} ({kind}) uses the {stages[p - 1]} stage')
                self.state['stage'] = stages[p - 1]
                self.save()
            if kind == 'rft':
                rft, stalls = plan['rft'], 0
                for r in range(1, rft.get('max_rounds', 12) + 1):
                    tag = f'p{p}_r{r}'
                    best = self.state['best']['checkpoint'] if self.state['best'] else first
                    ckpt = self.rft_round(tag, 1000 * p + r, best)
                    improved = ckpt is not None and self.judge(
                        f'eval_sft_{tag}', self.stage(f'eval_sft_{tag}', self.evaluate, f'eval_sft_{tag}', ckpt))
                    stalls = 0 if improved else stalls + 1
                    log(f'phase {p} RFT round {r}: {"improved" if improved else "no improvement"} '
                        f'({stalls} of {rft.get("patience", 3)} rounds without improvement)')
                    if stalls >= rft.get('patience', 3):
                        break
            elif kind == 'gdpo':
                g = plan['gdpo']
                start = self.state['best']['checkpoint'] if self.state['best'] else first
                extra = {'TMAX_PROGRAM_COMPACT_WEIGHT': plan.get('compact_weight', 0.5)}
                gckpt = self.stage(f'gdpo_p{p}', self.train, f'gdpo_p{p}', g['conf'], str(Path(plan['dataset'])),
                                   str(self.path(f'gdpo_p{p}', 'out')), self.policy(start), g.get('max_steps', 30), extra)
                self.judge(f'eval_gdpo_p{p}', self.stage(f'eval_gdpo_p{p}', self.evaluate, f'eval_gdpo_p{p}', gckpt))
            else:
                raise ValueError(f'unknown phase {kind!r}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args(argv)
    Schedule(args.plan, args.dry_run).main()


if __name__ == '__main__':
    main()
