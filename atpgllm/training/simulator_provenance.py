"""Record simulator/reward identity and prevent incompatible full-state resumes."""
import json
import os
from pathlib import Path
from urllib import request as http

from transformers import TrainerCallback
from ._paths import ensure_data_preprocessing_on_path


def runtime_provenance():
    ensure_data_preprocessing_on_path()
    from fault_sim import resolve_fault_sim_runner
    from atpgllm.llm.reward_funcs import active_reward_objectives
    native = resolve_fault_sim_runner().__name__ == 'tetramax_fault_sim'
    keys, weights = active_reward_objectives()
    # The staged profile (propagation and controlling stages, answer-verified detection)
    # is its own contract; a v4 checkpoint cannot resume under it, nor the reverse.
    staged = 'propagation' in keys or 'energy_descent' in keys
    program = os.environ.get('TMAX_REWARD_PROFILE') == 'program'
    # staged_v2 adds the claim and reading objectives: again its own contract.
    staged_v2 = staged and 'claim' in keys
    # staged_v3 has the staged_v2 objectives with a cost for a missing verdict, so only its
    # profile name tells it apart. staged_v4 replaces propagation/controlling with causal energy descent.
    staged_v4 = 'energy_descent' in keys
    staged_v3 = staged_v2 and not staged_v4 and os.environ.get('TMAX_REWARD_PROFILE') == 'staged_v3'
    contract = ('atpg-rewards-program' if program
                else 'atpg-rewards-staged-v4' if staged_v4
                else 'atpg-rewards-staged-v3' if staged_v3
                else 'atpg-rewards-staged-v2' if staged_v2
                else 'atpg-rewards-staged' if staged else 'atpg-rewards-v4')
    result = {'backend': 'tetramax' if native or program else 'fast',
              'reward_contract': contract,
              'objectives': list(keys), 'weights': list(weights),
              'profile': ('program' if program
                          else ('staged_v4' if staged_v4 else 'staged_v3' if staged_v3 else 'staged_v2' if staged_v2 else 'staged') if staged
                          else os.environ.get('TMAX_REWARD_PROFILE', 'po') if native else 'full')}
    if program:
        # The program task always simulates with program_sim (two TetraMAX views).
        from program_sim import VERSION as PROGRAM_VERSION, fingerprint as program_fingerprint
        result['program_simulator'] = {'schema': PROGRAM_VERSION, 'fingerprint': program_fingerprint()}
        result['program_stage'] = os.environ.get('TMAX_PROGRAM_STAGE', 'grow')
        native = True
    from atpgllm.training.prompt_protocol import prompt_version
    # The prompt and the tool's x rule change what a checkpoint was trained to read. Version 1
    # is left out, so the provenance of earlier checkpoints still matches.
    if prompt_version() != 1:
        result['prompt_version'] = prompt_version()
    if native:
        from tetramax_backend import configuration, _identity, VERSION
        if os.environ.get('TMAX_SERVER_FILE') or os.environ.get('TMAX_SERVER_URL'):
            from tetramax_service import credentials
            from tetramax_seats import SimulationError
            url, token = credentials()
            req = http.Request(url+'/health', headers={'Authorization':'Bearer '+token})
            try:
                with http.build_opener(http.ProxyHandler({})).open(req, timeout=5) as response:
                    result['simulator'] = json.load(response)['simulator']
            except (OSError, ValueError, KeyError) as exc:
                raise SimulationError(f'TetraMAX service preflight failed: {exc}') from exc
        else:
            binary, libs = configuration()
            fingerprint, version = _identity({}, binary, libs)
            result['simulator'] = {'schema': VERSION, 'fingerprint': fingerprint, 'tool_version': version}
    return result


def _differences(previous, current, prefix=''):
    for key in sorted(previous.keys() | current.keys()):
        name = f'{prefix}{key}'
        old, new = previous.get(key), current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            yield from _differences(old, new, name + '.')
        elif old != new:
            yield f'{name}: {old!r} -> {new!r}'


def validate_simulator_resume(resume_checkpoint, provenance):
    """Return an audited fingerprint transition, or reject incompatible state."""
    path = Path(resume_checkpoint) / 'simulator_provenance.json'
    previous = json.loads(path.read_text()) if path.exists() else {'backend': 'fast'}
    if previous != provenance and 'tetramax' in (previous.get('backend'), provenance.get('backend')):
        # A byte fingerprint is stricter than training-state compatibility: a
        # reviewed adapter repair need not invalidate Adam/scheduler/RNG state.
        # Scope the exception to BOTH exact fingerprints, and require every
        # other identity field (including reward semantics) to remain equal.
        old_simulator, new_simulator = previous.get('simulator', {}), provenance.get('simulator', {})
        old, new = old_simulator.get('fingerprint'), new_simulator.get('fingerprint')
        transition = os.environ.get('TMAX_RESUME_FINGERPRINT_TRANSITION', '')
        expected = dict(previous, simulator=dict(old_simulator, fingerprint=new))
        if (previous.get('backend') == provenance.get('backend') == 'tetramax'
                and old and new and old != new and expected == provenance
                and transition == f'{old}:{new}'):
            return {'checkpoint': str(Path(resume_checkpoint).resolve()),
                    'previous': previous, 'current': provenance,
                    'authorization': 'TMAX_RESUME_FINGERPRINT_TRANSITION'}
        changes = '\n  '.join(_differences(previous, provenance))
        raise ValueError(
            f'Simulator/reward identity differs from checkpoint {resume_checkpoint}:\n  {changes}\n'
            'The simulator fingerprint includes the Python adapter, Tcl script, STIL writer, '
            'tool and cell libraries; adapter fixes also change it. '
            'For a reviewed adapter-only repair with all other identity fields unchanged, '
            'set TMAX_RESUME_FINGERPRINT_TRANSITION=<checkpoint fingerprint>:<current fingerprint> '
            'to continue with the saved optimizer/scheduler/RNG state and record the transition. '
            'Backend, reward, profile, schema and tool-version changes remain incompatible. '
            'Alternatively, a separate run with RESUME_TRAINING_STATE=False, a new OUTPUT_DIR '
            'and FIXED_EVAL_MANIFEST can load weights with a fresh optimizer.'
        )


class SimulatorProvenanceCallback(TrainerCallback):
    def __init__(self, resume_checkpoint=None):
        self.provenance = runtime_provenance()
        self.resume_history = []
        if resume_checkpoint:
            transition = validate_simulator_resume(resume_checkpoint, self.provenance)
            history = Path(resume_checkpoint) / 'simulator_resume_history.json'
            if history.exists():
                self.resume_history = json.loads(history.read_text())
                if not isinstance(self.resume_history, list):
                    raise ValueError(f'Invalid simulator resume history: {history}')
            if transition:
                self.resume_history.append(transition)
                print('[Simulator resume] Accepted the configured adapter fingerprint transition; '
                      'restoring full training state. The old checkpoint provenance is preserved.')

    def _write(self, path, state):
        if state.is_world_process_zero:
            path.mkdir(parents=True, exist_ok=True)
            (path/'simulator_provenance.json').write_text(json.dumps(self.provenance, indent=2)+'\n')
            if self.resume_history:
                (path/'simulator_resume_history.json').write_text(json.dumps(self.resume_history, indent=2)+'\n')

    def on_train_begin(self, args, state, control, **kwargs):
        self._write(Path(args.output_dir), state)

    def on_save(self, args, state, control, **kwargs):
        self._write(Path(args.output_dir)/f'checkpoint-{state.global_step}', state)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Check simulator compatibility before GPU startup.')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    try:
        SimulatorProvenanceCallback(args.checkpoint)
    except ValueError as exc:
        parser.exit(1, f'ERROR: {exc}\n')
    print('Simulator/reward checkpoint compatibility verified.')
