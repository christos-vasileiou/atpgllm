"""The complete test program task: records, messages, completions and circuits.

The format, the simulator and the report live in data_preprocessing
(``program_format``, ``program_sim``), so the dataset builder and training use
one implementation. Design: docs/proposals/TEST_PROGRAM_GENERATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import threading
from typing import Any

from atpgllm.training._paths import ensure_data_preprocessing_on_path

ensure_data_preprocessing_on_path()

import program_format as pf  # noqa: E402
import program_sim as ps  # noqa: E402
from tetramax_seats import SimulationError  # noqa: E402,F401

from atpgllm.training.revert_template import parse_tool_call  # noqa: E402

TOOL_NAME = pf.TOOL_NAME
PROGRAM_TOOLS = [pf.tool_schema()]
ANSWER_TEXT = 'I will fault simulate the complete program.'
DATASET_ENV = 'PROGRAM_DATASET'


def is_program_record(record: dict) -> bool:
    return isinstance(record, dict) and 'row_kind' in record and 'program_after' in record


def prompt_messages(record: dict) -> list[dict]:
    return [{'role': 'system', 'content': record['system_content']},
            {'role': 'user', 'content': record['user_content']}]


def messages(record: dict) -> list[dict]:
    """System, state and the target turn: reasoning plus one tool call with the program.

    The program argument is JSON text. Arrow cannot store objects whose keys are
    the entry indices, and Granite 4.2 renders text and objects identically.
    """
    out = prompt_messages(record)
    if record.get('program_after'):
        program = json.dumps(json.loads(record['program_after']), separators=(', ', ': '))
        out.append({'role': 'assistant',
                    'content': f"<think>{record.get('reasoning_content', '')}</think>\n\n{ANSWER_TEXT}",
                    'tool_calls': [{'type': 'function', 'function': {
                        'name': TOOL_NAME, 'arguments': {'program': program, 'doc_id': record['doc_id']}}}]})
    return out


def ports_of(record: dict) -> pf.Ports:
    return pf.Ports(tuple(record['inputs'].split()), tuple(record['outputs'].split()))


@dataclass
class Parsed:
    program: pf.Program | None
    error: str | None
    called: bool          # a tool call to the program tool was present


def parse_completion(text: str, ports: pf.Ports, doc_id: str | None = None) -> Parsed:
    """The program of the first tool call in a completion, or the reason it has none."""
    call = parse_tool_call(text or '')
    if call is None:
        return Parsed(None, 'no tool call', False)
    if call.get('name') != TOOL_NAME:
        return Parsed(None, f'unknown tool {call.get("name")!r}', False)
    args = call.get('arguments') or {}
    if doc_id is not None and str(args.get('doc_id', doc_id)) != str(doc_id):
        return Parsed(None, 'tool call names another netlist', True)
    if 'program' not in args:
        return Parsed(None, 'tool call has no program argument', True)
    try:
        return Parsed(pf.parse_program(args['program'], ports), None, True)
    except pf.ProgramError as exc:
        return Parsed(None, str(exc), True)


# ---------------------------------------------------------------------------
# Circuit data written by program_dataset.assemble
# ---------------------------------------------------------------------------
def _fault(text: str) -> tuple[str, str]:
    kind, pin = text.split(' ', 1)
    return kind, pin


class Circuit:
    """Reference lengths, reward weights and random baselines of one circuit."""

    def __init__(self, data: dict):
        self.data = data
        self.name = data['source_module_name']
        self.ports = pf.Ports(tuple(data['inputs']), tuple(data['outputs']))
        self.L_ref = int(data['L_ref'])
        self.L_compact = int(data['L_compact'])
        self.grid = [int(g) for g in data['grid']]
        self.weights, self.miss = {}, {}
        for key in ('sa', 'tf'):
            faults = [_fault(f) for f in data[f'faults_{key}']]
            self.weights[key] = dict(zip(faults, data[f'weights_{key}']))
            self.miss[key] = {int(L): dict(zip(faults, values)) for L, values in data[f'miss_{key}'].items()}

    def weighted(self, model: 'ps.ModelResult', key: str) -> float:
        """C^w with the circuit's fixed weights (faults outside the table weigh 1)."""
        weights = self.weights[key]
        testable = model.testable
        total = sum(weights.get(f, 1.0) for f in testable)
        if not total:
            return 1.0
        found = model.detected()
        return sum(weights.get(f, 1.0) for f in testable if f in found) / total

    def random_weighted(self, key: str, length: int) -> float:
        """Expected weighted coverage of random programs of ``length`` cycles."""
        miss = ps.interpolate_miss(self.miss[key], max(2, length))
        weights = self.weights[key]
        total = sum(weights.values())
        return 1.0 if not total else sum(w * (1 - miss.get(f, 1.0)) for f, w in weights.items()) / total

    def random_mean(self, key: str, length: int) -> float:
        """Expected unweighted coverage of random programs of ``length`` cycles."""
        miss = ps.interpolate_miss(self.miss[key], max(2, length))
        return 1 - sum(miss.values()) / max(1, len(miss))


class CircuitStore:
    _lock = threading.Lock()

    def __init__(self, dataset_dir: str | os.PathLike | None = None):
        dataset_dir = dataset_dir or os.environ.get(DATASET_ENV)
        if not dataset_dir:
            raise ValueError(f'Set {DATASET_ENV} to the dataset-test-program directory')
        self.directory = Path(dataset_dir)
        if not (self.directory / 'circuits').is_dir():
            raise FileNotFoundError(f'{self.directory} has no circuits/ directory (run program_dataset assemble)')
        self._cache: dict[str, Circuit] = {}

    def __getitem__(self, name: str) -> Circuit:
        with self._lock:
            if name not in self._cache:
                path = self.directory / 'circuits' / f'{name}.json'
                self._cache[name] = Circuit(json.loads(path.read_text()))
            return self._cache[name]


@lru_cache(maxsize=4)
def circuit_store(dataset_dir: str | None = None) -> CircuitStore:
    return CircuitStore(dataset_dir)


# ---------------------------------------------------------------------------
# Tool and next states
# ---------------------------------------------------------------------------
def simulate(netlist: str, program: pf.Program, ports: pf.Ports, cancel=None) -> 'ps.ProgramResult':
    return ps.simulate_program(netlist, program, ports=ports, cancel=cancel)


def tool_report(record: dict, program_argument: Any, cancel=None) -> tuple[str, Any]:
    """What the tool returns to the model for one call: (text, result or None)."""
    ports = ports_of(record)
    try:
        program = pf.parse_program(program_argument, ports)
    except pf.ProgramError as exc:
        return f'Tool execution failed: {exc}', None
    result = simulate(record['netlist'], program, ports, cancel=cancel)
    return ps.render_report(result, record['module_name']), result


def next_state_record(record: dict, program: pf.Program, result: 'ps.ProgramResult',
                      history: list[dict] | None = None, round_index: int | None = None) -> dict:
    """A prompt row whose state is ``program`` and its report (no target)."""
    history = list(history or [])
    report = ps.render_report(result, record['module_name'])
    state = dict(record)
    state.update({
        'user_content': pf.user_prompt(record['module_name'], record['doc_id'], record['netlist'],
                                       ports_of(record), program, report, history),
        'program_before': json.dumps(program.to_json(), separators=(',', ':')),
        'report_before': report, 'program_after': '', 'reasoning_content': '', 'answer_content': '',
        'row_kind': 'state', 'round': (record.get('round', 0) + 1) if round_index is None else round_index,
        'c_sa_before': result.c_sa, 'c_tf_before': result.c_tf, 'fidelity_before': result.fidelity,
        'cycles_before': float(program.cycles),
    })
    return state


def history_entry(round_index: int, result: 'ps.ProgramResult') -> dict:
    return {'round': round_index, 'sa': result.c_sa, 'tf': result.c_tf, 'cycles': result.program.cycles}
