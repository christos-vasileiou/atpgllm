from transformers.utils import get_json_schema
import json
from typing import Dict
import regex as re
import ast
import asyncio
from collections import OrderedDict
from functools import lru_cache
import hashlib
import threading
import os
import time
from concurrent.futures import ThreadPoolExecutor

from atpgllm.training._paths import ensure_data_preprocessing_on_path, resolve_sim_config_path
ensure_data_preprocessing_on_path()

from fault_sim import convert_string_to_dict, prepare_netlist, resolve_fault_sim_runner
from tetramax_seats import SimulationError, acquire_timeout_s, per_run_timeout_s


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================
def fault_simulation_tool(input_vector: str | Dict[str, int], output_vector: str | Dict[str, int], fault: str, doc_id: str) -> str:
    """
    Perform fault simulation on a netlist injecting the specified fault.
    
    Args:
        input_vector: dictionary of input nets and their values
        output_vector: dictionary of output nets and their values
        fault: string representation of the fault to inject
        doc_id: Netlist ID to simulate
    """
    pass


# The schema the model sees is generated from the placeholder above by
# transformers.get_json_schema: its name, the "Args:" lines of its docstring and
# its type hints, nothing else. The rules the simulator applies live in
# fault_simulation_tool_handler and data_preprocessing/tetramax_backend.make_request
# (an exact set of nets, x allowed, output_vector validated but never simulated),
# so version 1 told the model none of them. Version 2 states them in the docstring.
def _fault_simulation_tool_v2(input_vector: str | Dict[str, str], output_vector: str | Dict[str, str],
                              fault: str, doc_id: str) -> str:
    """
    Simulate one test vector on the circuit without the fault (Good Machine) and with it (Bad Machine). Values are three-valued: 1 (logic one), 0 (logic zero) and x (don't care, unknown). You write only 1 or 0, and every net you leave out of a vector is x. The fault is detected when at least one primary output is 0 in one machine and 1 in the other. An x does not count.

    Args:
        input_vector: The value, 1 or 0, of every primary input (and scan cell) the test needs, as {"net": value}. An input you leave out is x, which can block the fault effect, so leave out only inputs whose value must not matter.
        output_vector: The Good Machine value, 1 or 0, you expect at each primary output for this input vector, as {"net": value}. An output you leave out is x. It records your prediction only. It is not simulated and does not decide detection.
        fault: The target fault exactly as the task names it, for example "sa0 n27".
        doc_id: The doc_id given with the netlist in the task (a 16-character id).

    Returns:
        JSON with "Good Machine" and "Bad Machine", the value (1, 0 or x) of every net in each machine for your input vector.
    """
    pass


FAULT_SIMULATION_TOOL_V1 = get_json_schema(fault_simulation_tool)
FAULT_SIMULATION_TOOL_V2 = get_json_schema(_fault_simulation_tool_v2)
FAULT_SIMULATION_TOOL_V2["function"]["name"] = FAULT_SIMULATION_TOOL_V1["function"]["name"]

from atpgllm.training.prompt_protocol import fill_dont_cares, prompt_version  # noqa: E402

# One schema per process (ATPG_PROMPT), so SFT rows, sampling and GDPO prompts agree.
FAULT_SIMULATION_TOOL = FAULT_SIMULATION_TOOL_V2 if prompt_version() == 2 else FAULT_SIMULATION_TOOL_V1
TOOLS = [FAULT_SIMULATION_TOOL]


def _require_bit_mapping(name, vector):
    """Model-authored vectors must be caught as tool errors: the simulator raises
    AttributeError/IndexError on them, which would abort training as infrastructure.
    Values are 0, 1 or the don't-care x."""
    if isinstance(vector, str):
        vector = convert_string_to_dict(vector, sep=':' if ':' in vector else '=')
    if not isinstance(vector, dict):
        raise TypeError(f"{name} must map net names to 0, 1 or x")
    bad = [net for net, bit in vector.items()
           if not isinstance(bit, bool) and str(bit).strip().lstrip('-').isdigit()
           and int(bit) not in (0, 1)]
    if bad:
        raise ValueError(f"{name} has non-binary values for nets {bad[:5]}")


def tool_view() -> str:
    """What the tool returns to the model: ``FAULT_SIM_TOOL_VIEW`` (default
    ``full``, the whole Good/Bad table; ``po_fault``: primary outputs and the
    fault site, see :mod:`atpgllm.training.tool_feedback`). A model must be
    trained and rolled out with the same view."""
    return os.environ.get('FAULT_SIM_TOOL_VIEW', 'full')


def observation(snapshot, fault, view=None, outputs=None, *, model=None) -> str:
    """The model's view of a simulator table (fast or TetraMAX frame).
    ``outputs``: the primary outputs in declared order (default: as the table
    lists them)."""
    from atpgllm.training.tool_feedback import shown_snapshot
    table = snapshot[['Good Machine', 'Bad Machine']].to_json()
    if outputs is None:
        outputs = list(snapshot.index[snapshot['POs'].astype(bool)]) if 'POs' in snapshot else []
    effective_view = view or tool_view()
    graph = None
    if effective_view == 'causal' and model is not None:
        from atpgllm.llm.propagation_signals import signal_graph
        graph = signal_graph(model, _gates())
    return shown_snapshot(table, fault, list(outputs), effective_view, graph=graph)


_SIM_MODEL_CACHE: "OrderedDict[tuple[str, str], object]" = OrderedDict()
_SIM_MODEL_CACHE_LOCK = threading.Lock()
_SIM_MODEL_CACHE_MAX = 128


def simulation_model(netlist):
    """The parsed netlist the configured simulator (``FAULT_SIM_BACKEND``) takes."""
    runner_name = resolve_fault_sim_runner().__name__
    key = (runner_name, hashlib.sha256(str(netlist).encode("utf-8")).hexdigest()[:16])
    with _SIM_MODEL_CACHE_LOCK:
        cached = _SIM_MODEL_CACHE.get(key)
        if cached is not None:
            _SIM_MODEL_CACHE.move_to_end(key)
            return cached
    if runner_name == 'tetramax_fault_sim':
        parsed = prepare_netlist(netlist)
    else:
        from atpgllm.training.reward_function_factory import RewardFunctionFactory as RF
        parsed = prepare_netlist(netlist, _gates(), RF.DECL_RE, RF.NAME_RE)
    with _SIM_MODEL_CACHE_LOCK:
        _SIM_MODEL_CACHE[key] = parsed
        _SIM_MODEL_CACHE.move_to_end(key)
        while len(_SIM_MODEL_CACHE) > _SIM_MODEL_CACHE_MAX:
            _SIM_MODEL_CACHE.popitem(last=False)
    return parsed


@lru_cache(maxsize=4)
def _load_gates_cached(path_str: str):
    with open(path_str, encoding='utf-8') as f:
        return json.load(f)


def _gates():
    return _load_gates_cached(str(resolve_sim_config_path()))


def run_fault_simulation(input_vector, output_vector, fault, netlist=None, *,
                         model=None, doc_id=None, cancel=None):
    """The tool's simulation: the configured simulator's Good/Bad table for one
    vector (an ``error`` column when it rejects the request). Pass ``model``
    from :func:`simulation_model` to reuse a parsed netlist."""
    runner = resolve_fault_sim_runner()
    model = model if model is not None else simulation_model(netlist)
    if runner.__name__ == 'tetramax_fault_sim':
        return runner(input_vector, output_vector, fault, model, cancel=cancel)
    return runner(input_vector, output_vector, fault, model, _gates(), module_name=doc_id)


async def fault_simulation_tool_handler(input_vector, output_vector, fault, doc_id, netlist,
                                        expected_doc_id=None, expected_fault=None, cancel=None,
                                        view=None) -> str:
    """Execute off the event loop; cancellation waits for supervised cleanup."""
    if not isinstance(fault, str):
        raise TypeError("fault must be a string such as 'sa0 <net>'")
    if not isinstance(doc_id, str):
        raise TypeError("doc_id must be the netlist's doc_id string")
    if expected_doc_id is not None and str(doc_id) != str(expected_doc_id):
        raise ValueError("Tool document does not match the authoritative problem")
    if expected_fault is not None and fault.strip() != expected_fault.strip():
        raise ValueError("Tool fault does not match the authoritative problem")
    _require_bit_mapping("input_vector", input_vector)
    _require_bit_mapping("output_vector", output_vector)
    cancelled = cancel if cancel is not None else threading.Event()
    def filled(model):
        """Under prompt v2 a net left out of a call is x (don't care)."""
        if prompt_version() != 2:
            return input_vector, output_vector
        return (fill_dont_cares(input_vector, list(getattr(model, 'input_nets', None) or [])),
                fill_dont_cares(output_vector, list(getattr(model, 'output_nets', None) or [])))

    def execute():
        model = simulation_model(netlist)
        inputs, outputs = filled(model)
        snapshot = run_fault_simulation(inputs, outputs, fault, model=model,
                                        doc_id=doc_id, cancel=cancelled)
        if 'error' in snapshot.columns:
            # The simulator rejected the request (malformed vector, unknown net):
            # a model error, labelled like every other rejected call.
            return f"Tool execution failed: {snapshot.loc[0, 'error']}"
        return observation(snapshot, fault, view, outputs=model.output_nets, model=model)
    task = asyncio.create_task(asyncio.to_thread(execute))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancelled.set()
        try:
            await asyncio.shield(task)
        except Exception:
            pass
        raise


def max_tool_calls():
    """``GRPO_MAX_TOOL_CALLS``: executed tool calls allowed per GRPO completion.

    Unset or 0 means no cap (the loop then stops only at the context limit).
    A completion that asks for one more call after the cap ends there, with the
    call unexecuted, as the evaluator's ``tool_round_limit`` does.
    """
    value = os.environ.get("GRPO_MAX_TOOL_CALLS", "").strip()
    if not value:
        return None
    cap = int(value)
    if cap < 0:
        raise ValueError("GRPO_MAX_TOOL_CALLS must be zero (no cap) or positive")
    return cap or None


def executed_tool_calls(completion) -> int:
    """Tool answers already appended to a completion (a message list)."""
    if not isinstance(completion, list):
        return 0
    return sum(1 for message in completion if isinstance(message, dict) and message.get("role") == "tool")


def may_call_again(completion, cap) -> bool:
    """Whether a completion may have one more tool call executed under ``cap``."""
    return cap is None or executed_tool_calls(completion) < cap


def tool_deadline_s():
    return acquire_timeout_s() + per_run_timeout_s() + 20


class ToolContext(dict):
    """The problem a tool call is checked and run against (``netlist``,
    ``expected_doc_id``, ``expected_fault``, optionally ``view``), given by
    the caller instead of parsed from the prompt; graph-conditioned prompts
    carry no netlist."""


def _execute_tool(item, functions, cancelled):
    call, prompt = item
    try:
        name = call.get('name')
        if name not in functions:
            raise ValueError(f'Unknown tool: {name}')
        args = call.get('arguments', {})
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict) or set(args) != {'input_vector','output_vector','fault','doc_id'}:
            raise ValueError('Tool arguments must match the fault_simulation_tool schema')
        args = dict(args)
        args.update(prompt if isinstance(prompt, ToolContext) else ToolHelper.context(prompt))
        if name == 'fault_simulation_tool':
            args['cancel'] = cancelled
        fn = functions[name]
        value = fn(**args)
        if asyncio.iscoroutine(value):
            value = asyncio.run(value)
        return str(value), False
    except (ValueError, TypeError, SyntaxError) as exc:
        return f'Tool execution failed: {exc}', False
    except (SimulationError, OSError, MemoryError) as exc:
        # The synchronized abort only carries a boolean across ranks. Preserve
        # the original cause and diagnostics path in this rank's training log.
        print(f'[tools] {type(exc).__name__}: {exc}', flush=True)
        return f'Tool infrastructure failed: {exc}', True
    except Exception as exc:
        # Other errors come from simulating model-authored arguments; aborting
        # every rank on them would let one malformed sample end the run.
        print(f'[tools] {type(exc).__name__} treated as a tool error: {exc}', flush=True)
        return f'Tool execution failed: {exc}', False

def execute_tool_batch(calls, prompts, functions):
    """Concurrent independent tools, preserving order and infrastructure failures."""
    cancelled = threading.Event()
    with ThreadPoolExecutor(max_workers=min(16, max(1,len(calls)))) as executor:
        try:
            return list(executor.map(lambda item: _execute_tool(item, functions, cancelled), zip(calls,prompts)))
        except BaseException:
            cancelled.set()
            raise


def _vector_as_read(vector):
    """A vector the way the simulator reads it, with its nets in any order.
    Values stay exactly as written, so ``" 1"`` and ``1`` remain different."""
    if isinstance(vector, dict):
        try:
            return ('dict', json.dumps(vector, sort_keys=True, default=str))
        except TypeError:
            return ('raw', repr(vector))
    if isinstance(vector, str) and not vector.strip().startswith('{'):
        try:
            pairs = [field.rsplit(':' if ':' in field else '=', 1) for field in vector.split(',')]
            pairs = [(net.strip(), bit.strip()) for net, bit in pairs]
        except ValueError:
            return ('raw', vector)
        if len({net for net, _ in pairs}) == len(pairs):
            return ('text', tuple(sorted(pairs)))
    return ('raw', json.dumps(vector, default=str))


def _output_nets(outputs):
    """The output nets in their given order when every claimed value is a
    valid bit or don't-care (x), since the simulator then never reads the
    values; otherwise the vector exactly as written, because an invalid value
    is an error."""
    if isinstance(outputs, dict):
        if all(type(bit) in (int, str) and bit in (0, 1, '0', '1', 'x', 'X') for bit in outputs.values()):
            return ('names', tuple(outputs))
    elif isinstance(outputs, str):
        read = _vector_as_read(outputs)
        if read[0] == 'text' and all(bit in ('0', '1', 'x', 'X') for _, bit in read[1]):
            return ('names', tuple(net for net, _ in read[1]))
    return ('raw', json.dumps(outputs, default=str))


def repeat_key(call):
    """Two calls with the same key get the same observation from the tool: the
    same input vector, the same output nets, the same fault and the same
    circuit. Everything the tool checks is compared as written, so a call the
    tool rejects never shares a key with one it accepts."""
    arguments = call.get('arguments')
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    return (call.get('name'), _vector_as_read(arguments.get('input_vector')),
            _output_nets(arguments.get('output_vector')),
            json.dumps(arguments.get('fault'), default=str),
            json.dumps(arguments.get('doc_id'), default=str),
            tuple(sorted(arguments)))


class ToolScheduler:
    """Keep slow simulations running while ready trajectories resume generation.

    All collectives occur on the trainer thread. Trajectory indices, token masks,
    log probabilities and full-group optimization stay with the existing loop.
    A call that repeats an earlier call of the same trajectory is answered with
    the earlier observation instead of running the simulator again.
    """
    def __init__(self, functions):
        self.functions = functions
        self.cancelled = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=16)
        self.pending = {}
        self.observed = {}  # (trajectory index, repeat_key) -> tool result
        self.reused = 0
        self.pipelined = os.environ.get('TMAX_PIPELINED_TOOLS', '0') == '1'

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cancelled.set()
        self.executor.shutdown(wait=True, cancel_futures=True)

    def take(self, trainer, calls, indices, prompts):
        import torch
        from concurrent.futures import Future
        for call, index in zip(calls, indices):
            if index in self.pending:
                raise RuntimeError('Duplicate in-flight tool for a trajectory')
            key = repeat_key(call)
            if key is not None and (index, key) in self.observed:
                future = Future()
                future.set_result((self.observed[(index, key)], False))
                self.reused += 1
            else:
                future = self.executor.submit(
                    _execute_tool, (call, prompts[index]), self.functions, self.cancelled)
            self.pending[index] = (call, future)
        while True:
            ready = [idx for idx, (_, future) in self.pending.items() if future.done()]
            if not self.pipelined:
                ready = list(self.pending)
                for _, future in self.pending.values():
                    future.result()
                break
            flags = torch.tensor([bool(ready), bool(self.pending)], device=trainer.accelerator.device)
            if trainer.accelerator.num_processes > 1:
                flags = trainer.accelerator.gather(flags).reshape(-1, 2).any(dim=0)
            if flags[0].item() or not flags[1].item():
                break
            time.sleep(0.05)
        selected = [self.pending.pop(index) for index in ready]
        outcomes = [future.result() for _, future in selected]
        for index, (call, _), (result, failed) in zip(ready, selected, outcomes):
            key = repeat_key(call)
            if key is not None and not failed:
                self.observed[(index, key)] = result
        return [call for call, _ in selected], ready, outcomes


class ToolTrace:
    """Per trajectory, the text the model wrote in each turn and the tool calls
    that ran between turns, as recorded by the tool loop. The reward reads it
    (``tool_trace``) instead of re-parsing the decoded completion, where the
    model could write a ``<tool_response>`` of its own."""

    def __init__(self, first_turns):
        self.traces = [{'turns': [text], 'calls': []} for text in first_turns]

    def called(self, indices, calls, outcomes):
        for index, call, (result, _) in zip(indices, calls, outcomes):
            arguments = call.get('arguments')
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            self.traces[index]['calls'].append({'arguments': arguments, 'result': result})

    def continued(self, indices, texts):
        for index, text in zip(indices, texts):
            self.traces[index]['turns'].append(text)


def abort_on_simulator_failure(trainer, failed):
    """All DDP ranks stop before continuation or optimization on an infra failure."""
    import torch
    flag = torch.tensor([int(failed)], device=trainer.accelerator.device)
    if trainer.accelerator.num_processes > 1:
        flag = trainer.accelerator.gather(flag)
    if flag.any().item():
        raise SimulationError('TetraMAX infrastructure failure on a rank; no update performed. '
                              'Inspect simulator diagnostics and resume after recovery.')


# =============================================================================
# TOOL HELPER
# =============================================================================
class ToolHelper:
    netlist_re = re.compile(r"\{\s*['\"]doc_id['\"]\s*:\s*['\"][^\"\']+['\"]\s*,\s*['\"]netlist['\"]\s*:\s*(?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")\s*\}")
    
    @classmethod
    def context(cls, prompt):
        if isinstance(prompt, list):
            prompt = '\n'.join(str(m.get('content','')) for m in prompt if m.get('role') == 'user')
        document = cls.get_document(prompt)
        if not isinstance(document, dict):
            raise ValueError(document)
        # The authoritative instruction precedes the embedded Verilog document.
        match = re.search(r'\b(sa[01])\s+([^\s\"\']+)', prompt)
        if match is None:
            raise ValueError('Missing authoritative target fault')
        return {'netlist':document['netlist'], 'expected_doc_id':document['doc_id'],
                'expected_fault':match[1]+' '+match[2]}

    @classmethod
    def get_document(cls, prompt: str) -> str:
        match = cls.netlist_re.search(prompt)
        if match:
            try:
                return ast.literal_eval(match.group(0))
            except:
                return "Could not parse the document."
        return "Could not find the document."
    
    @classmethod
    def get_netlist(cls, prompt: str) -> str:
        document = cls.get_document(prompt)
        if isinstance(document, dict):
            return document.get("netlist", "Could not find the netlist in the document.")
        return "Could not find the netlist in the document."
    
    @classmethod
    def get_doc_id(cls, prompt: str) -> str:
        document = cls.get_document(prompt)
        if isinstance(document, dict):
            return document.get("doc_id", "Could not find the doc_id in the document.")
        return "Could not find the doc_id in the document."
