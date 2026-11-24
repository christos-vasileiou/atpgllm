"""The protocol prompt (``ATPG_PROMPT=v2``) and the three-valued vector rules it states.

Version 1 is the dataset's own system sentence ("You are an ATPG assistant used
to generate test patterns for structural Verilog netlists.") with the terse tool
schema. It says nothing about what detection is, what x means, how to read the
simulator's answer, that a miss calls for another call, or how the answer is
checked, so every behaviour had to come from SFT examples.

Version 2 replaces the system message of every prompt (SFT, RFT sampling, GDPO,
evaluation all build prompts through ``ConversationExample._prepare_record``)
and the tool schema (``atpgllm.training.tools.TOOLS``), and changes one rule of
the tool: an input or output left out of a call is x (don't care). Tool calls
in SFT rows then state their care bits only, as final answers already did.
The same process must use the same version everywhere, so it is read from the
environment once per process.
"""

from __future__ import annotations

import ast
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

NOT_DETECTED_FIELD = "NOT_DETECTED"

SYSTEM_PROMPT_V2 = """You are an ATPG assistant. You find a test vector that detects one stuck-at fault in a gate-level Verilog netlist, and you check every vector with fault_simulation_tool before you answer.

Values. Every net has one of three values: 1 (logic one), 0 (logic zero) or x (don't care, unknown). In a tool call and in your answer you write only 1 or 0. An input you leave out is x. So every input matters: give 1 or 0 to each input the test needs, and leave out only inputs whose value must not matter. A gate whose output depends on an x input gives x, and an x on the path hides the fault effect. In a sequential circuit the scan cells are extra inputs (their outputs) and extra outputs (their data inputs).

Detection. The tool returns every net in the Good Machine (the circuit without the fault) and in the Bad Machine (the circuit with the fault). The fault is detected when at least one primary output is 0 in one machine and 1 in the other. An output that is x in either machine does not count.

Procedure.
1. Plan the vector: the value the fault site needs (the opposite of its stuck value), a path from the fault site to a primary output, and the non-controlling value every side input of a gate on that path needs.
2. Call fault_simulation_tool with input_vector (the inputs you set) and output_vector (the Good Machine values you expect at the primary outputs).
3. Read the answer first: list the primary outputs as Good/Bad pairs, then say whether any pair is 0/1 or 1/0.
4. If no pair differs, the vector missed, and calling again is expected. Find why it missed: the fault site was not driven to the opposite of its stuck value, or the effect stopped at a gate whose side input is controlling or x. Change the inputs that cause it and call again with a new vector. You have at most 8 calls.
5. When a call detects the fault, answer with
INPUT_VECTOR: "<the inputs you set in that call, net: value>"
EXPECTED_OUTPUT: "<the Good Machine values at the primary outputs, net: value>"
DETECTED_FAULTS: "<the fault>"
Your answer is simulated again from the bits it states, with every input you leave out set to x, so it must state every bit the detection needs.
6. If no call detected the fault and you stop, write NOT_DETECTED: "<the fault>" instead of the three fields. Never claim a detection the simulator did not show."""


def prompt_version() -> int:
    """2 when ``ATPG_PROMPT`` is ``v2`` (or ``2``), else 1 (the dataset prompt)."""
    return 2 if os.environ.get("ATPG_PROMPT", "").strip().lower() in ("v2", "2") else 1


def system_prompt(dataset_system: str) -> str:
    """The system message for a record: the protocol prompt under v2, else the dataset's."""
    return SYSTEM_PROMPT_V2 if prompt_version() == 2 else dataset_system


def parse_assignment(vector: Any) -> Optional[List[Tuple[str, Any]]]:
    """``(net, value)`` pairs of a vector given as a dict, JSON text or ``a: 1, b: 0`` text.

    None when the text cannot be read as an assignment (the simulator then rejects it).
    """
    if isinstance(vector, dict):
        return [(str(net), value) for net, value in vector.items()]
    if not isinstance(vector, str):
        return None
    text = vector.strip()
    if not text:
        return []
    if text.startswith("{"):
        for loader in (json.loads, ast.literal_eval):
            try:
                value = loader(text)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(value, dict):
                return [(str(net), bit) for net, bit in value.items()]
        return None
    pairs = []
    for field in text.split(","):
        if not field.strip():
            continue
        sep = ":" if ":" in field else "="
        if sep not in field:
            return None
        net, bit = field.rsplit(sep, 1)
        pairs.append((net.strip(), bit.strip()))
    return pairs


def _is_dont_care(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "x"


def fill_dont_cares(vector: Any, nets: Sequence[str]) -> Any:
    """``vector`` with every net of ``nets`` it leaves out set to x, in ``nets`` order.

    Names outside ``nets`` are kept, so the simulator still rejects a call that
    names a net the circuit does not have. An unreadable vector is returned as is.
    """
    pairs = parse_assignment(vector)
    if pairs is None or not nets:
        return vector
    given = dict(pairs)
    filled: Dict[str, Any] = {net: given.get(net, "x") for net in nets}
    for net, value in pairs:
        filled.setdefault(net, value)
    return filled


def care_only(vector: Any) -> Any:
    """``vector`` without its x entries (how a v2 call or answer states don't cares)."""
    pairs = parse_assignment(vector)
    if pairs is None:
        return vector
    kept = {net: value for net, value in pairs if not _is_dont_care(value)}
    if isinstance(vector, str):
        return json.dumps(kept, ensure_ascii=False)
    return kept
