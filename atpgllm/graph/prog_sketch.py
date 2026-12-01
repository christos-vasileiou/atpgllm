"""Track 2, Design I3: Graph-Conditioned LLM Program Sketch Generator.

Bridges Designs I1 / I2 into the existing ``libatpgllm_test-program`` Granite 4.2 8B
pipeline via a clean, human-readable text sketch (following the proven text-hint
interface of ``atpgllm/multimodal/data.py`` rather than fragile latent tokens):

    // graph program sketch (top 5 high-leverage entries):
    //   pair 0: T0=0101x T1=1010x
    //   pair 1: T0=11001 T1=00110
    // uncovered cones: U14, U27 -> obs: out2

Provides ``inject_graph_sketch(record, sketch)`` compatible with
``libatpgllm_test-program/atpgllm/program/task.py::prompt_messages``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from atpgllm.graph.gen_dataset import ProgramCircuitSample, fast_detect_pair_sa_tf


def _fmt_vec(vec: Mapping[str, Any], inputs: Sequence[str]) -> str:
    return "".join(str(vec.get(n, "x")).strip().lower() if str(vec.get(n, "x")).strip().lower() in ("0", "1") else "x" for n in inputs)


def build_program_sketch(
    sample: ProgramCircuitSample,
    entries: Sequence[Dict[str, Any]],
    compiled: Optional[Any] = None,
    *,
    top_k: int = 5,
    max_cones: int = 8,
) -> str:
    """Format top-K candidate vectors/pairs + remaining uncovered structural cones as text."""
    lines = [f"// graph program sketch (top {min(top_k, len(entries))} high-leverage entries):"]
    for idx, entry in enumerate(entries[:top_k]):
        v0_s = _fmt_vec(entry["v0"], sample.inputs)
        if entry.get("type") == "tf" and entry.get("v1") is not None:
            v1_s = _fmt_vec(entry["v1"], sample.inputs)
            lines.append(f"//   pair {idx}: T0={v0_s} T1={v1_s}")
        else:
            lines.append(f"//   vec {idx}: V={v0_s}")

    if compiled is not None:
        cand_nets = sorted(sample.parsed.net_drivers.keys())
        uncov_sa = set(cand_nets)
        uncov_tf = set(cand_nets)
        for entry in entries[:top_k]:
            det = fast_detect_pair_sa_tf(compiled, cand_nets, sample.outputs, entry["v0"], entry.get("v1"))
            uncov_sa -= (det["sa0"] & det["sa1"])
            uncov_tf -= (det["t01"] & det["t10"])
        rem = sorted(uncov_sa | uncov_tf)[:max_cones]
        if rem:
            obs = ", ".join(sample.outputs[:6])
            lines.append(f"// uncovered cones: {', '.join(rem)} -> obs: {obs}")
        else:
            lines.append("// uncovered cones: none (sketch covers all fast-sim nets)")

    return "\n".join(lines)


def inject_graph_sketch(record: Mapping[str, Any], sketch: str) -> Dict[str, Any]:
    """Attach the graph sketch directly into a ``test-program`` record's ``user_content``."""
    updated = dict(record)
    user = str(updated.get("user_content") or "")
    if sketch and sketch not in user:
        updated["user_content"] = user.rstrip() + "\n\n" + sketch + "\n"
    updated["graph_sketch"] = sketch
    return updated
