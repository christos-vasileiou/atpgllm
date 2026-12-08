#!/usr/bin/env python
"""Build a difficulty-weighted synthetic SFT dataset for ``FAULT_SIM_TOOL_VIEW=causal``.

Constructs SFT trajectories directly from completed STaR-RFT rounds (``round_*/gen``)
so a short (e.g. 30-step) SFT run gently shifts the Round-10 policy to read and act on
the compact ``"Causal"`` JSON block (``status``, ``driver`` / ``fix_candidates``,
``d_frontier`` / ``blocking_sides``, ``diff_pos``).

Three complementary pools per difficulty bin (all verified with ``fast_fault_sim`` and
formatted with ``FAULT_SIM_TOOL_VIEW=causal`` + ``SFT_READ_OUTPUTS=1``):
  - ``kept``: Policy's own detecting trajectories (from ``sft_single.jsonl`` and
    unhinted detected ``slots.shard*.jsonl``), with every tool response re-simulated
    into ``causal`` JSON and post-tool ``<think>`` leads upgraded with explicit
    output-pair + ``Causal`` readings.
  - ``retry``: Multi-turn causal repair paths built from unhinted missed slots via
    ``RepairSearch`` (failed context calls masked with ``assistant_train=False``,
    followed by causal-reading repair calls until detection).
  - ``stop``: Effortful honest stops built from unhinted missed slots with >= 4
    unique calls (calls masked, final turn reads ``Causal`` and outputs ``NOT_DETECTED``).

Default target distribution (960 examples = 30 steps x 32 effective batch size):
  easy=8%, medium=12%, hard=22%, very_hard=26%, random_never_detects=32%.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "retry"))

DEFAULT_LEVELS = ("easy", "medium", "hard", "very_hard", "random_never_detects")
DEFAULT_WEIGHTS = {
    "easy": 0.08,
    "medium": 0.12,
    "hard": 0.22,
    "very_hard": 0.26,
    "random_never_detects": 0.32,
}

_THINK_BLOCK_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.DOTALL)


def parse_weights(spec: str) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        level, val = item.split("=", 1)
        weights[level.strip()] = float(val.strip())
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Difficulty weights must sum to a positive number")
    return {k: v / total for k, v in weights.items()}


def allocate_quotas(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    """Largest-remainder integer allocation summing exactly to ``total``."""
    raw = {k: total * w for k, w in weights.items()}
    quotas = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(quotas.values())
    order = sorted(raw, key=lambda k: (raw[k] - quotas[k], k), reverse=True)
    for k in order[:remainder]:
        quotas[k] += 1
    return quotas


def _parse_args_dict(arguments: Any) -> Optional[Dict[str, Any]]:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    out = dict(arguments)
    for key in ("input_vector", "output_vector"):
        val = out.get(key)
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except json.JSONDecodeError:
                return None
        if not isinstance(val, dict):
            return None
        out[key] = val
    return out


def _infer_circuit_kind(user_content: str, explicit: Optional[str] = None) -> str:
    if explicit in ("combinational", "sequential"):
        return explicit
    return "sequential" if "Scan chain (" in (user_content or "") else "combinational"


def _msg_content(msg: Dict[str, Any]) -> str:
    """Combine Inkling ``reasoning_content`` and ``content`` into a ``<think>`` string."""
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning}\n</think>\n\n{content}" if content else f"<think>\n{reasoning}\n</think>"
    return content


def _sft_call_with_reasoning(slot_message: Dict[str, Any]) -> Dict[str, Any]:
    from atpgllm.training.retry_trajectories import sft_first_call
    merged = dict(slot_message, content=_msg_content(slot_message))
    return sft_first_call(merged)


def _prepend_think_lead(content: str, lead: str) -> str:
    """Place ``lead`` at the start of an assistant turn's ``<think>`` block."""
    content = content or ""
    lead = lead.strip()
    if not lead:
        return content
    match = _THINK_BLOCK_RE.match(content)
    if match:
        inner, rest = match.group(1).strip(), match.group(2)
        # Drop duplicate stock prefix if already present.
        if inner.startswith(lead):
            new_inner = inner
        else:
            new_inner = f"{lead}\n{inner}" if inner else lead
        return f"<think>\n{new_inner}\n</think>\n\n{rest.lstrip()}" if rest.strip() else f"<think>\n{new_inner}\n</think>"
    return f"<think>\n{lead}\n</think>\n\n{content.lstrip()}" if content.strip() else f"<think>\n{lead}\n</think>"


def _simulate_causal(model: Any, vector: Dict[str, Any], output_vector: Dict[str, Any],
                     fault: str, outputs: Sequence[str]) -> Optional[Tuple[str, str]]:
    """Return ``(full_json, causal_json)`` for one vector using ``fast_fault_sim``."""
    from atpgllm.training.tools import observation, run_fault_simulation
    snap = run_fault_simulation(vector, output_vector, fault, model=model)
    if "error" in snap.columns:
        return None
    full_json = snap[["Good Machine", "Bad Machine"]].to_json()
    causal_json = observation(snap, fault, view="causal", outputs=list(outputs), model=model)
    return full_json, causal_json


def _upgrade_kept_one(job: Tuple[Dict[str, Any], str, str, str]) -> Dict[str, Any]:
    """Upgrade one kept detecting SFT example so every tool response is ``causal`` JSON."""
    row, level, source_tag, fault_hint = job
    os.environ["FAULT_SIM_BACKEND"] = "fast"
    os.environ["SFT_READ_OUTPUTS"] = "1"
    from atpgllm.training.retry_trajectories import STOCK_CALL_RE, STOCK_LEAD_RE
    from atpgllm.training.tool_feedback import (
        causal_reading_sentence,
        detected_sentence,
        read_snapshot,
        undetected_sentence,
        with_outputs,
    )
    from atpgllm.training.tools import TOOLS, ToolHelper, simulation_model

    try:
        messages = deepcopy(row["messages"])
        user = next(m["content"] for m in messages if m["role"] == "user")
        doc = ToolHelper.get_document(user)
        if not doc or not doc.get("netlist"):
            return {"status": "no_netlist"}
        model = simulation_model(doc["netlist"])
        outputs = list(getattr(model, "output_nets", None) or [])

        # Infer fault from tool call if not provided.
        fault = fault_hint
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                args = _parse_args_dict(m["tool_calls"][0]["function"]["arguments"])
                if args and args.get("fault"):
                    fault = str(args["fault"]).strip()
                    if not outputs:
                        outputs = list(args["output_vector"])
                    break
        if not fault or not outputs:
            return {"status": "no_fault_or_outputs"}

        # Walk assistant/tool pairs, re-simulate each call into causal JSON,
        # and upgrade each post-tool assistant turn to read the Causal block.
        upgraded = []
        last_causal: Optional[str] = None
        last_detected = False
        causal_statuses: List[str] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role")
            if role in ("system", "user"):
                upgraded.append(msg)
                i += 1
                continue
            if role == "assistant":
                content = msg.get("content") or ""
                if msg.get("tool_calls"):
                    if STOCK_CALL_RE.search(content):
                        content = STOCK_CALL_RE.sub("", content).rstrip() + "\n\n"
                    if last_causal is not None:
                        reading = read_snapshot(last_causal, fault, outputs)
                        lead = with_outputs(
                            detected_sentence(reading) if reading.detected else undetected_sentence(reading),
                            last_causal,
                            outputs,
                            enabled=True,
                        )
                        c_line = causal_reading_sentence(last_causal)
                        if c_line:
                            lead = f"{lead} {c_line}"
                        content = _prepend_think_lead(content, lead)
                    msg["content"] = content
                    upgraded.append(msg)
                    if i + 1 >= len(messages) or messages[i + 1].get("role") != "tool":
                        return {"status": "missing_tool_response"}
                    args = _parse_args_dict(msg["tool_calls"][0]["function"]["arguments"])
                    if args is None:
                        return {"status": "bad_tool_args"}
                    sim = _simulate_causal(model, args["input_vector"], args["output_vector"], fault, outputs)
                    if sim is None:
                        return {"status": "sim_error"}
                    _, causal_json = sim
                    causal_obj = json.loads(causal_json).get("Causal") or {}
                    causal_statuses.append(str(causal_obj.get("status", "unknown")))
                    last_causal = causal_json
                    last_detected = read_snapshot(causal_json, fault, outputs).detected
                    tool_msg = deepcopy(messages[i + 1])
                    tool_msg["content"] = causal_json
                    upgraded.append(tool_msg)
                    i += 2
                    continue
                # Final assistant turn (no tool_calls).
                if last_causal is None or not last_detected:
                    return {"status": "not_detected_at_final"}
                reading = read_snapshot(last_causal, fault, outputs)
                lead = with_outputs(detected_sentence(reading), last_causal, outputs, enabled=True)
                c_line = causal_reading_sentence(last_causal)
                if c_line:
                    lead = f"{lead} {c_line}"
                if STOCK_LEAD_RE.search(content):
                    content = STOCK_LEAD_RE.sub(lambda _: lead + " ", content)
                else:
                    content = _prepend_think_lead(content, lead)
                msg["content"] = content
                upgraded.append(msg)
                i += 1
                continue
            # Unexpected message role
            return {"status": f"unexpected_role:{role}"}

        if not last_detected:
            return {"status": "not_detected"}
        num_asst = sum(1 for m in upgraded if m["role"] == "assistant")
        problem = (row.get("star") or {}).get("problem") or [doc.get("doc_id", ""), fault]
        return {
            "status": "ok",
            "example": {
                "messages": upgraded,
                "tools": row.get("tools") or TOOLS,
                "assistant_train": [True] * num_asst,
                "causal_meta": {
                    "pool": "kept",
                    "source": source_tag,
                    "difficulty": level,
                    "kind": _infer_circuit_kind(user),
                    "problem": list(problem),
                    "causal_statuses": causal_statuses,
                },
            },
        }
    except Exception as exc:
        return {"status": f"error:{type(exc).__name__}:{exc}"[:200]}


def _build_retry_one(job: Tuple[Dict[str, Any], int, int, int]) -> Dict[str, Any]:
    """Run ``RepairSearch`` on one unhinted missed slot and assemble a causal retry trajectory."""
    slot, max_steps, max_flips, max_calls = job
    os.environ["FAULT_SIM_BACKEND"] = "fast"
    os.environ["SFT_READ_OUTPUTS"] = "1"
    from build_retry_sft import _slot_calls
    from atpgllm.training.retry_repair import RepairSearch, fast_simulator, fast_structure
    from atpgllm.training.retry_trajectories import (
        outputs_of,
        retry_example_from_context,
        sft_first_call,
    )
    from atpgllm.training.tool_feedback import read_snapshot
    from atpgllm.training.tools import TOOLS, ToolHelper, simulation_model

    try:
        parsed = _slot_calls(slot)
        if parsed is None:
            return {"status": "bad_slot"}
        user, calls = parsed
        if len(calls) >= max_calls:
            return {"status": "no_call_left"}
        doc = ToolHelper.get_document(user)
        if not doc or not doc.get("netlist"):
            return {"status": "no_netlist"}
        netlist, doc_id = doc["netlist"], doc["doc_id"]
        fault = slot["fault"]
        model = simulation_model(netlist)
        outputs = list(getattr(model, "output_nets", None) or list(calls[-1][1]["output_vector"]))
        structure = fast_structure(netlist)
        sim_full = fast_simulator(structure, fault, outputs)
        seed_key = json.dumps(
            [slot.get("problem"), slot.get("_round"), slot.get("seed"), slot.get("completion_slot")],
            sort_keys=True,
        )
        seed = int(hashlib.sha256(seed_key.encode()).hexdigest()[:8], 16)
        search = RepairSearch(
            structure,
            sim_full,
            fault,
            list(calls[-1][1]["input_vector"]),
            outputs,
            seed=seed,
            max_flips=max_flips,
        )

        # Convert existing missed calls into causal JSON context and verify none detect.
        context = []
        tried = []
        causal_statuses: List[str] = []
        last_full_snap = None
        for msg, args, _ in calls:
            sim = _simulate_causal(model, args["input_vector"], args["output_vector"], fault, outputs)
            if sim is None:
                return {"status": "context_sim_error"}
            full_json, causal_json = sim
            if read_snapshot(causal_json, fault, outputs).detected:
                return {"status": "context_already_detects"}
            causal_statuses.append(str((json.loads(causal_json).get("Causal") or {}).get("status", "unknown")))
            context.append((_sft_call_with_reasoning(msg), causal_json))
            tried.append(dict(args["input_vector"]))
            last_full_snap = full_json

        step_budget = min(max_steps, max_calls - len(calls))
        raw_steps = search.path(
            dict(calls[-1][1]["input_vector"]),
            start_snapshot=last_full_snap,
            max_steps=step_budget,
            avoid=tried[:-1],
        )
        if not raw_steps:
            return {"status": "no_path"}

        previous = search.explain(dict(calls[-1][1]["input_vector"]), last_full_snap)
        steps = []
        for s in raw_steps:
            out_vec = outputs_of(s.observation.snapshot, outputs)
            sim = _simulate_causal(model, s.observation.vector, out_vec, fault, outputs)
            if sim is None:
                return {"status": "step_sim_error"}
            full_json, causal_json = sim
            causal_statuses.append(str((json.loads(causal_json).get("Causal") or {}).get("status", "unknown")))
            steps.append({
                "vector": dict(s.observation.vector),
                "changes": [list(c) for c in s.changes],
                "snapshot": causal_json,
                "prev_reading": previous.reading,
                "prev_blockers": list(previous.blockers),
            })
            previous = search.explain(dict(s.observation.vector), full_json)

        prompt = [m for m in slot["prompt_messages"] if m["role"] in ("system", "user")]
        example = retry_example_from_context(prompt, context, steps, fault, doc_id, outputs, TOOLS)
        example["causal_meta"] = {
            "pool": "retry",
            "source": slot.get("_round", "unknown"),
            "difficulty": slot["difficulty"],
            "kind": _infer_circuit_kind(user, slot.get("kind")),
            "problem": list(slot.get("problem") or [doc_id, fault]),
            "causal_statuses": causal_statuses,
            "context_calls": len(context),
            "repair_steps": len(steps),
        }
        return {"status": "ok", "example": example}
    except Exception as exc:
        return {"status": f"error:{type(exc).__name__}:{exc}"[:200]}


def _build_stop_one(job: Tuple[Dict[str, Any], int]) -> Dict[str, Any]:
    """Assemble one effortful causal honest-stop example (>= min_unique_calls unique misses)."""
    slot, min_unique_calls = job
    os.environ["FAULT_SIM_BACKEND"] = "fast"
    os.environ["SFT_READ_OUTPUTS"] = "1"
    from build_retry_sft import _executed_calls
    from atpgllm.training.retry_trajectories import honest_stop_example, sft_first_call
    from atpgllm.training.tool_feedback import read_snapshot
    from atpgllm.training.tools import TOOLS, ToolHelper, simulation_model

    try:
        parsed = _executed_calls(slot)
        if parsed is None:
            return {"status": "bad_slot"}
        user, calls = parsed
        unique_vecs = {json.dumps(args["input_vector"], sort_keys=True) for _, args, _ in calls}
        if len(unique_vecs) < min_unique_calls:
            return {"status": "too_few_unique_calls"}
        doc = ToolHelper.get_document(user)
        if not doc or not doc.get("netlist"):
            return {"status": "no_netlist"}
        netlist, doc_id = doc["netlist"], doc["doc_id"]
        fault = slot["fault"]
        model = simulation_model(netlist)
        outputs = list(getattr(model, "output_nets", None) or list(calls[-1][1]["output_vector"]))

        context = []
        causal_statuses: List[str] = []
        for msg, args, _ in calls:
            sim = _simulate_causal(model, args["input_vector"], args["output_vector"], fault, outputs)
            if sim is None:
                return {"status": "sim_error"}
            _, causal_json = sim
            if read_snapshot(causal_json, fault, outputs).detected:
                return {"status": "call_detects"}
            causal_statuses.append(str((json.loads(causal_json).get("Causal") or {}).get("status", "unknown")))
            context.append((_sft_call_with_reasoning(msg), causal_json))

        prompt = [m for m in slot["prompt_messages"] if m["role"] in ("system", "user")]
        example = honest_stop_example(prompt, context, fault, outputs, TOOLS)
        example["causal_meta"] = {
            "pool": "stop",
            "source": slot.get("_round", "unknown"),
            "difficulty": slot["difficulty"],
            "kind": _infer_circuit_kind(user, slot.get("kind")),
            "problem": list(slot.get("problem") or [doc_id, fault]),
            "causal_statuses": causal_statuses,
            "context_calls": len(context),
            "unique_calls": len(unique_vecs),
        }
        return {"status": "ok", "example": example}
    except Exception as exc:
        return {"status": f"error:{type(exc).__name__}:{exc}"[:200]}


def _load_kept_candidates(rft_dir: Path, max_per_problem: int, seed: int) -> Dict[str, List[Tuple[Dict[str, Any], str, str, str]]]:
    """Collect unhinted detecting examples from ``sft_single.jsonl`` and detected unhinted slots."""
    from build_retry_sft import _slot_calls
    from atpgllm.training.retry_trajectories import sft_first_call
    from atpgllm.training.tools import TOOLS

    rng = random.Random(seed)
    by_level_prob: Dict[str, Dict[Tuple[str, ...], List[Tuple[Dict[str, Any], str, str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    # 1. Harvested sft_single.jsonl (already unhinted and verified across rounds).
    for path in sorted(glob.glob(str(rft_dir / "round_*" / "gen" / "sft_single.jsonl"))):
        rname = Path(path).parent.parent.name
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                star = row.get("star") or {}
                lvl = star.get("difficulty")
                if lvl not in DEFAULT_LEVELS:
                    continue
                prob = tuple(star.get("problem") or ())
                fault = prob[1] if len(prob) >= 2 else ""
                by_level_prob[lvl][prob].append((row, lvl, f"{rname}/sft_single", fault))

    # 2. Unhinted detected slots (adds multi-turn detections and extra hard/very_hard detections).
    for path in sorted(glob.glob(str(rft_dir / "round_*" / "gen" / "slots.shard*.jsonl"))):
        rname = Path(path).parent.parent.name
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                slot = json.loads(line)
                lvl = slot.get("difficulty")
                if lvl not in DEFAULT_LEVELS:
                    continue
                if slot.get("hint_mode") != "none" or slot.get("status") != "FINAL":
                    continue
                if not (slot.get("facts") or {}).get("detected"):
                    continue
                parsed = _slot_calls(slot)
                if parsed is None:
                    continue
                _, calls = parsed
                # Reconstruct clean SFT messages from prompt + calls + final assistant turn.
                prompt = [m for m in slot["prompt_messages"] if m["role"] in ("system", "user")]
                final_asst = next(
                    (m for m in reversed(slot["messages"]) if m["role"] == "assistant" and not m.get("tool_calls")),
                    None,
                )
                if final_asst is None:
                    continue
                msgs = deepcopy(prompt)
                for c_msg, _, tool_txt in calls:
                    msgs.append(_sft_call_with_reasoning(c_msg))
                    msgs.append({"role": "tool", "name": "fault_simulation_tool", "content": tool_txt})
                msgs.append({"role": "assistant", "content": _msg_content(final_asst)})
                row = {"messages": msgs, "tools": TOOLS, "star": {"problem": slot["problem"], "difficulty": lvl}}
                prob = tuple(slot.get("problem") or ())
                by_level_prob[lvl][prob].append((row, lvl, f"{rname}/slot", slot.get("fault") or ""))

    out: Dict[str, List[Tuple[Dict[str, Any], str, str, str]]] = {}
    for lvl, probs in by_level_prob.items():
        keys = sorted(probs)
        rng.shuffle(keys)
        items = []
        for k in keys:
            cands = probs[k]
            rng.shuffle(cands)
            items.extend(cands[:max_per_problem])
        out[lvl] = items
    return out


def _load_missed_candidates(
    rft_dir: Path,
    max_per_problem: int,
    max_calls: int,
    min_stop_unique: int,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """Collect unhinted missed slots for causal retry search and effortful honest stops."""
    from build_retry_sft import _executed_calls, _slot_calls

    rng = random.Random(seed + 1)
    retry_by_lvl: Dict[str, Dict[Tuple[str, ...], List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    stop_by_lvl: Dict[str, Dict[Tuple[str, ...], List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for path in sorted(glob.glob(str(rft_dir / "round_*" / "gen" / "slots.shard*.jsonl"))):
        rname = Path(path).parent.parent.name
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                slot = json.loads(line)
                lvl = slot.get("difficulty")
                if lvl not in DEFAULT_LEVELS:
                    continue
                if slot.get("hint_mode") != "none" or slot.get("status") not in ("FINAL", "EXHAUSTED"):
                    continue
                if (slot.get("facts") or {}).get("detected"):
                    continue
                if (slot.get("reward_components") or {}).get("detection", 0) >= 1:
                    continue
                slot["_round"] = rname
                prob = tuple(slot.get("problem") or ())

                parsed = _slot_calls(slot)
                if parsed is not None and len(parsed[1]) < max_calls:
                    retry_by_lvl[lvl][prob].append(slot)

                exec_parsed = _executed_calls(slot)
                if exec_parsed is not None:
                    unique_vecs = {json.dumps(a["input_vector"], sort_keys=True) for _, a, _ in exec_parsed[1]}
                    if len(unique_vecs) >= min_stop_unique:
                        stop_by_lvl[lvl][prob].append(slot)

    def sample_dict(src):
        res = {}
        for lvl, probs in src.items():
            keys = sorted(probs)
            rng.shuffle(keys)
            taken = []
            for k in keys:
                slots = probs[k]
                rng.shuffle(slots)
                taken.extend(slots[:max_per_problem])
            res[lvl] = taken
        return res

    return sample_dict(retry_by_lvl), sample_dict(stop_by_lvl)


def _filter_by_length(examples: List[Dict[str, Any]], tokenizer: Any, max_model_len: int) -> Tuple[List[Dict[str, Any]], int]:
    if tokenizer is None or max_model_len <= 0:
        return examples, 0
    from atpgllm.training.chat_length import chat_token_count
    from atpgllm.training.tools import TOOLS

    kept, dropped = [], 0
    for ex in examples:
        length = chat_token_count(tokenizer, ex["messages"], tools=ex.get("tools") or TOOLS)
        if length <= max_model_len:
            ex.setdefault("causal_meta", {})["tokens"] = length
            kept.append(ex)
        else:
            dropped += 1
    return kept, dropped


def _pick_kind_balanced(items: List[Dict[str, Any]], count: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Take up to ``count`` items balancing combinational and sequential 50/50 when available."""
    if count <= 0 or not items:
        return [], list(items)
    comb = [x for x in items if (x.get("causal_meta") or {}).get("kind") != "sequential"]
    seq = [x for x in items if (x.get("causal_meta") or {}).get("kind") == "sequential"]
    rng.shuffle(comb)
    rng.shuffle(seq)
    want_seq = min(len(seq), count // 2)
    want_comb = min(len(comb), count - want_seq)
    chosen = comb[:want_comb] + seq[:want_seq]
    rem_comb, rem_seq = comb[want_comb:], seq[want_seq:]
    for rem in (rem_seq, rem_comb):
        need = count - len(chosen)
        if need <= 0:
            break
        chosen.extend(rem[:need])
        del rem[:need]
    return chosen, rem_comb + rem_seq


def select_balanced_bin(
    quota: int,
    kept_pool: List[Dict[str, Any]],
    retry_pool: List[Dict[str, Any]],
    stop_pool: List[Dict[str, Any]],
    rng: random.Random,
    *,
    retry_share: float = 0.50,
    stop_max_share: float = 0.15,
) -> List[Dict[str, Any]]:
    """Select ``quota`` examples for one difficulty bin balancing retry, kept, honest stops, and circuit kind."""
    want_retry = min(len(retry_pool), int(round(quota * retry_share)))
    want_stop = min(len(stop_pool), int(round(quota * stop_max_share)))
    want_kept = min(len(kept_pool), quota - want_retry - want_stop)

    sel_retry, rem_retry = _pick_kind_balanced(retry_pool, want_retry, rng)
    sel_kept, rem_kept = _pick_kind_balanced(kept_pool, want_kept, rng)
    sel_stop, rem_stop = _pick_kind_balanced(stop_pool, want_stop, rng)
    chosen = sel_retry + sel_kept + sel_stop

    # Fill any shortfall preferring retry -> kept -> stop so exact quota is met whenever supply allows.
    for extra in (rem_retry, rem_kept, rem_stop):
        need = quota - len(chosen)
        if need <= 0:
            break
        take, _ = _pick_kind_balanced(extra, need, rng)
        chosen.extend(take)
    return chosen[:quota]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rft_dir", required=True, help="RFT run directory containing round_*/gen/")
    parser.add_argument("--out", required=True, help="Output directory for causal_sft.jsonl and report.json")
    parser.add_argument("--target_total", type=int, default=960,
                        help="Total SFT examples to output (default 960 = 30 steps x 32 batch)")
    parser.add_argument("--weights", default="easy=0.08,medium=0.12,hard=0.22,very_hard=0.26,random_never_detects=0.32",
                        help="Comma-separated difficulty=weight shares")
    parser.add_argument("--max_per_problem", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=4, help="Max RepairSearch steps per retry")
    parser.add_argument("--max_flips", type=int, default=3, help="Max simultaneous input flips in RepairSearch")
    parser.add_argument("--max_calls", type=int, default=8)
    parser.add_argument("--min_stop_unique", type=int, default=4,
                        help="Minimum unique valid calls for effortful honest-stop examples")
    parser.add_argument("--retry_share", type=float, default=0.50)
    parser.add_argument("--stop_max_share", type=float, default=0.15)
    parser.add_argument("--max_model_len", type=int, default=26368)
    parser.add_argument("--tokenizer", default="thinkingmachines/TML-d24-varloop-research",
                        help="Tokenizer name/path for length filtering (pass '' to skip)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    t0 = time.time()
    rft_dir = Path(args.rft_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = parse_weights(args.weights)
    quotas = allocate_quotas(args.target_total, weights)
    print(f"[causal-sft] Target total={args.target_total}, quotas={quotas}", flush=True)

    kept_cands = _load_kept_candidates(rft_dir, args.max_per_problem, args.seed)
    retry_cands, stop_cands = _load_missed_candidates(
        rft_dir, args.max_per_problem, args.max_calls, args.min_stop_unique, args.seed
    )

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    # Cap per-level worker jobs to a generous oversample factor so CPU build finishes quickly.
    kept_jobs = []
    retry_jobs = []
    stop_jobs = []
    for lvl, q in quotas.items():
        kept_jobs.extend(kept_cands.get(lvl, [])[: max(q * 2, 40)])
        retry_jobs.extend((s, args.max_steps, args.max_flips, args.max_calls) for s in retry_cands.get(lvl, [])[: max(q * 4, 80)])
        stop_jobs.extend((s, args.min_stop_unique) for s in stop_cands.get(lvl, [])[: max(q * 2, 40)])

    print(f"[causal-sft] Running workers={args.workers}: kept={len(kept_jobs)}, retry={len(retry_jobs)}, stop={len(stop_jobs)}", flush=True)
    status_counts = {"kept": Counter(), "retry": Counter(), "stop": Counter()}
    pools = {
        "kept": defaultdict(list),
        "retry": defaultdict(list),
        "stop": defaultdict(list),
    }

    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(_upgrade_kept_one, kept_jobs, chunksize=4):
            status_counts["kept"][res["status"]] += 1
            if res["status"] == "ok":
                ex = res["example"]
                pools["kept"][ex["causal_meta"]["difficulty"]].append(ex)

        for res in pool.imap_unordered(_build_retry_one, retry_jobs, chunksize=4):
            status_counts["retry"][res["status"]] += 1
            if res["status"] == "ok":
                ex = res["example"]
                pools["retry"][ex["causal_meta"]["difficulty"]].append(ex)

        for res in pool.imap_unordered(_build_stop_one, stop_jobs, chunksize=4):
            status_counts["stop"][res["status"]] += 1
            if res["status"] == "ok":
                ex = res["example"]
                pools["stop"][ex["causal_meta"]["difficulty"]].append(ex)

    # Length-filter each pool and select exact per-bin quotas.
    rng = random.Random(args.seed)
    dropped_len = Counter()
    final_examples: List[Dict[str, Any]] = []
    bin_summary: Dict[str, Any] = {}
    for lvl in DEFAULT_LEVELS:
        q = quotas.get(lvl, 0)
        if q <= 0:
            continue
        k_list, d_k = _filter_by_length(pools["kept"][lvl], tokenizer, args.max_model_len)
        r_list, d_r = _filter_by_length(pools["retry"][lvl], tokenizer, args.max_model_len)
        s_list, d_s = _filter_by_length(pools["stop"][lvl], tokenizer, args.max_model_len)
        dropped_len["kept"] += d_k
        dropped_len["retry"] += d_r
        dropped_len["stop"] += d_s

        # Deduplicate by (pool, problem) max_per_problem after length filtering.
        selected = select_balanced_bin(
            q,
            k_list,
            r_list,
            s_list,
            rng,
            retry_share=args.retry_share,
            stop_max_share=args.stop_max_share,
        )
        final_examples.extend(selected)
        pool_mix = Counter(ex["causal_meta"]["pool"] for ex in selected)
        kind_mix = Counter(ex["causal_meta"].get("kind", "combinational") for ex in selected)
        status_mix = Counter(st for ex in selected for st in ex["causal_meta"].get("causal_statuses", []))
        bin_summary[lvl] = {
            "quota": q,
            "selected": len(selected),
            "available": {"kept": len(k_list), "retry": len(r_list), "stop": len(s_list)},
            "pool_mix": dict(pool_mix),
            "kind_mix": dict(kind_mix),
            "causal_statuses": dict(status_mix),
        }

    rng.shuffle(final_examples)
    out_jsonl = out_dir / "causal_sft.jsonl"
    with open(out_jsonl, "w") as sink:
        for ex in final_examples:
            sink.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Write unique (netlist_id, fault) keys to parquet in the exact schema
    # scripts/star/rationalize.py:problem_keys reads for --exclude_problems.
    unique_probs = sorted({
        (str(prob[0]), str(prob[1]))
        for ex in final_examples
        for prob in [(ex.get("causal_meta") or {}).get("problem") or ()]
        if len(prob) >= 2 and prob[0] and prob[1]
    })
    sft_problems_path = out_dir / "sft_problems.parquet"
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(
        pa.Table.from_pydict({
            "netlist_id": [p[0] for p in unique_probs],
            "fault": [p[1] for p in unique_probs],
        }),
        sft_problems_path,
    )

    overall_kinds = Counter((ex.get("causal_meta") or {}).get("kind", "combinational") for ex in final_examples)
    report = {
        "rft_dir": str(rft_dir),
        "target_total": args.target_total,
        "selected_total": len(final_examples),
        "unique_problems": len(unique_probs),
        "sft_problems_parquet": str(sft_problems_path),
        "overall_kind_mix": dict(overall_kinds),
        "weights": weights,
        "quotas": quotas,
        "bins": bin_summary,
        "dropped_too_long": dict(dropped_len),
        "worker_status": {k: dict(v) for k, v in status_counts.items()},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(out_dir / "report.json", "w") as sink:
        json.dump(report, sink, indent=2)
    print(f"[causal-sft] Wrote {len(final_examples)} examples to {out_jsonl} in {report['elapsed_seconds']}s", flush=True)
    for lvl, info in bin_summary.items():
        print(f"  {lvl:22s}: {info['selected']:3d}/{info['quota']:3d}  mix={info['pool_mix']}  statuses={info['causal_statuses']}", flush=True)


if __name__ == "__main__":
    main()
