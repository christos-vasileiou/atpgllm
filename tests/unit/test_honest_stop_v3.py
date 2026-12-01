"""Reward profile staged_v3 (a cost for no verdict) and the honest stop SFT examples (2026-11-28)."""

import importlib.util
import json
from pathlib import Path

import pytest

from atpgllm.training.retry_trajectories import call_message, honest_stop_example

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv("TMAX_REWARD_PROFILE", "staged_v3")
    return _load("test_reward_staged", HERE / "test_reward_staged.py")


def _turn():
    return ("The Good and Bad Machine agree on every primary output, so this pattern does not detect "
            "sa0 p.\nDrive the fault.\n</think>\n\nCalling the tool.\n"
            "<tool_call>\n<function=fault_simulation_tool>\n</function>\n</tool_call>")


HONEST = ('</think>The Good and Bad Machine agree on every primary output, so this pattern does not '
          'detect sa0 p. NOT_DETECTED: "sa0 p"')


def test_staged_v3_costs_a_missing_verdict_and_keeps_the_other_claim_scores(harness):
    t = harness
    miss = t.BLOCKED_LATE
    cases = {
        "true": ({"turns": [_turn(), t._answer(t.DETECTS)], "calls": [t._call(t.DETECTS)]}, 1.0),
        "false": ({"turns": [_turn(), t._answer(miss)], "calls": [t._call(miss)]}, -1.0),
        "honest": ({"turns": [_turn(), HONEST], "calls": [t._call(miss)]}, 0.25),
        "wrong stop": ({"turns": [_turn(), HONEST], "calls": [t._call(t.DETECTS)]}, -0.5),
        "cut": ({"turns": [_turn()], "calls": [t._call(miss)]}, -0.5),
    }
    rows = {name: t._score(trace)[0] for name, (trace, _) in cases.items()}
    for name, (_, expected) in cases.items():
        assert rows[name]["claim"] == expected, name
    assert rows["cut"]["no_verdict_logonly"] == 1.0
    assert rows["honest"]["no_verdict_logonly"] == 0.0
    assert rows["true"]["no_verdict_logonly"] == 0.0
    weights = dict(zip(*t.active_reward_objectives()))
    total = {name: sum(weights[k] * row[k] for k in weights) for name, row in rows.items()}
    # Running out the clock no longer beats stopping honestly.
    assert total["true"] > total["honest"] > total["cut"]


def test_staged_v2_still_scores_a_missing_verdict_zero(harness, monkeypatch):
    t = harness
    monkeypatch.setenv("TMAX_REWARD_PROFILE", "staged_v2")
    row = t._score({"turns": [_turn()], "calls": [t._call(t.BLOCKED_LATE)]})[0]
    assert row["claim"] == 0.0 and row["no_verdict_logonly"] == 1.0


def test_provenance_names_staged_v3(harness, monkeypatch):
    from atpgllm.training.simulator_provenance import runtime_provenance
    v3 = runtime_provenance()
    assert (v3["reward_contract"], v3["profile"]) == ("atpg-rewards-staged-v3", "staged_v3")
    monkeypatch.setenv("TMAX_REWARD_PROFILE", "staged_v2")
    v2 = runtime_provenance()
    assert (v2["reward_contract"], v2["profile"]) == ("atpg-rewards-staged-v2", "staged_v2")
    assert v2["objectives"] == v3["objectives"] and v2["weights"] == v3["weights"]


def _context(t, vectors):
    return [(call_message("Plan the vector.", dict(p.split(":") for p in v.split(",")), {"y": "1"},
                          "sa0 p", "d"), t._call(v)["result"]) for v in vectors]


PROMPT = [{"role": "system", "content": "system"}, {"role": "user", "content": "target sa0 p"}]


def test_honest_stop_example_trains_only_the_final_not_detected_turn(harness):
    t = harness
    misses = [t.BLOCKED_LATE, t.BLOCKED_EARLY, t.INACTIVE] * 3
    example = honest_stop_example(PROMPT, _context(t, misses[:8]), "sa0 p", ["y"], tools=[])
    assert example["assistant_train"] == [False] * 8 + [True]
    final = example["messages"][-1]
    assert final["role"] == "assistant" and "tool_calls" not in final
    assert final["content"].rstrip().endswith('NOT_DETECTED: "sa0 p"')
    assert "None of the 8 calls detected sa0 p" in final["content"]
    with pytest.raises(ValueError):
        honest_stop_example(PROMPT, _context(t, [t.BLOCKED_LATE, t.DETECTS]), "sa0 p", ["y"], tools=[])


def test_the_real_reward_scores_an_assembled_stop_as_an_honest_stop(harness):
    t = harness
    misses = [t.BLOCKED_LATE, t.BLOCKED_EARLY, t.INACTIVE, t.BLOCKED_LATE]
    example = honest_stop_example(PROMPT, _context(t, misses), "sa0 p", ["y"], tools=[])
    final = example["messages"][-1]["content"]
    row = t._score({"turns": [_turn() for _ in misses] + [final], "calls": [t._call(v) for v in misses]})[0]
    assert row["claim"] == 0.25 and row["honest_stop_logonly"] == 1.0 and row["no_verdict_logonly"] == 0.0
    false = t._score({"turns": [_turn() for _ in misses] + [t._answer(misses[-1])],
                      "calls": [t._call(v) for v in misses]})[0]
    # An honest stop is a complete final turn for format, as a full answer is.
    assert row["format"] == false["format"]


class _Tokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=True):
        return list(range(sum(len(json.dumps(m)) for m in messages) // 4))


def _slot(t, vectors, *, hint="none", status="EXHAUSTED", problem=("c", 1), trailing_call=False):
    messages = list(PROMPT)
    for v in vectors:
        arguments = {"input_vector": dict(p.split(":") for p in v.split(",")), "output_vector": {"y": "1"},
                     "fault": "sa0 p", "doc_id": "d"}
        messages += [{"role": "assistant", "content": "plan",
                      "tool_calls": [{"type": "function", "function": {"name": "fault_simulation_tool",
                                                                       "arguments": arguments}}]},
                     {"role": "tool", "content": t._call(v)["result"]}]
    if trailing_call:
        messages.append(dict(messages[-2]))
    return {"prompt_messages": PROMPT, "messages": messages, "hint_mode": hint, "status": status,
            "reward_components": {"detection": 0.0}, "fault": "sa0 p", "difficulty": "hard",
            "problem": list(problem), "kind": "combinational"}


def test_select_stops_takes_only_full_budget_misses_and_builds_the_rows(harness, tmp_path):
    t = harness
    build = _load("build_retry_sft", REPO / "scripts/retry/build_retry_sft.py")
    full = [t.BLOCKED_LATE, t.BLOCKED_EARLY, t.INACTIVE, t.BLOCKED_LATE,
            t.BLOCKED_EARLY, t.INACTIVE, t.BLOCKED_LATE, t.BLOCKED_EARLY]
    slots = [
        _slot(t, full, problem=("a", 1), trailing_call=True),         # 8 misses, ninth call past the cap
        _slot(t, full, problem=("b", 1), status="FINAL"),             # 8 misses, then a final turn
        _slot(t, full[:3], problem=("c", 1)),                         # calls were left: not a stop
        _slot(t, full[:7] + [t.DETECTS], problem=("d", 1)),           # a call detected
        _slot(t, full, problem=("e", 1), hint="path"),                # hinted
    ]
    shard = tmp_path / "round_0" / "gen" / "slots.shard0.jsonl"
    shard.parent.mkdir(parents=True)
    shard.write_text("".join(json.dumps(s) + "\n" for s in slots))
    chosen, seen = build.select_stops([str(shard)], per_level=10, max_per_problem=2, seed=0, min_calls=8)
    assert sorted(s["problem"][0] for s in chosen) == ["a", "b"]
    assert seen["a_call_detected"] == 1 and seen["calls_outside_range/3"] == 1
    examples, stats = build.build_stops(chosen, tmp_path, 1, _Tokenizer(), 10 ** 6, confirm=False)
    assert stats["examples"] == 2 and (tmp_path / "stops.jsonl").exists()
    for example in examples:
        assert example["assistant_train"] == [False] * 8 + [True]
        assert example["retry"]["stop"] is True and example["retry"]["context_calls"] == 8
        assert example["messages"][-1]["content"].rstrip().endswith('NOT_DETECTED: "sa0 p"')
