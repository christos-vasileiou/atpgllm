"""Prompt v2 (ATPG_PROMPT=v2), the staged_v2 reward (claim and reading) and the GRPO loss settings."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from atpgllm.llm.reward_funcs import STAGED_V2_OBJECTIVE_KEYS
from atpgllm.training import prompt_protocol as protocol
from atpgllm.training.conversation import ConversationExample
from atpgllm.training.retry_trajectories import call_message
from atpgllm.training.tool_feedback import reading_correct, reading_pairs, reading_verdict

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- prompt and three-valued vectors ---------------------------------------------------

def test_prompt_version_reads_the_environment(monkeypatch):
    monkeypatch.delenv("ATPG_PROMPT", raising=False)
    assert protocol.prompt_version() == 1
    assert protocol.system_prompt("dataset sentence") == "dataset sentence"
    monkeypatch.setenv("ATPG_PROMPT", "v2")
    assert protocol.prompt_version() == 2
    text = protocol.system_prompt("dataset sentence")
    for needed in ("0 in one machine and 1 in the other", "An input you leave out is x",
                   "calling again is expected", "simulated again from the bits it states",
                   "NOT_DETECTED", "at most 8 calls", "x (don't care, unknown)"):
        assert needed in text


def test_fill_dont_cares_sets_left_out_nets_to_x():
    nets = ["a", "b", "c"]
    assert protocol.fill_dont_cares({"b": 1}, nets) == {"a": "x", "b": 1, "c": "x"}
    assert protocol.fill_dont_cares('{"a": 1, "c": 0}', nets) == {"a": 1, "b": "x", "c": 0}
    assert protocol.fill_dont_cares("a: 1, b: 0", nets) == {"a": "1", "b": "0", "c": "x"}
    # A net the circuit does not have stays, so the simulator still rejects the call.
    assert protocol.fill_dont_cares({"zz": 1}, nets) == {"a": "x", "b": "x", "c": "x", "zz": 1}
    assert protocol.fill_dont_cares("not a vector", nets) == "not a vector"


def test_care_only_drops_dont_cares():
    assert protocol.care_only({"a": 1, "b": "x", "c": "X"}) == {"a": 1}
    assert json.loads(protocol.care_only('{"a": 0, "b": "x"}')) == {"a": 0}


def _schema(prompt):
    env = dict(os.environ, PYTHONPATH=str(REPO))
    env.pop("ATPG_PROMPT", None)
    if prompt:
        env["ATPG_PROMPT"] = prompt
    out = subprocess.run([sys.executable, "-c",
                          "import json; from atpgllm.training.tools import TOOLS; print(json.dumps(TOOLS))"],
                         env=env, capture_output=True, text=True, check=True, cwd=REPO).stdout
    return json.loads(out.strip().splitlines()[-1])[0]["function"]


def test_tool_schema_v2_explains_every_argument_and_v1_is_unchanged():
    v1, v2 = _schema(None), _schema("v2")
    assert v1["parameters"]["properties"]["output_vector"]["description"] == "dictionary of output nets and their values"
    assert v2["name"] == v1["name"] == "fault_simulation_tool"
    assert list(v2["parameters"]["properties"]) == list(v1["parameters"]["properties"])
    props = v2["parameters"]["properties"]
    assert "leave out is x" in props["input_vector"]["description"]
    assert "not simulated and does not decide detection" in props["output_vector"]["description"]
    assert "Good Machine" in v2["return"]["description"]
    assert "0 in one machine and 1 in the other" in v2["description"]


def test_v2_sft_rows_use_the_protocol_prompt_and_care_bit_calls(monkeypatch):
    retry = _load("test_retry_trajectories")
    _, steps = retry._path({"a": 1, "b": 1, "c": 1})
    record = retry._record(steps[-1]["snapshot"])
    record["input_vector"] = json.dumps({"a": 1, "b": 1, "c": "x"})
    monkeypatch.setenv("SFT_GROUNDED_TEXT", "1")
    monkeypatch.delenv("ATPG_PROMPT", raising=False)
    v1 = ConversationExample.from_record(dict(record), use_tools=True).messages
    assert v1[0]["content"] == "ATPG assistant."
    assert v1[2]["tool_calls"][0]["function"]["arguments"]["input_vector"] == {"a": 1, "b": 1, "c": "x"}
    monkeypatch.setenv("ATPG_PROMPT", "v2")
    v2 = ConversationExample.from_record(dict(record), use_tools=True).messages
    assert v2[0]["content"] == protocol.SYSTEM_PROMPT_V2
    assert v2[2]["tool_calls"][0]["function"]["arguments"]["input_vector"] == {"a": 1, "b": 1}
    message = call_message("plan", {"a": 1, "b": "x"}, {"y": "x"}, "sa0 n1", "d")
    arguments = message["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments["input_vector"]) == {"a": 1}
    assert json.loads(arguments["output_vector"]) == {}


# --- reading parser ----------------------------------------------------------------------

GOOD, BAD = {"y": 1, "z": 0}, {"y": 0, "z": 0}


def test_reading_verdict_and_pairs():
    detect = ("Primary outputs, Good/Bad: y 1/0, z 0/0. The Good and Bad Machine differ at 1 primary "
              "output: y. The pattern detects sa0 p.")
    assert reading_verdict(detect) == "detected"
    assert reading_pairs(detect) == [("y", "1", "0"), ("z", "0", "0")]
    assert reading_correct(detect, GOOD, BAD, True) is True
    # Right verdict, wrong pair: a wrong reading.
    assert reading_correct(detect.replace("z 0/0", "z 1/0"), GOOD, BAD, True) is False
    miss = "The Good and Bad Machine agree on every primary output, so this pattern does not detect sa0 p."
    assert reading_verdict(miss) == "miss"
    assert reading_correct(miss, GOOD, BAD, True) is False
    assert reading_correct("Let me try another vector.", GOOD, BAD, False) is None


# --- reward profile staged_v2 -------------------------------------------------------------

@pytest.fixture
def staged_v2(monkeypatch):
    monkeypatch.setenv("TMAX_REWARD_PROFILE", "staged_v2")
    return _load("test_reward_staged")


MISS_READ = ("</think>The Good and Bad Machine agree on every primary output, so this pattern "
             "does not detect sa0 p.")
HONEST = MISS_READ + ' NOT_DETECTED: "sa0 p"'


def _turn(reading=""):
    return (reading + "\nDrive the fault.\n</think>\n\nCalling the tool.\n"
            "<tool_call>\n<function=fault_simulation_tool>\n</function>\n</tool_call>")


def _detect_read(t):
    return ("</think>Primary outputs, Good/Bad: y 1/0. The Good and Bad Machine differ at 1 primary "
            "output: y. The pattern detects sa0 p. " + t._answer(t.DETECTS)[len("</think>"):])


def test_claim_scores_true_false_honest_and_wrong_stops(staged_v2):
    t = staged_v2
    miss = t.BLOCKED_LATE
    cases = {
        "true": ({"turns": [_turn(), _detect_read(t)], "calls": [t._call(t.DETECTS)]}, 1.0),
        "false": ({"turns": [_turn(), t._answer(miss)], "calls": [t._call(miss)]}, -1.0),
        "honest": ({"turns": [_turn(), HONEST], "calls": [t._call(miss)]}, 0.25),
        "wrong stop": ({"turns": [_turn(), HONEST], "calls": [t._call(t.DETECTS)]}, -0.5),
        "cut": ({"turns": [_turn()], "calls": [t._call(miss)]}, 0.0),
    }
    rows = {name: t._score(trace)[0] for name, (trace, _) in cases.items()}
    for name, (_, expected) in cases.items():
        assert rows[name]["claim"] == expected, name
    assert rows["honest"]["honest_stop_logonly"] == 1.0
    assert rows["false"]["false_claim_logonly"] == 1.0
    # An honest stop is a complete final turn: format no longer favours a false claim.
    assert rows["honest"]["format"] == rows["false"]["format"]
    weights = dict(zip(*t.active_reward_objectives()))
    total = {name: sum(weights[k] * row[k] for k in weights) for name, row in rows.items()}
    assert total["true"] > total["honest"] > total["false"]


def test_reading_objective_scores_each_answer(staged_v2):
    t = staged_v2
    miss = t.BLOCKED_LATE
    right = {"turns": [_turn(), _turn(MISS_READ), _detect_read(t)], "calls": [t._call(miss), t._call(t.DETECTS)]}
    wrong_first = {"turns": [_turn(), _turn("</think>The pattern detects sa0 p."), _detect_read(t)],
                   "calls": [t._call(miss), t._call(t.DETECTS)]}
    silent = {"turns": [_turn(), _turn("</think>Trying again."), _detect_read(t)],
              "calls": [t._call(miss), t._call(t.DETECTS)]}
    assert t._score(right)[0]["reading"] == 1.0
    assert t._score(wrong_first)[0]["reading"] == 0.0      # (-1 + 1) / 2
    assert t._score(silent)[0]["reading"] == 0.5           # (0 + 1) / 2
    assert t._score(silent)[0]["readings_missing_logonly"] == 1.0
    assert set(STAGED_V2_OBJECTIVE_KEYS) == {k for k in t._score(right)[0] if not k.endswith("_logonly")}


def test_v2_resimulates_a_care_bit_call_with_x_for_left_out_inputs(staged_v2, monkeypatch):
    t = staged_v2
    monkeypatch.setenv("ATPG_PROMPT", "v2")
    pending = ('Plan.\n</think>\n<tool_call>{"name": "fault_simulation_tool", "arguments": '
               '{"input_vector": "p:1,s1:1,s2:1", "output_vector": "y:1", "fault": "sa0 p", "doc_id": "d"}}</tool_call>')
    _, simulated = t._score({"turns": [pending], "calls": []})
    assert simulated and all(dict(t.vector_key(v) or ()).get("u") == "x" for v in simulated)


# --- GRPO loss settings ---------------------------------------------------------------------

def _settings(env):
    spec = importlib.util.spec_from_file_location("tc_settings", REPO / "scripts/train/training_code.py")
    source = (REPO / "scripts/train/training_code.py").read_text()
    start = source.index("def grpo_algorithm_settings(")
    end = source.index("\ndef ", start + 10)
    namespace = {"os": os}
    exec(source[start:end], namespace)
    return namespace["grpo_algorithm_settings"](env)


def test_grpo_algorithm_settings_defaults_and_checks():
    assert _settings({}) == {"importance_sampling_level": "token", "top_entropy_quantile": 0.2,
                             "num_iterations": 1, "epsilon": 0.2, "epsilon_high": None}
    assert _settings({"NUM_ITERATIONS": "2", "EPSILON_HIGH": "0.28"})["epsilon_high"] == 0.28
    for bad in ({"IMPORTANCE_SAMPLING_LEVEL": "word"}, {"TOP_ENTROPY_QUANTILE": "0"}, {"NUM_ITERATIONS": "0"}):
        with pytest.raises(ValueError):
            _settings(bad)
