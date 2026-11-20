"""Hop-distance helpers and the paired decoder comparison."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reach():
    return _load("reach_by_hops")


@pytest.fixture(scope="module")
def cmp():
    return _load("compare_search")


def test_hops_from_undirected(reach):
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    assert reach.hops_from([0], edges, 4) == [0, 1, 2, 3]
    assert reach.hops_from([3], edges, 4) == [3, 2, 1, 0]          # edges count both ways
    assert reach.hops_from([0], torch.tensor([[0], [1]]), 3)[2] == -1


def test_bucket(reach):
    assert [reach.bucket(d) for d in (0, 6, 8, 9, 12, 13, -1)] == ["0", "6", "8", "9-12", "9-12", "13+", "unreached"]


def _rows(flags):
    return {i: {"row": i, "circuit_id": f"c{i % 3}", "kind": "comb" if i % 2 else "scan", "attempts": f}
            for i, f in enumerate(flags)}


def test_compare_paired_identical(cmp):
    base = _rows([[True], [False, True], [False, False, True], [True]])
    out = cmp.paired(base, base, set(base), k=1, resamples=200, seed=0)
    assert out["diff"] == 0 and out["ci"] == [0.0, 0.0] and out["n"] == 4


def test_compare_arm_better(cmp):
    base = _rows([[False, True]] * 6)
    arm = _rows([[True]] * 6)
    first = cmp.paired(base, arm, set(base), k=1, resamples=200, seed=0)
    assert first["base"] == 0.0 and first["arm"] == 1.0 and first["diff"] == 1.0
    assert cmp.paired(base, arm, set(base), k=2, resamples=200, seed=0)["diff"] == 0.0


def test_compare_groups_by_kind_and_hops(cmp):
    base = _rows([[True], [False], [True], [False]])
    hops = {0: 3, 1: 9, 2: 7, 3: 2}
    report = cmp.compare(base, base, attempts=[1], hops=hops, resamples=50)
    assert set(report) >= {"all", "kind:comb", "kind:scan", "hops<=6", "hops>6"}
    assert report["hops>6"]["within_1"]["n"] == 2


def _problems(spec):
    """``spec``: (circuit, fault, attempts) triples, one decoder row each."""
    return {i: {"row": i, "circuit_id": c, "fault": f, "kind": "comb", "attempts": a}
            for i, (c, f, a) in enumerate(spec)}


def test_netlist_coverage_weighs_each_netlist_equally(cmp):
    # c1: one fault, detected. c2: three faults, none detected. Rows give 1/4, netlists give (1 + 0) / 2.
    rows = _problems([("c1", "sa0 a", [True]), ("c2", "sa0 a", [False]), ("c2", "sa1 a", [False]),
                      ("c2", "sa0 b", [False])])
    assert cmp.netlist_coverage(rows, set(rows), k=1) == 0.5


def test_netlist_coverage_counts_a_problem_once(cmp):
    # The same (netlist, fault) twice in c1 counts once: c1 = 1/2, c2 = 1, mean 0.75 (rows would give 2/4).
    rows = _problems([("c1", "sa0 a", [False]), ("c1", "sa0 a", [False]), ("c1", "sa1 a", [True]),
                      ("c2", "sa0 a", [False, True])])
    assert cmp.netlist_coverage(rows, set(rows), k=1) == 0.25
    assert cmp.netlist_coverage(rows, set(rows), k=2) == 0.75


def test_paired_coverage_difference_and_report_key(cmp):
    base = _problems([("c1", "sa0 a", [False]), ("c2", "sa0 a", [False]), ("c2", "sa1 a", [False])])
    arm = _problems([("c1", "sa0 a", [True]), ("c2", "sa0 a", [False]), ("c2", "sa1 a", [False])])
    out = cmp.paired_coverage(base, arm, set(base), k=1, resamples=200, seed=0)
    assert out["base"] == 0.0 and out["arm"] == 0.5 and out["diff"] == 0.5 and out["circuits"] == 2
    assert 0.0 <= out["ci"][0] <= out["ci"][1] <= 1.0
    report = cmp.compare(base, arm, attempts=[1], resamples=50)
    assert report["all"]["coverage_within_1"]["diff"] == 0.5
    assert report["all"]["within_1"]["diff"] == pytest.approx(1 / 3)


def test_itc99_report_netlist_coverage():
    spec = importlib.util.spec_from_file_location("itc99_report", ROOT / "runs" / "itc99_eval" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    rows = [{"circuit": "b01", "fault": "sa0 a", "w1": True, "rejected": False},
            {"circuit": "b02", "fault": "sa0 a", "w1": False, "rejected": False},
            {"circuit": "b02", "fault": "sa1 a", "w1": False, "rejected": False},
            {"circuit": "b02", "fault": "sa1 a", "w1": False, "rejected": False},
            {"circuit": "b03", "fault": "sa0 a", "w1": True, "rejected": True}]
    assert report.coverage(rows, "w1") == 50.0


def test_netlist_coverage_splits_netlists_of_one_circuit_group(cmp):
    # One circuit group g1 holds two netlists: n1 (one fault, detected) and n2 (two faults, missed).
    # Per netlist (1 + 0) / 2, not the group's 1/3.
    rows = _problems([("g1", "sa0 a", [True]), ("g1", "sa0 a", [False]), ("g1", "sa1 a", [False])])
    netlist_of = {0: "n1", 1: "n2", 2: "n2"}
    assert cmp.netlist_coverage(rows, set(rows), k=1, netlist_of=netlist_of) == 0.5
    out = cmp.paired_coverage(rows, rows, set(rows), k=1, resamples=50, netlist_of=netlist_of)
    assert out["netlists"] == 2 and out["circuits"] == 1 and out["base"] == 0.5
    report = cmp.compare(rows, rows, attempts=[1], resamples=50, netlist_of=netlist_of)
    assert report["all"]["coverage_within_1"]["base"] == 0.5


def test_load_search_reads_new_and_old_file_names(cmp, tmp_path):
    (tmp_path / "search.s0.jsonl").write_text('{"row": 0, "circuit_id": "c", "attempts": [true]}\n')
    (tmp_path / "decoder.s1.jsonl").write_text('{"row": 1, "circuit_id": "c", "attempts": [false]}\n')
    assert sorted(cmp.load_search(str(tmp_path))) == [0, 1]
