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
    return _load("compare_decoders")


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
