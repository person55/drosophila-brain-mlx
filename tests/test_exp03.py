"""Protocol, paired input, and frozen report checks for EXP-03."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path("outputs/exp03")
ready = pytest.mark.skipif(
    not (ROOT / "report.json").exists(), reason="needs EXP-03 results"
)


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import exp03_balance
    import exp03_sense

    return exp03_balance, exp03_sense


@ready
def test_balance_splits_and_ties(modules):
    a, b = modules
    assert len(set.union(set(b.SEEDS), *map(set, a.PAIRS.values()))) == sum(
        map(len, a.PAIRS.values())
    ) + len(b.SEEDS)

    def r(n, v):
        return {"name": n, "fixed": v}

    assert a.choose([r("g01", [90, 90, 60]), r("g00", [67, 67, 67])]) == "g00"
    assert a.choose([r("g33", [90, 90, 60]), r("g40", [91, 90, 60])]) == "g40"
    assert a.choose([r("g33", [90, 90, 60]), r("g04", [90, 90, 60])]) == "g33"
    assert a.choose([r("g40", [90, 90, 60]), r("g04", [90, 90, 60])]) == "g04"


@ready
def test_transfer_equal_time_histogram(modules):
    a, _ = modules
    for task in (0, 1, 2):
        before = a.design((task, 7001, -1), False)
        after = a.design((task, 7001, -1), True)
        expected = before.copy()
        expected[expected[:, 1] < 10, 1] ^= 1
        assert np.array_equal(
            after, expected[np.lexsort((expected[:, 1], expected[:, 0]))]
        )
        assert not np.array_equal(before, after)


@ready
def test_paired_nested_drive(modules):
    _, b = modules
    groups = json.loads((ROOT / "sense/setup.json").read_text())["groups"]

    def stim(k):
        target, x = b.drive(k, 8101, groups)
        assert not x[4000:].any()
        ts, cols = np.where(x)
        return set(zip(ts, target[cols], strict=True))

    assert not stim("zero")
    assert stim("S") | stim("W") == stim("SW") == stim("SW-both")
    assert stim("S") | stim("B") | stim("W") == stim("SBW")
    assert stim("S") | stim("F") == stim("SF")
    assert stim("S") | stim("C") == stim("SC")
    assert stim("half") < stim("S")
    for k in ("S", "mixB", "mixW", "mixBW"):
        assert len(stim(k)) == 840
    assert stim("mixB") & stim("mixW") == stim("half")


@ready
def test_frozen_arms(modules):
    a, b = modules
    js = json.loads((ROOT / "report.json").read_text())
    assert len(js["balance"]["grid"]) == 25
    assert js["balance"]["selected"] == a.choose(js["balance"]["grid"])
    arms = {r["name"]: r["nodes"] for r in js["sense"]["rows"]}
    assert set(arms) == set(b.CASES)
    for start in ("S", "SW"):
        assert arms[start] == arms[start + "-restore"]
    assert len(js["sense"]["comparisons"]) == 8
    for v in arms.values():
        for node in v.values():
            assert len(node["bins"]) == 20 and sum(node["bins"]) == node["mean"]


@ready
def test_timing_separates_mn9_order_and_antenna(modules, tmp_path):
    import csv

    import exp03_timing

    (tmp_path / "sense").symlink_to(
        (ROOT / "sense").resolve(), target_is_directory=True
    )
    exp03_timing.timing(tmp_path)
    with (tmp_path / "timing.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 640
    primary = [r for r in rows if r["case"] == "S"]
    assert all(not r["first_aBN1"] for r in primary)
    assert 0 < sum(int(r["ordered"]) for r in primary) < 64
    assert all(int(r["overlap_25ms"]) > 0 for r in rows if r["case"] == "SC")
