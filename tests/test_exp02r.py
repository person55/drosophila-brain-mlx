"""EXP-02R, protocol and statistics checks with optional local archives."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path("outputs/exp02r")
recorded = pytest.mark.skipif(
    not (ROOT / "results.json").is_file(), reason="requires saved EXP-02R"
)


@pytest.fixture
def report_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import exp02r_report

    return exp02r_report


def test_sign_and_holm(report_module):
    ex = report_module
    assert ex.exact_sign(np.zeros(9)) == (1, 0, 0)
    assert ex.exact_sign(np.array([-1] * 6 + [0, 1e-13])) == (0.03125, 0, 6)
    assert ex.exact_sign(np.array([2, 1, 1, 1, -1])) == (0.375, 4, 1)
    np.testing.assert_allclose(
        ex.holm([0.041, 0.002, 0.019, 0.02]), [0.057, 0.008, 0.057, 0.057]
    )


def test_direction_and_threshold(report_module):
    ex = report_module
    pre = np.array([1.0, -1.0, 3.0, -1.0])
    post = pre + 2
    result = ex.compare(pre, post, [True] * 4, np.array([[0, 1], [1, 0]]))
    assert result["wins"] == 2 and result["correct"] == 2
    assert result["delta"] == 0 and result["flips"] == 2
    assert result["ci"] == [0, 0] and result["p"] == 1


@recorded
def test_groups_and_controls(report_module):
    from exp02r_focus import SEEDS
    from exp02r_plan import SPLITS, ex

    spec = json.loads((ROOT / "plan.json").read_text())
    rows, cases = report_module.plan()
    assert rows == spec["rows"] and cases == spec["cases"]
    assert not set(SEEDS).intersection(ex.SEEDS + ex.CONFIRM + SPLITS[1])
    assert len(set(SEEDS)) == 512
    groups = [r for r in rows if r["kind"] != "edge"]
    assert len(rows) == 154 and len(groups) == 48
    for size in {r["n"] for r in groups}:
        matched = [q for name, q in cases.items() if name.startswith(f"random-{size}-")]
        assert len(matched) == 12
        assert all(
            len(set(q)) == size and set(q) < set(cases["original"]) for q in matched
        )
    for row in groups:
        assert set(cases[row["key"]]) == {cases[k][0] for k in row["members"]}
    assert set(cases["e8"] + cases["e12"] + cases["e105"]) < set(cases["t18"])


@recorded
def test_focus_math_and_archive():
    d = json.loads((ROOT / "results.json").read_text())
    focus = d["focus"]
    assert focus == json.loads((ROOT / "focus/focus.json").read_text())
    assert len(focus["rows"]) == 6 and len(focus["conditions"]) == 16
    assert sum(1 for r in focus["rows"] if r["q"] is not None) == 3
    for r in focus["rows"]:
        assert r["correct"] + r["correctDelta"] == r["base"]["correct"]
        assert r["margin"] + r["delta"] == pytest.approx(r["base"]["margin"])
        assert (
            sum(
                c["correct"]
                for c in focus["conditions"]
                if c["task"] == r["task"] and c["key"] == r["key"]
            )
            == r["correct"]
        )
        assert (r["q"] is None) == (r["key"] in {"both", "t18"})
