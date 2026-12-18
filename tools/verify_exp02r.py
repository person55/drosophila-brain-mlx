"""Reconstruct the displayed contrasts from raw events without the experiment code."""

import argparse
import csv
import itertools
import json
from math import comb
from pathlib import Path
from urllib.request import urlopen

import numpy as np


def read_events(file, grid, projection, width):
    with np.load(file) as z:
        ev = z["events"]
        cuts = z["cuts"]
        assert np.array_equal(z["keys"], grid)
        assert len(cuts) == len(grid) + 1 and cuts[0] == 0 and cuts[-1] == len(ev)
        assert (np.diff(cuts) >= 0).all()
        assert ev[:, 0].min() >= 0 and ev[:, 0].max() < 1920
        assert ev[:, 1].min() >= 0 and ev[:, 1].max() < len(projection)
        trial = np.repeat(np.arange(len(grid)), np.diff(cuts))
        slot = projection[ev[:, 1]]
        keep = slot >= 0
        counts = np.bincount(
            trial[keep] * width + slot[keep], minlength=width * len(grid)
        )
        return counts.reshape(len(grid), width), [
            ev[a:b] for a, b in itertools.pairwise(cuts)
        ]


def score(x, spec, projection):
    return sum(
        (x[:, projection[i]] - m) * (w / s)
        for i, m, s, w in zip(
            spec["index"], spec["mean"], spec["std"], spec["coef"], strict=True
        )
    )


def signs(diff):
    wins = sum(int(x > 1e-12) for x in diff)
    losses = sum(int(x < -1e-12) for x in diff)
    n = wins + losses
    return min(
        1,
        sum(
            comb(n, i)
            for i in range(n + 1)
            if i <= min(wins, losses) or i >= max(wins, losses)
        )
        / 2**n,
    )


def correction(tests):
    prev = 0
    for j, (p, q) in enumerate(sorted(tests)):
        prev = min(1, max(prev, p * (len(tests) - j)))
        assert abs(prev - q) < 1e-12 and (prev == 0 or abs(q / prev - 1) < 1e-9)
    print(
        "PASS Holm comparisons",
        len(tests),
        "below 0.05",
        sum(q < 0.05 for p, q in tests),
    )


def counts_correct(x):
    return (x[::2] >= 0).astype(int) + (x[1::2] < 0).astype(int)


def verify_m(before, after, m):
    assert counts_correct(after).sum() == m["correct"]
    assert np.count_nonzero(after[::2] > after[1::2]) == m["wins"]
    assert abs((after[::2] - after[1::2]).mean() / 2 - m["margin"]) < 1e-11
    diff = ((before[::2] - before[1::2]) - (after[::2] - after[1::2])) / 2
    assert abs(diff.mean() - m["delta"]) < 1e-11
    assert np.sum((before >= 0) != (after >= 0)) == m["flips"]
    if m["p"] is not None:
        assert np.isclose(signs(diff), m["p"], atol=0, rtol=1e-10)
    if "correctP" in m:
        d = counts_correct(before) - counts_correct(after)
        assert d.sum() == m["correctDelta"]
        if m["correctP"] is not None:
            assert np.isclose(signs(d), m["correctP"], atol=0, rtol=1e-10)


def main(root, port, export, full):
    data = (root / "results.json").read_bytes()
    if port:
        with urlopen(f"http://127.0.0.1:{port}/api/restoration", timeout=20) as r:
            assert data == r.read()
    d = json.loads(data)
    prev = Path("outputs/exp02")
    ids = np.load(prev / "ids.npy")
    specs = json.loads((prev / "checkpoints/readouts.json").read_text())
    cols = sorted({j for spec in specs for j in spec["index"]})
    project = np.full(len(ids), -1, np.int32)
    project[cols] = np.arange(len(cols))
    p = json.loads((root / "plan.json").read_text())
    step = dict(json.loads((prev / "checkpoints/step3.json").read_text())["values"])
    ptr = np.load("data/pack/v630/row_ptr.npy")
    dst = np.load("data/pack/v630/destinations.npy")
    wt = np.load("data/pack/v630/signed_counts.npy")
    assert (
        len(d["rows"]) == 154
        and len(step) == 106
        and sorted(step) == p["cases"]["original"]
    )
    for row in d["rows"]:
        subset = p["cases"][row["key"]]
        assert len(set(subset)) == len(subset) == row["n"]
        assert subset == [p["cases"][k][0] for k in row["members"]]
        for e in subset:
            if row["target"]:
                assert str(ids[dst[e]]) == row["target"]
            if row["source"]:
                assert (
                    str(ids[np.searchsorted(ptr, e, side="right") - 1]) == row["source"]
                )
            if row["kind"] == "edge":
                assert row["original"] == wt[e] and step[e] == row["final"]
    grid = np.array(p["grid"])
    assert grid.shape == (528, 3)
    indices = [
        [
            np.flatnonzero((grid[:, 0] == t) & np.isin(grid[:, 1], s))
            for s in p["splits"]
        ]
        for t in range(3)
    ]
    tests = []
    with np.load(root / "scores.npz") as cache:
        arr = cache["scores"]
        assert np.array_equal(cache["grid"], grid)
        assert cache["keys"].tolist() == list(p["cases"])
        for j, key in enumerate(p["cases"]):
            x, ev = read_events(
                root / "events" / (key + ".npz"), grid, project, len(cols)
            )
            if key == "final":
                ref = ev
            for t, spec in enumerate(specs):
                mask = grid[:, 0] == t
                assert (
                    np.max(np.abs(score(x[mask], spec, project) - arr[j, mask])) < 1e-11
                )
            if key in ("final", "original") or key.startswith("random"):
                continue
            entry = next(v for v in d["rows"] if v["key"] == key)
            for t, ii in enumerate(indices):
                for z, ix in enumerate(ii):
                    m = entry["metrics"][t][z]
                    verify_m(arr[0, ix], arr[j, ix], m)
                    assert m["changed"] == sum(
                        not np.array_equal(ref[i], ev[i]) for i in ix
                    )
                    if z:
                        tests.append((m["p"], m["q"]))
        for control in d["controls"]:
            names = [
                j
                for j, k in enumerate(cache["keys"])
                if k.startswith(f"random-{control['n']}-")
            ]
            assert len(names) == 12
            for t, ii in enumerate(indices):
                for z, ix in enumerate(ii):
                    s = arr[0, ix] - arr[names][:, ix]
                    effect = (s[:, ::2] - s[:, 1::2]).mean(1) / 2
                    np.testing.assert_allclose(
                        [min(effect), np.median(effect), max(effect)],
                        control["range"][t][z],
                        atol=1e-11,
                    )
        print("PASS", arr.size, "screening scores and 924 contrasts from spike records")
    correction(tests)
    tests = []
    cell = project[np.flatnonzero(ids == 720575940631703608)[0]]
    records = []
    analyses = []
    for t, names in enumerate(
        [["final", "e105", "t18"], ["final", "e8", "e12", "both", "t18"]]
    ):
        grid = np.array([(t, s, y) for s in range(5200, 5712) for y in (1, -1)])
        for name in names:
            filename = f"{t}-{name}.npz"
            x, ev = read_events(root / "focus" / filename, grid, project, len(cols))
            if full:
                _, metal = read_events(
                    root / "metal_focus" / filename, grid, project, len(cols)
                )
                assert all(np.array_equal(a, b) for a, b in zip(ev, metal, strict=True))
            s = score(x, specs[t], project)
            if name == "final":
                before = s
            else:
                row = next(
                    r
                    for r in d["focus"]["rows"]
                    if r["key"] == name and r["task"] == d["tasks"][t]["key"]
                )
                verify_m(before, s, row)
                assert row["base"]["correct"] == counts_correct(before).sum()
                if row["q"] is not None:
                    tests.extend(
                        [(row["p"], row["q"]), (row["correctP"], row["correctQ"])]
                    )
            cond = []
            for i, y in enumerate((1, -1)):
                values = s[i::2]
                cond.extend(
                    [
                        int(np.sum((values >= 0) == (y > 0))),
                        float(x[i::2, cell].mean()),
                        float(values.mean()),
                    ]
                )
            taskname = d["tasks"][t]["key"]
            for i in range(2):
                detail = next(
                    q
                    for q in d["focus"]["conditions"]
                    if q["task"] == taskname
                    and q["key"] == name
                    and q["condition"] == i
                )
                np.testing.assert_allclose(
                    cond[3 * i : 3 * i + 3],
                    [detail["correct"], detail["spikes"], detail["score"]],
                    atol=1e-11,
                )
            analyses.append([taskname, name, *cond])
            records.extend(
                [
                    [
                        d["tasks"][t]["key"],
                        name,
                        seed,
                        y,
                        x[i, cell],
                        s[i],
                        int((s[i] >= 0) == (y > 0)),
                    ]
                    for i, (_, seed, y) in enumerate(grid)
                ]
            )
    correction(tests)
    assert len(records) == 8192
    print(
        "PASS",
        len(records),
        "focus scores, class totals, target cell counts. Full MLX check:",
        full,
    )
    if export:
        for file, header, rows in [
            (
                "focus-trials",
                "task restoration seed label neuron_720575940631703608 score correct",
                records,
            ),
            (
                "focus-class",
                "task restoration correct_pos spikes_pos score_pos correct_neg spikes_neg score_neg",
                analyses,
            ),
        ]:
            with (root / (file + ".csv")).open(
                "w", newline="", encoding="utf-8-sig"
            ) as f:
                w = csv.writer(f)
                w.writerow(header.split())
                w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/exp02r"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--full", action="store_true")
    a = parser.parse_args()
    main(a.root, a.port, a.export, a.full)
