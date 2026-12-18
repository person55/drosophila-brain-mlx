"""Paired analysis of the preselected EXP-02R restoration grid."""

import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
from exp02r_plan import DRAWS, GRID, PREV, SPLITS, ex, plan


def exact_sign(x):
    # Under equal chances of a positive and negative effect among non-ties.
    pos, neg = int(np.sum(x > 1e-12)), int(np.sum(x < -1e-12))
    n = pos + neg
    return (
        min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n),
        pos,
        neg,
    )


def holm(p):
    order = np.argsort(p, kind="stable")
    values = np.empty(len(p))
    values[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return values


def raw(score):
    pairs = score.reshape(-1, 2)
    return {
        "correct": int(np.sum(pairs[:, 0] >= 0) + np.sum(pairs[:, 1] < 0)),
        "wins": int(np.sum(pairs[:, 0] > pairs[:, 1])),
        "margin": float(np.mean(pairs[:, 0] - pairs[:, 1]) / 2),
    }


def compare(ref, score, changed, indices):
    d = (ref - score).reshape(-1, 2)
    losses = (d[:, 0] - d[:, 1]) / 2
    p, pos, neg = exact_sign(losses)
    interval = np.quantile(losses[indices].mean(1), [0.025, 0.975])
    return {
        **raw(score),
        "delta": float(losses.mean()),
        "ci": interval.tolist(),
        "changed": int(sum(changed)),
        "flips": int(np.sum((ref >= 0) != (score >= 0))),
        "hurtPairs": pos,
        "helpPairs": neg,
        "p": p,
        "q": None,
    }


def main(root):
    rows, cases = plan()
    spec = json.loads((root / "plan.json").read_text())
    assert rows == spec["rows"] and cases == spec["cases"]
    names = list(cases)
    dec = ex.decode_file(PREV)
    neurons = np.unique(np.concatenate([cols for cols, d in dec]))
    n = len(np.load(PREV / "ids.npy"))
    select = np.full(n, len(neurons), np.int32)
    select[neurons] = np.arange(len(neurons))
    ref = ex.archive(root / "events", "final")
    scores = np.empty((len(cases), len(GRID)), float)
    changed = np.empty_like(scores, dtype=bool)
    counts = np.empty((*scores.shape, len(neurons)), np.int32)
    previous = json.loads((PREV / "dashboard.json").read_text())
    for j, key in enumerate(names):
        events = ex.archive(root / "events", key)
        if list(events) != GRID:
            raise ValueError(key)
        for k, g in enumerate(GRID):
            ev = events[g]
            counts[j, k] = np.bincount(select[ev[:, 1]], minlength=len(neurons) + 1)[
                :-1
            ]
            changed[j, k] = not np.array_equal(ev, ref[g])
    rng = np.random.default_rng(420064)
    resample = [rng.integers(0, len(s), size=(10000, len(s))) for s in SPLITS]
    tasks = []
    entries = []
    controls = []
    for t, name in enumerate(["일반 순서", "간격", "방해 속 순서"]):
        task = {"key": ex.TASKS[t], "name": name, "base": [], "original": []}
        tasks.append(task)
        cols, d = dec[t]
        for z, seeds in enumerate(SPLITS):
            idx = np.array(
                [j for j, (a, b, _) in enumerate(GRID) if a == t and b in seeds]
            )
            assert [GRID[j][2] for j in idx] == [1, -1] * len(seeds)
            scores[:, idx] = ex.predict(d, counts[:, idx][:, :, select[cols]])
            baseline = scores[0, idx]
            task["base"].append(raw(baseline))
            task["original"].append(raw(scores[1, idx]))
            if z == 0:
                for i, stage in ((0, 3), (1, 0)):
                    assert raw(scores[i, idx])["correct"] == round(
                        previous["tasks"][t]["accuracy"][stage] * len(idx)
                    )
            for row in rows:
                if "metrics" not in row:
                    row["metrics"] = [[], [], []]
                i = names.index(row["key"])
                m = compare(baseline, scores[i, idx], changed[i, idx], resample[z])
                row["metrics"][t].append(m)
                if z == 1:
                    entries.append(m)
            for size in sorted({r["n"] for r in rows if r["n"] > 1}):
                if len(controls) == 0 or size not in [c["n"] for c in controls]:
                    controls.append({"n": size, "draws": DRAWS, "range": [[], [], []]})
                group = next(c for c in controls if c["n"] == size)
                randoms = [
                    raw(baseline)["margin"]
                    - raw(scores[names.index(f"random-{size}-{k}"), idx])["margin"]
                    for k in range(DRAWS)
                ]
                group["range"][t].append(np.quantile(randoms, [0, 0.5, 1.0]).tolist())
    for m, q in zip(entries, holm([v["p"] for v in entries]), strict=True):
        m["q"] = float(q)
    report = {
        "title": "EXP-02R",
        "tasks": tasks,
        "pairs": list(map(len, SPLITS)),
        "rows": rows,
        "controls": controls,
    }
    focus = root / "focus/focus.json"
    if focus.is_file():
        report["focus"] = json.loads(focus.read_text())
    np.savez_compressed(
        root / "scores.npz",
        scores=scores,
        counts=counts,
        changed=changed,
        neurons=neurons,
        keys=np.array(names),
        grid=np.array(GRID),
    )
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "key",
                "kind",
                "source",
                "target",
                "n",
                "task",
                "pairs",
                "baseCorrect",
                "correct",
                "wins",
                "margin",
                "delta",
                "lo",
                "hi",
                "changed",
                "flips",
                "positivePairs",
                "negativePairs",
                "p",
                "holm",
            ]
        )
        for row in rows:
            for t, task in enumerate(tasks):
                for z, m in enumerate(row["metrics"][t]):
                    w.writerow(
                        [
                            *[row[k] for k in ("key", "kind", "source", "target", "n")],
                            task["key"],
                            len(SPLITS[z]),
                            task["base"][z]["correct"],
                            m["correct"],
                            m["wins"],
                            m["margin"],
                            m["delta"],
                            *m["ci"],
                            m["changed"],
                            m["flips"],
                            m["hurtPairs"],
                            m["helpPairs"],
                            m["p"],
                            m["q"],
                        ]
                    )
    temp = root / "results.tmp"
    temp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1))
    temp.replace(root / "results.json")
    print("Holm tests", len(entries), "passed", sum(m["q"] < 0.05 for m in entries))
    for t, task in enumerate(tasks):
        print(task)
        for kind in ("edge", "source", "target"):
            top = sorted(
                (r for r in rows if r["kind"] == kind),
                key=lambda r: -abs(r["metrics"][t][1]["delta"]),
            )
            for r in top[:2]:
                a, b = r["metrics"][t]
                print(
                    r["key"],
                    r["source"],
                    r["target"],
                    r["n"],
                    "deltas",
                    round(a["delta"], 4),
                    round(b["delta"], 4),
                    "n",
                    b["correct"],
                    "wins",
                    b["wins"],
                    "holm",
                    round(b["q"], 6),
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
