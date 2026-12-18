"""Exploratory follow-up on independent 512-pair stimuli. See docs/EXP-02R-confirm.md."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from exp02r_plan import PREV, SPLITS, ex, plan
from exp02r_report import compare, exact_sign, holm, raw
from exp02r_run import worker

SEEDS = tuple(range(5200, 5712))
CONDITIONS = (("final", "e105", "t18"), ("final", "e8", "e12", "both", "t18"))
TESTED = ("e8", "e12", "e105")


def analysis(out):
    dec = ex.decode_file(PREV)
    entries = []
    conditions = []
    target = int(np.flatnonzero(np.load(PREV / "ids.npy") == 720575940631703608)[0])
    tests = []
    rng = np.random.default_rng(5200512)
    indices = rng.integers(0, len(SEEDS), (10000, len(SEEDS)))
    for t, names in enumerate(CONDITIONS):
        cols, d = dec[t]
        grid = [(t, s, y) for s in SEEDS for y in (1, -1)]

        def scores(records, grid=grid, cols=cols, d=d):
            counts = np.array(
                [[(records[k][:, 1] == i).sum() for i in cols] for k in grid]
            )
            return ex.predict(d, counts)

        base = ex.archive(out, f"{t}-final")
        pre = scores(base)

        def describe(name, records, values, t=t, grid=grid):
            for i in range(2):
                fired = [
                    np.count_nonzero(records[k][:, 1] == target) for k in grid[i::2]
                ]
                conditions.append(
                    {
                        "task": ex.TASKS[t],
                        "key": name,
                        "condition": i,
                        "correct": int(np.sum((values[i::2] >= 0) == (i == 0))),
                        "spikes": float(np.mean(fired)),
                        "score": float(np.mean(values[i::2])),
                    }
                )

        describe("final", base, pre)
        before = (pre >= 0) == (ex.labels(SEEDS) > 0)
        for name in names[1:]:
            rec = ex.archive(out, f"{t}-{name}")
            post = scores(rec)
            describe(name, rec, post)
            after = (post >= 0) == (ex.labels(SEEDS) > 0)
            right = (before.astype(int) - after.astype(int)).reshape(-1, 2).sum(1)
            p, plus, minus = exact_sign(right)
            row = compare(
                pre, post, [not np.array_equal(base[k], rec[k]) for k in grid], indices
            )
            row.update(
                key=name,
                task=ex.TASKS[t],
                base=raw(pre),
                correctDelta=int(right.sum()),
                correctCI=np.quantile(
                    right[indices].mean(1) / 2, [0.025, 0.975]
                ).tolist(),
                correctP=p,
                correctQ=None,
                correctHurt=plus,
                correctHelp=minus,
            )
            if name in TESTED:
                tests.append(row)
            else:
                row["p"] = row["correctP"] = None  # descriptive combinations
            entries.append(row)
    q = holm([v for row in tests for v in (row["p"], row["correctP"])])
    for row, v, w in zip(tests, q[::2], q[1::2], strict=True):
        row["q"], row["correctQ"] = map(float, (v, w))
    obj = {
        "pairs": len(SEEDS),
        "seeds": [SEEDS[0], SEEDS[-1]],
        "rows": entries,
        "conditions": conditions,
    }
    (out / "focus.json").write_text(json.dumps(obj, indent=1, allow_nan=False))
    for row in entries:
        print(
            row["task"],
            row["key"],
            row["base"]["correct"],
            row["correct"],
            row["wins"],
            round(row["delta"], 5),
            row["q"],
            row["correctQ"],
        )


def run(root):
    assert not set(SEEDS).intersection(ex.SEEDS + ex.CONFIRM + SPLITS[1])
    out = root / "focus"
    out.mkdir()
    compute = worker(Path("outputs/dev/bin/exp02r.dylib"))
    _, cases = plan()
    cases["both"] = cases["e8"] + cases["e12"]
    pack = ex.core.load_pack(ex.PACK)
    final = ex.checkpoints(PREV)[-1]
    target = ex.targets(pack.neuron_ids)
    for t, names in enumerate(CONDITIONS):
        grid = [(t, s, y) for s in SEEDS for y in (1, -1)]
        pulses = np.stack(
            [np.column_stack(np.where(ex.pattern(*k))).astype(np.int32) for k in grid]
        )
        np.save(out / f"pulses{t}.npy", pulses)

        def one(name, t=t, pulses=pulses, grid=grid):
            storage, cuts = compute(pulses, cases[name])
            records = {k: storage[cuts[j] : cuts[j + 1]] for j, k in enumerate(grid)}
            ex.save_archive(out, f"{t}-{name}", records)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(one, names))
        for name in names:
            model = ex.modify(
                pack, {e: w for e, w in final.items() if e not in cases[name]}
            )
            cpu = ex.archive(out, f"{t}-{name}")
            for k in grid[:8]:
                if not np.array_equal(ex.events(model, target, k), cpu[k]):
                    raise RuntimeError((name, k))
            print("PASS Metal", t, name, 8, flush=True)
    analysis(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
