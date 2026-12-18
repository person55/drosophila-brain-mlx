"""EXP-03A. Selection uses only training and screening data. Holdout runs start after lock."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from exp02r_plan import PREV, ex, plan
from exp02r_run import worker

E8 = (-91, -102, -114, -125, -136)
E12 = (79, 84, 89, 94, 99)
PAIRS = {
    "fit": range(6200, 6264),
    "grid": range(6400, 6528),
    "test": range(6600, 6856),
    "transfer": range(7000, 7128),
}
GRID = {f"g{i}{j}": (a, b) for i, a in enumerate(E8) for j, b in enumerate(E12)}
ALL = {**GRID, "original": (-91, 79)}
FINAL = ex.checkpoints(PREV)[-1]
SPEC = plan()
I, J = (SPEC[1][k][0] for k in ("e8", "e12"))
assert len(FINAL) == 106 and FINAL[I] == -136 and FINAL[J] == 99
DEC = ex.decode_file(PREV)
M = ("fixed", "cal", "refit")


def design(key, transfer):
    draws = ex.pattern(*key)
    if transfer:
        draws[:, :10] = draws[:, np.arange(10) ^ 1]
    return np.column_stack(np.where(draws)).astype(np.int32)


def score(recs, split):
    results = {}
    for t, (cols, dec) in enumerate(DEC):

        def key(seeds, t=t):
            return [(t, s, y) for s in seeds for y in (1, -1)]

        def count(keys, cols=cols):
            return np.array(
                [np.count_nonzero(recs[k][:, 1, None] == cols, axis=0) for k in keys]
            )

        train = count(key(PAIRS["fit"]))
        keys = key(PAIRS[split])
        x = count(keys)
        fixed = ex.predict(dec, x)
        cal = fixed - ex.predict(dec, train).mean()
        refit = ex.predict(ex.fit(train, ex.labels(PAIRS["fit"])), x)
        results.update(zip(keys, np.column_stack([fixed, cal, refit]), strict=True))
    return results


def entry(name, config, recs, split):
    a, b = ALL[config]
    row = {"name": name, "e8": a, "e12": b}
    vals = score(recs, split)
    for j, m in enumerate(M):
        row[m] = [
            sum(int((v[j] >= 0) == (k[2] > 0)) for k, v in vals.items() if k[0] == t)
            for t in range(3)
        ]
    return row


def choose(rows):
    def rank(r):
        i, j = map(int, r["name"][1:])
        return (-min(r["fixed"]), -sum(r["fixed"]), 8 - i - j, i, j)

    return min(rows, key=rank)["name"]


def load(root, config, stage):
    rec = ex.archive(root, "select-" + config)
    if stage != "grid":
        rec.update(ex.archive(root, "hold-" + config))
    return rec


def run(root):
    root.mkdir(parents=True)
    compute = worker(Path("outputs/dev/bin/exp02r.dylib"))

    def batch(stage, splits, names):
        keys = [k for split in splits for k in ex.keys(PAIRS[split])]
        pulses = np.stack([design(k, k[1] in PAIRS["transfer"]) for k in keys])

        def one(name):
            a, b = ALL[name]
            if name == "original":
                events, cuts = compute(pulses, FINAL.keys())
            else:
                events, cuts = compute(pulses, [], overrides={I: a, J: b})
            rec = {k: events[cuts[h] : cuts[h + 1]] for h, k in enumerate(keys)}
            ex.save_archive(root, stage + "-" + name, rec)
            print(stage, name, len(keys), len(events), flush=True)
            if stage == "select":
                return entry(name, name, rec, "grid")

        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(one, names))

    screened = batch("select", ("fit", "grid"), list(ALL))
    grid = screened[:-1]
    best = choose(grid)
    lock = {"grid": grid, "selected": best, "reference": screened[-1]}
    (root / "lock.json").write_text(json.dumps(lock, indent=1))
    print("LOCK", best, grid[list(GRID).index(best)], grid[-1], flush=True)
    batch("hold", ("test", "transfer"), list(dict.fromkeys(("original", "g44", best))))


if __name__ == "__main__":
    run(Path(sys.argv[1]) / "balance")
