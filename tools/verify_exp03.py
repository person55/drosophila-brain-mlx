"""Audit EXP-03 score, selection, paired contrasts, and neuron summaries against raw events."""

import argparse
import csv
import json
import math
import urllib.request
from pathlib import Path

import numpy as np


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def signs(diffs, rows):
    ps = []
    for x, r in zip(diffs, rows, strict=True):
        close(x.mean(), r["delta"])
        pos, neg = int((x > 0).sum()), int((x < 0).sum())
        assert (pos, neg, len(x) - pos - neg) == (r["up"], r["down"], r["ties"])
        n = pos + neg
        p = min(1, 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)
        assert r["p"] == p
        ps.append(p)
    for i, x in enumerate(ps):
        assert rows[i]["q"] == min(
            1, max(v * sum(k >= v for k in ps) for v in ps if v <= x)
        )


def read(path):
    with np.load(path) as z:
        idx = z["keys"]
        events = z["events"]
        cuts = z["cuts"]
    assert cuts[0] == 0 and cuts[-1] == len(events) and len(idx) + 1 == len(cuts)
    assert len(set(map(tuple, idx))) == len(idx) and (np.diff(cuts) >= 0).all()
    return {
        tuple(k): events[start:end]
        for k, start, end in zip(idx, cuts[:-1], cuts[1:], strict=True)
    }


def check_grid(root, data, rows):
    models = json.loads(Path("outputs/exp02/checkpoints/readouts.json").read_text())
    inputs = np.load("outputs/exp02/targets.npy")
    conditions = {}
    scores = 0
    sel = data["selected"]
    assert (
        len(data["grid"]) == 25
        and data["grid"] == json.loads((root / "lock.json").read_text())["grid"]
    )
    for j, model in enumerate([*data["grid"], data["reference"]]):
        config = model["name"]
        if j < 25:
            assert (
                config == f"g{j // 5}{j % 5}"
                and model["e8"] == [-91, -102, -114, -125, -136][j // 5]
                and model["e12"] == 79 + 5 * (j % 5)
            )
        ev = read(root / f"select-{config}.npz")
        splits = {"fit": range(6200, 6264), "grid": range(6400, 6528)}
        if config in (sel, "original", "g44"):
            ev.update(read(root / f"hold-{config}.npz"))
            splits.update(test=range(6600, 6856), transfer=range(7000, 7128))
        assert len(ev) == sum(6 * len(s) for s in splits.values())
        for t, dec in enumerate(models):
            for split, seeds in splits.items():
                keys = [(t, s, lbl) for s in seeds for lbl in [1, -1]]
                z = [rows.pop((config, *key)) for key in keys]
                x = np.array(
                    [
                        np.bincount(ev[k][:, 1], minlength=127400)[dec["index"]]
                        for k in keys
                    ]
                )
                assert all(
                    r["split"] == split
                    and (int(r["e8"]), int(r["e12"])) == (model["e8"], model["e12"])
                    and int(r["spikes"]) == len(ev[k])
                    for r, k in zip(z, keys)
                )
                assert (
                    sum(int(r["inputSpikes"]) for r in z)
                    == np.isin(
                        np.concatenate([ev[k][:, 1] for k in keys]), inputs
                    ).sum()
                )
                fixed = ((x - dec["mean"]) / dec["std"]) @ dec["coef"]
                if split == "fit":
                    cutoff = (fixed[::2].mean() + fixed[1::2].mean()) / 2
                    m = x.mean(0)
                    sig = x.std(0).clip(min=0.5)
                    design = (x - m) / sig
                    weights = np.linalg.solve(
                        design.T @ design + 10 * np.eye(x.shape[1]),
                        design.T @ np.tile([1, -1], len(seeds)),
                    )
                for field, pred in zip(
                    ("fixed", "cal", "refit"),
                    (fixed, fixed - cutoff, ((x - m) / sig) @ weights),
                ):
                    close(pred, [float(r[field]) for r in z])
                    if split == "fit":
                        continue
                    ok = (pred >= 0) == np.tile([True, False], len(seeds))
                    if split == "grid":
                        assert model[field][t] == int(ok.sum())
                    else:
                        for name, key in [
                            ("original", "original"),
                            ("selected", sel),
                            ("final", "g44"),
                        ]:
                            if key == config:
                                r = next(r for r in data[split] if r["name"] == name)
                                assert r[field][t] == int(ok.sum())
                        if field == "fixed" and split == "test":
                            conditions[config, t] = ok.reshape(-1, 2).sum(1)
                scores += len(keys)
    assert not rows
    winner = max(
        data["grid"],
        key=lambda r: (min(r["fixed"]), sum(r["fixed"]), sum(map(int, r["name"][1:]))),
    )
    assert winner["name"] == sel
    diffs = [(conditions[sel, i] - conditions["g44", i]) * 50 for i in range(3)]
    signs(diffs, data["contrasts"])
    ix = np.random.default_rng(3066).integers(0, 256, (10000, 256))

    def worst(config):
        return (
            np.min(
                np.array([conditions[config, k][ix].mean(1) for k in range(3)]), axis=0
            )
            * 50
        )

    wc = worst(sel) - worst("g44")
    for samples, row in zip(
        [*(x[ix].mean(1) for x in diffs), wc], [*data["contrasts"], data["worst"]]
    ):
        close(np.percentile(samples, [2.5, 97.5]), [row["lo"], row["hi"]])
    print(
        "PASS",
        scores,
        "balance trials, three readouts, selection, paired tests, intervals",
        flush=True,
    )


def check_sense(root, data, rows):
    setup = json.loads((root / "setup.json").read_text())
    ids = np.load("data/pack/v630/neuron_ids.npy")
    assert all(str(ids[j]) == setup["ids"][k] for k, j in setup["nodes"].items())
    assert len(data["rows"]) == len({r["name"] for r in data["rows"]}) == 32
    counts = {}
    for r in data["rows"]:
        case = r["name"]
        stim = case.split("-")[0]
        k = {"zero": "", "half": "S", "mixB": "SB", "mixW": "SW", "mixBW": "SBW"}.get(
            stim, stim
        )
        groups = [i for ch in k for i in setup["groups"][ch]]
        pulses = {"half": 420, "mixB": 840, "mixW": 840, "mixBW": 840}.get(
            stim, sum(len(setup["groups"][ch]) * (60 if ch in "CF" else 40) for ch in k)
        )
        assert pulses == r["pulses"]
        ev = read(root / (case + ".npz"))
        if case.endswith("-restore"):
            base = read(root / (stim + ".npz"))
            assert all(np.array_equal(x, base[i]) for i, x in ev.items())
        assert len(ev) == 64
        events = [ev[0, s, 1] for s in range(8100, 8164)]
        z = [rows.pop((case, s)) for s in range(8100, 8164)]
        for trial, x in zip(z, events):
            assert int(trial["pulses"]) == pulses and int(trial["spikes"]) == len(x)
            assert int(trial["inputSpikes"]) == np.isin(x[:, 1], groups).sum()
        for tag, idx in setup["nodes"].items():
            times = [x[x[:, 1] == idx, 0] for x in events]
            node = r["nodes"][tag]
            v = np.array([len(x) for x in times])
            counts[case, tag] = v
            assert list(v) == [int(tr[tag]) for tr in z]
            assert int((v > 0).sum()) == node["active"] and v.mean() == node["mean"]
            first = [min(x) / 10 if len(x) else None for x in times]
            assert [
                float(t[tag + "_first_ms"]) if t[tag + "_first_ms"] else None for t in z
            ] == first
            vals = [f for f in first if f is not None]
            if vals:
                close(np.median(vals), node["latency"])
            else:
                assert node["latency"] is None
            close(
                np.histogram(np.concatenate(times), bins=np.arange(0, 5001, 250))[0]
                / 64,
                node["bins"],
            )
    assert not rows
    comparisons = data["comparisons"]
    assert len(comparisons) == 8
    diffs = [
        counts[r["name"], "MN9"] - sum(counts[g, "MN9"] for g in r["ref"].split("+"))
        for r in comparisons
    ]
    signs(diffs, comparisons)
    idx = np.random.default_rng(3081).integers(0, 64, (10000, 64))
    for diff, row in zip(diffs, comparisons):
        close(np.percentile(diff[idx].mean(1), [2.5, 97.5]), [row["lo"], row["hi"]])
    print(
        "PASS 2048 sensory trials, 6 cells, 20 bins, restores, input counts, contrasts and intervals"
    )


def verify(root, port=0):
    assert __debug__, "Assertions required"
    data = json.loads((root / "report.json").read_text())
    tasks = ["order", "gap", "noise"]
    bal = {}
    sense = {}
    with (root / "trials.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["experiment"] == "balance":
                k = r["config"], tasks.index(r["task"]), int(r["seed"]), int(r["label"])
                assert k not in bal
                bal[k] = r
            else:
                k = r["config"], int(r["seed"])
                assert r["experiment"] == "sense" and k not in sense
                sense[k] = r
    check_grid(root / "balance", data["balance"], bal)
    check_sense(root / "sense", data["sense"], sense)
    if port:
        for suffix, file in [("", "report.json"), ("/trials.csv", "trials.csv")]:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/balance{suffix}", timeout=10
            ) as response:
                assert response.read() == (root / file).read_bytes()
        print("PASS live JSON and UTF-8 download exactly match disk")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=0)
    args = p.parse_args()
    verify(args.root, args.port)
