"""Derive both EXP-03 reports and the downloadable trial table from archived spikes."""

import csv
import json
import sys
from pathlib import Path

import exp03_balance as a
import exp03_sense as b
import numpy as np
from exp02r_plan import ex
from exp02r_report import exact_sign, holm


def contrast(diff, ix, **fields):
    p, pos, neg = exact_sign(diff)
    ci = np.quantile(diff[ix].mean(1), [0.025, 0.975])
    return dict(
        **fields,
        delta=float(diff.mean()),
        lo=float(ci[0]),
        hi=float(ci[1]),
        p=p,
        up=pos,
        down=neg,
        ties=len(diff) - pos - neg,
    )


def adjust(rows):
    for row, q in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["q"] = float(q)


def balance(root, writer):
    base = root / "balance"
    res = json.loads((base / "lock.json").read_text())
    chosen = res["selected"]
    assert chosen == a.choose(res["grid"])
    for split in ("test", "transfer"):
        res[split] = []
    records = {}
    for i, config in enumerate(a.ALL):
        data = ex.archive(base, "select-" + config)
        assert set(data) == set(ex.keys([*a.PAIRS["fit"], *a.PAIRS["grid"]]))
        check = a.entry(config, config, data, "grid")
        assert check == (res["reference"] if config == "original" else res["grid"][i])
        splits = ["fit", "grid"]
        if config in ("original", "g44", chosen):
            h = ex.archive(base, "hold-" + config)
            assert set(h) == set(ex.keys([*a.PAIRS["test"], *a.PAIRS["transfer"]]))
            data.update(h)
            splits += ["test", "transfer"]
        for split in splits:
            vals = a.score(data, split)
            if split in ("test", "transfer"):
                records[split, config] = a.entry(config, config, data, split)
            if split == "test":
                raw = np.array(
                    [int((v[0] >= 0) == (k[2] > 0)) for k, v in vals.items()]
                ).reshape(3, -1, 2)
                records[config] = raw.mean(2) * 100
            for (task, seed, label), v in vals.items():
                ev = data[task, seed, label]
                writer.writerow(
                    [
                        "balance",
                        split,
                        config,
                        *a.ALL[config],
                        ex.TASKS[task],
                        seed,
                        label,
                        *v,
                        126,
                        len(ev),
                        np.isin(ev[:, 1], TARGET).sum(),
                    ]
                )
    for split in ("test", "transfer"):
        for name, config in [
            ("original", "original"),
            ("final", "g44"),
            ("selected", chosen),
        ]:
            res[split].append(dict(records[split, config], name=name))
    u, v = records[chosen], records["g44"]
    ix = np.random.default_rng(3066).integers(0, u.shape[1], (10000, u.shape[1]))
    rows = [contrast(x, ix, task=k) for x, k in zip(u - v, ex.TASKS)]
    adjust(rows)
    res["contrasts"] = rows
    boot = lambda z: z[:, ix].mean(2).min(0)
    lo, hi = np.quantile(boot(u) - boot(v), [0.025, 0.975])
    res["worst"] = {
        "delta": float(u.mean(1).min() - v.mean(1).min()),
        "lo": float(lo),
        "hi": float(hi),
    }
    return res


TARGET = np.load(a.PREV / "targets.npy")


def sensory(root, writer):
    path = root / "sense"
    info = json.loads((path / "setup.json").read_text())
    rows = []
    counts = {}
    for name in b.CASES:
        rec = ex.archive(path, name)
        assert set(rec) == {(0, s, 1) for s in b.SEEDS}
        ts, pat = b.drive(name, 8100, info["groups"])
        ext = int(pat.sum())
        series = {k: [] for k in info["nodes"]}
        input_counts = []
        others = []
        for s in b.SEEDS:
            events = rec[0, s, 1]
            inside = int(np.isin(events[:, 1], ts).sum())
            input_counts.append(inside)
            others.append(len(events) - inside)
            fields = []
            for k, index in info["nodes"].items():
                t = events[events[:, 1] == index, 0]
                series[k].append(t)
                fields.extend([len(t), round(float(t[0]) * 0.1, 1) if len(t) else ""])
            writer.writerow(
                [
                    "sense",
                    "paired",
                    name,
                    "",
                    "",
                    "",
                    s,
                    "",
                    "",
                    "",
                    "",
                    ext,
                    len(events),
                    inside,
                    *fields,
                ]
            )
        nodes = {}
        for k, alltimes in series.items():
            times = np.concatenate(alltimes)
            n = np.array([len(t) for t in alltimes])
            counts[name, k] = n
            first = [int(t[0]) for t in alltimes if len(t)]
            bins = np.bincount(times // 250, minlength=20) / len(rec)
            assert len(bins) == 20 and bins.sum() == n.mean()
            nodes[k] = {
                "mean": float(n.mean()),
                "active": len(first),
                "latency": float(np.median(first) / 10) if first else None,
                "bins": bins.tolist(),
            }
        rows.append(
            {
                "name": name,
                "nodes": nodes,
                "pulses": ext,
                "inputMean": float(np.mean(input_counts)),
                "otherMean": float(np.mean(others)),
            }
        )
    ix = np.random.default_rng(3081).integers(0, len(b.SEEDS), (10000, len(b.SEEDS)))
    stats = []
    for name, ref in [
        (k, "S") for k in ("SB", "SW", "SBW", "mixB", "mixW", "mixBW")
    ] + [("SB", "S+B"), ("SW", "S+W")]:
        delta = counts[name, "MN9"] - sum(counts[k, "MN9"] for k in ref.split("+"))
        stats.append(contrast(delta, ix, name=name, ref=ref))
    adjust(stats)
    return {
        "rows": rows,
        "comparisons": stats,
        "controlId": info["controlId"],
        "controlWeight": info["controlWeight"],
    }


def coverage(log, selected):
    """Only publish replay counts when the current run's complete log is present."""
    if not log.exists():
        return None
    lines = log.read_text().splitlines()
    held = {"original", "g44", selected}
    checks = 0
    for name in a.ALL:
        checks += 12
        if f"PASS {name} select {checks}" not in lines:
            raise ValueError("Missing selection check")
        if name in held:
            checks += 2304
            if f"PASS {name} hold {checks}" not in lines:
                raise ValueError("Missing holdout check")
    if f"PASS balance all holdout and sample {checks}" not in lines or any(
        f"PASS sensory samples {case}" not in lines for case in b.CASES
    ):
        raise ValueError("Incomplete cross-check")
    return {
        "balanceTotal": len(a.ALL) * 1152 + len(held) * 2304,
        "balanceChecked": checks,
        "holdoutChecked": len(held) * 2304,
        "senseTotal": len(b.CASES) * len(b.SEEDS),
        "senseChecked": len(b.CASES) * 2,
    }


def export(root):
    with (root / "trials.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "experiment",
                "split",
                "config",
                "e8",
                "e12",
                "task",
                "seed",
                "label",
                "fixed",
                "cal",
                "refit",
                "pulses",
                "spikes",
                "inputSpikes",
                *(v for k in b.IDS for v in [k, k + "_first_ms"]),
            ]
        )

        class Table:
            def writerow(self, row):
                w.writerow(row + [""] * (14 + 2 * len(b.IDS) - len(row)))

        data = {
            "version": 1,
            "balance": balance(root, Table()),
            "sense": sensory(root, Table()),
        }
    data["coverage"] = coverage(root / "crosscheck.log", data["balance"]["selected"])
    (root / "report.tmp").write_text(json.dumps(data, indent=1, allow_nan=False))
    (root / "trials.tmp").replace(root / "trials.csv")
    (root / "report.tmp").replace(root / "report.json")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
