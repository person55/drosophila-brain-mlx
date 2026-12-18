"""Fixed EXP-02R intervention grid. No outcome-dependent selection."""

import json
from collections import Counter
from pathlib import Path

import exp02 as ex
import numpy as np

PREV = Path("outputs/exp02")
SPLITS = (ex.TEST, tuple(range(4200, 4264)))
GRID = [key for seeds in SPLITS for key in ex.keys(seeds)]
DRAWS = 12


def plan():
    ids = np.load(PREV / "ids.npy")
    ptr = np.load(ex.PACK / "row_ptr.npy")
    destinations = np.load(ex.PACK / "destinations.npy")
    orig = np.load(ex.PACK / "signed_counts.npy")
    final = ex.checkpoints(PREV)[-1]
    edges = sorted(final)
    rows = []
    membership = {}
    for j, e in enumerate(edges):
        src = int(np.searchsorted(ptr, e, side="right") - 1)
        dst = int(destinations[e])
        name = f"e{j + 1}"
        rows.append(
            {
                "key": name,
                "kind": "edge",
                "source": str(ids[src]),
                "target": str(ids[dst]),
                "original": int(orig[e]),
                "final": final[e],
                "n": 1,
                "members": [name],
            }
        )
        membership[name] = [e]
    for kind in ("source", "target"):
        counts = Counter(row[kind] for row in rows if row["kind"] == "edge")
        for j, (id_, n) in enumerate(sorted(counts.items())):
            if n == 1:
                continue
            key = kind[0] + str(j + 1)
            members = [
                row["key"] for row in rows if row["kind"] == "edge" and row[kind] == id_
            ]
            rows.append(
                {
                    "key": key,
                    "kind": kind,
                    "source": None,
                    "target": None,
                    kind: id_,
                    "original": None,
                    "final": None,
                    "n": n,
                    "members": members,
                }
            )
            membership[key] = [membership[k][0] for k in members]
    rng = np.random.default_rng(630042)
    for n in sorted({r["n"] for r in rows if r["n"] > 1}):
        for j in range(DRAWS):
            membership[f"random-{n}-{j}"] = sorted(
                rng.choice(edges, n, replace=False).tolist()
            )
    return rows, {"final": [], "original": edges, **membership}


def prepare(root):
    root.mkdir(parents=True)
    rows, cases = plan()
    (root / "plan.json").write_text(
        json.dumps(
            {"rows": rows, "cases": cases, "splits": SPLITS, "grid": GRID}, indent=1
        )
    )
    assert len(rows) == 154 and set(SPLITS[1]).isdisjoint(ex.SEEDS + ex.CONFIRM)
    print("Plan", len(rows), len(cases), len(GRID), flush=True)
    target = np.load(PREV / "targets.npy")
    old = ex.archive(PREV, "pulses")
    pulses = np.stack(
        [np.column_stack(np.where(ex.pattern(*k))).astype(np.int32) for k in GRID]
    )
    assert all(
        np.array_equal(old[k], pulses[j]) for j, k in enumerate(GRID) if k in old
    )
    np.save(root / "pulses.npy", pulses)
    (root / "mlx").mkdir()
    pack = ex.core.load_pack(ex.PACK)
    assert np.array_equal(pack.neuron_ids, np.load(PREV / "ids.npy"))
    assert np.array_equal(target, ex.targets(pack.neuron_ids))
    final = ex.checkpoints(PREV)[-1]
    for i, (case, subset) in enumerate(cases.items()):
        model = ex.modify(pack, {e: w for e, w in final.items() if e not in subset})
        # Both anchors at every trial and one independently run example per intervention.
        idx = range(len(GRID)) if i < 2 else [(i * 173 + 11) % len(GRID)]
        records = {GRID[j]: ex.events(model, target, GRID[j]) for j in idx}
        ex.save_archive(root / "mlx", case, records)
        if i < 2:
            ref = ex.archive(PREV, "stage3" if i == 0 else "base")
            assert all(np.array_equal(ref[k], records[k]) for k in ex.keys(ex.TEST))
        if i < 2 or i % 50 == 0:
            print("reference", case, len(records), flush=True)


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]))
