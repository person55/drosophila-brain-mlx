"""EXP-03B. Fixed v630 circuit, paired sensory pulses and reversible interventions."""

import ast
import functools
import hashlib
import json
import operator
import re
import sys
from pathlib import Path

import exp02 as ex
import mlx.core as mx
import numpy as np

Q = Path("outputs/dev/qa/sensory-review")
IDS = {
    "E8": 720575940612906518,
    "E12": 720575940614763666,
    "T": 720575940631703608,
    "D": 720575940619853515,
    "MN9": 720575940660219265,
    "aBN1": 720575940630907434,
}
SEEDS = range(8100, 8164)
TICKS = 5000
BASE = ("zero", "S", "B", "W", "SB", "SW", "BW", "SBW", "half", "mixB", "mixW", "mixBW")
CUTS = ("E12", "T", "D", "TD", "E12D", "both", "control", "restore")
CASES = (
    BASE
    + tuple(g + "-" + c for g in ("S", "SW") for c in CUTS)
    + ("C", "F", "SC", "SF")
)


def inputs():
    raw = (Q / "figures.ipynb").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "33cd73c0b4b4a291c51b7bab639c4fa28978e49e111ff0d6adbca5687addb84c"
    ):
        raise ValueError("Check published notebook version")
    text = "\n".join("".join(c["source"]) for c in json.loads(raw)["cells"])
    src = {
        k: ast.literal_eval(v)
        for k, v in re.findall(r"^(neu_\w+)\s*=\s*(\[[0-9,\s]*\])", text, re.MULTILINE)
    }
    groups = {
        k: src["neu_" + v]
        for k, v in zip("SBWCF", ("sugar", "bitter", "water", "JON_CE", "JON_F"))
    }
    assert list(map(len, groups.values())) == [21, 21, 18, 70, 60]
    assert len(set(functools.reduce(operator.iadd, groups.values(), []))) == 190
    return groups


def prepare():
    pack = ex.core.load_pack(ex.PACK)
    ix = {int(i): j for j, i in enumerate(pack.neuron_ids)}
    node = {k: ix[i] for k, i in IDS.items()}
    groups = {k: [ix[i] for i in v] for k, v in inputs().items()}
    assert np.array_equal(groups["S"], ex.targets(pack.neuron_ids))
    ptr, dst, w = map(np.asarray, (pack.row_ptr, pack.destinations, pack.signed_counts))

    def row(k):
        return range(ptr[node[k]], ptr[node[k] + 1])

    def edge(k):
        return next(int(i) for i in row(k) if dst[i] == node["D"])

    td, ed = edge("T"), edge("E12")
    assert w[td] == 7 and w[ed] == 5
    other = int(
        min(
            (e for e in row("T") if dst[e] not in node.values() and w[e] > 0),
            key=lambda e: (abs(int(w[e]) - 7), int(dst[e])),
        )
    )
    cuts = {"TD": [td], "E12D": [ed], "both": [td, ed], "control": [other]}
    info = {
        "nodes": node,
        "ids": {k: str(v) for k, v in IDS.items()},
        "groups": groups,
        "controlId": str(pack.neuron_ids[dst[other]]),
        "controlWeight": int(w[other]),
        "cuts": cuts,
    }
    return pack, info


def drive(name, seed, groups):
    k = name.split("-")[0]
    amounts = {
        "zero": {},
        "half": {"S": 420},
        "mixB": {"S": 420, "B": 420},
        "mixW": {"S": 420, "W": 420},
        "mixBW": {"S": 210, "B": 210, "W": 420},
    }
    if k not in amounts:
        counts = {a: len(groups[a]) * (60 if a in "CF" else 40) for a in k}
    else:
        counts = amounts[k]
    target = []
    times = []
    for a, count in counts.items():
        rng = np.random.default_rng([seed, ord(a)])
        n = len(groups[a])
        base, extra = divmod(count, n)
        order = rng.permutation(n)
        for i, j in enumerate(groups[a]):
            # Nested subsets of the exact same per-cell 40 or 60 draws.
            size = 60 if a in "CF" else 40
            time = rng.choice(4000, size, replace=False)[: base + int(order[i] < extra)]
            target.append(j)
            times.append(time)
    draws = np.zeros((TICKS, len(target)), bool)
    for i, x in enumerate(times):
        draws[x, i] = True
    assert draws.sum() == sum(counts.values())
    return np.array(target, np.int32), draws


def model(pack, info, name):
    c = name.partition("-")[2]
    if c in ("E12", "T", "D"):
        mask = np.zeros(pack.n_neurons, bool)
        mask[info["nodes"][c]] = True
        return pack, mask
    if c == "restore":
        pos = info["cuts"]["both"]
        modified = ex.modify(pack, {i: 0 for i in pos})
        restored = ex.modify(
            modified, {i: int(pack.signed_counts[i].item()) for i in pos}
        )
        assert np.array_equal(
            np.asarray(pack.signed_counts), np.asarray(restored.signed_counts)
        )
        return restored, None
    if c in info["cuts"]:
        return ex.modify(pack, {i: 0 for i in info["cuts"][c]}), None
    return pack, None


def run(root):
    path = root / "sense"
    path.mkdir(parents=True)
    pack, info = prepare()
    (path / "setup.json").write_text(json.dumps(info, indent=1))
    for case in CASES:
        rec = {}
        net, blocked = model(pack, info, case)
        for s in SEEDS:
            target, pulses = drive(case, s, info["groups"])
            inp = ex.core.Stimulus(target, mx.array(pulses), TICKS, float("nan"), s)
            result = ex.engine_fused.run(
                net,
                inp,
                silenced=blocked,
                chunk=32,
                edge_split=1,
                warmup=0,
                record=True,
            )
            arr = result.events.astype(np.int32)
            assert np.array_equal(
                np.bincount(arr[:, 1], minlength=pack.n_neurons), result.spike_counts
            )
            if case == "zero":
                assert not len(arr)
            rec[(0, s, 1)] = arr
        if case.endswith("restore"):
            ref = ex.archive(path, case.split("-")[0])
            assert all(np.array_equal(ref[k], v) for k, v in rec.items())
        ex.save_archive(path, case, rec)
        print("PASS", case, len(rec), sum(map(len, rec.values())), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
