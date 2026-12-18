"""Check the locally served atlas, the real published split and reference checksums."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


def main(port):
    root = Path("outputs/3d")

    def read(route):
        with urlopen(f"http://127.0.0.1:{port}/" + route, timeout=20) as r:
            return r.read()

    def atlas(filename):
        data = read("atlas/" + filename)
        assert data == (root / "atlas" / filename).read_bytes()
        return data

    meta = json.loads(atlas("atlas.json"))
    packed = np.load("data/pack/v630/neuron_ids.npy")
    assert list(map(str, packed)) == meta["ids"] and len(set(meta["ids"])) == 127400
    assert meta["version"] == "630"
    for name, n in {
        "points": 127400,
        "brain": 98402,
        "regions": 78,
        "body": 69,
        "fibers": 1352,
    }.items():
        xyz = np.frombuffer(atlas(name + ".bin"), "<f4").reshape(-1, 3)
        assert np.isfinite(xyz).all()
        if name in ("points", "brain"):
            assert len(xyz) == n * (3 if name == "brain" else 1)
        else:
            parts = meta[name]
            assert len(parts) == n
            stride = 2 if name == "fibers" else 3
            start = 0
            for part in parts:
                assert (
                    part["start"] == start
                    and part["count"] > 0
                    and part["count"] % stride == 0
                )
                start += part["count"]
            assert start == len(xyz)
        print(
            name,
            n,
            len(xyz),
            "vertices, bounds (µm)",
            np.round(np.array([xyz.min(0), xyz.max(0)], dtype=float), 1).tolist(),
        )
    skels = [f["id"] for f in meta["fibers"]]
    ids = (root / "research/wanted.txt").read_text().split()
    assert (
        skels[:840] == ids
        and len(set(skels)) == 1352
        and set(skels) <= set(meta["ids"])
    )
    lookup = dict(zip(meta["ids"], meta["signs"], strict=True))
    for mode, seed in [("real", 0), ("none", 0), *(("shuffled", i) for i in range(5))]:
        run = json.loads(read(f"api/run?mode={mode}&shuffle={seed}"))
        assert run["packHash"] in meta["packHashes"]
        assert set(n["id"] for n in run["nodes"]) <= set(ids)
        shown = {i for i, _, _ in run["edges"]}
        missing = sum(
            n["role"] == "other" and i not in shown for i, n in enumerate(run["nodes"])
        )
        unknown = sum(
            n["role"] == "other" and lookup[n["id"]] == "?" for n in run["nodes"]
        )
        print(
            mode,
            seed,
            "other neurons without sign, shown edges vs full rows",
            missing,
            unknown,
        )
        for i, _, weight in run["edges"]:
            sign = lookup[run["nodes"][i]["id"]]
            assert sign == "?" or (sign == "+") == (weight > 0)
    learn = json.loads(read("api/learning"))
    with Path("outputs/exp01/readout/weights.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 411 and [r["flywire_id"] for r in rows] == learn["ids"]
    assert set(learn["ids"]) <= set(ids) and learn["steps"] == [16, 32, 48, 64, 80]
    for task in "AB":
        coef = np.array(learn[task])
        ref = np.array([float(r["weight_" + task]) for r in rows])
        assert coef.shape == (5, 411) and np.isfinite(coef).all()
        np.testing.assert_allclose(ref, coef[-1], rtol=1e-6, atol=1e-9)
        print(
            task,
            "max absolute error",
            np.max(np.abs(ref - coef[-1])),
            "positive by stage",
            (coef > 0).sum(axis=1),
        )
    sources = (root / "research/sources.txt").read_text().splitlines()
    for line in sources:
        digest, filename, _ = line.split("  ", 2)
        assert (
            hashlib.sha256((root / "research" / filename).read_bytes()).hexdigest()
            == digest
        ), filename
    print(
        "PASS:",
        len(sources),
        "local source hashes and 6 served files matched, 411 coefficients per task.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    main(parser.parse_args().port)
