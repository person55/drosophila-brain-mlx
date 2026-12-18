"""Audit EXP-04 from stored contacts, raw pulses, physical poses and spike trains."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

MODES = ("closed", "cut", "blank")
SEEDS = (42, 43, 44)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def check_trial(a, mode, seed):
    from lif import core
    from lif import stimulus_flybrain as sugar

    need(np.array_equal(a["ms"], np.arange(201) * 5), "clock")
    need(a["feet"].shape == (201, 6, 3) and a["pose"].shape == (201, 483), "pose shape")
    need(a["contact"].shape == (201, 6) and a["joints"].shape == (201, 42), "limbs")
    for k, x in a.items():
        need(np.isfinite(x).all(), k)
    need(np.isin(a["contact"], [0, 1]).all(), "contact")
    need(
        np.allclose(np.linalg.norm(a["pose"].reshape(201, 69, 7)[:, :, 3:], axis=2), 1),
        "rotation",
    )
    feet = a["feet"][:-1, [0, 3], :2].astype(float)
    active = (np.linalg.norm(feet - [5, 0], axis=-1) <= 2) & (
        a["contact"][:-1, [0, 3]] != 0
    )
    gates = np.any(active, axis=1) & (mode != "blank")
    np.testing.assert_array_equal(a["taste"], np.r_[False, gates])
    pulses = (
        sugar.bernoulli(21, 10000, 150, core.DT, seed) & np.repeat(gates, 50)[:, None]
    )
    np.testing.assert_array_equal(pulses, a["draws"])
    np.testing.assert_array_equal(
        a["pulses"], np.r_[0, pulses.reshape(200, -1).sum(axis=1)]
    )
    events = a["events"]
    for k, sel in [
        ("mn9", events[:, 1] == a["mn9Index"]),
        ("spikes", np.ones(len(events), bool)),
    ]:
        bins = np.bincount(events[sel, 0] // 50, minlength=200)
        np.testing.assert_array_equal(a[k], np.r_[0, bins])
    past = np.convolve(a["mn9"], np.ones(8), mode="full")[:200]
    cmd = np.maximum(0.25, 1 - 0.15 * past) if mode == "closed" else np.ones(200)
    np.testing.assert_allclose(a["drive"], np.r_[1.0, cmd], atol=1e-12, rtol=0)
    need(
        mode != "blank" or (not len(events) and not pulses.any()), "spontaneous firing"
    )
    need(a["cost"].shape == (200, 2) and (a["cost"] > 0).all(), "timing samples")
    need(
        (a["xyz"][:, 2] > 0).all() and (abs(a["xyz"][:, :2]) < [20, 12]).all(),
        "out of arena",
    )
    xy = a["xyz"][:, :2].astype(float)
    return {
        "mn9": int(a["mn9"].sum()),
        "tasteMs": int(gates.sum() * 5),
        "pulses": int(pulses.sum()),
        "spikes": len(events),
        "distanceMm": float(np.linalg.norm(xy[0] - xy[-1])),
        "pathMm": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        "physicsS": a["cost"][:, 1].sum() / 1000,
        "p95Ms": np.percentile(a["cost"].sum(1), 95),
    }


def verify(root, port):
    import mlx.core as mx

    from lif import core, engine_metal, stimulus_flybrain

    pack = core.load_pack(core.PACK_DIR)
    targets = stimulus_flybrain.targets(pack.neuron_ids)
    raw = (root / "body.json").read_bytes()
    report = json.loads(raw)
    need(
        report["version"] == 1
        and report["seed"] == 42
        and report["dtMs"] == 5
        and report["durationMs"] == 1000
        and report["patch"] == {"x": 5, "y": 0, "r": 2},
        "report header",
    )
    need(
        len(report["meshes"]) == 69 and len(report["summary"]) == 9, "incomplete report"
    )
    need([r["id"] for r in report["runs"]] == list(MODES), "run list")
    for m in report["meshes"]:
        v = np.asarray(m["vertices"]).reshape(-1, 3)
        f = np.asarray(m["indices"]).reshape(-1, 3)
        need(
            len(f) > 0
            and f.dtype.kind in "iu"
            and f.min() >= 0
            and f.max() < len(v)
            and np.isfinite(v).all(),
            "mesh",
        )
    rows = {(r["id"], r["seed"]): r for r in report["summary"]}
    for seed in SEEDS:
        trials = {}
        for mode in MODES:
            with np.load(root / f"{mode}-{seed}.npz", allow_pickle=False) as z:
                a = trials[mode] = dict(z)
            expected = check_trial(a, mode, seed)
            row = rows[mode, seed]
            for k, val in expected.items():
                need(np.isclose(row[k], val, atol=1e-8, rtol=0), k)
            need(row["wallS"] >= row["physicsS"], "elapsed")
            if seed == 42:
                frames = next(r["frames"] for r in report["runs"] if r["id"] == mode)
                need(len(frames) == 201, "frame count")
                for k in (
                    "ms",
                    "taste",
                    "pulses",
                    "mn9",
                    "spikes",
                    "drive",
                    "xyz",
                    "feet",
                    "contact",
                    "pose",
                ):
                    np.testing.assert_allclose(
                        [f[k] for f in frames], a[k], rtol=0, atol=5.01e-8
                    )
            # A different GPU implementation consumes the recorded pulse matrix in one run.
            np.testing.assert_array_equal(a["targets"], targets)
            need(
                int(pack.neuron_ids[int(a["mn9Index"])]) == 720575940660219265, "MN9 ID"
            )
            stim = core.Stimulus(targets, mx.array(a["draws"]), 10000, 150.0, seed)
            replay = engine_metal.run(pack, stim, chunk=64, split=2, record=True)
            np.testing.assert_array_equal(replay.events, a["events"])
            print(
                "PASS",
                seed,
                mode,
                len(a["events"]),
                "spike events, inputs, motor commands and summary",
            )
        c, b, z = (trials[k] for k in MODES)
        changed = np.flatnonzero(c["drive"] != 1)
        first = int(changed[0]) if changed.size else len(c["drive"])
        for k in ("pose", "feet", "xyz", "joints", "contact"):
            np.testing.assert_array_equal(b[k], z[k])
            np.testing.assert_array_equal(c[k][:first], b[k][:first])
        need(changed.size > 0, "no motor response in this reference scenario")
        need(first == np.flatnonzero(c["mn9"])[0] + 1, "noncausal drive")
        need(
            not np.array_equal(c["joints"][first], b["joints"][first]),
            "no joint response",
        )
        first_input = int(np.flatnonzero(c["taste"])[0] - 1) * 5
        first_spike = int(c["events"][c["events"][:, 1] == c["mn9Index"], 0][0]) / 10
        next_gate = int(np.flatnonzero(c["taste"] != b["taste"])[0] - 1) * 5
        need(first_input <= first_spike < (first - 1) * 5 < next_gate, "feedback order")
        print(
            "PASS input, MN9, drive, gate divergence (ms)",
            first_input,
            first_spike,
            (first - 1) * 5,
            next_gate,
        )
        print(
            "PAIR",
            seed,
            "first changed interval end ms",
            first * 5 if changed.size else None,
            "gate differences",
            np.count_nonzero(c["taste"] != b["taste"]),
        )
    if port:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/body", timeout=10
        ) as response:
            need(response.read() == raw, "API bytes differ")
        print("PASS live response", hashlib.sha256(raw).hexdigest())


def compare_replica(root, replica):
    need(root.resolve() != replica.resolve(), "choose an independent output directory")
    for seed in SEEDS:
        for mode in MODES:
            name = f"{mode}-{seed}.npz"
            with np.load(root / name) as a, np.load(replica / name) as b:
                need(set(a.files) == set(b.files), name)
                for key in set(a.files) - {"cost"}:
                    np.testing.assert_array_equal(
                        a[key], b[key], err_msg=f"{name}/{key}"
                    )
    print(
        "PASS 9 repeated simulations including joint angles, contacts, mesh poses and spikes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--replica", type=Path)
    args = parser.parse_args()
    verify(args.root, args.port)
    if args.replica is not None:
        compare_replica(args.root, args.replica)
