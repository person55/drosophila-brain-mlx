"""Re-evaluate all trials for each weight subset on a CPU, checking against Metal."""

import argparse
import ctypes
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from exp02r_plan import GRID, PREV, ex, plan


def worker(library):
    lib = ctypes.CDLL(str(library.resolve()))
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    arg = ctypes.c_int
    lib.replay.argtypes = [arg, i32, i32, i32, i32, i32, f32, arg, i32, arg, i32, i32]
    lib.replay.restype = arg
    pack = ex.core.load_pack(ex.PACK)
    ptr, dst, orig = [
        np.asarray(v) for v in (pack.row_ptr, pack.destinations, pack.signed_counts)
    ]
    cf = ex.core.constants_f32()
    pars = np.array(
        [
            cf[k]
            for k in (
                "decay_v",
                "decay_g",
                "couple_g",
                "v0_term",
                "v_0",
                "v_th",
                "w_syn",
                "w_ext",
            )
        ],
        np.float32,
    )
    n = pack.n_neurons
    target = np.asarray(ex.targets(pack.neuron_ids), dtype=np.int32)
    assert (
        ptr.shape == (n + 1,)
        and ptr[0] == 0
        and (np.diff(ptr) >= 0).all()
        and ptr[-1] == len(dst) == len(orig)
    )
    assert (
        dst.min() >= 0
        and dst.max() < n
        and target.shape == (21,)
        and target.min() >= 0
        and target.max() < n
        and len(set(target)) == 21
    )
    assert ex.core.RFC_TICKS == 22 and ex.core.DELAY_TICKS == 18 and ex.TICKS == 1920
    final = ex.checkpoints(PREV)[-1]

    def compute(pulses, subset, *, overrides=None):
        size = len(pulses)
        if (
            pulses.shape != (size, 126, 2)
            or not np.all(pulses >= 0)
            or pulses[:, :, 1].max() >= 21
            or pulses[:, :, 0].max() >= 1920
            or np.any(np.diff(pulses[:, :, 0], axis=1) < 0)
        ):
            raise ValueError("Invalid input array")
        weights = orig.copy()
        changes = {e: w for e, w in final.items() if e not in subset}
        if overrides:
            for e, value in overrides.items():
                if e not in changes or not isinstance(value, int) or not (
                    min(int(orig[e]), final[e]) <= value <= max(int(orig[e]), final[e])
                ):
                    raise ValueError("Override must lie between original and final")
                changes[e] = value
        weights[list(changes)] = list(changes.values())
        storage = np.empty((size * 1600, 2), np.int32)
        cuts = np.empty(size + 1, np.int32)
        error = lib.replay(
            n,
            ptr,
            dst,
            orig,
            weights,
            target,
            pars,
            size,
            pulses,
            len(storage),
            storage,
            cuts,
        )
        if error:
            raise ValueError("Event capacity exceeded")
        return storage[: cuts[-1]], cuts

    return compute


def main(root, jobs, library):
    spec = json.loads((root / "plan.json").read_text())
    rows, cases = plan()
    assert (
        spec["cases"] == cases
        and spec["rows"] == rows
        and list(map(tuple, spec["grid"])) == GRID
    )
    compute = worker(library)
    pulses = np.load(root / "pulses.npy")
    if len(pulses) != len(GRID):
        raise ValueError("Unexpected input grid")
    start = time.monotonic()
    out = root / "events"
    out.mkdir(exist_ok=True)

    def run(name):
        ref = ex.archive(root / "mlx", name)
        path = out / (name + ".npz")
        if path.exists():
            records = ex.archive(out, name)
        else:
            storage, cuts = compute(pulses, cases[name])
            records = {k: storage[cuts[j] : cuts[j + 1]] for j, k in enumerate(GRID)}
        if set(records) != set(GRID):
            raise ValueError(name)
        for k in ref:
            if not np.array_equal(records[k], ref[k]):
                mismatch = set(map(tuple, records[k])) ^ set(map(tuple, ref[k]))
                raise ValueError(
                    (name, k, records[k].shape, ref[k].shape, sorted(mismatch)[:4])
                )
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    keys=np.array(GRID, np.int32),
                    events=storage[: cuts[-1]],
                    cuts=cuts,
                )
            os.replace(tmp, path)
        return len(ref)

    total = 0
    for key in ("final", "original"):
        total += run(key)
        print("CPU/Metal", key, total, "matched", time.monotonic() - start, flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for j, count in enumerate(pool.map(run, list(cases)[2:]), 3):
            total += count
            if j % 10 == 0:
                print(
                    "processed",
                    j,
                    len(cases),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    print(
        "PASS",
        len(cases),
        len(GRID),
        total,
        "Metal trials matched tick by tick",
        time.monotonic() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument(
        "--library", type=Path, default=Path("outputs/dev/bin/exp02r.dylib")
    )
    args = parser.parse_args()
    main(args.root, args.jobs, args.library)
