"""Single-fly causal feedback experiment. Use make exp04 with a new output path."""

import json
import sys
import time
from collections import deque
from pathlib import Path

import mlx.core as mx
import numpy as np
from exp04_body import PATCH, STEP, TICKS, Body

from lif import core, engine_fused
from lif import stimulus_flybrain as sugar

SEEDS = (42, 43, 44)
MODES = ("closed", "cut", "blank")
MN9 = 720575940660219265
STEPS = 10000


class Loop:
    def __init__(self, body, mode, mn9, pulses):
        self.body = body
        self.mode = mode
        self.mn9 = mn9
        self.pulses = pulses
        self.memory = deque(maxlen=8)
        self.mn9_total = self.total = 0
        self.frames = [
            dict(
                ms=0, taste=False, pulses=0, mn9=0, spikes=0, drive=1.0, **body.sample()
            )
        ]
        self.cost = []

    def sense(self, start_tick):
        self.start = time.perf_counter()
        prev = self.frames[-1]
        x, y, r = PATCH
        self.taste = self.mode != "blank" and any(
            prev["contact"][i]
            and (float(prev["feet"][i, 0]) - x) ** 2
            + (float(prev["feet"][i, 1]) - y) ** 2
            <= r * r
            for i in (0, 3)
        )
        self.num = (
            int(self.pulses[start_tick : start_tick + TICKS].sum()) if self.taste else 0
        )
        return self.taste

    def advance(self, end_tick, spike_counts):
        # The decision used in THIS interval sees only the preceding eight bins.
        drive = max(0.25, 1 - 0.15 * sum(self.memory)) if self.mode == "closed" else 1.0
        before = time.perf_counter()
        self.body.step(drive)
        frame = self.body.sample()
        after = time.perf_counter()
        total = int(spike_counts.sum())
        mn9 = int(spike_counts[self.mn9])
        self.memory.append(mn9 - self.mn9_total)
        self.frames.append(
            dict(
                ms=end_tick // 10,
                taste=self.taste,
                pulses=self.num,
                mn9=mn9 - self.mn9_total,
                spikes=total - self.total,
                drive=drive,
                **frame,
            )
        )
        self.total, self.mn9_total = total, mn9
        self.cost.append([(before - self.start) * 1000, (after - before) * 1000])


def arrays(loop):
    return {key: np.array([f[key] for f in loop.frames]) for key in loop.frames[0]}


def serialize(frames):
    return [
        {
            k: (v.astype(float).round(7).tolist() if k != "contact" else v.tolist())
            if isinstance(v, np.ndarray)
            else v
            for k, v in f.items()
            if k != "joints"
        }
        for f in frames
    ]


def write_report(root, report):
    path = root / "body.partial"
    path.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False))
    path.replace(root / "body.json")


def run(root):
    if not np.isclose(core.DT, STEP * 1000):
        raise ValueError("Neural and physics clocks disagree")
    root.mkdir(parents=True, exist_ok=False)
    pack = core.load_pack(core.PACK_DIR)
    targets = sugar.targets(pack.neuron_ids)
    (mn9,) = np.flatnonzero(np.asarray(pack.neuron_ids) == MN9)
    report = {
        "version": 1,
        "dtMs": 5,
        "durationMs": 1000,
        "seed": SEEDS[0],
        "patch": dict(zip(("x", "y", "r"), PATCH)),
        "runs": [],
        "summary": [],
    }
    for seed in SEEDS:
        potential = sugar.bernoulli(len(targets), STEPS, 150.0, core.DT, seed)
        stim = core.Stimulus(targets, mx.array(potential), STEPS, 150.0, seed)
        for mode in MODES:
            body = Body(seed)
            try:
                if "meshes" not in report:
                    report["meshes"] = body.meshes()
                    report["model"] = {
                        "joints": int(body.model.njnt),
                        "actuators": int(body.model.nu),
                    }
                loop = Loop(body, mode, mn9, potential)
                result = engine_fused.run(
                    pack,
                    stim,
                    chunk=TICKS,
                    edge_split=1,
                    record=True,
                    feedback=loop,
                    use_async=False,
                )
                if not np.isclose(body.data.time, 1.0):
                    raise RuntimeError("Incomplete simulation")
            finally:
                body.close()
            a = arrays(loop)
            cost = np.array(loop.cost)
            xy = a["xyz"][:, :2].astype(float)
            actual = potential & np.repeat(a["taste"][1:], TICKS)[:, None]
            np.savez_compressed(
                root / f"{mode}-{seed}.npz",
                **a,
                events=result.events,
                cost=cost,
                draws=actual,
                targets=targets,
                mn9Index=int(mn9),
            )
            stat = {
                "id": mode,
                "seed": seed,
                "distanceMm": float(np.linalg.norm(xy[-1] - xy[0])),
                "pathMm": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                "mn9": int(a["mn9"].sum()),
                "tasteMs": int(a["taste"].sum() * 5),
                "pulses": int(actual.sum()),
                "spikes": len(result.events),
                "wallS": result.seconds,
                "physicsS": cost[:, 1].sum() / 1000,
                "p95Ms": float(np.percentile(cost.sum(1), 95)),
            }
            print(json.dumps(stat), flush=True)
            report["summary"].append(stat)
            if seed == SEEDS[0]:
                report["runs"].append({"id": mode, "frames": serialize(loop.frames)})
    # Publish the web payload atomically, only after every paired run succeeded.
    write_report(root, report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
