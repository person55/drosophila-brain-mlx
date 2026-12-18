"""Compare EXP-03 CPU archives to MLX, and fused sensory events to unfused Metal."""

import json
import sys
from pathlib import Path

import exp03_balance as a
import exp03_sense as b
import numpy as np
from exp02r_plan import ex

from lif import engine_metal


def verify(root):
    p = root / "balance"
    pack, info = b.prepare()
    selected = json.loads((p / "lock.json").read_text())["selected"]
    target = ex.targets(pack.neuron_ids)
    counts = 0
    for name, (i, j) in a.ALL.items():
        changes = {} if name == "original" else {**a.FINAL, a.I: i, a.J: j}
        model = ex.modify(pack, changes)
        for stage in ("select", "hold"):
            if stage == "hold" and name not in ("original", "g44", selected):
                continue
            rec = ex.archive(p, stage + "-" + name)
            for key, events in rec.items():
                _task, s, _y = key
                if stage == "select" and s not in (6200, 6400):
                    continue
                if s not in a.PAIRS["transfer"]:
                    actual = ex.events(model, target, key)
                else:
                    mapped = target.copy()
                    mapped[:10] = target[:10].reshape(5, 2)[:, ::-1].ravel()
                    actual = ex.events(model, mapped, key)
                if not np.array_equal(actual, events):
                    raise RuntimeError((name, key))
                counts += 1
                if counts % 512 == 0:
                    print("verified", counts, flush=True)
            print("PASS", name, stage, counts, flush=True)
    print("PASS balance all holdout and sample", counts)
    for name in b.CASES:
        rec = ex.archive(root / "sense", name)
        net, blocked = b.model(pack, info, name)
        for s in [8100, 8163]:
            targets, draws = b.drive(name, s, info["groups"])
            stim = ex.core.Stimulus(
                targets, ex.mx.array(draws), b.TICKS, float("nan"), s
            )
            actual = engine_metal.run(
                net, stim, silenced=blocked, chunk=32, split=1, warmup=0, record=True
            )
            if not np.array_equal(rec[0, s, 1], actual.events):
                raise RuntimeError((name, s))
        print("PASS sensory samples", name, flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
