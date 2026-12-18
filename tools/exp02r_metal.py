"""Full native MLX cross-check of the three selected perturbations."""

import sys
from pathlib import Path

import numpy as np
from exp02r_focus import CONDITIONS, SEEDS
from exp02r_plan import GRID, PREV, ex, plan


def check_focus(root):
    """Compare every post-selection trial with a separate MLX replay."""
    _, cases = plan()
    cases["both"] = cases["e8"] + cases["e12"]
    out = root / "metal_focus"
    out.mkdir()
    pack = ex.core.load_pack(ex.PACK)
    target = ex.targets(pack.neuron_ids)
    final = ex.checkpoints(PREV)[-1]
    for t in (1, 0):
        grid = [(t, s, y) for s in SEEDS for y in (1, -1)]
        for name in CONDITIONS[t]:
            model = ex.modify(
                pack, {e: w for e, w in final.items() if e not in cases[name]}
            )
            key = f"{t}-{name}"
            cpu = ex.archive(root / "focus", key)
            matches = {}
            for k in grid:
                v = ex.events(model, target, k)
                if not np.array_equal(cpu[k], v):
                    raise RuntimeError((key, k))
                matches[k] = v
            ex.save_archive(out, key, matches)
            print(
                "PASS",
                key,
                len(matches),
                "every spike time and neuron matched",
                flush=True,
            )


def check(root):
    _, cases = plan()
    out = root / "metal_full"
    out.mkdir()
    pack = ex.core.load_pack(ex.PACK)
    target = ex.targets(pack.neuron_ids)
    final = ex.checkpoints(PREV)[-1]
    for name in ("e8", "e12", "e105"):
        model = ex.modify(
            pack, {e: w for e, w in final.items() if e not in cases[name]}
        )
        cpu = ex.archive(root / "events", name)
        matches = {}
        for k in GRID:
            v = ex.events(model, target, k)
            if not np.array_equal(cpu[k], v):
                raise RuntimeError((name, k))
            matches[k] = v
        ex.save_archive(out, name, matches)
        print("PASS", name, len(matches), "all spike events matched", flush=True)


if __name__ == "__main__":
    (check_focus if "--focus" in sys.argv else check)(Path(sys.argv[1]))
