"""Compare single-fly dynamics with recorded commands on a CPU, without MLX or a server."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

FIXTURE = Path(__file__).resolve().parents[1] / "bench" / "exp04_control.json"


def digest(xyz, joints, feet, contact):
    h = hashlib.sha256()
    for block in (xyz, joints, feet, contact):
        h.update(np.ascontiguousarray(block, dtype="<f4").tobytes())
    return h.hexdigest()


def export(root, path):
    # Only include motor commands, derived checkpoints and a digest. No brain data.
    runs = []
    for key in ("closed", "cut", "blank"):
        with np.load(root / f"{key}-42.npz", allow_pickle=False) as z:
            runs.append(
                {
                    "id": key,
                    "drive": z["drive"][1:].tolist(),
                    "xyz100ms": z["xyz"][::20].tolist(),
                    "expected": digest(z["xyz"], z["joints"], z["feet"], z["contact"]),
                }
            )
    with path.open("x") as f:
        json.dump({"seed": 42, "dtMs": 5, "runs": runs}, f, indent=2)
        f.write("\n")


def replay(row, seed):
    from exp04_body import Body

    commands = np.asarray(row["drive"], float)
    if commands.shape != (200,) or not ((commands >= 0.25) & (commands <= 1.0)).all():
        raise ValueError("Invalid control trace")
    body = Body(seed)
    try:
        frames = [body.sample()]
        start = perf_counter()
        for cmd in commands:
            body.step(float(cmd))
            frames.append(body.sample())
        elapsed = perf_counter() - start
    finally:
        body.close()
    values = [
        np.stack([f[k] for f in frames]) for k in ("xyz", "joints", "feet", "contact")
    ]
    code = digest(*values)
    errors = np.linalg.norm(values[0][::20] - np.asarray(row["xyz100ms"]), axis=1)
    return {
        "condition": row["id"],
        "matched": code == row["expected"],
        "sha256": code,
        "maxCheckpointErrorMm": float(errors.max()),
        "wallSeconds": elapsed,
        "machine": platform.machine(),
        "system": platform.system(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["closed", "cut", "blank", "all"], default="closed"
    )
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument(
        "--export-from", type=Path, help="create a new fixture from Mac archives"
    )
    args = parser.parse_args()
    if args.export_from:
        export(args.export_from, args.fixture)
        return
    spec = json.loads(args.fixture.read_text())
    if (
        spec["seed"] != 42
        or spec["dtMs"] != 5
        or [r["id"] for r in spec["runs"]] != ["closed", "cut", "blank"]
    ):
        raise ValueError("Expected EXP-04 seed 42")
    ok = True
    for row in spec["runs"]:
        if args.mode == "all" or args.mode == row["id"]:
            result = replay(row, spec["seed"])
            print(json.dumps(result, allow_nan=False), flush=True)
            ok &= result["matched"]
    if not ok:
        raise SystemExit(
            "Physics replay differs. Inspect checkpoint error before pooling results."
        )


if __name__ == "__main__":
    main()
