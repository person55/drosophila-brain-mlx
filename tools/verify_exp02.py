"""Reconstruct the published scores from archived events, without reusing training code."""

import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


def main(root, port):
    with urlopen(f"http://127.0.0.1:{port}/api/experiment2", timeout=20) as r:
        raw = r.read()
    assert raw == (root / "dashboard.json").read_bytes()
    assert len(raw) <= 20 * 1024**2
    report = json.loads(raw)
    assert report["restored"] and report["partialRestored"]
    print("PASS dashboard bytes", len(raw))
    ids = np.load(root / "ids.npy").astype(str)
    assert report["neurons"]["ids"] == ids.tolist()
    params = json.loads((root / "checkpoints/readouts.json").read_text())
    with (root / "predictions.csv").open() as f:
        predictions = {
            (v["task"], int(v["stage"]), int(v["seed"]), int(v["label"])): v
            for v in csv.DictReader(f)
        }
    assert len(predictions) == 3 * 6 * 48
    print("PASS HTTP file, 127400 string IDs and 864 prediction records")

    def read(file, task, first, stop):
        with np.load(root / (file + ".npz")) as data:
            records = {}
            for i, (t, s, y) in enumerate(data["keys"]):
                if t == task and first <= s < stop:
                    k = (int(s), int(y))
                    assert k not in records
                    ev = data["events"][data["cuts"][i] : data["cuts"][i + 1]]
                    assert (np.diff(ev[:, 0]) >= 0).all()
                    records[k] = ev
            assert set(records) == {(s, y) for s in range(first, stop) for y in (-1, 1)}
            return records

    def wins(points):
        return sum(points[s, 1] > points[s, -1] for s, y in points if y == 1)

    for t, task in enumerate(report["tasks"]):
        key = task["key"]
        for start, stop, source in [
            (1200, 1216, "pulses"),
            (2200, 2224, "pulses"),
            (3200, 3232, "confirm/pulses"),
        ]:
            inputs = read(source, t, start, stop)
            for s in range(start, stop):
                p, m = inputs[s, 1], inputs[s, -1]
                assert np.array_equal(p[:, 0], m[:, 0]) == (t != 1)
                for condition in (p, m):
                    assert (np.bincount(condition[:, 1], minlength=21) == 6).all()

        def scores(events, t=t, omit=None):
            d = params[t]
            offsets = dict(
                zip(
                    d["index"],
                    zip(d["coef"], d["mean"], d["std"], strict=True),
                    strict=True,
                )
            )
            return {
                k: sum(
                    w * (int(np.count_nonzero(ev[:, 1] == idx)) - mu) / sd
                    for idx, (w, mu, sd) in offsets.items()
                    if ids[idx] != omit
                )
                for k, ev in events.items()
            }

        def correct(scores):
            return sum(
                (value >= 0) == (label == 1) for (_, label), value in scores.items()
            )

        if t == 0:
            step = json.loads((root / "checkpoints/step1.json").read_text())
            train_scores = scores(read("base", t, 1208, 1216))
            np.testing.assert_allclose(
                [train_scores[s, y] for _, s, y in step["grid"]],
                step["trace"][0]["scores"],
                rtol=0,
                atol=1e-12,
            )
            print(
                "PASS training count and recorded event scores agree for 16 search trials"
            )

        for stage, filename in enumerate(
            ["base", "stage1", "stage2", "stage3", "stage4", "stage5"]
        ):
            ev = read(filename, t, 2200, 2224)
            values = scores(ev)
            for (s, y), v in values.items():
                p = predictions[key, stage, s, y]
                assert abs(float(p["score"]) - v) < 1e-12 and int(p["predicted"]) == (
                    1 if v >= 0 else -1
                )
            assert correct(values) / 48 == task["accuracy"][stage]
            if stage == 3:
                assert wins(values) == task["pairWins"]
                for cell in task["cells"]:
                    drop = correct(values) - correct(scores(ev, omit=cell["id"]))
                    assert abs(drop / 48 - cell["drop"]) < 1e-12
                    if cell["blocked"] is not None:
                        idx = np.flatnonzero(ids == cell["id"])[0]
                        block = read(f"block{t}-{idx}", t, 2200, 2224)
                        assert correct(scores(block)) / 48 == cell["blocked"]
                        assert wins(scores(block)) == cell["pairWins"]
        extra = report["confirmation"]["tasks"][t]
        for j, stage in enumerate(("base", "step1", "final")):
            ev = read("confirm/" + key + "-" + stage, t, 3200, 3232)
            assert correct(scores(ev)) / 64 == extra["accuracy"][j]
            if t == 2:
                assert correct(scores(ev, 0)) / 64 == extra["orderTransfer"][j]
        assert wins(scores(ev)) == extra["pairWins"]
        for cell in extra["cells"]:
            assert correct(scores(ev, omit=cell["id"])) / 64 == cell["without"]
            idx = np.flatnonzero(ids == cell["id"])[0]
            block = read(f"confirm/{key}-block-{idx}", t, 3200, 3232)
            assert correct(scores(block)) / 64 == cell["blocked"]
            assert wins(scores(block)) == cell["pairWins"]
            print(
                "PASS",
                key,
                cell["id"],
                "final, without, blocked /64",
                correct(scores(ev)),
                correct(scores(ev, omit=cell["id"])),
                correct(scores(block)),
            )
    print(
        "PASS all synthetic paired inputs, held-out scores, coefficients and output interventions"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path("outputs/exp02"))
    args = parser.parse_args()
    main(args.root, args.port)
