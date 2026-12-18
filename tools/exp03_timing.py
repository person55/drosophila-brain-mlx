"""Post hoc timing audit. Counting overlap is descriptive and does not test synchrony."""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def timing(root):
    p = root / "sense"
    idx = json.loads((p / "setup.json").read_text())["nodes"]
    with (root / "timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "seed",
                "first_E12",
                "first_T",
                "first_D",
                "first_MN9",
                "first_aBN1",
                "ordered",
                "overlap_10ms",
                "overlap_25ms",
                "overlap_50ms",
            ]
        )
        for case in (
            "S",
            "SB",
            "SW",
            "SBW",
            "S-TD",
            "S-E12D",
            "S-both",
            "SW-both",
            "SC",
            "SF",
        ):
            with np.load(p / (case + ".npz")) as z:
                keys, events, cuts = z["keys"], z["events"], z["cuts"]
            values = []
            for key, start, end in zip(keys, cuts[:-1], cuts[1:], strict=True):
                e = events[start:end]
                ts = [e[e[:, 1] == idx[k], 0] for k in ("E12", "T", "D", "MN9", "aBN1")]
                first = [float(x.min()) / 10 if len(x) else None for x in ts]
                ordered = int(
                    None not in first[:4]
                    and all(x < y for x, y in itertools.pairwise(first[:4]))
                )
                both = []
                for span in [100, 250, 500]:
                    a, b = ts[3:]
                    n = len(set(a // span) & set(b // span))
                    assert n == np.count_nonzero(
                        (np.histogram(a, bins=np.arange(0, 5001, span))[0] > 0)
                        & (np.histogram(b, bins=np.arange(0, 5001, span))[0] > 0)
                    )
                    both.append(n)
                w.writerow([case, key[1], *first, ordered, *both])
                values.append([ordered, *both])
            v = np.array(values)
            print(
                case,
                "ordered",
                v[:, 0].sum(),
                "overlap trials",
                np.count_nonzero(v[:, 1:], axis=0),
                "overlap mean",
                v[:, 1:].mean(0),
            )


if __name__ == "__main__":
    timing(Path(sys.argv[1]))
