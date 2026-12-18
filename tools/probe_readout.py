"""Offline linear readouts of recorded EXP-01 trials. Does not write to any pack."""
from pathlib import Path
import csv

import numpy as np
import pyarrow.parquet as pq

from lif.control_demo import MN9
from lif.stimulus_flybrain import RIGHT_SUGAR_GRN_IDS

ROOT = Path(__file__).resolve().parents[1] / "outputs/exp01"
RATES = (50, 100, 150, 200)
RIDGE = 10.0


def counts():
    """Form one 1-second count vector per trial, excluding directly stimulated cells."""
    rows = []
    for hz in RATES:
        path = (ROOT / "baseline/v630_real.parquet" if hz == 100
                else ROOT / f"rate-check/v630_real_{hz}.parquet")
        table = pq.read_table(path, columns=["trial", "flywire_id"])
        trial, ids = (col.to_numpy() for col in table.columns)
        keep = ~np.isin(ids, RIGHT_SUGAR_GRN_IDS)
        rows.extend(ids[(trial == seed) & keep] for seed in range(30))
    index = np.unique(np.concatenate(rows))
    return index, np.array([np.bincount(np.searchsorted(index, row), minlength=index.size)
                            for row in rows], dtype=float)


def fit(x, y, train):
    """Balanced targets are -1 or +1, and the train-set feature means give the origin."""
    center = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    z = (x - center) / np.where(scale > 0, scale, 1.)
    a = z[train]
    w = a.T @ np.linalg.solve(a @ a.T + RIDGE * np.eye(len(a)), y[train])
    return z, w, center, scale


def main():
    out = ROOT / "readout"
    out.mkdir(exist_ok=True)
    ids, x = counts()
    rates = np.repeat(RATES, 30)
    seeds = np.tile(np.arange(30), len(RATES))
    train = seeds < 20
    test = ~train
    # Feature screening uses the training rows only, with no labels.
    keep = ((x[train] > 0).sum(axis=0) >= 10) & (x[train].std(axis=0) > 0)
    tasks = np.array([rates >= 150, np.isin(rates, [100, 150])]).T.astype(int) * 2 - 1
    print(f"train {train.sum()} / held-out {test.sum()}, features {keep.sum()}, lambda {RIDGE:g}")
    print("tasks A=150,200 vs 50,100 | B=100,150 vs 50,200")
    total = x.sum(axis=1)
    means = np.array([total[train & (rates == hz)].mean() for hz in RATES])
    closest = np.argmin(abs(total[test, None] - means), axis=1)
    simple = tasks[30 * closest]
    print("nearest of four train mean totals, held-out correct A/B",
          (simple == tasks[test]).sum(axis=0).tolist())
    for label, data in [("MN9 only", x[:, ids == MN9]), ("total non-input", x.sum(axis=1, keepdims=True)),
                        ("population", x[:, keep])]:
        z, w, center, scale = fit(data, tasks, train)
        pred = np.where(z @ w >= 0, 1, -1)
        print(label, "held-out correct A/B", (pred[test] == tasks[test]).sum(axis=0).tolist())
    # For the example picked before fitting (200 Hz, seed 29), contributions sum exactly to scores.
    terms = z[-1, :, None] * w
    assert np.allclose(terms.sum(axis=0), z[-1] @ w)
    print("200 Hz seed 29 scores A/B", terms.sum(axis=0).round(6).tolist())
    print("cosine between standardized readout weights", round(float(
        w[:, 0] @ w[:, 1] / np.prod(np.linalg.norm(w, axis=0))), 6))
    for i in (0, 1):
        top = np.argmax(abs(terms[:, i]))
        print("AB"[i], "largest |contribution|", str(ids[keep][top]),
              round(float(terms[top, i]), 6), "score if this term removed",
              round(float(terms[:, i].sum() - terms[top, i]), 6))
    with (out / "weights.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["flywire_id", "mean_train", "std_train", "weight_A", "weight_B",
                         "contribution_A_200_29", "contribution_B_200_29"])
        for cell, mu, sigma, ww, term in zip(ids[keep], center, scale, w, terms):
            writer.writerow([str(cell), mu, sigma, *ww, *term])
    with (out / "held-out.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rate", "seed", "target_A", "target_B", "score_A", "score_B"])
        for rate, seed, y, score in zip(rates[test], seeds[test], tasks[test], z[test] @ w):
            writer.writerow([rate, seed, *y, *score])


if __name__ == "__main__":
    main()
