"""GET /api/learning: EXP-01's population readout refitted on growing training sets.

Read-only: nothing is written and no model is changed. tools/probe_readout.py fitted
two ridge readouts (lambda 10) on the 1-second spike counts of seeds 0-19 at every
rate and wrote them to outputs/exp01/readout/weights.csv. Here that table fixes the
features, their order and the standardisation (mean_train, std_train over those 80
training trials, common to every stage), and the readouts are refitted from the
recorded spikes on the first 4, 8, 12, 16 and 20 seeds of every rate -- never on the
held-out seeds 20-29. The last stage is the table's own fit and must reproduce
weight_A and weight_B, or nothing is served.

Tasks, as in probe_readout: A is +1 at 150 and 200 Hz, B is +1 at 100 and 150 Hz,
-1 otherwise.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "exp01"
RATES = (50, 100, 150, 200)
STAGES = (4, 8, 12, 16, 20)   # first seeds of every rate trained on, per stage
TRAIN_SEEDS = 20              # seeds 20-29 are held out and never enter a fit
RIDGE = 10.0
COLUMNS = ("flywire_id", "mean_train", "std_train", "weight_A", "weight_B")


class LearningUnavailable(RuntimeError):
    """The recorded inputs are missing, unreadable or disagree with the table; HTTP 503."""


def spikes_path(root: Path, hz: int) -> Path:
    return root / ("baseline/v630_real.parquet" if hz == 100 else f"rate-check/v630_real_{hz}.parquet")


def read_weights(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """flywire ids int64[F] and float64[F, 4]: mean_train, std_train, weight_A, weight_B."""
    if not path.is_file():
        raise LearningUnavailable(f"가중치 표가 없습니다: {path.name} (python tools/probe_readout.py)")
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not set(COLUMNS) <= set(reader.fieldnames or ()):
                raise ValueError("missing columns")
            rows = [[r[c] for c in COLUMNS] for r in reader]
        if not rows or not all(r[0].isascii() and r[0].isdigit() for r in rows):
            raise ValueError("flywire_id must be a decimal integer")
        ids = np.array([int(r[0]) for r in rows], dtype=np.int64)
        table = np.array([[float(v) for v in r[1:]] for r in rows], dtype=np.float64)
    except (OSError, ValueError, TypeError, AttributeError, OverflowError, csv.Error) as e:
        raise LearningUnavailable(f"가중치 표를 읽을 수 없습니다: {path.name}") from e
    if np.unique(ids).size != ids.size or not np.isfinite(table).all() or (table[:, 1] < 0).any():
        raise LearningUnavailable(f"가중치 표가 올바르지 않습니다: {path.name}")
    return ids, table


def train_counts(root: Path, ids: np.ndarray) -> np.ndarray:
    """float64[rates, TRAIN_SEEDS, F]: each feature's spikes in each training trial."""
    import pyarrow.parquet as pq

    order = np.argsort(ids)
    ranked = ids[order]
    x = np.zeros((len(RATES), TRAIN_SEEDS, ids.size))
    for r, hz in enumerate(RATES):
        path = spikes_path(root, hz)
        label = f"{path.parent.name}/{path.name}"
        if not path.is_file():
            raise LearningUnavailable(f"기록된 발화가 없습니다: {label}")
        try:
            table = pq.read_table(path, columns=["trial", "flywire_id"])
            trial = table["trial"].to_numpy().astype(np.int64)
            fid = table["flywire_id"].to_numpy().astype(np.int64)
        except Exception as e:
            raise LearningUnavailable(f"기록된 발화를 읽을 수 없습니다: {label}") from e
        pos = np.minimum(np.searchsorted(ranked, fid), ids.size - 1)
        hit = (trial >= 0) & (trial < TRAIN_SEEDS) & (ranked[pos] == fid)
        x[r] = np.bincount(trial[hit] * ids.size + order[pos[hit]],
                           minlength=TRAIN_SEEDS * ids.size).reshape(TRAIN_SEEDS, ids.size)
    return x


def ridge(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """probe_readout.fit's dual form: w = z' (z z' + lambda I)^-1 y."""
    return z.T @ np.linalg.solve(z @ z.T + RIDGE * np.eye(len(z)), y)


def compute(root: Path | str = ROOT) -> dict:
    root = Path(root)
    ids, table = read_weights(root / "readout" / "weights.csv")
    mean, std, recorded = table[:, 0], table[:, 1], table[:, 2:]
    z = (train_counts(root, ids) - mean) / np.where(std > 0, std, 1.0)
    y = np.array([[hz >= 150, hz in (100, 150)] for hz in RATES], dtype=float) * 2 - 1
    # Rows rate-major, then seed: probe_readout's order of the training trials.
    fits = [ridge(z[:, :k].reshape(-1, ids.size), np.repeat(y, k, axis=0)) for k in STAGES]
    if not np.allclose(fits[-1], recorded, rtol=1e-6, atol=1e-9):
        raise LearningUnavailable("기록된 발화로 다시 맞춘 가중치가 weights.csv의 weight_A/B와 다릅니다")
    return {"steps": [len(RATES) * k for k in STAGES],
            "ids": [str(i) for i in ids.tolist()],
            "mean": mean.tolist(), "std": std.tolist(),
            "A": [w[:, 0].tolist() for w in fits], "B": [w[:, 1].tolist() for w in fits]}


class Learning:
    """compute() once per process, on first request. A failure is not cached."""

    def __init__(self, root: Path | str = ROOT):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._body: dict | None = None

    def get(self) -> dict:
        with self._lock:
            if self._body is None:
                self._body = compute(self.root)
            return self._body
