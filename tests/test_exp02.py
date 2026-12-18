"""EXP-02 protocol invariants and reproducible checks of the local run."""

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
import pytest

from tools import exp02 as exp

ROOT = Path("outputs/exp02")
recorded = pytest.mark.skipif(
    not (ROOT / "dashboard.json").is_file(), reason="requires EXP-02 records"
)


def test_disjoint_paired_protocol():
    s = exp.SEEDS + exp.CONFIRM
    assert len(set(s)) == len(s)
    for seed in s:
        for task in range(3):
            a, b = (exp.pattern(task, seed, y) for y in (1, -1))
            assert (a.sum(0) == 6).all() and (b.sum(0) == 6).all()
            assert np.array_equal(a[:, 20], b[:, 20])
            if task == 1:
                assert not np.array_equal(a.sum(1), b.sum(1))
            else:
                assert np.array_equal(a.sum(1), b.sum(1))
                assert np.array_equal(a[:, :20:2], b[:, 1:20:2])
                assert np.array_equal(a[:, 1:20:2], b[:, :20:2])


def test_readout_excludes_inputs_and_other_splits():
    rec = {
        (0, seed, y): np.array([[0, 0], [1, 1 if y > 0 else 3]])
        for seed in exp.FIT
        for y in (1, -1)
    }
    chosen, d = exp.decoder(rec, 0, 5, np.array([1]))
    assert chosen.tolist() == [3]
    assert exp.predict(d, np.array([1])) < 0
    rec[(0, exp.TEST[0], 1)] = np.array([[1, 2]] * 50)
    ids2, params2 = exp.decoder(rec, 0, 5, np.array([1]))
    assert np.array_equal(chosen, ids2)
    assert all(np.array_equal(u, v) for u, v in zip(d, params2))


def test_last_effective_stage_and_signed_restore():
    @dataclass(frozen=True)
    class Toy:
        signed_counts: mx.array

    pack = Toy(mx.array([5, -4, 3]))
    changes = [{}, {0: 6, 1: -5}, {0: 7, 2: 4}, {0: 7, 2: 4}]
    assert exp.rollback_index(changes) == 1
    assert exp.rollback_index(changes[:-1]) == 1
    assert exp.rollback_index([{}, {}, {}, {}]) == 0
    reverted = exp.restore(pack, changes[-1], changes[1])
    assert reverted.signed_counts.tolist() == [6, -5, 3]
    assert exp.restore(pack, changes[-1], {}).signed_counts.tolist() == [5, -4, 3]
    assert pack.signed_counts.tolist() == [5, -4, 3]


def test_archive_roundtrip_and_missing_first_spike(tmp_path):
    records = {
        (0, 3, 1): np.array([[6, 0], [8, 0]]),
        (0, 4, 1): np.empty((0, 2), np.int32),
    }
    exp.save_archive(tmp_path, "trial", records)
    with pytest.raises(FileExistsError):
        exp.save_archive(tmp_path, "trial", records)
    saved = exp.archive(tmp_path, "trial")
    count, prob, first = exp.summarize_condition(saved, 0, 1, [3, 4], 2)
    assert count.tolist() == [1, 0] and prob.tolist() == [0.5, 0]
    assert first[0] == pytest.approx(0.6) and np.isnan(first[1])


@recorded
def test_training_trace_and_restoration():
    meta = json.loads((ROOT / "dashboard.json").read_text())
    steps = exp.checkpoints(ROOT)
    for i in range(1, 4):
        step = json.loads((ROOT / f"checkpoints/step{i}.json").read_text())
        assert all(s in exp.SEARCH for t, s, y in step["grid"])
        best = step["trace"][0]["loss"]
        selected = steps[i - 1]
        for proposal in step["trace"][1:]:
            assert proposal["accepted"] == (proposal["loss"] < best - 1e-9)
            if proposal["accepted"]:
                selected = dict(proposal["values"])
                best = proposal["loss"]
        assert best == step["loss"] and selected == steps[i]
    assert meta["partialSource"] == exp.rollback_index(steps)
    for i, source in [(4, meta["partialSource"]), (5, 0)]:
        actual = exp.archive(ROOT, f"stage{i}")
        ref = exp.archive(ROOT, f"stage{source}" if source else "base")
        assert set(actual) == set(exp.keys(exp.TEST))
        assert all(np.array_equal(v, ref[k]) for k, v in actual.items())
    for w in meta["weights"]:
        v = np.array(w["values"])
        assert (np.sign(v) == np.sign(v[0])).all()
        assert (np.abs(v / v[0] - 1) <= 0.5).all()
        assert v[-1] == v[0] and v[-2] == v[meta["partialSource"]]


@recorded
def test_neuron_table_and_confirmed_interventions():
    meta = json.loads((ROOT / "dashboard.json").read_text())
    ids = np.load(ROOT / "ids.npy")
    tab = pq.read_table(ROOT / "neurons.parquet")
    assert tab.shape == (len(ids), 128)
    assert tab["id"].to_pylist() == list(map(str, ids))
    assert sum(tab["input"].to_pylist()) == 21
    view = meta["neurons"]
    assert view["ids"] == tab["id"].to_pylist()
    assert view["inputs"] == ids[np.load(ROOT / "targets.npy")].astype(str).tolist()
    found = set()
    for t, task in enumerate(exp.TASKS):
        for stage in range(7):
            fields = [
                f"{task}_{stage}_{sign}_{stat}"
                for sign in ("pos", "neg")
                for stat in ("mean", "prob", "first_ms")
            ]
            for idx in np.flatnonzero(
                tab[fields[0]].to_numpy() + tab[fields[3]].to_numpy()
            ):
                name = str(ids[idx])
                found.add(name)
                assert view["active"][name][t][stage] == [
                    tab[k][idx].as_py() for k in fields
                ]
    assert found == set(view["active"])
    for t, (cols, d) in enumerate(exp.decode_file(ROOT)):
        key = exp.TASKS[t]
        task = meta["tasks"][t]
        conf = meta["confirmation"]["tasks"][t]
        assert set(cols).isdisjoint(np.load(ROOT / "targets.npy"))
        for j, stage in enumerate(("base", "step1", "final")):
            x = exp.dataset(
                exp.archive(ROOT / "confirm", f"{key}-{stage}"),
                t,
                exp.CONFIRM,
                len(ids),
            )
            scores = exp.predict(d, x[:, cols])
            assert exp.accuracy(scores, exp.CONFIRM).mean() == conf["accuracy"][j]
        for cell, c in zip(task["cells"][:2], conf["cells"], strict=True):
            idx = int(np.flatnonzero(ids == int(c["id"]))[0])
            assert cell["id"] == c["id"]
            for j, tag in enumerate(("pos", "neg")):
                assert tab[f"{key}_3_{tag}_prob"][idx].as_py() == cell["rate"][j]
                assert np.mean(x[j::2, idx] > 0) == c["rate"][j]
            b = exp.dataset(
                exp.archive(ROOT / "confirm", f"{key}-block-{idx}"),
                t,
                exp.CONFIRM,
                len(ids),
            )
            assert (
                exp.accuracy(exp.predict(d, b[:, cols]), exp.CONFIRM).mean()
                == c["blocked"]
            )
