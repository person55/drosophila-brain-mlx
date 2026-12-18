"""EXP-02. Full v630 paired stimuli, sparse event archive and frozen decoders."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lif import core, engine_fused
from lif.control_demo import MN9
from lif.stimulus_flybrain import targets

PACK = Path("data/pack/v630")
TICKS = 1920
FIT = tuple(range(1200, 1208))
SEARCH = tuple(range(1208, 1216))
TEST = tuple(range(2200, 2224))
CONFIRM = tuple(range(3200, 3232))
SEEDS = FIT + SEARCH + TEST
TASKS = ("order", "gap", "noise")
STAGES = ("원본", "순서 학습", "간격 학습", "방해 학습", "부분 복원", "전체 복원")
DETAILS = (
    (
        "순서 구별",
        "A → B",
        "B → A",
        "뉴런 집단 A와 B에 같은 펄스를 64 ms 간격으로 줍니다. 어느 쪽이 먼저였는지 판별합니다.",
    ),
    (
        "간격 구별",
        "짧은 간격",
        "긴 간격",
        "두 자극의 중심 간격이 44 ms 또는 84 ms입니다. 먼저 받는 집단은 시드에 따라 바뀝니다.",
    ),
    (
        "방해 속 순서",
        "A 우선",
        "B 우선",
        "집단마다 일부 펄스를 반대 시간대로 보내 순서를 흐립니다. 한 뉴런의 총 입력 수는 그대로입니다.",
    ),
)


def pattern(task, seed, label):
    """Use matched templates in each half: the paired order cases have identical aggregate input at every tick."""
    rng = np.random.default_rng(seed)
    center = 770 + int(rng.integers(-65, 66))
    gap = (440 if label == 1 else 840) if task == 1 else 640
    first = (seed % 2) if task == 1 else int(label < 0)
    draws = np.zeros((TICKS, 21), bool)
    for i in range(10):
        # Equal inputs per cell, shared shape for a matched A/B pair; at least 1.5 ms apart.
        offsets = np.arange(6) * 56 - 140 + rng.integers(-20, 21, size=6)
        swap = np.zeros(6, dtype=bool)
        if task == 2:
            swap[rng.choice(6, 2, replace=False)] = True
        for group in (0, 1):
            second = np.logical_xor(group != first, swap)
            t = center - gap // 2 + offsets + second * gap
            draws[t, 2 * i + group] = True
    # Uninformative background on channel 21, identical across the pair.
    draws[center + np.arange(-360, 361, 144) + rng.integers(-25, 26, 6), 20] = True
    assert (draws.sum(axis=0) == 6).all()
    return draws


def keys(seeds):
    return [(task, s, y) for task in range(3) for s in seeds for y in (1, -1)]


def pathkey(key):
    t, s, y = key
    return f"{TASKS[t]}_{s}_{'pos' if y > 0 else 'neg'}"


def events(pack, target, key, blocked=None, record=True):
    t, s, y = key
    stim = core.Stimulus(target, mx.array(pattern(t, s, y)), TICKS, float("nan"), s)
    mask = None
    if blocked is not None:
        mask = np.zeros(pack.n_neurons, dtype=bool)
        mask[blocked] = True
    result = engine_fused.run(
        pack, stim, chunk=32, edge_split=1, warmup=0, record=record, silenced=mask
    )
    if not record:
        return result.spike_counts
    return result.events.astype(np.int32)


def save_archive(root, stage, records):
    rows = []
    arrays = []
    cuts = [0]
    for k, v in records.items():
        rows.append(k)
        arrays.append(v)
        cuts.append(cuts[-1] + len(v))
    path = root / (stage + ".npz")
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(
        path, keys=np.array(rows, dtype=np.int32), events=np.vstack(arrays), cuts=cuts
    )


def archive(root, stage):
    with np.load(root / (stage + ".npz")) as z:
        a, k, b = z["events"], z["keys"], z["cuts"]
    return {tuple(map(int, key)): a[b[i] : b[i + 1]] for i, key in enumerate(k)}


def baseline(root):
    root.mkdir(exist_ok=False, parents=True)
    pack = core.load_pack(PACK)
    target = targets(pack.neuron_ids)
    np.save(root / "ids.npy", pack.neuron_ids)
    np.save(root / "targets.npy", target)
    grid = keys(SEEDS)
    stimuli = {k: np.column_stack(np.where(pattern(*k))).astype(np.int32) for k in grid}
    save_archive(root, "pulses", stimuli)
    for stage, folder in [
        ("base", PACK),
        ("shuffle", Path("data/pack/v630-shuffled-seed0")),
    ]:
        if stage == "shuffle":
            pack = core.load_pack(folder)
            assert np.array_equal(pack.neuron_ids, np.load(root / "ids.npy"))
        trial = {}
        start = time.monotonic()
        for k in grid:
            trial[k] = events(pack, target, k)
            if len(trial) % 40 == 0:
                print(
                    stage,
                    len(trial),
                    len(trial[k]),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        save_archive(root, stage, trial)
        (root / (stage + "-pack.json")).write_text(json.dumps(pack.manifest, indent=2))
    quiet = core.Stimulus(
        np.empty(0, np.int32), mx.array(np.empty((TICKS, 0), bool)), TICKS, 0.0, 0
    )
    q = engine_fused.run(
        core.load_pack(PACK), quiet, chunk=32, edge_split=1, warmup=0, record=True
    )
    assert q.total_spikes() == 0 and len(q.events) == 0
    np.save(root / "no-drive.npy", q.events)
    print("BASELINE SEALED", root, flush=True)


def dataset(records, task, seeds, n):
    return np.stack(
        [
            np.bincount(records[task, s, y][:, 1], minlength=n)
            for s in seeds
            for y in (1, -1)
        ]
    )


def fit(x, y):
    mean = x.mean(0)
    std = np.maximum(x.std(0), 0.5)
    z = (x - mean) / std
    w = z.T @ np.linalg.solve(z @ z.T + 10 * np.eye(len(y)), y)
    return mean, std, w


def predict(decoded, x):
    mean, std, w = decoded
    return ((x - mean) / std) @ w


def labels(seeds):
    return np.tile([1, -1], len(seeds))


def decoder(records, task, n, exclude):
    # Select with the fit split only. Retain large paired contrasts that repeat across seeds.
    x = dataset(records, task, FIT, n)
    diff = x[::2] - x[1::2]
    merit = np.abs(diff.mean(0)) / (diff.std(0) + 0.5)
    merit[exclude] = -1
    merit[x.std(0) == 0] = -1
    chosen = np.argsort(-merit, kind="stable")[:12]
    chosen = chosen[merit[chosen] >= 0]
    return chosen, fit(x[:, chosen], labels(FIT))


def modify(pack, changes):
    if not changes:
        return pack
    # Absolute effective contact equivalents; the original immutable MLX array is never altered.
    pos = mx.array(sorted(changes), dtype=mx.int32)
    value = mx.array([int(changes[i]) for i in sorted(changes)], dtype=mx.int32)
    updated = pack.signed_counts.at[pos].add(value - pack.signed_counts[pos])
    mx.eval(updated)
    return replace(pack, signed_counts=updated)


def score_pack(pack, target, decoders, grid):
    scores = []
    for k in grid:
        cols, d = decoders[k[0]]
        counts = events(pack, target, k, record=False)
        scores.append(float(predict(d, counts[cols])))
    margins = np.array(scores) * np.array([k[-1] for k in grid])
    return float(np.logaddexp(0.0, -margins).mean()), scores


def candidates(pack, base, task, cols, target):
    # Each candidate is an existing non-input to non-input directed connection.
    # Only sources active on FIT and connected to the selected decoder cells are eligible.
    x = dataset(base, task, FIT, pack.n_neurons)
    active = np.flatnonzero((x > 0).sum(0) >= 3)
    active = np.setdiff1d(active, target)
    ptr = np.asarray(pack.row_ptr)
    dst = np.asarray(pack.destinations)
    weights = np.asarray(pack.signed_counts)
    eligible = []
    for i in active:
        positions = np.arange(ptr[i], ptr[i + 1])
        take = (
            np.isin(dst[positions], cols)
            & (abs(weights[positions]) >= 2)
            & (dst[positions] != i)
        )
        eligible.extend(positions[take].tolist())
    if not eligible:
        raise ValueError("No active directed contacts")
    # Cap the pool by estimated presynaptic drive, without using evaluation samples.
    src = np.searchsorted(ptr, eligible, side="right") - 1
    rank = np.argsort(-abs(weights[eligible]) * x[:, src].mean(0), kind="stable")
    return np.asarray(eligible)[rank[:128]]


def train(root):
    pack = core.load_pack(PACK)
    target = targets(pack.neuron_ids)
    base = archive(root, "base")
    assert (root / "no-drive.npy").exists()
    weights = np.asarray(pack.signed_counts)
    decoders = [decoder(base, t, pack.n_neurons, target) for t in range(3)]

    def record(d):
        cols, (mu, sd, w) = d
        return {
            "index": cols.tolist(),
            "mean": mu.tolist(),
            "std": sd.tolist(),
            "coef": w.tolist(),
        }

    output = root / "checkpoints"
    output.mkdir()
    (output / "readouts.json").write_text(
        json.dumps(list(map(record, decoders)), indent=2)
    )
    rng = np.random.default_rng(63002)
    current = {}
    log = []
    for t in range(3):
        pool = candidates(pack, base, t, decoders[t][0], target)
        # Search labels are available only on the training pairs. Replay two earlier pairs per task.
        grid = [(t, s, y) for s in SEARCH for y in (1, -1)]
        grid += [(q, s, y) for q in range(t) for s in SEARCH[:2] for y in (1, -1)]
        loss, scores = score_pack(modify(pack, current), target, decoders, grid)
        print("stage", t, "pool", len(pool), "initial loss", loss, flush=True)
        trace = [{"proposal": 0, "loss": loss, "accepted": False, "scores": scores}]
        initial = current.copy()
        for j in range(6):
            edges = rng.choice(pool, size=min(len(pool), 24), replace=False)
            direction = rng.choice([-1, 1], size=len(edges))
            # Evaluate both signs relative to the same checkpoint.
            start = current.copy()
            for side in (1, -1):
                proposal = start.copy()
                for e, delta in zip(edges, direction):
                    i = int(e)
                    orig = int(weights[i])
                    mag = abs(orig)
                    amount = max(1, round(0.25 * mag))
                    new = np.clip(
                        abs(start.get(i, orig)) + amount * side * delta,
                        (mag + 1) // 2,
                        (3 * mag) // 2,
                    )
                    value = int(np.sign(orig) * new)
                    if value == orig:
                        proposal.pop(i, None)
                    else:
                        proposal[i] = value
                fitted, trial = score_pack(
                    modify(pack, proposal), target, decoders, grid
                )
                take = fitted < loss - 1e-9
                if take:
                    current = proposal
                    loss = fitted
                trace.append(
                    {
                        "proposal": len(trace),
                        "loss": fitted,
                        "accepted": bool(take),
                        "scores": trial,
                        "values": [[i, v] for i, v in sorted(proposal.items())],
                    }
                )
            print(t, j, len(current), round(loss, 5), flush=True)
        assert all(
            weights[e] * int(np.sign(value)) > 0 and value != weights[e]
            for e, value in current.items()
        )
        path = output / f"step{t + 1}.json"
        path.write_text(
            json.dumps(
                {
                    "task": TASKS[t],
                    "grid": grid,
                    "eligible": pool.tolist(),
                    "loss": loss,
                    "trace": trace,
                    "values": [[i, v] for i, v in sorted(current.items())],
                },
                indent=1,
            )
        )
        log.append(
            [t, len(current), len(set(current.items()) - set(initial.items())), loss]
        )
    print("trained", log, flush=True)


def checkpoints(root):
    return [{}] + [
        dict(json.loads((root / f"checkpoints/step{i}.json").read_text())["values"])
        for i in (1, 2, 3)
    ]


def decode_file(root):
    spec = json.loads((root / "checkpoints/readouts.json").read_text())
    return [
        (
            np.asarray(v["index"], dtype=int),
            tuple(np.array(v[k]) for k in ("mean", "std", "coef")),
        )
        for v in spec
    ]


def restore(pack, current, previous):
    # Undo the delta on a copy of the final pack, rather than reusing prior recordings.
    original = np.asarray(pack.signed_counts)
    revert = {
        e: previous.get(e, int(original[e])) for e in set(current) | set(previous)
    }
    reverted = modify(modify(pack, current), revert)
    assert np.array_equal(
        np.asarray(reverted.signed_counts),
        np.asarray(modify(pack, previous).signed_counts),
    )
    return reverted


def rollback_index(steps):
    """Undo the most recent stage that actually changed a connection."""
    return next(
        (i - 1 for i in range(len(steps) - 1, 0, -1) if steps[i] != steps[i - 1]), 0
    )


def evaluate(root):
    pack = core.load_pack(PACK)
    target = targets(pack.neuron_ids)
    steps = checkpoints(root)
    partial = rollback_index(steps)
    grid = keys(TEST)
    base = archive(root, "base")
    for stage in range(1, 6):
        model = (
            modify(pack, steps[stage])
            if stage <= 3
            else restore(pack, steps[3], steps[partial if stage == 4 else 0])
        )
        results = {k: events(model, target, k) for k in grid}
        save_archive(root, f"stage{stage}", results)
        if stage > 3:
            ref = archive(root, f"stage{partial}") if stage == 4 and partial else base
            assert all(np.array_equal(results[k], ref[k]) for k in grid)
        print("evaluated stage", stage, len(results), flush=True)
    final = modify(pack, steps[-1])
    for t, (cols, (_, _, w)) in enumerate(decode_file(root)):
        strongest = cols[np.argsort(-np.abs(w), kind="stable")[:2]]
        for i in strongest:
            which = [k for k in grid if k[0] == t]
            save_archive(
                root,
                f"block{t}-{i}",
                {k: events(final, target, k, blocked=i) for k in which},
            )
            print("block", t, int(pack.neuron_ids[i]), flush=True)
    print("recorded evaluation and independent restoration replays", flush=True)


def accuracy(scores, seeds=TEST):
    return (np.where(scores >= 0, 1, -1) == labels(seeds)).astype(float)


def pair_wins(scores):
    """Count strict wins within paired stimuli, independent of a common offset."""
    return int(np.count_nonzero(scores[::2] > scores[1::2]))


def contrast_interval(original, final, seeds=TEST):
    dif = (accuracy(final, seeds) - accuracy(original, seeds)).reshape(-1, 2).mean(1)
    rng = np.random.default_rng(220024)
    samples = rng.choice(dif, (10000, len(dif))).mean(1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def controls(base, rewired, t, n, exclude):
    """Keep the same train/test split for all controls. Input neurons are never read out."""
    seeds = FIT + TEST
    y = labels(FIT)
    x = dataset(base, t, seeds, n)
    x[:, exclude] = 0
    cells = np.flatnonzero(x[: len(y)].sum(0))
    times = []
    population = []
    for s in seeds:
        for sign in (1, -1):
            ticks, neuron = base[t, s, sign].T
            bins = ticks // 160
            ids = np.searchsorted(cells, neuron)
            keep = (ids < len(cells)) & (
                cells[np.minimum(ids, len(cells) - 1)] == neuron
            )
            times.append(np.bincount(bins[~np.isin(neuron, exclude)], minlength=12))
            population.append(
                np.bincount(12 * ids[keep] + bins[keep], minlength=len(cells) * 12)
            )
    out = {}
    for name, features in (
        ("total", x.sum(1, keepdims=True)),
        ("time", np.stack(times)),
        ("cellsTime", np.stack(population)),
    ):
        out[name] = float(
            accuracy(predict(fit(features[: len(y)], y), features[len(y) :])).mean()
        )
    cols, d = decoder(rewired, t, n, exclude)
    shuffled = dataset(rewired, t, TEST, n)
    shuffled[:, exclude] = 0
    out["shuffleCells"] = len(cols)
    out["shuffleSpikes"] = int(shuffled.sum())
    out["shuffle"] = (
        float(accuracy(predict(d, shuffled[:, cols])).mean()) if len(cols) else None
    )
    return out


def summarize_condition(records, task, y, seeds, n):
    total = np.zeros(n, np.int32)
    active = np.zeros(n, np.int32)
    first = np.zeros(n, np.float64)
    for s in seeds:
        ticks, index = records[task, s, y].T
        cells, pos, counts = np.unique(index, return_index=True, return_counts=True)
        total[cells] += counts
        active[cells] += 1
        first[cells] += ticks[pos] * 0.1
    return (
        total / len(seeds),
        active / len(seeds),
        np.divide(first, active, out=np.full(n, np.nan), where=active > 0),
    )


def confirm(root):
    """Exploratory repeat on fresh pairs. No refitting or candidate selection."""
    assert set(CONFIRM).isdisjoint(SEEDS)
    out = root / "confirm"
    out.mkdir()
    pack = core.load_pack(PACK)
    target = targets(pack.neuron_ids)
    dec = decode_file(root)
    steps = checkpoints(root)
    grid = keys(CONFIRM)
    save_archive(
        out,
        "pulses",
        {k: np.column_stack(np.where(pattern(*k))).astype(np.int32) for k in grid},
    )
    models = [pack, modify(pack, steps[1]), modify(pack, steps[3])]
    result = []
    for t, (cols, d) in enumerate(dec):
        one = [k for k in grid if k[0] == t]

        def counts(model, name, block=None, *, one=one, t=t):
            records = {k: events(model, target, k, blocked=block) for k in one}
            save_archive(out, f"{TASKS[t]}-{name}", records)
            return dataset(records, t, CONFIRM, pack.n_neurons)

        def acc(score):
            return float(accuracy(score, CONFIRM).mean())

        xs = [
            counts(model, name)
            for model, name in zip(models, ("base", "step1", "final"))
        ]
        scores = [predict(d, x[:, cols]) for x in xs]
        final = scores[-1]
        row = {
            "key": TASKS[t],
            "accuracy": list(map(acc, scores)),
            "ci": contrast_interval(scores[0], final, CONFIRM),
            "cells": [],
        }
        if t == 2:
            clean, readout = dec[0]
            row["orderTransfer"] = [acc(predict(readout, x[:, clean])) for x in xs]
        for j in np.argsort(-np.abs(d[2]), kind="stable")[:2]:
            i = int(cols[j])
            cx = counts(models[-1], f"block-{i}", i)
            blocked = predict(d, cx[:, cols])
            term = (xs[-1][:, i] - d[0][j]) / d[1][j] * d[2][j]
            row["cells"].append(
                {
                    "id": str(pack.neuron_ids[i]),
                    "rate": [float(np.mean(xs[-1][q::2, i] > 0)) for q in (0, 1)],
                    "mean": [float(np.mean(xs[-1][q::2, i])) for q in (0, 1)],
                    "without": acc(final - term),
                    "blocked": acc(blocked),
                    "blockCI": contrast_interval(final, blocked, CONFIRM),
                }
            )
        result.append(row)
        print(row, flush=True)
    (out / "summary.json").write_text(
        json.dumps({"pairs": len(CONFIRM), "tasks": result}, allow_nan=False, indent=1)
    )


def sparse_responses(table, ids, target):
    """Keep zero-response IDs searchable without serializing millions of nulls."""
    active = np.zeros(len(ids), dtype=bool)
    for key, col in table.items():
        if key.endswith("_mean"):
            active |= col.to_numpy() > 0
    where = np.flatnonzero(active)
    values = np.stack(
        [
            table[f"{task}_{stage}_{sign}_{stat}"].to_numpy(zero_copy_only=False)[where]
            for task in TASKS
            for stage in range(7)
            for sign in ("pos", "neg")
            for stat in ("mean", "prob", "first_ms")
        ],
        axis=1,
    ).reshape(len(where), 3, 7, 6)
    data = np.where(np.isnan(values), None, values).tolist()
    return {
        "ids": ids.astype(str).tolist(),
        "inputs": ids[target].astype(str).tolist(),
        "active": {str(ids[i]): row for i, row in zip(where, data, strict=True)},
    }


def add_confirm_details(out, entry, t, cols, d, ids):
    """Derive paired and stage diagnostics directly from the saved trials."""

    def read(name):
        rec = archive(out, f"{TASKS[t]}-{name}")
        return predict(d, dataset(rec, t, CONFIRM, len(ids))[:, cols])

    base, step, final = map(read, ("base", "step1", "final"))
    entry["pairWins"] = pair_wins(final)
    entry["stepCI"] = [
        contrast_interval(base, step, CONFIRM),
        contrast_interval(step, final, CONFIRM),
    ]
    for cell in entry["cells"]:
        idx = int(np.flatnonzero(ids == int(cell["id"]))[0])
        blocked = read(f"block-{idx}")
        if cell["blocked"] != float(accuracy(blocked, CONFIRM).mean()):
            raise ValueError("Confirmation archive mismatch")
        cell["pairWins"] = pair_wins(blocked)


def report(root):
    ids = np.load(root / "ids.npy")
    target = np.load(root / "targets.npy")
    n = len(ids)
    mn = int(np.flatnonzero(ids == MN9)[0])
    lookup = json.loads(Path("outputs/3d/atlas/atlas.json").read_text())["cells"]
    steps = checkpoints(root)
    partial = rollback_index(steps)
    steps.extend([steps[partial], steps[0]])
    base = archive(root, "base")
    rewired = archive(root, "shuffle")
    versions = [base] + [archive(root, f"stage{i}") for i in range(1, 6)]
    assert set(base) == set(rewired) == set(keys(SEEDS))
    assert all(set(v) == set(keys(TEST)) for v in versions[1:])

    def matches(i, j):
        return all(np.array_equal(versions[i][k], versions[j][k]) for k in keys(TEST))

    ptr = np.load(PACK / "row_ptr.npy")
    dst = np.load(PACK / "destinations.npy")
    original = np.load(PACK / "signed_counts.npy")
    assert np.array_equal(ids, np.load(PACK / "neuron_ids.npy"))
    dashboard = {
        "experiment": "EXP-02",
        "version": "v630",
        "durationMs": 192,
        "trainPairs": len(FIT) + len(SEARCH),
        "fitPairs": len(FIT),
        "testPairs": len(TEST),
        "stages": STAGES,
        "tasks": [],
        "weights": [],
        "changed": list(map(len, steps)),
        "partialSource": partial,
        "totalEdges": len(original),
        "restored": matches(5, 0),
        "partialRestored": matches(4, partial),
    }
    allchanged = sorted(set().union(*steps))
    extra = root / "confirm/summary.json"
    if extra.is_file():
        dashboard["confirmation"] = json.loads(extra.read_text())
    for e in allchanged:
        before = int(original[e])
        src = int(np.searchsorted(ptr, e, side="right") - 1)
        vals = [int(m.get(e, before)) for m in steps]
        assert all(
            v * before > 0
            and abs(v) <= 1.5 * abs(before)
            and abs(v) >= 0.5 * abs(before)
            for v in vals
        )
        assert src not in target and dst[e] not in target and vals[-1] == vals[0]
        dashboard["weights"].append(
            {"id": str(ids[src]), "to": str(ids[dst[e]]), "values": vals}
        )
    dashboard["weights"].sort(
        key=lambda w: -max(abs(v - w["values"][0]) for v in w["values"])
    )

    def name(i):
        if i == mn:
            return "MN9"
        return lookup.get(str(ids[i]), {}).get("name") or "미분류"

    # A complete 127400-row map. Missing event implies zero count. First-spike means use firing trials only.
    table = {
        "id": pa.array(ids.astype(str).tolist()),
        "input": pa.array(np.isin(np.arange(n), target)),
    }
    predictions = []
    blocks = []
    for t, (cols, d) in enumerate(decode_file(root)):
        title, pos, neg, desc = DETAILS[t]
        if "confirmation" in dashboard:
            add_confirm_details(
                root / "confirm", dashboard["confirmation"]["tasks"][t], t, cols, d, ids
            )
        xs = [dataset(rec, t, TEST, n) for rec in versions]
        scores = [predict(d, x[:, cols]) for x in xs]
        task = {
            "key": TASKS[t],
            "title": title,
            "positive": pos,
            "negative": neg,
            "description": desc,
            "accuracy": [float(accuracy(v).mean()) for v in scores],
            "margin": [float((v * labels(TEST)).mean()) for v in scores],
            "ci": contrast_interval(scores[0], scores[3]),
            "pairWins": pair_wins(scores[3]),
            "stepCI": [
                contrast_interval(scores[0], scores[1]),
                contrast_interval(scores[1], scores[3]),
            ],
            "controls": controls(base, rewired, t, n, target),
            "cells": [],
        }
        for stage, v in enumerate(scores):
            for j, k in enumerate(k for k in keys(TEST) if k[0] == t):
                predictions.append(
                    (
                        TASKS[t],
                        stage,
                        k[1],
                        k[2],
                        float(v[j]),
                        1 if v[j] >= 0 else -1,
                        int(xs[stage][j, mn]),
                    )
                )
        for s, rec in enumerate(versions + [rewired]):
            for y, tag in ((1, "pos"), (-1, "neg")):
                stats = summarize_condition(rec, t, y, TEST, n)
                for stat, col in zip(("mean", "prob", "first_ms"), stats):
                    key = f"{TASKS[t]}_{s}_{tag}_{stat}"
                    table[key] = pa.array(col, from_pandas=True)
        for j in np.argsort(-np.abs(d[-1]), kind="stable"):
            i = cols[j]

            def pairs(row):
                return [float(row[q::2].mean()) for q in (0, 1)]

            term = (xs[3][:, i] - d[0][j]) / d[1][j] * d[2][j]
            drop = task["accuracy"][3] - float(accuracy(scores[3] - term).mean())
            row = {
                "id": str(ids[i]),
                "name": name(i),
                "base": pairs(xs[0][:, i]),
                "final": pairs(xs[3][:, i]),
                "rate": pairs(xs[3][:, i] > 0),
                "coef": float(d[2][j]),
                "drop": drop,
                "blocked": None,
                "mn9Delta": None,
            }
            fname = f"block{t}-{i}"
            if (root / (fname + ".npz")).exists():
                bx = dataset(archive(root, fname), t, TEST, n)
                bscore = predict(d, bx[:, cols])
                row.update(
                    blocked=float(accuracy(bscore).mean()),
                    pairWins=pair_wins(bscore),
                    mn9Delta=float((bx[:, mn] - xs[3][:, mn]).mean(0)),
                )
                for ix, (a, b) in enumerate(zip(scores[3], bscore)):
                    blocks.append(
                        (
                            TASKS[t],
                            str(ids[i]),
                            TEST[ix // 2],
                            int(labels(TEST)[ix]),
                            a,
                            a - term[ix],
                            b,
                            int(xs[3][ix, mn]),
                            int(bx[ix, mn]),
                        )
                    )
            task["cells"].append(row)
        assert sum(x["blocked"] is not None for x in task["cells"]) == 2
        print(
            task["key"],
            "accuracy",
            task["accuracy"],
            "95% CI",
            task["ci"],
            "controls",
            task["controls"],
            flush=True,
        )
        dashboard["tasks"].append(task)
    for file, header, rows in [
        ("predictions", "task stage seed label score predicted mn9", predictions),
        (
            "interventions",
            "task id seed label score score_without_coef score_blocked mn9 mn9_blocked",
            blocks,
        ),
    ]:
        with (root / (file + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(rows)
    pq.write_table(pa.table(table), root / "neurons.parquet", compression="zstd")
    dashboard["neurons"] = sparse_responses(table, ids, target)
    (root / "dashboard.tmp").write_text(
        json.dumps(
            dashboard, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    )
    (root / "dashboard.tmp").replace(root / "dashboard.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("base", "train", "evaluate", "confirm", "report", "all")
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for stage, fn in [
        ("base", baseline),
        ("train", train),
        ("evaluate", evaluate),
        ("confirm", confirm),
        ("report", report),
    ]:
        if args.stage in ("all", stage):
            fn(args.out)


if __name__ == "__main__":
    main()
