#!/usr/bin/env python3
"""Independent check of the EXP-01 web API (docs/WEB_API.md v1) against the baseline.

    .venv/bin/python tools/verify_web.py [--port 8765] [--all]

The server must already be running (.venv/bin/python -m lif.web_api --port 8765).
Nothing here imports the server or the engine. The reference comes from

  data/pack/<pack>/         arrays memory-mapped, every digest checked once per pack
  outputs/exp01/baseline/   v630_*.parquet events and metadata, manifests/, trials.csv
  numpy default_rng(seed)   the external pulses (README.ko.md, step 4), which have to
                            hash to trials.csv's stimulus_sha256_reconstructed

Each run is compared field by field: the applied arguments, dataset and packHash,
the node list (pack order, decimal-string IDs, roles), events and pulses as
multisets of (tick, id), and edges against every pack edge between the returned
nodes, a shuffled pack's self-loops included. The quick set is seed 0 on all six
packs, real seed 29, the no-input control, one rate that has no baseline, the
defaults and the bad-parameter cases. --all runs the 180 baseline trials by pack.

Exit status: 0 all passed, 1 a check failed, 2 no server answered.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
try:
    from lif.stimulus_flybrain import RIGHT_SUGAR_GRN_IDS
except ImportError:  # the package is not installed in this interpreter
    sys.path.insert(0, str(ROOT / "src"))
    from lif.stimulus_flybrain import RIGHT_SUGAR_GRN_IDS

BASE = ROOT / "outputs" / "exp01" / "baseline"
SUGAR = np.array(RIGHT_SUGAR_GRN_IDS, dtype=np.int64)
MN9 = 720575940660219265
TICKS, DT_MS, NEURONS = 10000, 0.1, 127400
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback, never a proxy

# Outside the documented domains. Left out as ambiguous: a bad seed or shuffle in a
# mode that does not apply it.
BAD = ["mode=bogus", "rate=75", "rate=abc", "rate=-100", "rate=0", "mode=shuffled&rate=0",
       "mode=none&rate=75", "seed=30", "seed=-1", "seed=1.5", "seed=abc",
       "mode=shuffled&shuffle=5", "mode=shuffled&shuffle=-1", "mode=shuffled&shuffle=x"]
# Query, the mode, rate, seed and shuffle the response must report, and whether the
# baseline has the run's events. A set lists the values that are all acceptable.
ON_REAL = [("mode=none", "none", 0, 0, 0, True),
           ("mode=none&rate=0&seed=29&shuffle=4", "none", 0, {0, 29}, 0, True),
           ("mode=real&rate=200&seed=1", "real", 200, 1, 0, False)]
# After the shuffled packs: the defaults and an unused shuffle, each from a reset state.
AT_END = [("", "real", 100, 0, 0, True), ("mode=real&seed=29&shuffle=3", "real", 100, 29, 0, True)]


def need(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def brief(x) -> str:
    """Up to 100 characters: an error body's text, any other object's keys, else the value."""
    s = x if isinstance(x, str) else str(x.get("error", sorted(x))) if isinstance(x, dict) else repr(x)
    return s if len(s) <= 100 else s[:97] + "..."


def get(port: int, query: str = "", path: str = "/api/run"):
    """(status, parsed JSON or None, seconds) of one GET; 4xx and 5xx are results, not errors."""
    url = f"http://127.0.0.1:{port}{path}" + (f"?{query}" if query else "")
    start = time.perf_counter()
    try:
        with HTTP.open(url, timeout=600) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    return status, body, time.perf_counter() - start


# ---------------------------------------------------------------- reference
def reference(mode: str, shuffle: int) -> SimpleNamespace:
    """One pack and its baseline, loaded and cross-checked once; ValueError names what disagrees."""
    name, folder, dataset = ("v630_real", "v630", "flywire-v630") if mode != "shuffled" else (
        f"v630_shuffled{shuffle}", f"v630-shuffled-seed{shuffle}",
        f"flywire-v630-degree-shuffled-seed{shuffle}")
    pack = ROOT / "data" / "pack" / folder
    manifest = json.loads((pack / "manifest.json").read_text())
    arrays = {}
    for key, meta in manifest["arrays"].items():
        a = np.load(pack / meta["file"], mmap_mode="r")
        h = hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode())  # then the raw buffer
        for i in range(0, a.size, 1 << 22):
            h.update(a[i:i + (1 << 22)].tobytes())
        need(h.hexdigest() == meta["sha256"], f"{folder}/{meta['file']} does not hash to its manifest digest")
        arrays[key] = a
    digests = {key: meta["sha256"] for key, meta in manifest["arrays"].items()}
    need(sorted(digests) == ["destinations", "neuron_ids", "row_ptr", "signed_counts"]
         and manifest["dataset"] == dataset, f"{folder}/manifest.json is not the {dataset} pack")
    ids, row_ptr = np.asarray(arrays["neuron_ids"]), arrays["row_ptr"]
    need(ids.size == NEURONS == row_ptr.size - 1
         and row_ptr[-1] == arrays["destinations"].size == arrays["signed_counts"].size,
         f"{folder} is not a {NEURONS}-neuron CSR pack")
    # experiment._pack_sha256: one "name digest" line per array, by name.
    pack_hash = hashlib.sha256(
        "".join(f"{key} {digests[key]}\n" for key in sorted(digests)).encode()).hexdigest()

    kept = json.loads((BASE / "manifests" / f"{name}.json").read_text())
    need(kept["dataset"] == dataset
         and {key: meta["sha256"] for key, meta in kept["arrays"].items()} == digests,
         f"manifests/{name}.json does not describe {folder}")
    parquet = BASE / f"{name}.parquet"
    meta = json.loads((pq.read_schema(parquet).metadata or {})[b"mlx_lif_engine"])
    want = {"dataset": dataset, "pack_sha256": pack_hash, "seed": 0, "n_run": 30, "t_run_s": 1.0,
            "dt_ms": DT_MS, "r_poi_hz": 100.0, "r_poi2_hz": 0.0,
            "neu_exc": RIGHT_SUGAR_GRN_IDS, "neu_exc2": [], "neu_slnc": []}
    off = [key for key, value in want.items() if meta.get(key) != value]
    need(not off, f"{name}.parquet metadata differs in {off}")

    table = pq.read_table(parquet, columns=["t", "trial", "flywire_id"], memory_map=True)
    sec, trial, fid = (table[c].to_numpy() for c in ("t", "trial", "flywire_id"))
    tick = np.rint(sec * 1e4).astype(np.int64)  # seconds to 0.1 ms ticks
    need(np.abs(sec * 1e4 - tick).max() < 1e-6 and 0 <= tick.min() and tick.max() < TICKS
         and np.array_equal(np.unique(trial), np.arange(30)),
         f"{name}.parquet is not 30 trials of {TICKS} ticks")
    with (BASE / "trials.csv").open(newline="") as f:
        record = {int(r["trial"]): r for r in csv.DictReader(f) if r["condition"] == name}
    need(sorted(record) == list(range(30)), f"trials.csv does not have 30 rows for {name}")

    order = np.argsort(ids, kind="stable")
    ref = SimpleNamespace(name=name, dataset=dataset, pack_hash=pack_hash, ids=ids, order=order,
                          sorted_ids=ids[order], row_ptr=row_ptr, dst=arrays["destinations"],
                          cnt=arrays["signed_counts"], tick=tick, trial=trial, fid=fid, record=record)
    ref.anchors = index(ref, np.append(SUGAR, MN9))  # the 22 nodes every response keeps
    return ref


def index(ref, ids: np.ndarray) -> np.ndarray:
    """Pack index of each dataset ID; ValueError if one is not in the pack."""
    j = np.minimum(np.searchsorted(ref.sorted_ids, ids), NEURONS - 1)
    need(bool((ref.sorted_ids[j] == ids).all()), "an ID is not in the pack")
    return ref.order[j]


def drive(rate: int, seed: int):
    """(tick, id) rows of the external pulses and the draw matrix's sha256, from the seed alone."""
    draws = np.random.default_rng(seed).random((TICKS, SUGAR.size)) < rate * (DT_MS / 1000.0)
    tick, lane = np.nonzero(draws)
    return np.column_stack([tick, SUGAR[lane]]), hashlib.sha256(draws.astype(np.uint8).tobytes()).hexdigest()


def induced(ref, idx: np.ndarray) -> np.ndarray:
    """Every pack edge with both ends in idx, as (source, target, signedCount) by position in idx."""
    where = np.full(NEURONS, -1, np.int64)
    where[idx] = np.arange(idx.size)
    out = [np.zeros((0, 3), np.int64)]
    for u, i in enumerate(idx.tolist()):
        lo, hi = int(ref.row_ptr[i]), int(ref.row_ptr[i + 1])
        v = where[ref.dst[lo:hi]]
        keep = v >= 0
        out.append(np.column_stack([np.full(int(keep.sum()), u), v[keep], ref.cnt[lo:hi][keep]]))
    return np.concatenate(out)


# ---------------------------------------------------------------- response
def rows(x, width: int, what: str, limits) -> np.ndarray:
    """A JSON list of integer rows as int64[n, width], column c within 0..limits[c]-1."""
    need(isinstance(x, list), f"{what} is not a list")
    try:
        a = np.asarray(x) if x else np.zeros((0, width), np.int64)
    except ValueError:  # ragged
        a = np.empty(0, object)
    need(a.dtype.kind in "iu" and a.shape == (len(x), width), f"{what} is not rows of {width} integers")
    a = a.astype(np.int64)
    for c, top in enumerate(limits):
        need(a.size == 0 or (0 <= a[:, c].min() and a[:, c].max() < top),
             f"{what} column {c} leaves 0..{top - 1}")
    return a


def same_rows(got: np.ndarray, want: np.ndarray) -> str:
    """'' when two int64[n, k] arrays hold the same rows the same number of times, else a short diff."""
    g, w = (a[np.lexsort(a.T[::-1])] if len(a) else a for a in (got, want))
    if g.shape == w.shape and np.array_equal(g, w):
        return ""
    gs, ws = (set(map(tuple, a.tolist())) for a in (g, w))
    missing, extra = sorted(ws - gs), sorted(gs - ws)
    return (f"{len(g)} rows, {len(w)} expected; {len(missing)} missing {missing[:2]}, "
            f"{len(extra)} unexpected {extra[:2]}"
            + ("" if missing or extra else "; same rows, repeated differently"))


def plain(port: int, query: str, path: str, expected: int):
    """(failures, '') for a response that is a status and a JSON object, with error text on 4xx."""
    status, body, _ = get(port, query, path)
    ok = status == expected and isinstance(body, dict) and (
        status < 400 or (isinstance(body.get("error"), str) and body["error"] != ""))
    return ([] if ok else [f"HTTP {status}: {brief(body)}; expected {expected} and a JSON object"
                           + (" with an error string" if expected >= 400 else "")]), ""


def check_run(port: int, ref, query: str, mode: str, rate: int, seed, shuffle: int, baseline: bool = True):
    """(failures, size summary) of one GET /api/run that must have applied the given arguments."""
    status, body, took = get(port, query)
    if status != 200 or not isinstance(body, dict):
        return [f"HTTP {status}: {brief(body)}"], ""
    bad, none = [], mode == "none"
    want = {"mode": mode, "rate": 0 if none else rate, "seed": seed,
            "shuffle": shuffle if mode == "shuffled" else 0, "dataset": ref.dataset,
            "packHash": ref.pack_hash, "ticks": TICKS, "dtMs": DT_MS, "totalNeurons": NEURONS}
    for key, value in want.items():
        g = body.get(key)
        if (isinstance(g, bool) or not isinstance(g, (int, float, str))
                or not (g in value if isinstance(value, set) else g == value)):
            bad.append(f"{key} is {brief(g)}, expected {value}")

    # The reference: events from the Parquet trial, pulses from the seed, nothing from the response.
    ev = pu = np.zeros((0, 2), np.int64)
    if not none:
        pu, digest = drive(rate, seed)
        ev = None
        if baseline:
            ev = np.column_stack([ref.tick[ref.trial == seed], ref.fid[ref.trial == seed]])
            r = ref.record[seed]
            if ((int(r["stimulus_seed"]), r["stimulus_sha256_reconstructed"], int(r["external_pulses"]),
                 int(r["all_spikes"]), float(r["mn9_hz"]))
                    != (seed, digest, len(pu), len(ev), float((ev[:, 1] == MN9).sum()))):
                bad.append("baseline: trials.csv disagrees with the rebuilt pulses or the Parquet trial")

    try:
        nodes = body.get("nodes")
        need(isinstance(nodes, list) and all(isinstance(n, dict) for n in nodes),
             "nodes is not a list of objects")
        got = [(n.get("id"), n.get("role")) for n in nodes]
        need(all(type(i) is str and i.isascii() and i.isdigit() and str(int(i)) == i for i, _ in got),
             "a node id is not a canonical decimal string")
        ids = np.array([int(i) for i, _ in got], dtype=np.int64)
        need(np.unique(ids).size == ids.size, "node ids repeat")
        idx, m = index(ref, ids), len(got)
        events = rows(body.get("events"), 2, "events", (TICKS, m))
        pulses = rows(body.get("pulses"), 2, "pulses", (TICKS, m))
        edges = rows(body.get("edges"), 3, "edges", (m, m))
    except (ValueError, OverflowError) as error:
        return bad + [brief(str(error))], ""

    # Without baseline events, the nodes must still be the response's own firing set plus the 22.
    fired = ids[events[:, 1]] if ev is None else ev[:, 1]
    union = np.union1d(index(ref, np.unique(fired)), ref.anchors)
    expect = [(str(i), "mn9" if i == MN9 else "sugar" if i in RIGHT_SUGAR_GRN_IDS else "other")
              for i in ref.ids[union].tolist()]
    if got != expect:
        k = next((i for i, (a, b) in enumerate(zip(got, expect)) if a != b), min(len(got), len(expect)))
        bad.append(f"nodes: {len(got)}, {len(expect)} expected; first difference at {k}: "
                   f"{got[k:k + 1]} for {expect[k:k + 1]}")
    if ev is not None and (d := same_rows(np.column_stack([events[:, 0], ids[events[:, 1]]]), ev)):
        bad.append(f"events (tick, id): {d}")
    if (np.diff(events[:, 0]) < 0).any():
        bad.append("events are not in ascending tick order")
    if d := same_rows(np.column_stack([pulses[:, 0], ids[pulses[:, 1]]]), pu):
        bad.append(f"pulses (tick, id): {d}")
    if d := same_rows(edges, induced(ref, idx)):
        bad.append(f"edges (source, target, signedCount): {d}")
    return bad, (f"nodes {m} edges {len(edges)} events {len(events)} pulses {len(pulses)} {took:.1f}s"
                 + ("" if ev is not None else "  (no baseline events to compare)"))


# ---------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description="Check the EXP-01 web API against the baseline.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--all", action="store_true", help="all 180 baseline trials, by pack")
    args = parser.parse_args()
    port, done, failed, refs = args.port, 0, 0, {}

    def attempt(label: str, check, *a) -> None:
        nonlocal done, failed
        try:
            bad, note = check(*a)
        except Exception as error:  # a broken case is a failed case, not a crashed verifier
            bad, note = [f"{type(error).__name__}: {brief(str(error))}"], ""
        done, failed = done + 1, failed + bool(bad)
        print(f"{'FAIL' if bad else 'ok  '}  {label:<42} {note}", flush=True)
        for line in bad[:6]:
            print(f"        {line}", flush=True)

    def load(mode: str, shuffle: int):
        refs[mode, shuffle] = ref = reference(mode, shuffle)
        return [], f"{ref.dataset}  packHash {ref.pack_hash[:12]}  arrays and baseline agree"

    try:
        get(port, path="/api/health")
    except OSError as error:
        print(f"no server at 127.0.0.1:{port} ({error}); "
              f"start .venv/bin/python -m lif.web_api --port {port}")
        return 2
    attempt("/api/health", plain, port, "", "/api/health", 200)
    for query in BAD:
        attempt(f"400  {query}", plain, port, query, "/api/run", 400)

    for mode, shuffle in [("real", 0)] + [("shuffled", k) for k in range(5)]:
        attempt(f"reference {mode} {shuffle}", load, mode, shuffle)
        ref = refs.get((mode, shuffle))
        if ref is None:
            continue
        for seed in range(30) if args.all else (0, 29) if mode == "real" else (0,):
            query = f"mode={mode}&rate=100&seed={seed}&shuffle={shuffle}"
            attempt(query, check_run, port, ref, query, mode, 100, seed, shuffle)
        for query, *applied in ON_REAL if mode == "real" else []:
            attempt(query, check_run, port, ref, query, *applied)
    for query, *applied in AT_END if ("real", 0) in refs else []:
        attempt(query or "(no query: the defaults)", check_run, port, refs["real", 0], query, *applied)

    print(f"{done - failed}/{done} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
