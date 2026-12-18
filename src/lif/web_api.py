"""EXP-01 web interface v1: the static page in web/ and a JSON API, one loopback origin.

    .venv/bin/python -m lif.web_api --port 8765

docs/WEB_API.md is the specification; this module implements it and nothing more.

GET /api/run computes one second of the whole network on the fused lane: the 21
right sugar GRNs of lif.stimulus_flybrain.targets, in that order, receive
core.make_stimulus_for at `rate` with seed `seed` (run_exp's first trial), or
nothing at all in mode `none`. Every run starts from core.initial_state; nothing
is cached between runs except the loaded packs.

Threads. HTTP connections are served on worker threads, but MLX is touched only
by the thread that calls GpuQueue.run_forever -- the main thread in main(). A
worker hands its run to that queue and waits, so GPU work is serialised and a
long run does not block the page, its assets or /api/health. The queue is
bounded; a full queue answers 503 at once instead of piling up work.

Static files. Only flat names directly in web/ with an allowed suffix are
served: no subdirectories, no hidden files, no symlinks, no directory listings.

For the 3D viewer, beyond docs/WEB_API.md v1:
  * GET/HEAD /atlas/<name> serves exactly the ATLAS_FILES names from
    outputs/3d/atlas, read on each request under the same rules as static files.
  * GET /api/learning is lif.web_learning's staged readout fits, computed once
    on a worker thread (numpy only, no MLX) and kept in memory.
  * /api/run's `lif` holds the engine's float32 update constants and tick counts,
    so the page can rebuild an approximate voltage from the recorded events.

For EXP-02:
  * /api/run takes an optional `silence`, one FlyWire ID in the pack. The run
    blocks that neuron's outgoing synapses (core.silenced_mask: it still spikes),
    the neuron is always a node, its outgoing edges are left out of `edges`, and
    the response adds "silenced": the ID string. Without `silence` nothing changes.
  * GET/HEAD /api/experiment2 serves outputs/exp02/dashboard.json, read on each
    request under the same rules as static files.
  * GET/HEAD /api/restoration serves outputs/exp02r/results.json, read on each
    request under the same rules as static files.

For EXP-03:
  * GET/HEAD /api/balance serves outputs/exp03/report.json, and GET/HEAD
    /api/balance/trials.csv serves outputs/exp03/trials.csv as a UTF-8 CSV
    download; each is read on each request under the same rules as static files.

For EXP-04:
  * GET/HEAD /api/body serves outputs/exp04/body.json, read on each request
    under the same rules as static files.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import queue
import re
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

import mlx.core as mx
import numpy as np

from lif import core, experiment, stimulus_flybrain, web_learning
from lif.control_demo import MN9

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
ATLAS_DIR = ROOT / "outputs" / "3d" / "atlas"
HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# ---------------------------------------------------------------- the run
TICKS = round(1000.0 / core.DT)      # one second of biological time: 10000 ticks
CHUNK = 32
EDGE_SPLIT = 1
WARMUP = 0

MODES = ("real", "shuffled", "none")
RATES = (50, 100, 150, 200)
SEEDS = range(0, 30)
SHUFFLES = range(0, 5)
DEFAULTS = {"mode": "real", "rate": "100", "seed": "0", "shuffle": "0"}
OPTIONAL = ("silence",)  # absent unless given: no default value
INT64_MAX = (1 << 63) - 1

# Bounds on one response. A run past them is refused, never truncated: the
# specification asks for every event and every edge between shown neurons.
MAX_EVENTS = 1_000_000
MAX_EDGES = 1_000_000
EDGE_BLOCK = 1 << 20     # CSR edges examined per step when collecting the induced edges

# ---------------------------------------------------------------- the server
MAX_QUERY = 256
MAX_STATIC_BYTES = 16 << 20
MAX_CONNECTIONS = 32
QUEUE_SIZE = 4
WAIT_SECONDS = 900.0     # the first run also loads the pack and compiles the kernels

STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
}
# One path segment: starts with a letter or digit, dot-separated parts, no "..".
_STATIC_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)+")
_UINT = re.compile(r"0|[1-9][0-9]{0,8}")
_FLYWIRE_ID = re.compile(r"[1-9][0-9]{0,18}")

# Same origin only: no remote scripts, fonts, analytics or connections.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; "
       "worker-src 'self' blob:; object-src 'none'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")
JSON_TYPE = "application/json; charset=utf-8"

# The atlas: exactly these names, nothing else in or under outputs/3d/atlas.
MAX_ATLAS_BYTES = 30 << 20
_BIN = "application/octet-stream"
ATLAS_FILES = {"brain.bin": _BIN, "regions.bin": _BIN, "body.bin": _BIN, "points.bin": _BIN,
               "fibers.bin": _BIN, "atlas.json": JSON_TYPE}

# EXP-02: exactly this one file, nothing else in or under outputs/exp02.
EXP02_DIR = ROOT / "outputs" / "exp02"
EXP02_FILE = "dashboard.json"
MAX_EXPERIMENT2_BYTES = 20 << 20

# EXP-02 restoration: exactly this one file, nothing else in or under outputs/exp02r.
RESTORATION_DIR = ROOT / "outputs" / "exp02r"
RESTORATION_FILE = "results.json"
MAX_RESTORATION_BYTES = 20 << 20

# EXP-03 balance: exactly these two files, nothing else in or under outputs/exp03.
BALANCE_DIR = ROOT / "outputs" / "exp03"
BALANCE_FILE = "report.json"
BALANCE_TRIALS_FILE = "trials.csv"
MAX_BALANCE_BYTES = 20 << 20
MAX_BALANCE_TRIALS_BYTES = 20 << 20
CSV_TYPE = "text/csv; charset=utf-8"
BALANCE_TRIALS_DISPOSITION = 'attachment; filename="exp03-trials.csv"'

# EXP-04 body: exactly this one file, nothing else in or under outputs/exp04.
BODY_DIR = ROOT / "outputs" / "exp04"
BODY_FILE = "body.json"
MAX_BODY_BYTES = 48 << 20


def _log(message: str) -> None:
    sys.stderr.write(f"lif.web_api: {message}\n")


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _clear_cache() -> None:
    """Hand MLX's freed buffers back, so memory does not ratchet up across runs."""
    fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if fn is not None:
        fn()


# ---------------------------------------------------------------- query
class QueryError(ValueError):
    """A bad /api/run argument; HTTP 400."""


@dataclass(frozen=True)
class RunQuery:
    """The arguments as applied: rate is 0 in mode none, shuffle 0 outside mode shuffled.
    silence is the FlyWire ID whose outgoing synapses are blocked, or None."""

    mode: str = "real"
    rate: int = 100
    seed: int = 0
    shuffle: int = 0
    silence: int | None = None


def _show(value: str) -> str:
    return repr(value if len(value) <= 24 else value[:24] + "...")


def _uint(key: str, value: str) -> int:
    if not _UINT.fullmatch(value):
        raise QueryError(f"{key}는 부호, 소수점, 앞자리 0이 없는 십진 정수여야 합니다: {_show(value)}")
    return int(value)


def _flywire_id(key: str, value: str) -> int:
    if not _FLYWIRE_ID.fullmatch(value) or int(value) > INT64_MAX:
        raise QueryError(f"{key}는 부호와 앞자리 0이 없는 1~{INT64_MAX} 십진 FlyWire ID 하나여야 합니다: "
                         f"{_show(value)}")
    return int(value)


def parse_run_query(query: str) -> RunQuery:
    """Strict: unknown, repeated, blank or malformed arguments are refused, not ignored."""
    if len(query) > MAX_QUERY:
        raise QueryError(f"쿼리 문자열이 {MAX_QUERY}자를 넘습니다")
    pairs: list[tuple[str, str]] = []
    if query:
        try:
            pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True,
                              errors="strict", max_num_fields=len(DEFAULTS) + len(OPTIONAL))
        except ValueError as e:   # UnicodeDecodeError included
            raise QueryError("쿼리 문자열 형식이 잘못되었습니다") from e
    given: dict[str, str] = {}
    for key, value in pairs:
        if key not in DEFAULTS and key not in OPTIONAL:
            raise QueryError(f"알 수 없는 인수 {_show(key)}; 허용: {', '.join((*DEFAULTS, *OPTIONAL))}")
        if key in given:
            raise QueryError(f"{key}가 두 번 이상 주어졌습니다")
        given[key] = value
    args = {**DEFAULTS, **given}

    mode = args["mode"]
    if mode not in MODES:
        raise QueryError(f"mode는 {', '.join(MODES)} 중 하나여야 합니다: {_show(mode)}")
    rate = _uint("rate", args["rate"])
    seed = _uint("seed", args["seed"])
    shuffle = _uint("shuffle", args["shuffle"])
    allowed = (0, *RATES) if mode == "none" else RATES
    if rate not in allowed:
        raise QueryError(f"rate는 {', '.join(map(str, RATES))} Hz 중 하나여야 합니다"
                         f"(none에서는 0도 허용): {rate}")
    if seed not in SEEDS:
        raise QueryError(f"seed는 {SEEDS.start}~{SEEDS.stop - 1} 정수여야 합니다: {seed}")
    if shuffle not in SHUFFLES:
        raise QueryError(f"shuffle은 {SHUFFLES.start}~{SHUFFLES.stop - 1} 정수여야 합니다: {shuffle}")
    silence = _flywire_id("silence", given["silence"]) if "silence" in given else None
    return RunQuery(mode=mode,
                    rate=0 if mode == "none" else rate,
                    seed=seed,
                    shuffle=shuffle if mode == "shuffled" else 0,
                    silence=silence)


def silence_index(neuron_ids, silence: int) -> int:
    """The pack index of FlyWire ID `silence`. Not in the pack: QueryError (HTTP 400)."""
    hits = np.flatnonzero(np.asarray(neuron_ids) == np.int64(silence))
    if hits.size == 0:
        raise QueryError(f"silence {silence}는 이 팩에 없는 FlyWire ID입니다")
    if hits.size > 1:
        raise PackUnavailable(f"팩에 FlyWire ID {silence}가 두 번 이상 있습니다")
    return int(hits[0])


# ---------------------------------------------------------------- response arrays
class ResponseTooLarge(RuntimeError):
    """A run whose events or edges exceed the response bounds; HTTP 500."""


def _induced_edges(shown: np.ndarray, pos: np.ndarray, row_ptr, destinations, signed_counts,
                   edge_block: int, max_edges: int, blocked: int = -1) -> np.ndarray:
    """Every CSR edge whose source and destination are both shown, as node indices,
    except the outgoing edges of node `blocked` (a silenced neuron), if not -1.

    Walks the shown rows in blocks of about edge_block edges, so a hub-heavy set
    of shown neurons costs bounded scratch memory.
    """
    rp = np.asarray(row_ptr)
    starts = rp[shown].astype(np.int64)
    deg = rp[shown + 1].astype(np.int64) - starts
    if blocked >= 0:
        deg[blocked] = 0
    cum = np.cumsum(deg)
    parts, kept, b0 = [], 0, 0
    while b0 < shown.size:
        base = int(cum[b0 - 1]) if b0 else 0
        b1 = max(b0 + 1, int(np.searchsorted(cum, base + edge_block, side="right")))
        d, s = deg[b0:b1], starts[b0:b1]
        total = int(d.sum())
        if total:
            offset = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(d) - d, d)
            eidx = np.repeat(s, d) + offset
            dst = pos[np.asarray(destinations[eidx], dtype=np.int64)]
            keep = dst >= 0
            n_keep = int(keep.sum())
            kept += n_keep
            if kept > max_edges:
                raise ResponseTooLarge(f"표시 뉴런 사이 연결이 {max_edges:,}개를 넘습니다")
            if n_keep:
                src = np.repeat(np.arange(b0, b1, dtype=np.int64), d)[keep]
                sc = np.asarray(signed_counts[eidx[keep]], dtype=np.int64)
                parts.append(np.column_stack((src, dst[keep], sc)))
        b0 = b1
    if not parts:
        return np.zeros((0, 3), dtype=np.int64)
    edges = np.concatenate(parts)
    return edges[np.lexsort((edges[:, 1], edges[:, 0]))]


def assemble(*, neuron_ids, row_ptr, destinations, signed_counts, sugar, mn9: int,
             events, targets, draws, ticks: int = TICKS, edge_block: int = EDGE_BLOCK,
             max_events: int = MAX_EVENTS, max_edges: int = MAX_EDGES,
             silenced: int | None = None) -> dict:
    """nodes, edges, events and pulses of docs/WEB_API.md from one recorded run.

    events is int[E, 2] of (tick, neuron index); targets and draws are the
    stimulus's (draws bool[ticks, len(targets)]). silenced is the neuron index
    whose outgoing synapses the run blocked, or None: it is always a node, with
    its usual role, and its outgoing edges are left out. Pure numpy, no MLX.
    """
    ids = np.asarray(neuron_ids)
    n = int(ids.shape[0])
    ev = np.asarray(events)
    if ev.ndim != 2 or ev.shape[1] != 2:
        raise ValueError(f"events must be [E, 2], got shape {ev.shape}")
    if ev.shape[0] > max_events:
        raise ResponseTooLarge(f"발화가 {max_events:,}회를 넘습니다: {ev.shape[0]:,}")
    ev = ev.astype(np.int64, copy=False)
    if ev.size and (ev[:, 0].min() < 0 or ev[:, 0].max() >= ticks
                    or ev[:, 1].min() < 0 or ev[:, 1].max() >= n):
        raise ValueError("events outside the run's ticks or the pack's neurons")
    sugar = np.asarray(sugar, dtype=np.int64)
    mn9 = int(mn9)
    anchors = np.append(sugar, mn9)
    if silenced is not None:
        anchors = np.append(anchors, int(silenced))
    if anchors.min() < 0 or anchors.max() >= n:
        raise ValueError("sugar, MN9 or silenced index outside the pack")

    shown = np.union1d(np.unique(ev[:, 1]), anchors).astype(np.int64)   # sorted, unique
    pos = np.full(n, -1, dtype=np.int64)
    pos[shown] = np.arange(shown.size, dtype=np.int64)

    roles = ["other"] * shown.size
    for i in sugar.tolist():
        roles[pos[i]] = "sugar"
    roles[pos[mn9]] = "mn9"
    nodes = [{"id": str(int(fid)), "role": role}
             for fid, role in zip(ids[shown].tolist(), roles, strict=True)]

    spikes = np.column_stack((ev[:, 0], pos[ev[:, 1]]))
    spikes = spikes[np.lexsort((spikes[:, 1], spikes[:, 0]))]

    tg = np.asarray(targets, dtype=np.int64)
    d = np.asarray(draws)
    if d.dtype != np.bool_ or d.shape != (ticks, tg.size):
        raise ValueError(f"draws must be bool [{ticks}, {tg.size}], got {d.dtype} {d.shape}")
    t_idx, col = np.nonzero(d)
    p_node = pos[tg[col]] if tg.size else np.zeros(0, dtype=np.int64)
    if (p_node < 0).any():
        raise ValueError("a stimulus target is not a shown neuron")
    pulses = np.column_stack((t_idx.astype(np.int64), p_node))
    pulses = pulses[np.lexsort((pulses[:, 1], pulses[:, 0]))]

    blocked = -1 if silenced is None else int(pos[int(silenced)])
    edges = _induced_edges(shown, pos, row_ptr, destinations, signed_counts, edge_block, max_edges,
                           blocked)
    return {"nodes": nodes, "edges": edges.tolist(), "events": spikes.tolist(),
            "pulses": pulses.tolist()}


def lif_constants() -> dict:
    """The engine's float32 constants as plain JSON numbers, and its tick counts.

    Read only; the update order they enter is engine_fused's tick kernel, e.g.
    v <- v0Term + (g*coupleG + v*decayV), g <- g*decayG outside the refractory period.
    """
    c = core.constants_f32()
    return {"rest": float(c["v_0"]), "threshold": float(c["v_th"]),
            "decayV": float(c["decay_v"]), "decayG": float(c["decay_g"]),
            "v0Term": float(c["v0_term"]), "coupleG": float(c["couple_g"]),
            "wSyn": float(c["w_syn"]), "wExt": float(c["w_ext"]),
            "delayTicks": int(core.DELAY_TICKS), "refractoryTicks": int(core.RFC_TICKS)}


# ---------------------------------------------------------------- packs and runs
class PackUnavailable(RuntimeError):
    """The pack a mode needs is missing, unreadable or not what it claims; HTTP 503."""


@dataclass
class _Loaded:
    pack: core.Pack
    dataset: str
    pack_hash: str
    sugar: np.ndarray        # int32[21], stimulus_flybrain.targets order
    mn9: int
    row_ptr: np.ndarray      # host views of the device CSR, read by assemble
    destinations: np.ndarray
    signed_counts: np.ndarray


class Backend:
    """Owns the packs and the runs. run() and preload() touch MLX: call them on the
    GPU thread only. health() is safe from any thread."""

    def __init__(self, pack_dir: Path | str = core.PACK_DIR, max_shuffled: int = 1):
        if max_shuffled < 1:
            raise ValueError(f"max_shuffled must be at least 1, got {max_shuffled}")
        self.pack_dir = Path(pack_dir)
        self.max_shuffled = max_shuffled
        self._real: _Loaded | None = None
        self._shuffled: OrderedDict[int, _Loaded] = OrderedDict()
        self._lock = threading.Lock()
        self._status = {"status": "starting", "error": None, "dataset": None,
                        "packHash": None, "totalNeurons": None}
        self._loaded_shuffled: list[int] = []

    def shuffled_dir(self, k: int) -> Path:
        """Where lif.shuffle_pack puts seed k by default: beside the source pack."""
        return self.pack_dir.with_name(f"{self.pack_dir.name}-shuffled-seed{k}")

    # ------------------------------------------------------------ status
    def _set_status(self, status: str, error: str | None = None, entry: _Loaded | None = None):
        with self._lock:
            self._status["status"] = status
            self._status["error"] = error
            if entry is not None:
                self._status.update(dataset=entry.dataset, packHash=entry.pack_hash,
                                    totalNeurons=entry.pack.n_neurons)

    def health(self) -> dict:
        with self._lock:
            s = dict(self._status)
            loaded = list(self._loaded_shuffled)
        available = [k for k in SHUFFLES if (self.shuffled_dir(k) / "manifest.json").is_file()]
        return {
            "ready": s["status"] == "ready", **s,
            "ticks": TICKS, "dtMs": core.DT,
            "defaults": {"mode": DEFAULTS["mode"], "rate": int(DEFAULTS["rate"]),
                         "seed": int(DEFAULTS["seed"]), "shuffle": int(DEFAULTS["shuffle"])},
            "params": {"mode": list(MODES), "rate": list(RATES), "rateNone": [0, *RATES],
                       "seed": [SEEDS.start, SEEDS.stop - 1],
                       "shuffle": [SHUFFLES.start, SHUFFLES.stop - 1]},
            "shuffledAvailable": available,
            "shuffledLoaded": loaded,
        }

    # ------------------------------------------------------------ packs
    def preload(self) -> None:
        try:
            self._get(None)
        except PackUnavailable:
            pass   # recorded in the status; a later run tries again

    def _get(self, shuffle: int | None) -> _Loaded:
        if shuffle is None:
            if self._real is None:
                self._set_status("loading")
                try:
                    self._real = self._load(self.pack_dir, None, None)
                except PackUnavailable as e:
                    self._set_status("unavailable", str(e))
                    raise
                self._set_status("ready", entry=self._real)
            return self._real

        entry = self._shuffled.get(shuffle)
        if entry is not None:
            self._shuffled.move_to_end(shuffle)
            return entry
        real_arrays = self._real_arrays()
        if len(self._shuffled) >= self.max_shuffled:
            while len(self._shuffled) >= self.max_shuffled:
                self._shuffled.popitem(last=False)
            self._note_shuffled()
            _clear_cache()
        entry = self._load(self.shuffled_dir(shuffle), shuffle, real_arrays)
        self._shuffled[shuffle] = entry
        self._note_shuffled()
        return entry

    def _note_shuffled(self):
        with self._lock:
            self._loaded_shuffled = sorted(self._shuffled)

    def _real_arrays(self) -> dict:
        if self._real is not None:
            manifest = self._real.pack.manifest
        else:
            path = self.pack_dir / "manifest.json"
            if not path.is_file():
                raise PackUnavailable(f"원본 팩이 없어 재배선 팩을 확인할 수 없습니다: {self.pack_dir.name}")
            try:
                manifest = json.loads(path.read_text())
            except (OSError, ValueError) as e:
                _log(f"{path}: {e!r}")
                raise PackUnavailable(f"원본 팩을 읽을 수 없습니다: {self.pack_dir.name}") from e
        try:
            return {name: meta["sha256"] for name, meta in manifest["arrays"].items()}
        except (KeyError, TypeError, AttributeError) as e:
            raise PackUnavailable(f"원본 팩 manifest가 올바르지 않습니다: {self.pack_dir.name}") from e

    def _load(self, path: Path, shuffle: int | None, real_arrays: dict | None) -> _Loaded:
        label = path.name
        if not (path / "manifest.json").is_file():
            hint = "" if shuffle is None else f" (python -m lif.shuffle_pack --seed {shuffle})"
            raise PackUnavailable(f"팩이 없습니다: {label}{hint}")
        try:
            manifest = json.loads((path / "manifest.json").read_text())
            if shuffle is None:
                if "shuffle" in manifest:
                    raise PackUnavailable(f"{label}은 재배선 팩이라 원본으로 쓸 수 없습니다")
            else:
                if manifest.get("shuffle", {}).get("seed") != shuffle:
                    raise PackUnavailable(f"{label}의 재배선 시드가 {shuffle}이 아닙니다")
                if manifest.get("derived_from", {}).get("arrays") != real_arrays:
                    raise PackUnavailable(f"{label}은 원본 팩에서 만든 재배선 팩이 아닙니다")
            pack = core.load_pack(path, verify_hashes=True)   # raises SystemExit on a bad hash
            ids = np.asarray(pack.neuron_ids)
            row_ptr = np.asarray(pack.row_ptr)
            if ids.shape != (pack.n_neurons,) or row_ptr.shape != (pack.n_neurons + 1,):
                raise PackUnavailable(f"{label}의 배열 크기가 manifest와 다릅니다")
            sugar = stimulus_flybrain.targets(ids)
            hits = np.flatnonzero(ids == MN9)
            if hits.size != 1:
                raise PackUnavailable(f"{label}에 MN9({MN9})이 정확히 하나 있지 않습니다")
            return _Loaded(
                pack=pack, dataset=str(pack.manifest.get("dataset", "unknown")),
                pack_hash=experiment._pack_sha256(pack), sugar=sugar, mn9=int(hits[0]),
                row_ptr=row_ptr, destinations=np.asarray(pack.destinations),
                signed_counts=np.asarray(pack.signed_counts))
        except PackUnavailable:
            raise
        except (Exception, SystemExit) as e:   # load_pack reports corruption as SystemExit
            _log(f"pack {path}: {e!r}")
            raise PackUnavailable(f"팩을 읽을 수 없습니다: {label}") from e

    # ------------------------------------------------------------ runs
    def run(self, q: RunQuery) -> dict:
        """One exact fused run from the initial state, and its response object."""
        entry = self._get(q.shuffle if q.mode == "shuffled" else None)
        silenced = None if q.silence is None else silence_index(entry.pack.neuron_ids, q.silence)
        from lif import engine_fused

        pack = entry.pack
        targets = entry.sugar if q.mode != "none" else np.zeros(0, dtype=np.int32)
        mask = None
        if silenced is not None:   # core.silenced_mask's form: bool[n_neurons]
            mask = np.zeros(pack.n_neurons, dtype=np.bool_)
            mask[silenced] = True
        try:
            stim = core.make_stimulus_for(pack, targets, float(q.rate), TICKS, q.seed)
            result = engine_fused.run(pack, stim, silenced=mask, chunk=CHUNK, edge_split=EDGE_SPLIT,
                                      warmup=WARMUP, record=True)
            events = result.events
            if int(np.asarray(result.spike_counts, dtype=np.int64).sum()) != events.shape[0]:
                raise RuntimeError("recorded events disagree with the spike counts")
            arrays = assemble(
                neuron_ids=pack.neuron_ids, row_ptr=entry.row_ptr,
                destinations=entry.destinations, signed_counts=entry.signed_counts,
                sugar=entry.sugar, mn9=entry.mn9, events=events,
                targets=stim.targets, draws=np.asarray(stim.draws), ticks=TICKS,
                silenced=silenced)
        finally:
            stim = result = None
            _clear_cache()
        return {
            "mode": q.mode, "rate": q.rate, "seed": q.seed, "shuffle": q.shuffle,
            **({} if q.silence is None else {"silenced": str(q.silence)}),
            "dataset": entry.dataset, "packHash": entry.pack_hash,
            "ticks": TICKS, "dtMs": core.DT, "totalNeurons": pack.n_neurons,
            "lif": lif_constants(),
            **arrays,
        }


# ---------------------------------------------------------------- GPU queue
class Busy(RuntimeError):
    """The run queue is full or the server is stopping; HTTP 503."""


class _Job:
    __slots__ = ("fn", "done", "result", "error", "waiting")

    def __init__(self, fn: Callable[[], object]):
        self.fn = fn
        self.done = threading.Event()
        self.result = None
        self.error: BaseException | None = None
        self.waiting = 0


class GpuQueue:
    """Runs jobs one at a time on whichever thread calls run_forever.

    At most `maxsize` distinct jobs are queued or running. A job submitted while
    an identical one (same key) is pending joins it instead of running twice:
    the runs are deterministic, so both callers get the same answer.
    """

    def __init__(self, maxsize: int = QUEUE_SIZE):
        if maxsize < 1:
            raise ValueError(f"maxsize must be at least 1, got {maxsize}")
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._keys: queue.SimpleQueue = queue.SimpleQueue()
        self._pending: dict[Hashable, _Job] = {}
        self._running: Hashable | None = None

    def submit(self, key: Hashable, fn: Callable[[], object]) -> _Job:
        with self._lock:
            job = self._pending.get(key)
            if job is None:
                if len(self._pending) >= self.maxsize:
                    raise Busy(f"계산 대기열이 가득 찼습니다({self.maxsize}건). 잠시 후 다시 요청하세요")
                job = _Job(fn)
                self._pending[key] = job
                self._keys.put(key)
            job.waiting += 1
            return job

    def wait(self, job: _Job, timeout: float | None) -> bool:
        try:
            return job.done.wait(timeout)
        finally:
            with self._lock:
                job.waiting -= 1

    def stats(self) -> dict:
        with self._lock:
            return {"busy": self._running is not None, "pending": len(self._pending),
                    "capacity": self.maxsize,
                    "waiting": sum(j.waiting for j in self._pending.values())}

    def run_once(self, timeout: float | None = None) -> bool:
        try:
            key = self._keys.get(timeout=timeout)
        except queue.Empty:
            return False
        with self._lock:
            job = self._pending[key]
            self._running = key
        try:
            job.result = job.fn()
        except KeyboardInterrupt:
            job.error = Busy("서버가 종료 중입니다")
            raise
        except (Exception, SystemExit) as e:
            job.error = e
        finally:
            job.fn = None
            with self._lock:
                self._pending.pop(key, None)
                self._running = None
            job.done.set()
        return True

    def run_forever(self, stop: threading.Event, poll: float = 0.25) -> None:
        while not stop.is_set():
            self.run_once(poll)


def _encoded_run(backend, q: RunQuery) -> bytes:
    return _json_bytes(backend.run(q))


# ---------------------------------------------------------------- HTTP
def _read_static(web_dir: str | None, name: str, limit: int) -> bytes | None:
    """The regular file web_dir/name, or None. Never follows a symlink, never
    blocks on a FIFO, never reads more than limit bytes."""
    if web_dir is None:
        return None
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
             | getattr(os, "O_CLOEXEC", 0))
    try:
        fd = os.open(os.path.join(web_dir, name), flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            return None
        chunks, left = [], limit + 1
        while left > 0:
            b = os.read(fd, min(1 << 20, left))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        data = b"".join(chunks)
        return data if len(data) <= limit else None
    except OSError:
        return None
    finally:
        os.close(fd)


class Handler(BaseHTTPRequestHandler):
    server_version = "lif-web"
    sys_version = ""
    protocol_version = "HTTP/1.0"   # one request per connection: no idle keep-alive threads
    timeout = 30                    # seconds per socket read or write, against stalled clients

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, format, *args):
        if not self.server.quiet:
            super().log_message(format, *args)

    # ------------------------------------------------------------ responses
    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def _json(self, code: int, obj, headers: dict | None = None) -> None:
        self._send(code, _json_bytes(obj), JSON_TYPE, {"Cache-Control": "no-store", **(headers or {})})

    def send_error(self, code, message=None, explain=None):
        # The base class answers in HTML and names the Python version; keep JSON throughout.
        self.close_connection = True
        try:
            phrase = HTTPStatus(code).phrase
        except ValueError:
            phrase = "error"
        self.log_error("code %d, message %s", code, message or phrase)
        self._json(code, {"error": message or phrase})

    # ------------------------------------------------------------ methods
    def do_GET(self):
        self._dispatch()

    def do_HEAD(self):
        self._dispatch()

    def _not_allowed(self):
        allow = "GET" if self.path.split("?", 1)[0] == "/api/run" else "GET, HEAD"
        self._json(405, {"error": f"허용되지 않는 메서드입니다: {self.command}"}, {"Allow": allow})

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_TRACE = do_CONNECT = _not_allowed

    # ------------------------------------------------------------ routing
    def _dispatch(self) -> None:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) > 1 or (hosts and hosts[0].strip().lower() not in self.server.allowed_hosts):
            return self._json(403, {"error": "허용되지 않은 Host 헤더입니다"})
        if not self.path.startswith("/") or self.path.startswith("//"):
            return self._json(400, {"error": "요청 경로가 올바르지 않습니다"})
        split = urlsplit(self.path)
        path = split.path
        if path == "/api/health":
            return self._health()
        if path == "/api/run":
            if self.command != "GET":
                return self._not_allowed()
            return self._run(split.query)
        if path == "/api/learning":
            return self._learning()
        if path == "/api/experiment2":
            return self._experiment2()
        if path == "/api/restoration":
            return self._restoration()
        if path == "/api/balance":
            return self._balance()
        if path == "/api/balance/trials.csv":
            return self._balance_trials()
        if path == "/api/body":
            return self._body()
        if path == "/api"or path.startswith("/api/"):
            return self._json(404, {"error": f"없는 API입니다: {_show(path)}"})
        if path == "/atlas" or path.startswith("/atlas/"):
            return self._atlas(path[len("/atlas/"):])
        return self._static(path)

    def _health(self) -> None:
        try:
            body = dict(self.server.backend.health())
        except Exception as e:
            self.log_error("health failed: %r", e)
            return self._json(500, {"error": "상태를 확인할 수 없습니다"})
        body["gpu"] = self.server.gpu.stats()
        self._json(200, body)

    def _run(self, query: str) -> None:
        try:
            q = parse_run_query(query)
        except QueryError as e:
            return self._json(400, {"error": str(e)})
        gpu = self.server.gpu
        try:
            job = gpu.submit(q, functools.partial(_encoded_run, self.server.backend, q))
        except Busy as e:
            return self._json(503, {"error": str(e)}, {"Retry-After": "2"})
        if not gpu.wait(job, self.server.wait_s):
            return self._json(504, {"error": "계산이 제한 시간 안에 끝나지 않았습니다"})
        err = job.error
        if err is None:
            return self._send(200, job.result, JSON_TYPE, {"Cache-Control": "no-store"})
        if isinstance(err, QueryError):   # e.g. a silence ID the pack does not have
            return self._json(400, {"error": str(err)})
        if isinstance(err, (PackUnavailable, Busy)):
            return self._json(503, {"error": str(err)})
        if isinstance(err, ResponseTooLarge):
            return self._json(500, {"error": str(err)})
        self.log_error("run %s failed:\n%s", q, "".join(traceback.format_exception(err)))
        return self._json(500, {"error": "시뮬레이션에 실패했습니다. 서버 로그를 확인하세요"})

    def _learning(self) -> None:
        try:
            body = self.server.learning.get()
        except web_learning.LearningUnavailable as e:
            return self._json(503, {"error": str(e)})
        except Exception as e:
            self.log_error("learning failed:\n%s", "".join(traceback.format_exception(e)))
            return self._json(500, {"error": "학습 곡선을 계산할 수 없습니다. 서버 로그를 확인하세요"})
        self._json(200, body)

    def _experiment2(self) -> None:
        """outputs/exp02/dashboard.json as written, read on every request; never parsed."""
        data = _read_static(self.server.exp02_dir, EXP02_FILE, MAX_EXPERIMENT2_BYTES)
        if data is None:
            return self._json(404, {"error": f"EXP-02 결과({EXP02_FILE})가 없습니다"})
        self._send(200, data, JSON_TYPE, {"Cache-Control": "no-store"})

    def _restoration(self) -> None:
        """outputs/exp02r/results.json as written, read on every request; never parsed."""
        data = _read_static(self.server.restoration_dir, RESTORATION_FILE, MAX_RESTORATION_BYTES)
        if data is None:
            return self._json(404, {"error": f"복원 결과({RESTORATION_FILE})가 없습니다"})
        self._send(200, data, JSON_TYPE, {"Cache-Control": "no-store"})

    def _balance(self) -> None:
        """outputs/exp03/report.json as written, read on every request; never parsed."""
        data = _read_static(self.server.balance_dir, BALANCE_FILE, MAX_BALANCE_BYTES)
        if data is None:
            return self._json(404, {"error": f"EXP-03 결과({BALANCE_FILE})가 없습니다"})
        self._send(200, data, JSON_TYPE, {"Cache-Control": "no-store"})

    def _balance_trials(self) -> None:
        """outputs/exp03/trials.csv as written, read on every request, offered as a
        download; never parsed or re-encoded."""
        data = _read_static(self.server.balance_dir, BALANCE_TRIALS_FILE, MAX_BALANCE_TRIALS_BYTES)
        if data is None:
            return self._json(404, {"error": f"EXP-03 시행 기록({BALANCE_TRIALS_FILE})이 없습니다"})
        self._send(200, data, CSV_TYPE, {"Cache-Control": "no-store",
                                         "Content-Disposition": BALANCE_TRIALS_DISPOSITION})

    def _body(self) -> None:
        """outputs/exp04/body.json as written, read on every request; never parsed."""
        data = _read_static(self.server.body_dir, BODY_FILE, MAX_BODY_BYTES)
        if data is None:
            return self._json(404, {"error": f"EXP-04 결과({BODY_FILE})가 없습니다"})
        self._send(200, data, JSON_TYPE, {"Cache-Control": "no-store"})

    def _atlas(self, name: str) -> None:
        """Exact names only: no unquoting, so no encoded separators or dots get through."""
        ctype = ATLAS_FILES.get(name)
        data = None if ctype is None else _read_static(self.server.atlas_dir, name, MAX_ATLAS_BYTES)
        if data is None:
            return self._json(404, {"error": "없는 아틀라스 파일입니다"})
        self._send(200, data, ctype, {"Cache-Control": "no-cache"})

    def _static(self, path: str) -> None:
        try:
            name = "index.html" if path == "/" else unquote(path[1:], errors="strict")
        except UnicodeDecodeError:
            name = ""
        ctype = STATIC_TYPES.get(os.path.splitext(name)[1])
        data = None
        if len(name) <= 128 and _STATIC_NAME.fullmatch(name) and ctype is not None:
            data = _read_static(self.server.web_dir, name, MAX_STATIC_BYTES)
        if data is None:
            return self._json(404, {"error": "없는 파일입니다"})
        headers = {"Cache-Control": "no-cache"}
        if name.endswith(".html"):
            headers["Content-Security-Policy"] = CSP
        self._send(200, data, ctype, headers)


class WebServer(ThreadingHTTPServer):
    """Loopback only. Connections beyond max_connections are refused with 503."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, port: int, web_dir: Path | str | None, backend, gpu: GpuQueue, *,
                 max_connections: int = MAX_CONNECTIONS, wait_s: float = WAIT_SECONDS,
                 quiet: bool = False, atlas_dir: Path | str | None = ATLAS_DIR,
                 learning: web_learning.Learning | None = None,
                 exp02_dir: Path | str | None = EXP02_DIR,
                 restoration_dir: Path | str | None = RESTORATION_DIR,
                 balance_dir: Path | str | None = BALANCE_DIR,
                 body_dir: Path | str | None = BODY_DIR):
        self.web_dir = None if web_dir is None else os.path.realpath(web_dir)
        self.atlas_dir = None if atlas_dir is None else os.path.realpath(atlas_dir)
        self.exp02_dir = None if exp02_dir is None else os.path.realpath(exp02_dir)
        self.restoration_dir = None if restoration_dir is None else os.path.realpath(restoration_dir)
        self.balance_dir = None if balance_dir is None else os.path.realpath(balance_dir)
        self.body_dir = None if body_dir is None else os.path.realpath(body_dir)
        self.learning = web_learning.Learning() if learning is None else learning
        self.backend = backend
        self.gpu = gpu
        self.wait_s = wait_s
        self.quiet = quiet
        self._slots = threading.BoundedSemaphore(max_connections)
        super().__init__((HOST, port), Handler)
        actual = self.server_address[1]
        self.allowed_hosts = frozenset({f"127.0.0.1:{actual}", f"localhost:{actual}"})

    def server_bind(self):
        # HTTPServer.server_bind resolves a fully qualified name, which can stall on DNS.
        socketserver.TCPServer.server_bind(self)
        self.server_name = HOST
        self.server_port = self.server_address[1]

    @staticmethod
    def _refuse(request) -> None:
        """503 on the accepting thread, in at most about half a second.

        The request is read first: closing a socket with unread input sends a
        reset, which can destroy the 503 before the client reads it.
        """
        body = _json_bytes({"error": "동시 연결이 너무 많습니다"})
        deadline = time.monotonic() + 0.5
        seen = b""
        try:
            while b"\r\n\r\n" not in seen and len(seen) < 65536:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                request.settimeout(left)
                chunk = request.recv(4096)
                if not chunk:
                    break
                seen += chunk
        except OSError:
            pass
        try:
            request.settimeout(0.5)
            request.sendall(b"HTTP/1.0 503 Service Unavailable\r\n"
                            b"Content-Type: " + JSON_TYPE.encode() + b"\r\n"
                            b"Content-Length: " + str(len(body)).encode() + b"\r\n"
                            b"Retry-After: 2\r\nConnection: close\r\n\r\n" + body)
            request.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        finally:
            request.close()

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self._refuse(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        if not self.quiet:
            super().handle_error(request, client_address)


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--pack", type=Path, default=core.PACK_DIR,
                    help="the real pack; shuffled seed k is <pack>-shuffled-seed<k> beside it")
    ap.add_argument("--web", type=Path, default=WEB_DIR, help="flat directory of static files")
    ap.add_argument("--atlas", type=Path, default=ATLAS_DIR, help="directory of the ATLAS_FILES")
    ap.add_argument("--max-shuffled-packs", type=int, default=1,
                    help="shuffled packs kept loaded besides the real one (each ~0.2 GB)")
    ap.add_argument("--queue", type=int, default=QUEUE_SIZE, help="distinct runs queued at most")
    ap.add_argument("--quiet", action="store_true", help="no request log")
    args = ap.parse_args(argv)
    if not 1 <= args.port <= 65535:
        ap.error(f"--port must be from 1 to 65535, got {args.port}")
    if args.max_shuffled_packs < 1:
        ap.error("--max-shuffled-packs must be at least 1")
    if args.queue < 1:
        ap.error("--queue must be at least 1")

    backend = Backend(args.pack, max_shuffled=args.max_shuffled_packs)
    gpu = GpuQueue(args.queue)
    try:
        server = WebServer(args.port, args.web, backend, gpu, quiet=args.quiet,
                           atlas_dir=args.atlas)
    except OSError as e:
        _log(f"cannot listen on {HOST}:{args.port}: {e}")
        return 1
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    http_thread = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    http_thread.start()
    _log(f"serving http://{HOST}:{server.server_port}/ (GPU runs on the main thread)")
    gpu.submit(("preload",), backend.preload)
    try:
        gpu.run_forever(stop)   # MLX is used on this thread only
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
