"""lif.web_api: argument parsing, response assembly, routing, static files, the GPU
queue, and -- where the packs exist -- the documented spike counts.

Everything above the pack section runs without a pack and without the GPU: the
HTTP tests use a fake backend, and the packs they ask for are missing on purpose.
"""

import csv
import http.client
import json
import os
import threading
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lif import core, web_api, web_learning


# ---------------------------------------------------------------- arguments
def test_defaults_are_the_spec_example():
    assert web_api.parse_run_query("") == web_api.RunQuery("real", 100, 0, 0)
    assert web_api.parse_run_query("mode=real&rate=100&seed=0&shuffle=0") == \
        web_api.RunQuery("real", 100, 0, 0)


@pytest.mark.parametrize("query, applied", [
    ("mode=shuffled&shuffle=3&seed=29&rate=200", ("shuffled", 200, 29, 3)),
    ("mode=real&shuffle=4&rate=50", ("real", 50, 0, 0)),        # shuffle is 0 outside shuffled
    ("mode=none", ("none", 0, 0, 0)),                            # rate recorded as 0
    ("mode=none&rate=0", ("none", 0, 0, 0)),
    ("mode=none&rate=150&seed=7&shuffle=2", ("none", 0, 7, 0)),
    ("seed=%32%39", ("real", 100, 29, 0)),                       # percent-encoded digits
    ("rate=150&mode=shuffled", ("shuffled", 150, 0, 0)),
])
def test_applied_arguments(query, applied):
    assert web_api.parse_run_query(query) == web_api.RunQuery(*applied)


def test_every_documented_combination_is_accepted():
    for mode in web_api.MODES:
        for rate in web_api.RATES:
            for seed in (0, 29):
                for shuffle in (0, 4):
                    q = web_api.parse_run_query(f"mode={mode}&rate={rate}&seed={seed}&shuffle={shuffle}")
                    assert q.seed == seed
                    assert q.rate == (0 if mode == "none" else rate)
                    assert q.shuffle == (shuffle if mode == "shuffled" else 0)


@pytest.mark.parametrize("query", [
    "mode=fake", "mode=REAL", "mode=", "rate=0", "rate=75", "rate=100.0", "rate=+100",
    "rate=0100", "rate=%20100", "rate=", "rate", "seed=30", "seed=-1", "seed=1e1",
    "seed=%D9%A1", "shuffle=5", "shuffle=-0", "mode=shuffled&shuffle=5", "mode=none&rate=75",
    "mode=none&shuffle=9", "seed=1&seed=1", "foo=1", "=1", "mode=real&", "&",
    "mode=real&rate=100&seed=0&shuffle=0&x=1", "mode=%ff", "seed=" + "9" * 300,
    "seed=1;rate=50",
])
def test_bad_arguments_are_refused(query):
    with pytest.raises(web_api.QueryError):
        web_api.parse_run_query(query)


# ---------------------------------------------------------------- silence (EXP-02)
FID = 720575940600000011


def test_silence_is_optional_and_absent_by_default():
    assert web_api.parse_run_query("").silence is None
    assert web_api.RunQuery() == web_api.RunQuery("real", 100, 0, 0, None)
    assert web_api.parse_run_query(f"silence={FID}") == web_api.RunQuery("real", 100, 0, 0, FID)
    assert web_api.parse_run_query("mode=shuffled&rate=200&seed=29&shuffle=4&silence=1") == \
        web_api.RunQuery("shuffled", 200, 29, 4, 1)
    assert web_api.parse_run_query(f"mode=none&silence={web_api.INT64_MAX}") == \
        web_api.RunQuery("none", 0, 0, 0, web_api.INT64_MAX)
    encoded = "".join(f"%{b:02X}" for b in str(FID).encode())         # percent-encoded digits
    assert web_api.parse_run_query(f"silence={encoded}").silence == FID


@pytest.mark.parametrize("query", [
    "silence=", "silence", "silence=0", "silence=00", "silence=01", "silence=-1", "silence=+1",
    "silence=%2B1", "silence=%201", "silence=1%20", "silence=1.0", "silence=1e3", "silence=0x1F",
    "silence=1,2", "silence=%00", "silence=%D9%A1", "silence=%EF%BC%91",
    f"silence={web_api.INT64_MAX + 1}", "silence=" + "9" * 20, "silence=1&silence=1",
    "silence=1&silence=2", "Silence=1", "silenced=1",
    "mode=real&rate=100&seed=0&shuffle=0&silence=1&x=1",
])
def test_bad_silence_is_refused(query):
    with pytest.raises(web_api.QueryError):
        web_api.parse_run_query(query)


def test_silence_index_is_the_ids_place_in_the_pack():
    assert web_api.silence_index(TOY["neuron_ids"], 14) == 4
    with pytest.raises(web_api.QueryError):
        web_api.silence_index(TOY["neuron_ids"], 16)
    with pytest.raises(web_api.PackUnavailable):
        web_api.silence_index(np.array([7, 7], dtype=np.int64), 7)


def test_an_unknown_silence_id_is_refused_before_the_engine_runs(tmp_path):
    backend = web_api.Backend(tmp_path / "pack")
    backend._real = SimpleNamespace(pack=SimpleNamespace(neuron_ids=TOY["neuron_ids"]))
    with pytest.raises(web_api.QueryError):
        backend.run(web_api.RunQuery(silence=16))


# ---------------------------------------------------------------- assembly
# Six neurons. Rows: 0 -> 1(+2) 2(-3) 5(+1); 1 -> 0(+4) 3(+1); 2 -> 2(+1);
# 3 -> none; 4 -> 1(+7); 5 -> 4(-2). Sugar targets [2, 0] in that order, MN9 = 5.
TOY = dict(
    neuron_ids=np.array([10, 11, 12, 13, 14, 15], dtype=np.int64),
    row_ptr=np.array([0, 3, 5, 6, 6, 7, 8], dtype=np.int32),
    destinations=np.array([1, 2, 5, 0, 3, 2, 1, 4], dtype=np.int32),
    signed_counts=np.array([2, -3, 1, 4, 1, 1, 7, -2], dtype=np.int32),
    sugar=np.array([2, 0], dtype=np.int32),
    mn9=5,
    targets=np.array([2, 0], dtype=np.int32),
)


def _draws(on, ticks=4, k=2):
    d = np.zeros((ticks, k), dtype=bool)
    for t, c in on:
        d[t, c] = True
    return d


def test_assemble_nodes_edges_events_pulses():
    events = np.array([[3, 1], [1, 3], [0, 1]], dtype=np.int32)
    out = web_api.assemble(**TOY, events=events, draws=_draws([(0, 0), (0, 1), (2, 1)]), ticks=4)
    assert out["nodes"] == [
        {"id": "10", "role": "sugar"}, {"id": "11", "role": "other"},
        {"id": "12", "role": "sugar"}, {"id": "13", "role": "other"},
        {"id": "15", "role": "mn9"},
    ]
    # Induced on the shown set {0, 1, 2, 3, 5}: 4 is not shown, so 4->1 and 5->4 drop out.
    assert out["edges"] == [[0, 1, 2], [0, 2, -3], [0, 4, 1], [1, 0, 4], [1, 3, 1], [2, 2, 1]]
    assert out["events"] == [[0, 1], [1, 3], [3, 1]]
    # Column 0 is neuron 2 (node 2), column 1 is neuron 0 (node 0).
    assert out["pulses"] == [[0, 0], [0, 2], [2, 0]]
    json.dumps(out)   # plain Python values only


@pytest.mark.parametrize("block", [1, 2, 3, 1 << 20])
def test_edge_blocks_do_not_change_the_edges(block):
    events = np.array([[0, 1], [1, 3], [2, 4]], dtype=np.int32)
    ref = web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4)
    got = web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, edge_block=block)
    assert got == ref
    # Everything is shown now: all eight edges, signs kept.
    assert sorted(map(tuple, got["edges"])) == sorted(
        [(0, 1, 2), (0, 2, -3), (0, 5, 1), (1, 0, 4), (1, 3, 1), (2, 2, 1), (4, 1, 7), (5, 4, -2)])


def test_no_spikes_keeps_the_anchors():
    out = web_api.assemble(**TOY, events=np.zeros((0, 2), np.int32), draws=_draws([]), ticks=4)
    assert out["nodes"] == [{"id": "10", "role": "sugar"}, {"id": "12", "role": "sugar"},
                            {"id": "15", "role": "mn9"}]
    assert out["edges"] == [[0, 1, -3], [0, 2, 1], [1, 1, 1]]
    assert out["events"] == [] and out["pulses"] == []


def test_no_stimulus_has_no_pulses():
    toy = dict(TOY, targets=np.zeros(0, np.int32))
    out = web_api.assemble(**toy, events=np.zeros((0, 2), np.int32),
                           draws=np.zeros((4, 0), bool), ticks=4)
    assert out["pulses"] == [] and len(out["nodes"]) == 3


@pytest.mark.parametrize("events", [[[4, 0]], [[-1, 0]], [[0, 6]], [[0, -1]]])
def test_events_outside_the_run_are_refused(events):
    with pytest.raises(ValueError):
        web_api.assemble(**TOY, events=np.array(events), draws=_draws([]), ticks=4)


def test_draws_of_the_wrong_shape_are_refused():
    with pytest.raises(ValueError):
        web_api.assemble(**TOY, events=np.zeros((0, 2), np.int32), draws=_draws([], ticks=3), ticks=4)
    with pytest.raises(ValueError):
        web_api.assemble(**TOY, events=np.zeros((0, 2), np.int32),
                         draws=np.zeros((4, 2), np.uint8), ticks=4)


def test_a_silent_silenced_neuron_is_shown_without_its_outgoing_edges():
    events = np.array([[0, 1], [1, 3]], dtype=np.int32)
    out = web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, silenced=4)
    assert out["nodes"] == [
        {"id": "10", "role": "sugar"}, {"id": "11", "role": "other"},
        {"id": "12", "role": "sugar"}, {"id": "13", "role": "other"},
        {"id": "14", "role": "other"}, {"id": "15", "role": "mn9"},
    ]
    # 4 never fired but is shown; its own 4->1 is gone, the incoming 5->4 stays.
    assert out["edges"] == [[0, 1, 2], [0, 2, -3], [0, 5, 1], [1, 0, 4], [1, 3, 1], [2, 2, 1],
                            [5, 4, -2]]
    assert out["events"] == [[0, 1], [1, 3]]
    for block in (1, 2, 3):
        assert web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, silenced=4,
                                edge_block=block) == out
    # silenced=None is the unsilenced answer.
    assert web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, silenced=None) == \
        web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4)


def test_a_silenced_neuron_keeps_its_spikes_and_loses_its_self_loop():
    events = np.array([[0, 2], [1, 1]], dtype=np.int32)
    out = web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, silenced=2)
    assert [n["id"] for n in out["nodes"]] == ["10", "11", "12", "15"]
    assert out["events"] == [[0, 2], [1, 1]]
    assert out["edges"] == [[0, 1, 2], [0, 2, -3], [0, 3, 1], [1, 0, 4]]   # no [2, 2, 1]


@pytest.mark.parametrize("silenced", [-1, 6])
def test_a_silenced_index_outside_the_pack_is_refused(silenced):
    with pytest.raises(ValueError):
        web_api.assemble(**TOY, events=np.zeros((0, 2), np.int32), draws=_draws([]), ticks=4,
                         silenced=silenced)


def test_oversized_responses_are_refused_not_truncated():
    events = np.array([[0, 1], [1, 3], [2, 4]], dtype=np.int32)
    with pytest.raises(web_api.ResponseTooLarge):
        web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, max_events=2)
    with pytest.raises(web_api.ResponseTooLarge):
        web_api.assemble(**TOY, events=events, draws=_draws([]), ticks=4, max_edges=7)


# ---------------------------------------------------------------- lif constants
def test_lif_constants_are_the_engines_float32_values():
    lif = web_api.lif_constants()
    c = core.constants_f32()
    names = {"rest": "v_0", "threshold": "v_th", "decayV": "decay_v", "decayG": "decay_g",
             "v0Term": "v0_term", "coupleG": "couple_g", "wSyn": "w_syn", "wExt": "w_ext"}
    assert set(lif) == {*names, "delayTicks", "refractoryTicks"}
    for key, name in names.items():
        assert type(lif[key]) is float and np.float32(lif[key]) == c[name], key
    assert (lif["rest"], lif["threshold"], lif["wExt"]) == (-52.0, -45.0, 68.75)
    assert (lif["delayTicks"], lif["refractoryTicks"]) == (core.DELAY_TICKS, core.RFC_TICKS) == (18, 22)
    assert type(lif["delayTicks"]) is int and type(lif["refractoryTicks"]) is int
    assert json.loads(web_api._json_bytes(lif)) == lif


# ---------------------------------------------------------------- GPU queue
def test_jobs_run_on_the_thread_that_drains_the_queue():
    gpu = web_api.GpuQueue(2)
    ran_on = []
    jobs = []
    t = threading.Thread(target=lambda: jobs.append(gpu.submit("k", lambda: ran_on.append(
        threading.current_thread()) or 7)))
    t.start()
    t.join()
    assert gpu.run_once(1.0)
    assert ran_on == [threading.main_thread()]
    assert jobs[0].done.is_set() and jobs[0].result == 7
    assert gpu.stats() == {"busy": False, "pending": 0, "capacity": 2, "waiting": 0}


def test_queue_bound_and_identical_jobs_are_joined():
    gpu = web_api.GpuQueue(1)
    a = gpu.submit("a", lambda: 1)
    assert gpu.submit("a", lambda: 2) is a
    with pytest.raises(web_api.Busy):
        gpu.submit("b", lambda: 3)
    gpu.run_once(1.0)
    assert a.result == 1
    gpu.submit("b", lambda: 3)   # room again


def test_a_failing_job_reports_its_error():
    gpu = web_api.GpuQueue(1)
    job = gpu.submit("x", lambda: 1 / 0)
    gpu.run_once(1.0)
    assert isinstance(job.error, ZeroDivisionError) and job.done.is_set()


# ---------------------------------------------------------------- HTTP
class FakeBackend:
    def __init__(self, gate=None, error=None):
        self.calls = []
        self.started = threading.Event()
        self.gate = gate
        self.error = error

    def run(self, q):
        self.calls.append(q)
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        if self.error is not None:
            raise self.error
        return {"mode": q.mode, "rate": q.rate, "seed": q.seed, "shuffle": q.shuffle,
                "nodes": [], "edges": [], "events": [], "pulses": []}

    def health(self):
        return {"ready": True, "status": "ready"}


@pytest.fixture
def serve():
    running = []

    def start(backend, web_dir=None, maxsize=4, **kw):
        gpu = web_api.GpuQueue(maxsize)
        server = web_api.WebServer(0, web_dir, backend, gpu, quiet=True, **kw)
        stop = threading.Event()
        threads = [threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05},
                                    daemon=True),
                   threading.Thread(target=gpu.run_forever, args=(stop, 0.05), daemon=True)]
        for t in threads:
            t.start()
        running.append((server, stop, threads))
        return server

    yield start
    for server, stop, threads in running:
        stop.set()
        server.shutdown()
        server.server_close()
        for t in threads:
            t.join(5)


def fetch(server, path, method="GET", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=15)
    try:
        conn.request(method, path, headers=headers or {})
        r = conn.getresponse()
        body = r.read()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, body
    finally:
        conn.close()


def _error(body):
    obj = json.loads(body)
    assert set(obj) == {"error"} and isinstance(obj["error"], str) and obj["error"]
    return obj["error"]


def test_run_echoes_the_applied_arguments(serve):
    fake = FakeBackend()
    server = serve(fake)
    status, headers, body = fetch(server, "/api/run?mode=none&rate=150&seed=4&shuffle=2")
    assert status == 200
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert headers["cache-control"] == "no-store"
    assert json.loads(body)["mode"] == "none"
    assert fake.calls == [web_api.RunQuery("none", 0, 4, 0)]


def test_bad_arguments_answer_400_without_running(serve):
    fake = FakeBackend()
    server = serve(fake)
    for q in ("seed=30", "rate=75", "mode=x", "seed=1&seed=2", "foo=1"):
        status, headers, body = fetch(server, f"/api/run?{q}")
        assert status == 400, q
        _error(body)
    assert fake.calls == []


def test_run_passes_silence_through_and_refuses_bad_ids(serve):
    fake = FakeBackend()
    server = serve(fake)
    assert fetch(server, f"/api/run?silence={FID}&seed=2")[0] == 200
    assert fetch(server, "/api/run?seed=2")[0] == 200     # a separate job: silence is in the key
    for q in ("silence=0", "silence=01", "silence=-1", "silence=%2B1", "silence=",
              f"silence={FID}&silence={FID}", "silence=1.0"):
        status, _, body = fetch(server, f"/api/run?{q}")
        assert status == 400, q
        _error(body)
    assert fake.calls == [web_api.RunQuery("real", 100, 2, 0, FID), web_api.RunQuery("real", 100, 2, 0)]


def test_a_silence_id_missing_from_the_pack_answers_400(serve):
    server = serve(FakeBackend(error=web_api.QueryError("silence 1는 이 팩에 없는 FlyWire ID입니다")))
    status, headers, body = fetch(server, "/api/run?silence=1")
    assert status == 400 and headers["content-type"] == "application/json; charset=utf-8"
    assert "silence" in _error(body)


def test_health(serve):
    server = serve(FakeBackend())
    status, _, body = fetch(server, "/api/health")
    assert status == 200
    obj = json.loads(body)
    assert obj["ready"] is True and obj["gpu"]["busy"] is False


def test_methods_and_unknown_paths(serve):
    server = serve(FakeBackend())
    status, headers, body = fetch(server, "/api/run", method="POST")
    assert status == 405 and headers["allow"] == "GET"
    _error(body)
    status, headers, _ = fetch(server, "/api/run", method="HEAD")
    assert status == 405 and headers["allow"] == "GET"
    status, headers, _ = fetch(server, "/", method="DELETE")
    assert status == 405 and headers["allow"] == "GET, HEAD"
    status, _, body = fetch(server, "/", method="BREW")
    assert status == 501
    _error(body)
    for path in ("/api", "/api/", "/api/nope", "/api/run/", "/api/health/x"):
        status, _, body = fetch(server, path)
        assert status == 404, path
        _error(body)
    # http.server's parse_request collapses a leading "//" to "/" before dispatch,
    # so this becomes the unknown path /etc/passwd: a JSON 404, never file data.
    status, _, body = fetch(server, "//etc/passwd")
    assert status == 404
    _error(body)


def test_foreign_host_headers_are_refused(serve):
    server = serve(FakeBackend())
    status, _, body = fetch(server, "/api/health", headers={"Host": "evil.example:8765"})
    assert status == 403
    _error(body)
    status, _, _ = fetch(server, "/api/health", headers={"Host": f"localhost:{server.server_port}"})
    assert status == 200


def test_backend_failures_map_to_503_and_500_without_leaking_details(serve):
    server = serve(FakeBackend(error=web_api.PackUnavailable("팩이 없습니다: v630")))
    status, _, body = fetch(server, "/api/run")
    assert status == 503 and _error(body) == "팩이 없습니다: v630"

    server = serve(FakeBackend(error=RuntimeError("/private/secret/path")))
    status, _, body = fetch(server, "/api/run")
    assert status == 500 and "secret" not in _error(body)

    server = serve(FakeBackend(error=web_api.ResponseTooLarge("too many")))
    status, _, body = fetch(server, "/api/run")
    assert status == 500 and _error(body) == "too many"


def test_a_full_queue_answers_503_and_health_stays_responsive(serve):
    gate = threading.Event()
    fake = FakeBackend(gate=gate)
    server = serve(fake, maxsize=1)
    first = []
    t = threading.Thread(target=lambda: first.append(fetch(server, "/api/run?seed=1")))
    t.start()
    try:
        assert fake.started.wait(5)
        status, headers, body = fetch(server, "/api/run?seed=2")
        assert status == 503 and headers["retry-after"] == "2"
        _error(body)
        status, _, body = fetch(server, "/api/health")
        assert status == 200 and json.loads(body)["gpu"]["busy"] is True
    finally:
        gate.set()
        t.join(10)
    assert first[0][0] == 200
    assert [q.seed for q in fake.calls] == [1]


def test_identical_concurrent_runs_share_one_computation(serve):
    gate = threading.Event()
    fake = FakeBackend(gate=gate)
    server = serve(fake)
    out = []
    threads = [threading.Thread(target=lambda: out.append(fetch(server, "/api/run?seed=3")))
               for _ in range(2)]
    for t in threads:
        t.start()
    try:
        deadline = time.monotonic() + 5
        while server.gpu.stats()["waiting"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.gpu.stats()["waiting"] == 2
    finally:
        gate.set()
        for t in threads:
            t.join(10)
    assert [s for s, _, _ in out] == [200, 200]
    assert out[0][2] == out[1][2]
    assert len(fake.calls) == 1


def test_connections_beyond_the_limit_are_refused(serve):
    gate = threading.Event()
    fake = FakeBackend(gate=gate)
    server = serve(fake, max_connections=1)
    first = []
    t = threading.Thread(target=lambda: first.append(fetch(server, "/api/run")))
    t.start()
    try:
        assert fake.started.wait(5)
        status, _, body = fetch(server, "/api/health")
        assert status == 503
        _error(body)
    finally:
        gate.set()
        t.join(10)
    assert first[0][0] == 200


# ---------------------------------------------------------------- static files
@pytest.fixture
def web(tmp_path):
    d = tmp_path / "web"
    d.mkdir()
    (d / "index.html").write_text("<!doctype html><title>t</title>")
    (d / "app.js").write_text("console.log(1)")
    (d / "style.css").write_text("body{}")
    (d / "mark.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (d / "font.woff2").write_bytes(b"wOF2")
    (d / "notes.txt").write_text("secret")
    (d / ".hidden.js").write_text("secret")
    (d / "sub").mkdir()
    (d / "sub" / "x.js").write_text("secret")
    (d / "dir.js").mkdir()
    (tmp_path / "outside.js").write_text("secret")
    os.symlink(tmp_path / "outside.js", d / "leak.js")
    os.mkfifo(d / "pipe.js")
    return d


def test_static_files_are_served(serve, web):
    server = serve(FakeBackend(), web_dir=web)
    for path, name, ctype in (("/", "index.html", "text/html; charset=utf-8"),
                              ("/index.html", "index.html", "text/html; charset=utf-8"),
                              ("/app.js?v=2", "app.js", "text/javascript; charset=utf-8"),
                              ("/style.css", "style.css", "text/css; charset=utf-8"),
                              ("/mark.svg", "mark.svg", "image/svg+xml"),
                              ("/font.woff2", "font.woff2", "font/woff2")):
        status, headers, body = fetch(server, path)
        assert status == 200, path
        assert body == (web / name).read_bytes()
        assert headers["content-type"] == ctype
        assert headers["x-content-type-options"] == "nosniff"
        assert ("content-security-policy" in headers) == name.endswith(".html")
    status, headers, body = fetch(server, "/app.js", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(len("console.log(1)"))


@pytest.mark.parametrize("path", [
    "/notes.txt", "/.hidden.js", "/sub/x.js", "/sub%2Fx.js", "/sub/", "/dir.js", "/leak.js",
    "/pipe.js", "/../outside.js", "/%2e%2e/outside.js", "/..%2Foutside.js", "/missing.js",
    "/index.html/", "/%ff.js", "/index.html%00.js", "/a..js", "/" + "a" * 200 + ".js",
])
def test_nothing_else_is_served(serve, web, path):
    server = serve(FakeBackend(), web_dir=web)
    status, _, body = fetch(server, path)
    assert status == 404, path
    assert b"secret" not in body
    _error(body)


def test_no_web_directory_serves_nothing(serve, tmp_path):
    server = serve(FakeBackend(), web_dir=tmp_path / "absent")
    assert fetch(server, "/")[0] == 404
    server = serve(FakeBackend(), web_dir=None)
    assert fetch(server, "/")[0] == 404


# ---------------------------------------------------------------- atlas
@pytest.fixture
def atlas(tmp_path):
    d = tmp_path / "atlas"
    d.mkdir()
    (d / "brain.bin").write_bytes(bytes(range(256)) * 3)
    (d / "atlas.json").write_text('{"regions":[]}')
    (d / "fibers.bin").write_bytes(b"\0" * 17)
    (d / "extra.bin").write_text("secret")
    (d / "notes.txt").write_text("secret")
    (d / "sub").mkdir()
    (d / "sub" / "brain.bin").write_text("secret")
    (d / "regions.bin").mkdir()
    (tmp_path / "outside.bin").write_text("secret")
    os.symlink(tmp_path / "outside.bin", d / "points.bin")
    os.mkfifo(d / "body.bin")
    return d


def test_atlas_files_are_served(serve, atlas):
    server = serve(FakeBackend(), atlas_dir=atlas)
    status, headers, body = fetch(server, "/atlas/brain.bin")
    assert status == 200 and body == (atlas / "brain.bin").read_bytes()
    assert headers["content-type"] == "application/octet-stream"
    assert headers["x-content-type-options"] == "nosniff"
    status, headers, body = fetch(server, "/atlas/atlas.json")
    assert status == 200 and json.loads(body) == {"regions": []}
    assert headers["content-type"] == "application/json; charset=utf-8"
    status, headers, body = fetch(server, "/atlas/brain.bin", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == "768"
    status, headers, _ = fetch(server, "/atlas/brain.bin", method="POST")
    assert status == 405 and headers["allow"] == "GET, HEAD"


@pytest.mark.parametrize("path", [
    "/atlas", "/atlas/", "/atlas/extra.bin", "/atlas/notes.txt", "/atlas/sub/brain.bin",
    "/atlas/regions.bin", "/atlas/points.bin", "/atlas/body.bin", "/atlas/brain%2Ebin",
    "/atlas/../atlas/brain.bin", "/atlas/./brain.bin", "/atlas/brain.bin/", "/atlas//brain.bin",
    "/atlas/BRAIN.BIN", "/atlas%2Fbrain.bin", "/brain.bin", "/atlas/brain.bin%00",
])
def test_nothing_else_is_served_from_the_atlas(serve, atlas, path):
    server = serve(FakeBackend(), atlas_dir=atlas)
    status, _, body = fetch(server, path)
    assert status == 404, path
    assert b"secret" not in body
    _error(body)


def test_atlas_size_limit_and_missing_directory(serve, atlas, tmp_path, monkeypatch):
    server = serve(FakeBackend(), atlas_dir=atlas)
    monkeypatch.setattr(web_api, "MAX_ATLAS_BYTES", 16)
    assert fetch(server, "/atlas/fibers.bin")[0] == 404
    monkeypatch.setattr(web_api, "MAX_ATLAS_BYTES", 17)
    assert fetch(server, "/atlas/fibers.bin")[0] == 200
    for d in (tmp_path / "absent", None):
        server = serve(FakeBackend(), atlas_dir=d)
        assert fetch(server, "/atlas/atlas.json")[0] == 404


# ---------------------------------------------------------------- EXP-02 dashboard
@pytest.fixture
def exp02(tmp_path):
    d = tmp_path / "exp02"
    d.mkdir()
    (d / "dashboard.json").write_text('{"runs":[1]}')
    (d / "other.json").write_text('"secret"')
    (tmp_path / "outside.json").write_text('"secret"')
    return d


def test_experiment2_serves_the_dashboard_fresh_on_every_request(serve, exp02, monkeypatch):
    server = serve(FakeBackend(), exp02_dir=exp02)
    status, headers, body = fetch(server, "/api/experiment2")
    assert status == 200 and json.loads(body) == {"runs": [1]}
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert headers["cache-control"] == "no-store" and headers["x-content-type-options"] == "nosniff"
    status, headers, body = fetch(server, "/api/experiment2", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(len('{"runs":[1]}'))
    status, headers, _ = fetch(server, "/api/experiment2", method="POST")
    assert status == 405 and headers["allow"] == "GET, HEAD"

    text = '{"runs":[1,2]}'
    (exp02 / "dashboard.json").write_text(text)                  # not cached: the new file is served
    assert fetch(server, "/api/experiment2?t=1")[2] == text.encode()
    monkeypatch.setattr(web_api, "MAX_EXPERIMENT2_BYTES", len(text) - 1)
    assert fetch(server, "/api/experiment2")[0] == 404
    monkeypatch.setattr(web_api, "MAX_EXPERIMENT2_BYTES", len(text))
    assert fetch(server, "/api/experiment2")[0] == 200

    (exp02 / "dashboard.json").unlink()
    status, headers, body = fetch(server, "/api/experiment2")
    assert status == 404 and headers["content-type"] == "application/json; charset=utf-8"
    assert "dashboard.json" in _error(body) and str(exp02) not in _error(body)
    assert exp02.is_dir() and not (exp02 / "dashboard.json").exists()    # nothing written


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory"])
def test_experiment2_serves_only_a_regular_file(serve, exp02, tmp_path, kind):
    (exp02 / "dashboard.json").unlink()
    if kind == "symlink":
        os.symlink(tmp_path / "outside.json", exp02 / "dashboard.json")
    elif kind == "fifo":
        os.mkfifo(exp02 / "dashboard.json")
    else:
        (exp02 / "dashboard.json").mkdir()
    server = serve(FakeBackend(), exp02_dir=exp02)
    status, _, body = fetch(server, "/api/experiment2")
    assert status == 404 and b"secret" not in body
    _error(body)


@pytest.mark.parametrize("path", [
    "/api/experiment2/", "/api/experiment2/dashboard.json", "/api/experiment2/other.json",
    "/api/experiment2%2Fother.json", "/api/Experiment2", "/api/experiment2/../experiment2",
    "/dashboard.json", "/other.json",
])
def test_nothing_else_is_served_from_exp02(serve, exp02, path):
    server = serve(FakeBackend(), exp02_dir=exp02)
    status, _, body = fetch(server, path)
    assert status == 404, path
    assert b"secret" not in body and b"runs" not in body
    _error(body)


def test_experiment2_without_a_directory_answers_404(serve, tmp_path):
    for d in (tmp_path / "absent", None):
        server = serve(FakeBackend(), exp02_dir=d)
        status, _, body = fetch(server, "/api/experiment2")
        assert status == 404
        _error(body)


# ---------------------------------------------------------------- EXP-02 restoration results
RESULTS = '{"payload": [1], "note": "복원"}\n'.encode()   # served byte for byte, never re-encoded


@pytest.fixture
def exp02r(tmp_path):
    d = tmp_path / "exp02r"
    d.mkdir()
    (d / "results.json").write_bytes(RESULTS)
    (d / "dashboard.json").write_text('"secret"')    # the EXP-02 name, in the wrong directory
    (d / "other.json").write_text('"secret"')
    (tmp_path / "outside.json").write_text('"secret"')
    return d


def test_restoration_location_and_limit():
    assert web_api.RESTORATION_DIR == web_api.ROOT / "outputs" / "exp02r"
    assert web_api.RESTORATION_FILE == "results.json"
    assert web_api.MAX_RESTORATION_BYTES == 20 * 1024 * 1024


def test_restoration_serves_the_results_fresh_on_every_request(serve, exp02r, monkeypatch):
    server = serve(FakeBackend(), restoration_dir=exp02r)
    status, headers, body = fetch(server, "/api/restoration")
    assert status == 200 and body == RESULTS
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert headers["cache-control"] == "no-store" and headers["x-content-type-options"] == "nosniff"
    status, headers, body = fetch(server, "/api/restoration", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(len(RESULTS))
    assert headers["cache-control"] == "no-store"
    for method in ("POST", "PUT", "DELETE", "OPTIONS"):
        status, headers, body = fetch(server, "/api/restoration", method=method)
        assert status == 405 and headers["allow"] == "GET, HEAD", method
        _error(body)

    text = '{"payload":[1,2]}'
    (exp02r / "results.json").write_text(text)                   # not cached: the new file is served
    assert fetch(server, "/api/restoration?t=1")[2] == text.encode()
    monkeypatch.setattr(web_api, "MAX_RESTORATION_BYTES", len(text) - 1)
    status, _, body = fetch(server, "/api/restoration")
    assert status == 404 and b"payload" not in body
    monkeypatch.setattr(web_api, "MAX_RESTORATION_BYTES", len(text))
    assert fetch(server, "/api/restoration")[0] == 200

    (exp02r / "results.json").unlink()
    status, headers, body = fetch(server, "/api/restoration")
    assert status == 404 and headers["content-type"] == "application/json; charset=utf-8"
    assert headers["cache-control"] == "no-store"
    assert "results.json" in _error(body) and str(exp02r) not in _error(body)
    status, _, body = fetch(server, "/api/restoration", method="HEAD")
    assert status == 404 and body == b""
    assert exp02r.is_dir() and not (exp02r / "results.json").exists()    # nothing written


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory"])
def test_restoration_serves_only_a_regular_file(serve, exp02r, tmp_path, kind):
    (exp02r / "results.json").unlink()
    if kind == "symlink":
        os.symlink(tmp_path / "outside.json", exp02r / "results.json")
    elif kind == "fifo":
        os.mkfifo(exp02r / "results.json")
    else:
        (exp02r / "results.json").mkdir()
    server = serve(FakeBackend(), restoration_dir=exp02r)
    status, _, body = fetch(server, "/api/restoration")
    assert status == 404 and b"secret" not in body
    _error(body)


@pytest.mark.parametrize("path", [
    "/api/restoration/", "/api/restoration/results.json", "/api/restoration/other.json",
    "/api/restoration%2Fother.json", "/api/Restoration", "/api/restoration/../restoration",
    "/api/restoration.json", "/api/restorations", "/api/restoration%00", "/api/exp02r",
    "/results.json", "/other.json", "/atlas/results.json",
])
def test_nothing_else_is_served_from_exp02r(serve, exp02r, path):
    server = serve(FakeBackend(), restoration_dir=exp02r)
    status, _, body = fetch(server, path)
    assert status == 404, path
    assert b"secret" not in body and b"payload" not in body
    _error(body)


def test_restoration_without_a_directory_answers_404(serve, tmp_path):
    for d in (tmp_path / "absent", None):
        server = serve(FakeBackend(), restoration_dir=d)
        status, _, body = fetch(server, "/api/restoration")
        assert status == 404
        _error(body)


def test_restoration_and_experiment2_never_read_each_others_directory(serve, exp02, exp02r):
    server = serve(FakeBackend(), exp02_dir=exp02, restoration_dir=exp02r)
    assert fetch(server, "/api/restoration")[2] == RESULTS
    assert json.loads(fetch(server, "/api/experiment2")[2]) == {"runs": [1]}

    server = serve(FakeBackend(), exp02_dir=exp02, restoration_dir=None)
    status, _, body = fetch(server, "/api/restoration")
    assert status == 404 and b"runs" not in body                  # no fallback to exp02
    _error(body)
    assert fetch(server, "/api/experiment2")[0] == 200

    server = serve(FakeBackend(), exp02_dir=None, restoration_dir=exp02r)
    status, _, body = fetch(server, "/api/experiment2")
    assert status == 404 and b"secret" not in body                # exp02r/dashboard.json unseen
    _error(body)
    assert fetch(server, "/api/restoration")[2] == RESULTS


# ---------------------------------------------------------------- EXP-03 balance
REPORT = '{"summary": {"균형": 0.5}}\n'.encode()                          # served byte for byte
TRIALS = "seed,condition,score\r\n0,좌,1\r\n1,우,-1\r\n".encode()       # UTF-8, CRLF kept as written
CSV = "text/csv; charset=utf-8"
JSON = "application/json; charset=utf-8"


@pytest.fixture
def exp03(tmp_path):
    d = tmp_path / "exp03"
    d.mkdir()
    (d / "report.json").write_bytes(REPORT)
    (d / "trials.csv").write_bytes(TRIALS)
    # Decoys: the other experiments' names and near-misses, in the EXP-03 directory.
    for name in ("results.json", "dashboard.json", "other.json", "other.csv", "trials.json",
                 "report.csv"):
        (d / name).write_text('"secret"')
    (tmp_path / "outside.csv").write_text('"secret"')
    return d


def test_balance_location_limits_and_default(serve):
    assert web_api.BALANCE_DIR == web_api.ROOT / "outputs" / "exp03"
    assert web_api.BALANCE_FILE == "report.json"
    assert web_api.BALANCE_TRIALS_FILE == "trials.csv"
    assert web_api.MAX_BALANCE_BYTES == 20 * 1024 * 1024
    assert web_api.MAX_BALANCE_TRIALS_BYTES == 20 * 1024 * 1024
    server = serve(FakeBackend())                                  # what main() builds: the default
    assert server.balance_dir == os.path.realpath(web_api.BALANCE_DIR)


def test_balance_serves_the_report_fresh_on_every_request(serve, exp03, monkeypatch):
    server = serve(FakeBackend(), balance_dir=exp03)
    status, headers, body = fetch(server, "/api/balance")
    assert status == 200 and body == REPORT
    assert headers["content-type"] == JSON and "content-disposition" not in headers
    assert headers["cache-control"] == "no-store" and headers["x-content-type-options"] == "nosniff"
    status, headers, body = fetch(server, "/api/balance", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(len(REPORT))
    assert headers["content-type"] == JSON and headers["cache-control"] == "no-store"
    for method in ("POST", "PUT", "DELETE", "OPTIONS"):
        status, headers, body = fetch(server, "/api/balance", method=method)
        assert status == 405 and headers["allow"] == "GET, HEAD", method
        _error(body)

    text = '{"summary":{"n":2}}'
    (exp03 / "report.json").write_text(text)                      # not cached: the new file is served
    assert fetch(server, "/api/balance?t=1")[2] == text.encode()
    monkeypatch.setattr(web_api, "MAX_BALANCE_BYTES", len(text) - 1)
    status, _, body = fetch(server, "/api/balance")
    assert status == 404 and b"summary" not in body
    _error(body)
    assert fetch(server, "/api/balance/trials.csv")[2] == TRIALS     # its own limit, untouched
    monkeypatch.setattr(web_api, "MAX_BALANCE_BYTES", len(text))
    assert fetch(server, "/api/balance")[0] == 200

    (exp03 / "report.json").unlink()
    status, headers, body = fetch(server, "/api/balance")
    assert status == 404 and headers["content-type"] == JSON and headers["cache-control"] == "no-store"
    assert "report.json" in _error(body) and str(exp03) not in _error(body)
    status, _, body = fetch(server, "/api/balance", method="HEAD")
    assert status == 404 and body == b""
    assert fetch(server, "/api/balance/trials.csv")[2] == TRIALS     # the other file stands alone
    assert not (exp03 / "report.json").exists()                     # nothing written


def test_balance_trials_are_a_utf8_csv_download(serve, exp03, monkeypatch):
    server = serve(FakeBackend(), balance_dir=exp03)
    status, headers, body = fetch(server, "/api/balance/trials.csv")
    assert status == 200 and body == TRIALS
    assert body.decode("utf-8").splitlines()[1:] == ["0,좌,1", "1,우,-1"]
    assert headers["content-type"] == CSV
    assert headers["content-disposition"] == 'attachment; filename="exp03-trials.csv"'
    assert headers["cache-control"] == "no-store" and headers["x-content-type-options"] == "nosniff"
    status, headers, body = fetch(server, "/api/balance/trials.csv", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(len(TRIALS))
    assert headers["content-type"] == CSV and headers["content-disposition"].startswith("attachment;")
    for method in ("POST", "PUT", "DELETE", "OPTIONS"):
        status, headers, body = fetch(server, "/api/balance/trials.csv", method=method)
        assert status == 405 and headers["allow"] == "GET, HEAD", method
        assert "content-disposition" not in headers
        _error(body)

    text = "seed,score\n0,1\n1,0\n"
    (exp03 / "trials.csv").write_text(text, encoding="utf-8")   # not cached: the new file is served
    assert fetch(server, "/api/balance/trials.csv?download=1")[2] == text.encode()
    monkeypatch.setattr(web_api, "MAX_BALANCE_TRIALS_BYTES", len(text) - 1)
    status, headers, body = fetch(server, "/api/balance/trials.csv")
    assert status == 404 and b"seed" not in body and "content-disposition" not in headers
    _error(body)
    assert fetch(server, "/api/balance")[2] == REPORT               # its own limit, untouched
    monkeypatch.setattr(web_api, "MAX_BALANCE_TRIALS_BYTES", len(text))
    assert fetch(server, "/api/balance/trials.csv")[0] == 200

    (exp03 / "trials.csv").unlink()
    status, headers, body = fetch(server, "/api/balance/trials.csv")
    assert status == 404 and headers["content-type"] == JSON and headers["cache-control"] == "no-store"
    assert "content-disposition" not in headers
    assert "trials.csv" in _error(body) and str(exp03) not in _error(body)
    status, _, body = fetch(server, "/api/balance/trials.csv", method="HEAD")
    assert status == 404 and body == b""
    assert fetch(server, "/api/balance")[2] == REPORT
    assert not (exp03 / "trials.csv").exists()                      # nothing written


@pytest.mark.parametrize("name, path", [("report.json", "/api/balance"),
                                        ("trials.csv", "/api/balance/trials.csv")])
@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory"])
def test_balance_serves_only_regular_files(serve, exp03, tmp_path, name, path, kind):
    (exp03 / name).unlink()
    if kind == "symlink":
        os.symlink(tmp_path / "outside.csv", exp03 / name)
    elif kind == "fifo":
        os.mkfifo(exp03 / name)
    else:
        (exp03 / name).mkdir()
    server = serve(FakeBackend(), balance_dir=exp03)
    status, headers, body = fetch(server, path)
    assert status == 404 and b"secret" not in body and "content-disposition" not in headers
    _error(body)


@pytest.mark.parametrize("path", [
    "/api/balance/", "/api/balance/report.json", "/api/balance/other.json", "/api/balance/other.csv",
    "/api/balance/trials.json", "/api/balance/report.csv", "/api/balance/trials",
    "/api/balance/TRIALS.csv", "/api/balance/Trials.csv", "/api/balance/trials.CSV",
    "/api/balance/trials.csv/", "/api/balance/trials.csv.", "/api/balance/trials%2Ecsv",
    "/api/balance/trials.csv%00", "/api/balance%2Ftrials.csv", "/api/balance/./trials.csv",
    "/api/balance//trials.csv", "/api/balance/../balance/trials.csv", "/api/balance/../../outside.csv",
    "/api/balance/..%2Foutside.csv", "/api/balance/results.json", "/api/balance/dashboard.json",
    "/api/Balance", "/api/BALANCE", "/api/balance.json", "/api/balances", "/api/balance%00",
    "/api/balance%2F", "/api/exp03", "/api/exp03/trials.csv", "/api/trials.csv",
    "/report.json", "/trials.csv", "/exp03/trials.csv", "/atlas/report.json", "/atlas/trials.csv",
])
def test_nothing_else_is_served_from_exp03(serve, exp03, path):
    server = serve(FakeBackend(), balance_dir=exp03)
    status, headers, body = fetch(server, path)
    assert status == 404, path
    assert b"secret" not in body and b"summary" not in body and b"seed," not in body
    assert "content-disposition" not in headers
    _error(body)


def test_balance_without_a_directory_answers_404(serve, tmp_path):
    for d in (tmp_path / "absent", None):
        server = serve(FakeBackend(), balance_dir=d)
        for path in ("/api/balance", "/api/balance/trials.csv"):
            status, headers, body = fetch(server, path)
            assert status == 404 and "content-disposition" not in headers, (d, path)
            _error(body)
            status, _, body = fetch(server, path, method="HEAD")
            assert status == 404 and body == b"", (d, path)


def test_balance_and_the_other_results_never_read_each_others_directory(serve, exp02, exp02r, exp03):
    server = serve(FakeBackend(), exp02_dir=exp02, restoration_dir=exp02r, balance_dir=exp03)
    assert fetch(server, "/api/balance")[2] == REPORT
    assert fetch(server, "/api/balance/trials.csv")[2] == TRIALS
    assert fetch(server, "/api/restoration")[2] == RESULTS
    assert json.loads(fetch(server, "/api/experiment2")[2]) == {"runs": [1]}

    server = serve(FakeBackend(), exp02_dir=exp02, restoration_dir=exp02r, balance_dir=None)
    for path in ("/api/balance", "/api/balance/trials.csv"):
        status, _, body = fetch(server, path)
        assert status == 404 and b"runs" not in body and b"payload" not in body, path   # no fallback
        _error(body)

    server = serve(FakeBackend(), exp02_dir=None, restoration_dir=None, balance_dir=exp03)
    for path in ("/api/experiment2", "/api/restoration"):
        status, _, body = fetch(server, path)
        assert status == 404 and b"secret" not in body, path       # exp03's decoys unseen
        _error(body)
    assert fetch(server, "/api/balance")[2] == REPORT


# ---------------------------------------------------------------- EXP-04 body
BODY = '{"frames": [[0, 1.5]], "note": "몸"}\n'.encode()                    # served byte for byte


@pytest.fixture
def exp04(tmp_path):
    d = tmp_path / "exp04"
    d.mkdir()
    (d / "body.json").write_bytes(BODY)
    # Decoys: the other routes' names, in the EXP-04 directory. (No case variants of
    # body.json: on a case-insensitive volume they would overwrite it.)
    for name in ("report.json", "trials.csv", "results.json", "dashboard.json", "atlas.json",
                 "other.json"):
        (d / name).write_text('"secret"')
    (tmp_path / "outside.json").write_text('"secret"')
    return d


def test_body_location_limit_and_default(serve):
    assert web_api.BODY_DIR == web_api.ROOT / "outputs" / "exp04"
    assert web_api.BODY_FILE == "body.json"
    assert web_api.MAX_BODY_BYTES == 48 * 1024 * 1024
    server = serve(FakeBackend())                                  # what main() builds: the default
    assert server.body_dir == os.path.realpath(web_api.BODY_DIR)


def test_body_serves_the_file_fresh_on_every_request(serve, exp04):
    server = serve(FakeBackend(), body_dir=exp04)
    status, headers, body = fetch(server, "/api/body")
    assert status == 200 and body == BODY and json.loads(body.decode("utf-8"))["note"] == "몸"
    assert headers["content-type"] == JSON and "content-disposition" not in headers
    assert headers["cache-control"] == "no-store" and headers["x-content-type-options"] == "nosniff"
    status, headers, body = fetch(server, "/api/body", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(len(BODY))
    assert headers["content-type"] == JSON and headers["cache-control"] == "no-store"
    for method in ("POST", "PUT", "DELETE", "OPTIONS"):
        status, headers, body = fetch(server, "/api/body", method=method)
        assert status == 405 and headers["allow"] == "GET, HEAD", method
        _error(body)
    assert (exp04 / "body.json").read_bytes() == BODY               # nothing written

    text = '{"frames":[[1,2.5]]}'
    (exp04 / "body.json").write_text(text)                        # not cached: the new file is served
    assert fetch(server, "/api/body?t=1")[2] == text.encode()
    assert fetch(server, "/api/body", method="HEAD")[1]["content-length"] == str(len(text))

    (exp04 / "body.json").unlink()
    status, headers, body = fetch(server, "/api/body")
    assert status == 404 and headers["content-type"] == JSON and headers["cache-control"] == "no-store"
    assert "body.json" in _error(body) and str(exp04) not in _error(body)
    status, _, body = fetch(server, "/api/body", method="HEAD")
    assert status == 404 and body == b""
    assert not (exp04 / "body.json").exists()                       # nothing written


def test_body_is_served_up_to_48_mib_and_refused_beyond(serve, exp04):
    server = serve(FakeBackend(), body_dir=exp04)
    limit = web_api.MAX_BODY_BYTES
    os.truncate(exp04 / "body.json", limit)                         # sparse: nothing large is written
    status, headers, body = fetch(server, "/api/body", method="HEAD")
    assert status == 200 and body == b"" and headers["content-length"] == str(limit)
    os.truncate(exp04 / "body.json", limit + 1)
    status, headers, body = fetch(server, "/api/body")
    assert status == 404 and headers["content-type"] == JSON
    _error(body)
    status, _, body = fetch(server, "/api/body", method="HEAD")
    assert status == 404 and body == b""


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory"])
def test_body_serves_only_a_regular_file(serve, exp04, tmp_path, kind):
    (exp04 / "body.json").unlink()
    if kind == "symlink":
        os.symlink(tmp_path / "outside.json", exp04 / "body.json")
    elif kind == "fifo":
        os.mkfifo(exp04 / "body.json")
    else:
        (exp04 / "body.json").mkdir()
    server = serve(FakeBackend(), body_dir=exp04)
    status, headers, body = fetch(server, "/api/body")
    assert status == 404 and headers["content-type"] == JSON and b"secret" not in body
    _error(body)


@pytest.mark.parametrize("path", [
    "/api/body/", "/api/body/body.json", "/api/body/other.json", "/api/body/report.json",
    "/api/body/.", "/api/body/..", "/api/body/../body", "/api/body//", "/api/body%2F",
    "/api/body%2Fbody.json", "/api/body%00", "/api/body%20", "/api/body;x", "/api/body.",
    "/api/body.json", "/api/bodies", "/api/bod", "/api/Body", "/api/BODY", "/api//body",
    "/api/./body", "/api/exp04", "/api/exp04/body.json", "/body.json", "/exp04/body.json",
    "/outputs/exp04/body.json", "/atlas/body.json",
])
def test_nothing_else_is_served_from_exp04(serve, exp04, path):
    server = serve(FakeBackend(), body_dir=exp04)
    status, _, body = fetch(server, path)
    assert status == 404, path
    assert b"secret" not in body and b"frames" not in body
    _error(body)


def test_body_without_a_directory_answers_404(serve, tmp_path):
    for d in (tmp_path / "absent", None):
        server = serve(FakeBackend(), body_dir=d)
        status, headers, body = fetch(server, "/api/body")
        assert status == 404 and headers["content-type"] == JSON, d
        _error(body)
        status, _, body = fetch(server, "/api/body", method="HEAD")
        assert status == 404 and body == b"", d


def test_body_and_the_other_results_never_read_each_others_directory(serve, exp02, exp02r, exp03,
                                                                       exp04):
    dirs = dict(exp02_dir=exp02, restoration_dir=exp02r, balance_dir=exp03)
    server = serve(FakeBackend(), body_dir=exp04, **dirs)
    assert fetch(server, "/api/body")[2] == BODY
    assert fetch(server, "/api/balance")[2] == REPORT
    assert fetch(server, "/api/balance/trials.csv")[2] == TRIALS
    assert fetch(server, "/api/restoration")[2] == RESULTS
    assert json.loads(fetch(server, "/api/experiment2")[2]) == {"runs": [1]}

    server = serve(FakeBackend(), body_dir=None, **dirs)
    status, _, body = fetch(server, "/api/body")
    assert status == 404 and b"secret" not in body and b"summary" not in body   # no fallback
    _error(body)
    assert fetch(server, "/api/balance")[2] == REPORT                # the other routes unchanged

    server = serve(FakeBackend(), exp02_dir=None, restoration_dir=None, balance_dir=None,
                   body_dir=exp04)
    for path in ("/api/experiment2", "/api/restoration", "/api/balance", "/api/balance/trials.csv"):
        status, _, body = fetch(server, path)
        assert status == 404 and b"secret" not in body, path       # exp04's decoys unseen
        _error(body)
    assert fetch(server, "/api/body")[2] == BODY


# ---------------------------------------------------------------- learning
# Out of id order on purpose: the table's order, not sorted order, is the feature order.
FEATURES = np.array([720575940600000011, 720575940600000003, 720575940600000007,
                     720575940600000005, 720575940600000002], dtype=np.int64)
TASKS = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], dtype=float)   # A, B at 50/100/150/200 Hz


def _spikes(counts, extra):
    """One row per spike for counts int[30, F], plus `extra` spikes per trial of a non-feature."""
    trial, fid = [], []
    for seed, row in enumerate(counts):
        for f, n in enumerate(row.tolist()):
            trial += [seed] * n
            fid += [int(FEATURES[f])] * n
        trial += [seed] * extra
        fid += [720575940699999999] * extra
    return pa.table({"trial": pa.array(trial, pa.int64()), "flywire_id": pa.array(fid, pa.int64())})


def _primal(z, y):
    """Ridge in primal form, independent of web_learning's dual form."""
    return np.linalg.solve(z.T @ z + web_learning.RIDGE * np.eye(z.shape[1]), z.T @ y)


@pytest.fixture
def exp01(tmp_path):
    """Synthetic recorded spikes at four rates and the weights.csv probe_readout would write."""
    rng = np.random.default_rng(0)
    root = tmp_path / "exp01"
    lam = np.arange(1, 5)[:, None, None] * rng.uniform(1, 4, FEATURES.size)
    counts = rng.poisson(lam, size=(4, 30, FEATURES.size))
    for r, hz in enumerate(web_learning.RATES):
        path = web_learning.spikes_path(root, hz)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_spikes(counts[r], extra=r + 1), path)
    x = counts[:, :20].reshape(80, -1).astype(float)
    mean, std = x.mean(axis=0), x.std(axis=0)
    w = _primal((x - mean) / std, np.repeat(TASKS, 20, axis=0))
    (root / "readout").mkdir()
    with (root / "readout" / "weights.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow([*web_learning.COLUMNS, "contribution_A_200_29", "contribution_B_200_29"])
        for row in zip(FEATURES.tolist(), mean.tolist(), std.tolist(), w[:, 0].tolist(),
                       w[:, 1].tolist(), strict=True):
            out.writerow([*row, 0.0, 0.0])
    return root, counts, mean, std


def test_learning_refits_on_growing_training_sets(exp01):
    root, counts, mean, std = exp01
    got = web_learning.compute(root)
    assert got["steps"] == [16, 32, 48, 64, 80]
    assert got["ids"] == [str(i) for i in FEATURES.tolist()]
    assert got["mean"] == mean.tolist() and got["std"] == std.tolist()   # fixed at every stage
    assert len(got["A"]) == len(got["B"]) == 5
    for k, a, b in zip((4, 8, 12, 16, 20), got["A"], got["B"], strict=True):
        z = (counts[:, :k].reshape(-1, FEATURES.size) - mean) / std
        w = _primal(z, np.repeat(TASKS, k, axis=0))
        np.testing.assert_allclose(np.array([a, b]).T, w, rtol=1e-8, atol=1e-12)
    assert json.loads(web_api._json_bytes(got)) == got


def test_learning_never_reads_the_held_out_seeds(exp01):
    root, counts, _, _ = exp01
    before = web_learning.compute(root)
    for r, hz in enumerate(web_learning.RATES):
        changed = counts[r].copy()
        changed[20:] = 50 + 3 * changed[20:]
        pq.write_table(_spikes(changed, extra=0), web_learning.spikes_path(root, hz))
    assert web_learning.compute(root) == before


def test_learning_refuses_a_table_it_cannot_reproduce(exp01):
    path = exp01[0] / "readout" / "weights.csv"
    rows = list(csv.reader(path.read_text().splitlines()))
    rows[1][3] = repr(float(rows[1][3]) + 1e-3)
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(web_learning.LearningUnavailable, match="weight_A/B"):
        web_learning.compute(exp01[0])


@pytest.mark.parametrize("victim", ["readout/weights.csv", "baseline/v630_real.parquet",
                                    "rate-check/v630_real_150.parquet"])
def test_learning_without_its_inputs_is_unavailable(exp01, victim):
    (exp01[0] / victim).unlink()
    with pytest.raises(web_learning.LearningUnavailable):
        web_learning.compute(exp01[0])


def test_learning_is_served_and_kept_in_memory(serve, exp01):
    root = exp01[0]
    server = serve(FakeBackend(), learning=web_learning.Learning(root))
    status, headers, body = fetch(server, "/api/learning")
    assert status == 200 and headers["content-type"] == "application/json; charset=utf-8"
    assert json.loads(body) == web_learning.compute(root)
    (root / "readout" / "weights.csv").unlink()     # inputs gone: the cached fit is still served
    assert fetch(server, "/api/learning")[2] == body
    assert fetch(server, "/api/learning", method="HEAD")[0] == 200
    status, headers, _ = fetch(server, "/api/learning", method="POST")
    assert status == 405 and headers["allow"] == "GET, HEAD"


def test_learning_without_inputs_answers_503(serve, tmp_path):
    server = serve(FakeBackend(), learning=web_learning.Learning(tmp_path / "absent"))
    status, _, body = fetch(server, "/api/learning")
    assert status == 503 and "weights.csv" in _error(body) and str(tmp_path) not in _error(body)


# ---------------------------------------------------------------- missing or wrong packs
def _manifest(path, obj):
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps(obj))


def test_missing_packs_answer_503(serve, tmp_path):
    backend = web_api.Backend(tmp_path / "pack" / "v630")
    server = serve(backend)
    assert json.loads(fetch(server, "/api/health")[2])["status"] == "starting"
    for q in ("", "mode=none", "mode=shuffled&shuffle=2"):
        status, _, body = fetch(server, f"/api/run?{q}")
        assert status == 503, q
        _error(body)
    health = json.loads(fetch(server, "/api/health")[2])
    assert health["ready"] is False and health["status"] == "unavailable"
    assert "v630" in health["error"] and str(tmp_path) not in health["error"]
    assert health["shuffledAvailable"] == []


def test_shuffled_packs_are_checked_against_the_real_one(serve, tmp_path):
    real = tmp_path / "pack" / "v630"
    _manifest(real, {"dataset": "x", "arrays": {"a": {"sha256": "1"}}})
    _manifest(tmp_path / "pack" / "v630-shuffled-seed0",
              {"shuffle": {"seed": 0}, "derived_from": {"arrays": {"a": "2"}}})
    _manifest(tmp_path / "pack" / "v630-shuffled-seed1",
              {"shuffle": {"seed": 0}, "derived_from": {"arrays": {"a": "1"}}})
    _manifest(tmp_path / "pack" / "v630-shuffled-seed2",
              {"shuffle": {"seed": 2}, "derived_from": {"arrays": {"a": "1"}}})
    server = serve(web_api.Backend(real))
    status, _, body = fetch(server, "/api/run?mode=shuffled&shuffle=0")
    assert status == 503 and "원본 팩에서 만든" in _error(body)
    status, _, body = fetch(server, "/api/run?mode=shuffled&shuffle=1")
    assert status == 503 and "시드" in _error(body)
    status, _, body = fetch(server, "/api/run?mode=shuffled&shuffle=2")   # no arrays to load
    assert status == 503 and "읽을 수 없습니다" in _error(body)
    health = json.loads(fetch(server, "/api/health")[2])
    assert health["shuffledAvailable"] == [0, 1, 2] and health["shuffledLoaded"] == []


def test_a_shuffled_pack_is_not_accepted_as_the_real_one(serve, tmp_path):
    real = tmp_path / "pack" / "v630"
    _manifest(real, {"shuffle": {"seed": 0}, "arrays": {}})
    server = serve(web_api.Backend(real))
    status, _, body = fetch(server, "/api/run")
    assert status == 503 and "재배선 팩" in _error(body)


# ---------------------------------------------------------------- with the packs (GPU, main thread)
needs_pack = pytest.mark.skipif(not (core.PACK_DIR / "manifest.json").is_file(),
                                reason="needs data/pack/v630")
SHUFFLED0 = core.PACK_DIR.with_name(f"{core.PACK_DIR.name}-shuffled-seed0")


@pytest.fixture(scope="module")
def backend():
    return web_api.Backend(core.PACK_DIR)


def _check(body, entry, silenced=None):
    """silenced: the pack index the run silenced, whose outgoing edges must be absent."""
    assert body["ticks"] == 10000 and body["dtMs"] == 0.1 and body["totalNeurons"] == 127400
    nodes = body["nodes"]
    assert all(isinstance(n["id"], str) for n in nodes)
    roles = Counter(n["role"] for n in nodes)
    assert roles["sugar"] == 21 and roles["mn9"] == 1

    index = {int(v): i for i, v in enumerate(entry.pack.neuron_ids)}
    shown = np.array([index[int(n["id"])] for n in nodes])
    assert (np.diff(shown) > 0).all()                                # pack index order

    ev = np.array(body["events"], dtype=np.int64).reshape(-1, 2)
    assert (np.diff(ev[:, 0]) >= 0).all() and ((ev[:, 0] >= 0) & (ev[:, 0] < 10000)).all()
    fired = set(np.unique(ev[:, 1]).tolist())
    others = {k for k, n in enumerate(nodes) if n["role"] == "other" and n["id"] != body.get("silenced")}
    assert others <= fired                                           # no idle "other" node

    pulses = np.array(body["pulses"], dtype=np.int64).reshape(-1, 2)
    assert all(nodes[k]["role"] == "sugar" for k in set(pulses[:, 1].tolist()))

    # The induced signed edges, recomputed independently from the CSR.
    rp, dst, cnt = entry.row_ptr, entry.destinations, entry.signed_counts
    where = {int(s): k for k, s in enumerate(shown)}
    expected = sorted((k, where[int(d)], int(c))
                      for k, s in enumerate(shown) if int(s) != silenced
                      for d, c in zip(dst[rp[s]:rp[s + 1]], cnt[rp[s]:rp[s + 1]], strict=True)
                      if int(d) in where)
    got = [tuple(e) for e in body["edges"]]
    assert sorted(got) == expected
    assert [e[:2] for e in got] == sorted(e[:2] for e in got)       # source, then target order
    return ev, pulses


@needs_pack
def test_real_default_run(backend):
    body = backend.run(web_api.parse_run_query(""))
    entry = backend._real
    assert (body["mode"], body["rate"], body["seed"], body["shuffle"]) == ("real", 100, 0, 0)
    assert body["dataset"] == "flywire-v630" and len(body["packHash"]) == 64
    assert body["lif"] == web_api.lif_constants()
    ev, pulses = _check(body, entry)
    assert len(ev) == 10401
    stim = core.make_stimulus_for(entry.pack, entry.sugar, 100.0, 10000, 0)
    assert len(pulses) == int(np.asarray(stim.draws).sum())
    # Every run starts from the initial state: the same arguments give the same answer.
    assert backend.run(web_api.parse_run_query("")) == body


@needs_pack
def test_silenced_run_blocks_outgoing_synapses_only_and_does_not_persist(backend):
    entry = backend._get(None)
    with pytest.raises(web_api.QueryError):           # not a FlyWire ID of the pack; no run
        backend.run(web_api.parse_run_query("silence=1"))
    k = int(entry.sugar[0])                           # a stimulated GRN: it fires, and has targets
    fid = str(int(entry.pack.neuron_ids[k]))
    body = backend.run(web_api.parse_run_query(f"silence={fid}"))
    assert body["silenced"] == fid
    ev, _ = _check(body, entry, silenced=k)          # edges = the CSR induced edges minus row k
    node = next(i for i, n in enumerate(body["nodes"]) if n["id"] == fid)
    assert body["nodes"][node]["role"] == "sugar"
    assert (ev[:, 1] == node).any()                   # it still spikes ...
    assert all(e[0] != node for e in body["edges"])   # ... but delivers nothing
    # The next run starts from scratch: the default answer, documented count and all.
    default = backend.run(web_api.parse_run_query(""))
    assert "silenced" not in default and len(default["events"]) == 10401
    assert body["events"] != default["events"]


@needs_pack
def test_no_stimulus_run_keeps_the_22_anchors(backend):
    body = backend.run(web_api.parse_run_query("mode=none&seed=3"))
    assert (body["mode"], body["rate"], body["shuffle"]) == ("none", 0, 0)
    assert body["events"] == [] and body["pulses"] == [] and len(body["nodes"]) == 22
    _check(body, backend._real)


@needs_pack
@pytest.mark.skipif(not (SHUFFLED0 / "manifest.json").is_file(), reason="needs v630-shuffled-seed0")
def test_shuffled_default_run(backend):
    body = backend.run(web_api.parse_run_query("mode=shuffled&shuffle=0"))
    assert (body["mode"], body["shuffle"]) == ("shuffled", 0)
    assert body["packHash"] != backend._real.pack_hash
    ev, _ = _check(body, backend._shuffled[0])
    assert len(ev) == 2569


# ---------------------------------------------------------------- with the recorded EXP-01 outputs
@pytest.mark.skipif(not all(p.is_file() for p in (
    web_learning.ROOT / "readout" / "weights.csv",
    *(web_learning.spikes_path(web_learning.ROOT, hz) for hz in web_learning.RATES))),
    reason="needs outputs/exp01 readout and recorded spikes")
def test_learning_from_the_recorded_experiment():
    got = web_learning.compute()   # raises unless the 80-trial stage reproduces weights.csv
    assert got["steps"] == [16, 32, 48, 64, 80] and len(got["ids"]) == 411
    assert len(got["A"]) == len(got["B"]) == 5
    assert all(len(w) == 411 for w in got["A"] + got["B"])
    assert len(got["mean"]) == len(got["std"]) == 411
