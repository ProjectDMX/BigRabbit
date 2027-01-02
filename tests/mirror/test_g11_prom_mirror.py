"""G11 mirror tests: the Prometheus /metrics export — exposition validity,
counter/gauge aggregation, escaping, the auth gate and the route wiring.

Stdlib only, no torch, no FastAPI: ``prometheus.py`` is dependency-free by
design and is loaded straight from its file; the ``/metrics`` route function in
``api_server.py`` (which sits behind the heavy module) is extracted with
``ast`` and run against mocks, so this runs anywhere python3 does:

    python3 tests/mirror/test_g11_prom_mirror.py   # exit 0 = all pass, 1 = a failure

Covered here:
  * the module stays stdlib-only (the promise that lets this test run bare)
  * exposition format validity: every line is a comment or a well-formed
    sample; every family declares HELP + TYPE before its samples; TYPE matches
    the counter/gauge/summary shapes; counters are ``_total``-suffixed;
    summary carries quantile + count samples; values are finite floats;
    label values are properly quoted and escaped (quotes, backslashes)
  * aggregation: the families are computed from the live trackers' shapes —
    outcome tallies, token counters, prefix-cache hit ratio, running/waiting
    queue depth, KV occupancy, host-tier bytes, engine relief events, uptime,
    latency summaries — and a missing reading exports no sample (no fabricated
    numbers, no empty families)
  * auth gating: open with no keys configured; Bearer / x-api-key precedence,
    case-insensitivity, constant-time matching incl. non-ASCII keys, the
    missing/invalid 401 decisions
  * the real route function: serves the exposition when open or authorized,
    401s otherwise; the key seam normalizes flags and falls back to the
    BIGRABBIT_API_KEY env convention
"""
import __future__
import ast
import asyncio
import importlib.util
import os
import re
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
PROM_REL = "python/bigrabbit/server/prometheus.py"
API_REL = "python/bigrabbit/server/api_server.py"

STDLIB = {"__future__", "hmac", "time", "dataclasses", "typing"}


def _load_prom():
    spec = importlib.util.spec_from_file_location("g11_prom", ROOT / PROM_REL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {PROM_REL}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec: 3.14's dataclasses resolves the module namespace
    # via sys.modules when processing the Family dataclass.
    sys.modules["g11_prom"] = module
    spec.loader.exec_module(module)
    return module


prom = _load_prom()


# ------------------------------------------------------------------ exposition parser (a strict reader)

SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^{}]*)\})? (\S+)$")
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_exposition(text: str) -> dict:
    """Parse one scrape; raise AssertionError on any format violation.
    Returns {name: {"help", "type", "samples": [(labels, value_str)], "line"}}."""
    families: dict[str, dict] = {}
    order: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        if line.startswith("# HELP "):
            parts = line[len("# HELP "):].split(" ", 1)
            assert len(parts) == 2 and parts[0] and parts[1], f"line {lineno}: malformed HELP"
            name, help_ = parts
            fam = families.setdefault(name, {"samples": []})
            assert "help" not in fam, f"line {lineno}: duplicate HELP for {name}"
            fam["help"] = help_
        elif line.startswith("# TYPE "):
            parts = line[len("# TYPE "):].split(" ", 1)
            assert len(parts) == 2 and parts[0] and parts[1], f"line {lineno}: malformed TYPE"
            name, kind = parts
            assert kind in ("counter", "gauge", "summary", "histogram"), \
                f"line {lineno}: unknown type {kind!r}"
            fam = families.setdefault(name, {"samples": []})
            assert "type" not in fam, f"line {lineno}: duplicate TYPE for {name}"
            fam["type"] = kind
        else:
            match = SAMPLE_RE.match(line)
            assert match, f"line {lineno}: not a comment or a sample: {line!r}"
            name, _, labels_src, value = match.groups()
            labels: dict[str, str] = {}
            if labels_src is not None:
                inside = [False] * len(labels_src)
                for lm in LABEL_RE.finditer(labels_src):
                    assert lm.group(1) not in labels, f"line {lineno}: duplicate label"
                    labels[lm.group(1)] = lm.group(2)
                    for i in range(lm.start(), lm.end()):
                        inside[i] = True
                rest = "".join(c for c, hit in zip(labels_src, inside) if not hit)
                assert not rest.strip(","), f"line {lineno}: stray label text {rest!r}"
            value_str = value
            try:
                value_float = float(value_str)
            except ValueError:
                raise AssertionError(f"line {lineno}: value {value_str!r} is not a number")
            assert value_float == value_float and value_float not in (
                float("inf"), float("-inf")), f"line {lineno}: non-finite value"
            if name not in families:
                families[name] = {"samples": []}
                order.append(name)
            families[name]["samples"].append((labels, value_str))
            families[name].setdefault("line", lineno)
    for name, fam in families.items():
        assert "help" in fam, f"family {name} has no HELP"
        assert "type" in fam, f"family {name} has no TYPE"
        assert fam["samples"], f"family {name} is empty (must be omitted)"
    # HELP/TYPE must precede the family's first sample: re-check by scan order
    decl_re = re.compile(r"^# (?:HELP|TYPE) ([^ ]+)")
    seen: set[str] = set()
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("# "):
            match = decl_re.match(line)
            assert match, f"malformed comment line: {line!r}"
            seen.add(match.group(1))
        else:
            name = SAMPLE_RE.match(line).group(1)
            assert name in seen, f"sample of {name} appears before its HELP/TYPE"
    return families


def test_module_is_stdlib_only():
    tree = ast.parse((ROOT / PROM_REL).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in STDLIB, f"non-stdlib import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in STDLIB, f"non-stdlib import {node.module}"


# ------------------------------------------------------------------ mock state + ring

def _state(**over):
    stats = dict(
        prompt_tokens_total=1000, completion_tokens_total=250,
        cached_prompt_tokens_total=400, running=2, active=5,
        kv_used_pages=10, kv_total_pages=100,
        recovery_events={"paused": 3, "restored": 2, "recompute": 1},
        prefix_cache={"host_used_bytes": 1 << 30, "host_budget_bytes": 4 << 30,
                      "host_evicted_bytes": 123,
                      "runtime": {"used_bytes": 5 << 30, "budget_bytes": 10 << 30}},
    )
    stats.update(over.pop("stats", {}))
    return SimpleNamespace(
        stats=SimpleNamespace(**stats),
        config=SimpleNamespace(served_model_name="test-model"),
        ready_at=None,
        **over,
    )


class _Ring:
    def __init__(self, outcomes=None, latencies=None):
        self._outcomes = outcomes if outcomes is not None else {
            "completed": 7, "successful": 5, "rejected": 1, "failed": 1, "cancelled": 0}
        self._latencies = latencies if latencies is not None else {
            "e2e_ms": {"count": 7, "mean": 12.3, "p50": 10, "p95": 30, "p99": 40},
            "ttft_ms": {"count": 0, "mean": 0, "p50": 0, "p95": 0, "p99": 0}}

    def request_outcomes(self):
        return dict(self._outcomes)

    def request_latencies(self):
        return dict(self._latencies)


def _families(fam_list):
    return {f.name: f for f in fam_list}


def test_exposition_format_is_valid():
    text = prom.render(prom.collect_metrics(_state(), _Ring()))
    families = parse_exposition(text)
    assert text.endswith("\n")
    # counters carry the _total suffix; every sample has the model_name label
    for name, fam in families.items():
        if fam["type"] == "counter":
            assert name.endswith("_total"), f"counter {name} lacks _total"
        for labels, _ in fam["samples"]:
            assert "model_name" in labels, f"{name}: no model_name label"
    # the summary family has quantile samples plus exactly one count sample
    summary = families["bigrabbit_request_duration_milliseconds"]
    quantiles = [labels.get("quantile") for labels, _ in summary["samples"]]
    assert quantiles.count(None) == 1, "summary needs exactly one count sample"
    for q in ("0.5", "0.95", "0.99"):
        assert q in quantiles


def test_aggregation_values():
    fams = _families(prom.collect_metrics(_state(), _Ring()))
    # outcome tallies: one family, one sample per outcome
    outcomes = {dict(labels)["outcome"]: value
                for labels, value in fams["bigrabbit_requests_total"].samples}
    assert outcomes == {"successful": 5, "rejected": 1, "failed": 1, "cancelled": 0}
    assert fams["bigrabbit_requests_completed_total"].samples[0][1] == 7
    # token counters and the prefix-cache pair
    assert fams["bigrabbit_prompt_tokens_total"].samples[0][1] == 1000
    assert fams["bigrabbit_generation_tokens_total"].samples[0][1] == 250
    assert fams["bigrabbit_prefix_cache_queries_total"].samples[0][1] == 1000
    assert fams["bigrabbit_prefix_cache_hits_total"].samples[0][1] == 400
    assert fams["bigrabbit_prefix_cache_hit_ratio"].samples[0][1] == 0.4
    # queue depth: waiting = active - running
    assert fams["bigrabbit_requests_running"].samples[0][1] == 2
    assert fams["bigrabbit_requests_waiting"].samples[0][1] == 3
    # KV occupancy + host tier + shared pool
    assert fams["bigrabbit_kv_cache_usage_perc"].samples[0][1] == 0.1
    assert fams["bigrabbit_host_kv_used_bytes"].samples[0][1] == 1 << 30
    assert fams["bigrabbit_host_kv_budget_bytes"].samples[0][1] == 4 << 30
    assert fams["bigrabbit_host_kv_evicted_bytes_total"].samples[0][1] == 123
    assert fams["bigrabbit_shared_pool_usage_perc"].samples[0][1] == 0.5
    # engine relief events
    assert fams["bigrabbit_engine_pause_events_total"].samples[0][1] == 3
    assert fams["bigrabbit_engine_restore_events_total"].samples[0][1] == 2
    assert fams["bigrabbit_engine_recompute_events_total"].samples[0][1] == 1
    # latency summaries: ttft window empty -> family absent; e2e present
    assert "bigrabbit_time_to_first_token_milliseconds" not in fams
    dur = fams["bigrabbit_request_duration_milliseconds"]
    values = {dict(labels).get("quantile"): value for labels, value in dur.samples}
    assert values == {"0.5": 10, "0.95": 30, "0.99": 40, None: 7}


def test_missing_readings_export_no_samples():
    # no KV totals (shared runtime), no prefix cache, no recovery events, no ring data
    state = _state()
    state.stats.kv_total_pages = 0
    state.stats.prefix_cache = None
    state.stats.recovery_events = {}
    state.stats.prompt_tokens_total = 0
    state.stats.cached_prompt_tokens_total = 0
    ring = _Ring(outcomes={}, latencies={})
    fams = _families(prom.collect_metrics(state, ring))
    for absent in ("bigrabbit_kv_cache_usage_perc", "bigrabbit_host_kv_used_bytes",
                   "bigrabbit_host_kv_budget_bytes", "bigrabbit_host_kv_evicted_bytes_total",
                   "bigrabbit_shared_pool_usage_perc", "bigrabbit_prefix_cache_hit_ratio",
                   "bigrabbit_requests_total", "bigrabbit_request_duration_milliseconds",
                   "bigrabbit_time_to_first_token_milliseconds"):
        assert absent not in fams, f"{absent} must not appear without data"
    # the render drops empty families and stays valid
    parse_exposition(prom.render([prom.Family("x", "gauge", "h", [((), None)])]))
    # tracker entirely absent (server still loading): no crash, request families still there
    state = _state()
    state.stats = None
    fams = _families(prom.collect_metrics(state, _Ring()))
    assert "bigrabbit_requests_total" in fams
    assert "bigrabbit_requests_running" not in fams
    # a broken ring exports nothing rather than failing the scrape
    class BadRing:
        def request_outcomes(self):
            raise RuntimeError("no ring")

        def request_latencies(self):
            raise RuntimeError("no ring")
    parse_exposition(prom.render(prom.collect_metrics(_state(), BadRing())))


def test_uptime_and_boolean_exclusion():
    import time as _time
    state = _state()
    state.ready_at = _time.monotonic() - 10
    fams = _families(prom.collect_metrics(state, _Ring()))
    assert 9 <= fams["bigrabbit_uptime_seconds"].samples[0][1] <= 11
    # bools and strings are not samples; NaN/Inf are not samples
    text = prom.render([
        prom.Family("b", "counter", "h", [((), True)]),
        prom.Family("s", "counter", "h", [((), "12")]),
        prom.Family("n", "gauge", "h", [((), float("nan"))]),
        prom.Family("i", "gauge", "h", [((), float("inf"))]),
    ])
    assert "# HELP" not in text and "# TYPE" not in text  # every family empty -> omitted
    assert text.strip() == ""


def test_escaping():
    state = _state()
    state.config.served_model_name = 'we"ird\\path\n'
    text = prom.render(prom.collect_metrics(state, _Ring()))
    parse_exposition(text)  # the parser must accept the escaped labels
    assert 'model_name="we\\"ird\\\\path\\n"' in text
    # HELP text escapes backslash and newline but keeps quotes literal
    text = prom.render([prom.Family("h_family", "gauge", 'a "quoted" \\ line\nbreak',
                                    [((), 1)])])
    assert "# HELP h_family a \"quoted\" \\\\ line\\nbreak" in text


def test_auth_gate():
    # no keys configured: open, byte-for-byte the old behaviour
    decision = prom.check_metrics_auth({}, ())
    assert decision.allow and decision.code == "disabled"
    assert prom.check_metrics_auth({}, None).allow
    assert prom.check_metrics_auth({}, ("", "  ")).code == "disabled"  # empty entries filtered
    # Bearer wins; x-api-key is the fallback; names/scheme case-insensitive
    assert prom.extract_api_key({"Authorization": "Bearer abc"}) == "abc"
    assert prom.extract_api_key({"authorization": "bearer abc"}) == "abc"
    assert prom.extract_api_key({"x-api-key": "abc"}) == "abc"
    assert prom.extract_api_key({"X-API-KEY": " abc "}) == "abc"
    assert prom.extract_api_key({"Authorization": "Bearer"}) is None  # bare scheme: absent
    assert prom.extract_api_key({"Authorization": "Basic abc"}) is None
    # precedence: when both are present, Authorization decides (a stale x-api-key
    # must not rescue a wrong Bearer value)
    assert prom.extract_api_key({"Authorization": "Bearer b", "x-api-key": "x"}) == "b"
    # decisions against configured keys
    assert prom.check_metrics_auth({"Authorization": "Bearer s3cret"}, ("s3cret",)).allow
    assert prom.check_metrics_auth({"x-api-key": "s3cret"}, ("other", "s3cret")).allow
    decision = prom.check_metrics_auth({}, ("s3cret",))
    assert not decision.allow and decision.code == "missing_key" and "Bearer" in decision.message
    decision = prom.check_metrics_auth({"Authorization": "Bearer wrong"}, ("s3cret",))
    assert not decision.allow and decision.code == "invalid_key"
    assert "s3cret" not in decision.message  # never reveal which keys exist
    # a key sent as UTF-8 bytes survives the latin-1 header round trip
    assert prom.check_metrics_auth({"Authorization": "Bearer clé"}, ("clé",)).allow
    # multi-key flags: commas split, entries stripped
    assert prom.check_metrics_auth({"x-api-key": "b"}, ("a, b ,c",)).allow


# ------------------------------------------------------------------ route wiring (ast-extracted)

def _extract(rel: str, name: str, async_ok=False):
    tree = ast.parse((ROOT / rel).read_text())
    kinds = (ast.AsyncFunctionDef, ast.FunctionDef) if async_ok else (ast.FunctionDef,)
    node = next((n for n in tree.body if isinstance(n, kinds) and n.name == name), None)
    if node is None:
        raise RuntimeError(f"{rel}: function {name!r} not found")
    node.decorator_list = []  # the route decorator needs the live app; test the body only
    mod = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {}
    # future-annotations (PEP 563) so annotations like ``request: Request`` are
    # stored lazily: on Python <=3.13 annotations are evaluated eagerly at def
    # time, which would NameError on names only injected into ns after exec
    # returns (Request is a test stub, injected by _run_route afterwards).
    exec(compile(mod, rel, "exec", flags=__future__.annotations.compiler_flag), ns)
    return ns, ns[name]


class _CapturedResponse:
    def __init__(self, body, media_type=None, status_code=None, headers=None, **_kw):
        self.body, self.media_type = body, media_type
        self.status_code, self.headers = status_code, headers


def _run_route(keys, headers_raw, state=None, ring=None):
    ns, route = _extract(API_REL, "metrics", async_ok=True)
    ns.update({
        "get_metrics_keys": lambda: tuple(keys),
        "prom_metrics": prom,
        "get_global_state": lambda: state if state is not None else _state(),
        "request_ring": ring if ring is not None else _Ring(),
        "JSONResponse": _CapturedResponse,
        "Response": _CapturedResponse,
        "Request": object,  # annotation never evaluated (future-annotations); intent stub
    })
    request = SimpleNamespace(headers=SimpleNamespace(raw=headers_raw))
    return asyncio.run(route(request))


def test_route_serves_exposition_when_open():
    resp = _run_route(keys=(), headers_raw=[])
    assert resp.status_code is None  # not an error response
    assert resp.media_type == prom.CONTENT_TYPE
    assert "# TYPE bigrabbit_requests_running gauge" in resp.body
    # scrapes are not generations: the middleware's path list never sees /metrics
    tree = ast.parse((ROOT / "python/bigrabbit/server/request_ring.py").read_text())
    paths = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", "") == "_GENERATION_PATHS" for t in n.targets))
    assert "/metrics" not in ast.literal_eval(paths.value)


def test_route_requires_key_when_configured():
    good = _run_route(keys=("s3cret",), headers_raw=[(b"authorization", b"Bearer s3cret")])
    assert "# TYPE bigrabbit_requests_running gauge" in good.body
    fallback = _run_route(keys=("s3cret",), headers_raw=[(b"x-api-key", b"s3cret")])
    assert "# TYPE bigrabbit_requests_running gauge" in fallback.body
    missing = _run_route(keys=("s3cret",), headers_raw=[])
    assert missing.status_code == 401
    assert missing.headers == {"WWW-Authenticate": "Bearer"}
    assert missing.body["error"]["code"] == "missing_key"
    wrong = _run_route(keys=("s3cret",), headers_raw=[(b"authorization", b"Bearer nope")])
    assert wrong.status_code == 401 and wrong.body["error"]["code"] == "invalid_key"


def test_key_seam_normalizes_and_falls_back_to_env():
    import typing
    # both functions in one namespace: the setter's `global _METRICS_KEYS`
    # writes the tuple the getter reads
    tree = ast.parse((ROOT / API_REL).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ("set_metrics_keys", "get_metrics_keys")]
    assert len(nodes) == 2
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    shared: dict = {"List": typing.List, "os": os, "_METRICS_KEYS": ()}
    exec(compile(mod, API_REL, "exec",
                 flags=__future__.annotations.compiler_flag), shared)
    os.environ.pop("BIGRABBIT_API_KEY", None)
    assert shared["get_metrics_keys"]() == ()
    set = shared["set_metrics_keys"]
    set("a, b ,c")
    assert shared["get_metrics_keys"]() == ("a", "b", "c")
    set(["x", "y,x"])  # list input, duplicate stripped
    assert shared["get_metrics_keys"]() == ("x", "y")
    # env convention when nothing registered
    set(())
    os.environ["BIGRABBIT_API_KEY"] = "env-key, env-key2"
    try:
        assert shared["get_metrics_keys"]() == ("env-key", "env-key2")
    finally:
        os.environ.pop("BIGRABBIT_API_KEY", None)


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
