"""G12 mirror tests: backend-failure classification (G-a), the structured 503 gate
payload and per-request retry hints (G-b), and load-progress visibility (G-c).

Stdlib only, no torch/fastapi: the two pure modules (server/failure_class.py,
server/supervisor.py) are loaded straight from their files, and the adapter
functions that carry the new logic (openai `_maintenance_gate`/`_error_body`,
anthropic `_anthropic_unavailable_response`, responses `_error_response`,
control_api `build_health`, generation `unavailable_reason`) are extracted with
``ast`` and run against a stub JSONResponse and the REAL constants resolved from
generation.py's source, so this runs anywhere python3 does, on any machine:

    python3 tests/mirror/test_g12_oom_mirror.py   # exit 0 = all pass, 1 = a failure

Covered here (the gap map behind each group is in report.md):
  * G-a classify_backend_failure: torch/MemoryError OOM texts -> "oom" (retryable,
    not poisoned); device-side assert -> its own class (poisoned, never retryable,
    and it wins over any OOM/CUDA wording); illegal access / cuBLAS -> "cuda_error"
    (poisoned); config errors -> "backend_error"; reason-less deaths -> "worker_exit".
    Concept reference: Strata's is_oom_error / is_gpu_fatal_error phrase classifiers.
  * G-b service_unavailable_payload: the one structured gate body (historical
    "error" prose kept, additive code/retryable/loading/failure fields) for every
    maintenance state; generation.unavailable_reason delegates to it so the prose
    and the payload can never drift (the historical strings are pinned exactly);
    the openai gate returns it verbatim; _error_body/_error_response add the
    per-request retry hint (inference_memory_exhausted retryable, backend_unavailable
    not); the anthropic gate keeps its envelope with additive siblings.
  * G-c LoadProgress tracks worker acks (drain_ready sets expected, counts ready);
    the loading payload / /health doc carry phase + byte progress + workers N/M.

Not mirror-able by design: the live ZMQ ack path (launch.py -> supervisor thread)
and the uvicorn route wiring need torch/fastapi; their shapes are pinned here at
the function level, and the integration README's forced-OOM procedure (report.md,
window verification) exercises them on a GPU box.
"""
import ast
import importlib.util
import queue
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec: on py3.14+ the dataclasses decorator resolves
    # cls.__module__ through sys.modules, and an unregistered module breaks it.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _function_node(rel: str, class_name: str | None, name: str):
    """The ast node of one function (of a class or of the module), without executing
    the module's heavy imports (same pattern as test_g05_hostkv_mirror.py)."""
    tree = ast.parse((ROOT / rel).read_text())
    scope = tree
    if class_name is not None:
        scope = next(n for n in ast.walk(tree)
                     if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next((n for n in ast.walk(scope)
                 if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        raise RuntimeError(f"{rel}: function {name!r} not found")
    return node


def _run_function(node, rel: str, ns: dict):
    """Exec one function node into ``ns`` (its globals) and return the function."""
    mod = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, rel, "exec"), ns)
    return ns[node.name]


def _resolve(node, env):
    """Resolve a simple constant expression (names / literals / tuple / dict) against
    ``env`` — enough for generation.py's wire constants without importing torch."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_resolve(e, env) for e in node.elts)
    if isinstance(node, ast.Dict):
        return {_resolve(k, env): _resolve(v, env) for k, v in zip(node.keys, node.values)}
    raise RuntimeError(f"unsupported constant node: {ast.dump(node)}")


fc = _load("g12_failure_class", "python/bigrabbit/server/failure_class.py")
sv = _load("g12_supervisor", "python/bigrabbit/server/supervisor.py")

# The real wire constants, resolved from generation.py's source (INFERENCE_MEMORY_
# EXHAUSTED's literal is pinned from message/tokenizer.py, which needs torch to import).
_gen_src = (ROOT / "python/bigrabbit/server/generation.py").read_text()
_tok_src = (ROOT / "python/bigrabbit/message/tokenizer.py").read_text()
assert 'INFERENCE_MEMORY_EXHAUSTED = "inference_memory_exhausted"' in _tok_src
_CONST_ENV = {"INFERENCE_MEMORY_EXHAUSTED": "inference_memory_exhausted"}
for _node in ast.parse(_gen_src).body:
    if (isinstance(_node, ast.Assign) and isinstance(_node.targets[0], ast.Name)
            and _node.targets[0].id in ("BACKEND_UNAVAILABLE", "SERVICE_UNAVAILABLE_CODES",
                                        "WIRE_RETRY_HINTS")):
        _CONST_ENV[_node.targets[0].id] = _resolve(_node.value, _CONST_ENV)
SERVICE_UNAVAILABLE_CODES = _CONST_ENV["SERVICE_UNAVAILABLE_CODES"]
WIRE_RETRY_HINTS = _CONST_ENV["WIRE_RETRY_HINTS"]
assert SERVICE_UNAVAILABLE_CODES == ("backend_unavailable", "inference_memory_exhausted")
assert WIRE_RETRY_HINTS == {"inference_memory_exhausted": True, "backend_unavailable": False}


class JSONResponse:
    """Stub for fastapi.responses.JSONResponse, capturing both call styles the
    adapters use (positional content / keyword content=...)."""

    def __init__(self, content=None, status_code=200, **kwargs):
        self.content = content
        self.status_code = status_code


def _state(**kw):
    base = {"maintenance_state": "serving", "fatal_error": None, "failure_record": None,
            "load_progress": None, "instance_id": "inst-1", "config": None}
    base.update(kw)
    return SimpleNamespace(**base)


# --------------------------------------------------------------------------- G-a: classification


def test_classify_oom_texts_are_retryable_and_unpoisoned():
    """Both shapes the #16 crash and the TVM FFI path produce: OOM is transient memory
    pressure — retryable (matches the per-request inference_memory_exhausted semantics
    from #17/#18) and it does not poison the CUDA context."""
    for text in (
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 128.00 MiB",
        "MemoryError: CUDA out of memory.",
        "RuntimeError: HIP out of memory",
        "MemoryError: cannot allocate 4096 bytes",
    ):
        rec = fc.classify_backend_failure(text)
        assert rec.category == fc.CATEGORY_OOM, (text, rec)
        assert rec.retryable is True, (text, rec)
        assert rec.context_poisoned is False, (text, rec)
        assert rec.message == text.partition("\n")[0]


def test_classify_device_assert_is_its_own_poisoned_class():
    """A device-side assert is NOT an OOM and NOT a generic CUDA error: the context is
    tainted, no retry of the same work can succeed (this is the #3-production-wave
    fault class the contributor's fleet saw)."""
    rec = fc.classify_backend_failure("RuntimeError: CUDA error: device-side assert triggered")
    assert rec.category == fc.CATEGORY_CUDA_DEVICE_ASSERT
    assert rec.retryable is False
    assert rec.context_poisoned is True


def test_classify_assert_wins_over_oom_and_cuda_wording():
    """Precedence pin: a message that contains both assert and OOM wording classifies
    as assert — the class whose recovery semantics differ most must not be lost."""
    rec = fc.classify_backend_failure(
        "RuntimeError: CUDA error: device-side assert triggered (out of memory check skipped)")
    assert rec.category == fc.CATEGORY_CUDA_DEVICE_ASSERT


def test_classify_other_cuda_faults_are_poisoned():
    for text in (
        "RuntimeError: CUDA error: an illegal memory access was encountered",
        "RuntimeError: cuBLAS execution failed",
        "RuntimeError: CUDA error: unspecified launch failure",
    ):
        rec = fc.classify_backend_failure(text)
        assert rec.category == fc.CATEGORY_CUDA_ERROR, (text, rec)
        assert rec.retryable is False and rec.context_poisoned is True, (text, rec)


def test_classify_plain_errors_and_reasonless_exits():
    rec = fc.classify_backend_failure("ValueError: unknown flag --nope")
    assert rec.category == fc.CATEGORY_BACKEND_ERROR
    assert rec.retryable is False and rec.context_poisoned is False
    for text in (None, "", "backend worker scheduler exited"):
        rec = fc.classify_backend_failure(text)
        assert rec.category == fc.CATEGORY_WORKER_EXIT, (text, rec)
        assert rec.retryable is False


def test_failure_record_log_shape_is_json_ready():
    rec = fc.classify_backend_failure("torch.OutOfMemoryError: CUDA out of memory")
    doc = rec.to_log_dict()
    assert doc["event"] == "backend_failure"
    assert doc["category"] == "oom" and doc["retryable"] is True
    assert doc["context_poisoned"] is False and doc["message"].startswith("torch.")


# ------------------------------------------------------------------- G-b: gate payload contract


def test_payload_is_none_while_serving():
    assert fc.service_unavailable_payload(_state()) is None


def test_loading_payload_carries_progress_and_retry_hint():
    """G-c through G-b: the gate 503 while loading is no longer a bare prose string —
    phase, byte percent and worker acks N/M ride along, and the hint says retry."""
    lp = sv.LoadProgress(desc="Loading weights (BRW)", done_bytes=512, total_bytes=1024,
                         ready=1, expected=2)
    payload = fc.service_unavailable_payload(_state(maintenance_state="loading", load_progress=lp))
    assert payload["error"] == "model is still loading"
    assert payload["code"] == fc.CODE_MODEL_LOADING
    assert payload["retryable"] is True
    loading = payload["loading"]
    assert loading["phase"] == "weights"
    assert loading["percent"] == 50.0
    assert (loading["workers_ready"], loading["workers_expected"]) == (1, 2)


def test_backend_failure_payload_uses_the_classification():
    oom_rec = fc.classify_backend_failure("torch.OutOfMemoryError: CUDA out of memory")
    assert_rec = fc.classify_backend_failure("RuntimeError: CUDA error: device-side assert triggered")
    p_oom = fc.service_unavailable_payload(_state(
        maintenance_state="failed", fatal_error=oom_rec.message, failure_record=oom_rec))
    assert p_oom["code"] == fc.CODE_BACKEND_FAILURE
    assert p_oom["retryable"] is True  # an OOM death: waiting for the restart may serve
    assert p_oom["failure"]["category"] == "oom"
    p_assert = fc.service_unavailable_payload(_state(
        maintenance_state="failed", fatal_error=assert_rec.message, failure_record=assert_rec))
    assert p_assert["retryable"] is False
    assert p_assert["failure"]["context_poisoned"] is True
    assert "restart required" in p_assert["error"]


def test_rebuilding_is_retryable_stopping_and_maintenance_failure_are_not():
    p = fc.service_unavailable_payload(_state(maintenance_state="rebuilding"))
    assert p["code"] == fc.CODE_CACHE_REBUILDING and p["retryable"] is True
    p = fc.service_unavailable_payload(_state(maintenance_state="stopping"))
    assert p["code"] == fc.CODE_SHUTTING_DOWN and p["retryable"] is False
    p = fc.service_unavailable_payload(_state(maintenance_state="failed"))
    assert p["code"] == fc.CODE_MAINTENANCE_FAILED and p["retryable"] is False


def test_unavailable_reason_delegates_without_drift():
    """generation.unavailable_reason (the pre-G12 prose API every adapter and the
    desktop relied on) now delegates to the payload builder: the historical strings
    are pinned exactly, and one source feeds both prose and structured body."""
    ns = {"service_unavailable_payload": fc.service_unavailable_payload, "Any": object}
    fn = _run_function(_function_node("python/bigrabbit/server/generation.py", None,
                                      "unavailable_reason"), "generation.py", ns)
    assert fn(_state()) is None
    assert fn(_state(maintenance_state="loading")) == "model is still loading"
    assert fn(_state(maintenance_state="rebuilding")) == \
        "server unavailable: cache rebuild in progress"
    assert fn(_state(maintenance_state="stopping")) == "server unavailable: shutting down"
    assert fn(_state(maintenance_state="failed")) == \
        "server unavailable: maintenance failed (restart required)"
    assert fn(_state(maintenance_state="failed",
                     fatal_error="RuntimeError: boom")) == \
        "server unavailable: RuntimeError: boom (restart required)"


def test_openai_gate_returns_the_structured_payload():
    ns = {"service_unavailable_payload": fc.service_unavailable_payload,
          "JSONResponse": JSONResponse, "Any": object}
    fn = _run_function(_function_node("python/bigrabbit/server/openai_api.py", None,
                                      "_maintenance_gate"), "openai_api.py", ns)
    assert fn(_state()) is None
    resp = fn(_state(maintenance_state="loading"))
    assert resp.status_code == 503
    assert resp.content["error"] == "model is still loading"  # historical key kept
    assert resp.content["code"] == fc.CODE_MODEL_LOADING and resp.content["retryable"] is True


def test_openai_error_body_retry_hint_matches_the_wire_codes():
    ns = {"SERVICE_UNAVAILABLE_CODES": SERVICE_UNAVAILABLE_CODES,
          "WIRE_RETRY_HINTS": WIRE_RETRY_HINTS}
    fn = _run_function(_function_node("python/bigrabbit/server/openai_api.py", None,
                                      "_error_body"), "openai_api.py", ns)
    body = fn("Insufficient GPU memory for inference.", "inference_memory_exhausted")
    assert body["error"]["type"] == "server_error"
    assert body["error"]["retryable"] is True
    body = fn("backend gone", "backend_unavailable")
    assert body["error"]["type"] == "server_error"
    assert body["error"]["retryable"] is False
    body = fn("bad prompt", None)
    assert body["error"]["type"] == "invalid_request_error"
    assert "retryable" not in body["error"]  # no hint where none applies


def test_anthropic_gate_keeps_its_envelope_with_additive_fields():
    ns = {"JSONResponse": JSONResponse}
    fn = _run_function(_function_node("python/bigrabbit/server/anthropic_api.py", None,
                                      "_anthropic_unavailable_response"), "anthropic_api.py", ns)
    lp = sv.LoadProgress(desc="Loading weights (BRW)", done_bytes=1, total_bytes=2,
                         ready=0, expected=2)
    payload = fc.service_unavailable_payload(
        _state(maintenance_state="loading", load_progress=lp))
    resp = fn(payload)
    assert resp.status_code == 503
    err = resp.content["error"]
    assert resp.content["type"] == "error"
    assert err["type"] == "overloaded_error" and err["message"] == "model is still loading"
    assert err["code"] == fc.CODE_MODEL_LOADING and err["retryable"] is True
    assert "loading" in err


def test_responses_error_response_merges_gate_and_wire_hints():
    ns = {"JSONResponse": JSONResponse, "SERVICE_UNAVAILABLE_CODES": SERVICE_UNAVAILABLE_CODES,
          "WIRE_RETRY_HINTS": WIRE_RETRY_HINTS}
    fn = _run_function(_function_node("python/bigrabbit/server/responses_api.py", None,
                                      "_error_response"), "responses_api.py", ns)
    resp = fn(503, "model is still loading", code=fc.CODE_MODEL_LOADING,
              extra={"retryable": True})
    assert resp.status_code == 503
    err = resp.content["error"]
    assert err["type"] == "server_error" and err["code"] == fc.CODE_MODEL_LOADING
    assert err["retryable"] is True
    resp = fn(400, "bad input", code="something_else")
    assert resp.status_code == 400 and "retryable" not in resp.content["error"]


def test_build_health_exposes_classification_and_worker_counts():
    ns = {"time": time, "Any": object}
    fn = _run_function(_function_node("python/bigrabbit/server/control_api.py", None,
                                      "build_health"), "control_api.py", ns)
    rec = fc.classify_backend_failure("RuntimeError: CUDA error: device-side assert triggered")
    doc = fn(_state(maintenance_state="failed", fatal_error=rec.message, failure_record=rec),
             "0.0.3")
    assert doc["status"] == "error"
    assert doc["failure"]["category"] == "cuda_device_assert"
    assert doc["failure"]["context_poisoned"] is True
    lp = sv.LoadProgress(desc="Loading experts", done_bytes=1, total_bytes=2, ready=0,
                         expected=2)
    doc = fn(_state(maintenance_state="loading", load_progress=lp), "0.0.3")
    assert doc["status"] == "loading"
    assert (doc["workers_ready"], doc["workers_expected"]) == (0, 2)
    # No record / no expectations -> no new keys (older consumers stay untouched).
    doc = fn(_state(maintenance_state="failed", fatal_error="x"), "0.0.3")
    assert "failure" not in doc
    doc = fn(_state(maintenance_state="loading"), "0.0.3")
    assert "workers_ready" not in doc


# ------------------------------------------------------- G-c: supervisor ack tracking + deaths


def test_drain_ready_tracks_worker_acks():
    """drain_ready now maintains LoadProgress.expected/ready, which is what the gate
    payload's workers N/M reads. Meta and progress acks do NOT count toward readiness
    (unchanged semantics)."""
    msgs = iter([("progress", "Loading weights (BRW)", 10, 100, None),
                 ("meta", {"kv_bytes_per_token": 4}),
                 ("progress", "Loading experts", 50, 100, None),
                 "Scheduler is ready",
                 "Tokenize server 0 is ready"])
    handle = sv.BackendHandle(
        ack_queue=None,
        processes=[SimpleNamespace(name="scheduler", is_alive=lambda: True),
                   SimpleNamespace(name="tokenizer", is_alive=lambda: True)],
        expected_acks=2,
    )
    progress = sv.LoadProgress()

    def get(timeout):
        try:
            return next(msgs)
        except StopIteration:
            raise queue.Empty

    sv.drain_ready(handle, progress, get=get, poll=0.01)
    assert progress.expected == 2
    assert progress.ready == 2
    assert progress.phase == "expert_banks"  # last progress bar wins


def test_drain_ready_reports_the_real_death_reason():
    """A worker pushing ("error", reason) before exiting still surfaces its real cause
    (unchanged from the pre-G12 supervisor; pinned so G-a's classifier input stays
    the same string format)."""
    msgs = iter([("error", "RuntimeError: CUDA error: device-side assert triggered")])

    def get(timeout):
        try:
            return next(msgs)
        except StopIteration:
            raise queue.Empty

    handle = sv.BackendHandle(ack_queue=None, processes=[], expected_acks=1)
    try:
        sv.drain_ready(handle, sv.LoadProgress(), get=get, poll=0.01)
    except sv.WorkerDied as exc:
        assert "device-side assert" in exc.message
        # ...and the classifier reads exactly that string format.
        assert fc.classify_backend_failure(exc.message).category == fc.CATEGORY_CUDA_DEVICE_ASSERT
    else:
        raise AssertionError("WorkerDied not raised")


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