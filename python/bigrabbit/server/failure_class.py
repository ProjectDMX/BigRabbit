"""Backend-failure classification and the structured "service unavailable" payload.

Two jobs, both pure (no torch, no fastapi — the mirror test loads this file directly):

1. ``classify_backend_failure`` turns the free-form reason a dying worker reports
   (``"torch.OutOfMemoryError: CUDA out of memory ..."`` from launch._report_worker_errors,
   or the supervisor's generic "backend worker X exited") into a stable failure class.
   OOM and device-side assert are *different fault classes*: an arena/allocator OOM is
   transient memory pressure (the per-request path already treats it as retryable —
   #17/#18), while a device-side assert or illegal memory access poisons the CUDA
   context of the whole worker and no retry of the same work will succeed. The phrase
   matching follows the concept of Strata's engine-error classifiers (is_oom_error /
   is_gpu_fatal_error) — reference only, written against BigRabbit's own shapes.

2. ``service_unavailable_payload`` builds the one structured body every adapter's 503
   gate returns: the historical ``{"error": <prose>}`` string stays (clients that parse
   it keep working) next to a machine-readable ``code``, a ``retryable`` hint, and —
   while loading — the phase / byte progress / worker-ack progress so clients back off
   on information instead of storm-retrying a bare 503.

No Prometheus endpoint here on purpose: the classification is a structured record
(log line + ``/health`` field + response payload), exportable later by whoever owns
metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------- #
# Stable failure categories (G-a). Machine-readable; do not rename without a
# major bump — /health, log records and 503 payloads all carry them.
# --------------------------------------------------------------------------- #
CATEGORY_OOM = "oom"
CATEGORY_CUDA_DEVICE_ASSERT = "cuda_device_assert"
CATEGORY_CUDA_ERROR = "cuda_error"
CATEGORY_BACKEND_ERROR = "backend_error"
CATEGORY_WORKER_EXIT = "worker_exit"

# Stable gate error codes (G-b). Distinct from the per-request wire codes
# (backend_unavailable / inference_memory_exhausted in bigrabbit.message):
# those classify a failed request, these classify why the server takes NO request.
CODE_MODEL_LOADING = "model_loading"
CODE_BACKEND_FAILURE = "backend_failure"
CODE_MAINTENANCE_FAILED = "maintenance_failed"
CODE_CACHE_REBUILDING = "cache_rebuilding"
CODE_SHUTTING_DOWN = "shutting_down"

# Lowered once; every phrase check below is against this.
_OOM_PHRASES = (
    "out of memory",
    "outofmemoryerror",
    "cudaerrormemoryallocation",
    "hiperroroutofmemory",
    "memoryallocationfailed",
    "cannot allocate",
    "not enough free vram",
    "memory allocation failed",
)
# Checked BEFORE the OOM phrases: a device-side assert message never contains an OOM
# phrase today, but the two classes must never compete — assert wins.
_ASSERT_PHRASES = (
    "device-side assert",
    "cuda assert",
    "assert triggered",
)
_CUDA_ERROR_PHRASES = (
    "illegal memory access",
    "cuda error",
    "cublas",
    "cudnn",
    "ctk assertion",
    "launch failure",
    "unspecified launch failure",
)


@dataclass(frozen=True)
class FailureRecord:
    """What we know about one backend death, in a form safe to log and ship."""

    category: str
    # True when retrying the same request (shape) may succeed: only genuine memory
    # pressure qualifies. A poisoned CUDA context does not recover by retrying.
    retryable: bool
    # True when the fault taints the worker's CUDA context (assert, illegal access):
    # the process must be replaced, not resumed.
    context_poisoned: bool
    # First line of the raw reason the worker/supervisor reported ("" when none).
    message: str

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "event": "backend_failure",
            "category": self.category,
            "retryable": self.retryable,
            "context_poisoned": self.context_poisoned,
            "message": self.message,
        }


def classify_backend_failure(reason: Optional[str]) -> FailureRecord:
    """Classify the text a backend death arrives as (``"<ExcType>: <message>"`` from
    launch._report_worker_errors, or a supervisor-generated string). Pure and total:
    None/empty input is a worker exit without a reported reason, not an error.

    Precedence: device-side assert > OOM > other CUDA fault > reason-less worker exit
    > generic backend error. Assert is checked first because it is the class whose
    recovery semantics differ most (context is poisoned; see module docstring), and OOM
    before generic CUDA because "CUDA out of memory" contains "cuda error"-adjacent
    wording."""
    text = str(reason or "")
    low = text.lower()
    first_line = text.strip().partition("\n")[0]
    if not low.strip():
        return FailureRecord(CATEGORY_WORKER_EXIT, False, False, first_line)
    if any(p in low for p in _ASSERT_PHRASES):
        return FailureRecord(CATEGORY_CUDA_DEVICE_ASSERT, False, True, first_line)
    if any(p in low for p in _OOM_PHRASES):
        # Retryable: memory pressure is transient. The per-request path already
        # rejects affected batches with a retryable code (inference_memory_exhausted);
        # a death *from* OOM (outside the covered forward paths) gets the same hint.
        return FailureRecord(CATEGORY_OOM, True, False, first_line)
    if any(p in low for p in _CUDA_ERROR_PHRASES):
        return FailureRecord(CATEGORY_CUDA_ERROR, False, True, first_line)
    # The supervisor's own liveness observations ("backend worker X exited",
    # "... exited during load") carry no exception text: the worker died without
    # reporting a reason, which is its own class — not a backend error.
    if low.endswith("exited") or "exited during load" in low:
        return FailureRecord(CATEGORY_WORKER_EXIT, False, False, first_line)
    return FailureRecord(CATEGORY_BACKEND_ERROR, False, False, first_line)


def loading_info(progress: Any) -> Dict[str, Any]:
    """The load progress snapshot a 503 / ``/health`` loading doc carries: phase slug,
    byte progress (when the size is known), and worker acks ready N/M. ``progress`` is
    a supervisor.LoadProgress (or anything duck-compatible); None yields {}."""
    if progress is None:
        return {}
    info: Dict[str, Any] = {"phase": getattr(progress, "phase", "other")}
    done = int(getattr(progress, "done_bytes", 0) or 0)
    total = int(getattr(progress, "total_bytes", 0) or 0)
    if total > 0:
        info["done_bytes"] = done
        info["total_bytes"] = total
        info["percent"] = round(100.0 * done / total, 1)
    label = getattr(progress, "desc", "") or ""
    if label:
        info["label"] = label
    ready = int(getattr(progress, "ready", 0) or 0)
    expected = int(getattr(progress, "expected", 0) or 0)
    if expected > 0:
        info["workers_ready"] = ready
        info["workers_expected"] = expected
    return info


def service_unavailable_payload(state: Any) -> Optional[Dict[str, Any]]:
    """The structured body for every "not taking requests right now" response, or None
    while the server serves. Messages match ``generation.unavailable_reason`` exactly
    (that function delegates here — one source of prose, three protocols of envelope).

    Additive by design: the historical ``error`` prose string stays at the top level so
    existing clients keep working; ``code`` / ``retryable`` / ``loading`` / ``failure``
    are new sibling fields."""
    mstate = getattr(state, "maintenance_state", "serving")
    if mstate == "serving":
        return None
    fatal = getattr(state, "fatal_error", None)
    record = getattr(state, "failure_record", None)
    payload: Dict[str, Any] = {}
    if mstate == "loading":
        code, message, retryable = CODE_MODEL_LOADING, "model is still loading", True
        info = loading_info(getattr(state, "load_progress", None))
        if info:
            payload["loading"] = info
    elif fatal:
        # A dead backend: say so, nothing will recover it in-process.
        code = CODE_BACKEND_FAILURE
        message = f"server unavailable: {fatal} (restart required)"
        retryable = bool(getattr(record, "retryable", False))
        if record is not None:
            payload["failure"] = record.to_log_dict()
    elif mstate == "failed":
        code, message, retryable = CODE_MAINTENANCE_FAILED, (
            "server unavailable: maintenance failed (restart required)"), False
    elif mstate == "stopping":
        code, message, retryable = CODE_SHUTTING_DOWN, "server unavailable: shutting down", False
    else:  # "rebuilding"
        code, message, retryable = CODE_CACHE_REBUILDING, (
            "server unavailable: cache rebuild in progress"), True
    payload["error"] = message
    payload["code"] = code
    payload["retryable"] = retryable
    return payload