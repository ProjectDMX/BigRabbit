from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from bigrabbit import __version__
from bigrabbit.core import SamplingParams
from bigrabbit.message import (
    AbortMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchFrontendMsg,
    CacheRebuildMsg,
    CacheRebuildReply,
    CacheStatusReply,
    TokenizeMsg,
    UserReply,
)
from bigrabbit.utils import (
    ZmqAsyncPullQueue,
    ZmqAsyncPushQueue,
    init_logger,
    load_generation_sampling,
)
from pydantic import BaseModel, ConfigDict

from .args import ServerArgs
from .anthropic_api import register_anthropic_routes
from .accounting import AdmissionClosedError, register_accounting_routes
from . import auth
from .control_api import register_control_routes, require_instance
from .tool_decisions import ToolDecisions
from .generation import BACKEND_UNAVAILABLE, unavailable_reason
from .openai_api import register_openai_routes
from . import request_ring
from .access_log_filter import install_polling_access_log_filter
from .request_logger import init as init_request_logging, log_request
from .responses_api import register_responses_routes
from .stats import StatsTracker

logger = init_logger(__name__, "FrontendAPI")

_GLOBAL_STATE = None
# Recommended sampling defaults from the checkpoint's generation_config.json, applied to
# request fields the caller left unspecified (sglang's sampling_defaults='model').
_MODEL_SAMPLING: Dict[str, Any] = {}
# Set on an orderly stop (uvicorn lifespan shutdown fired by SIGTERM/SIGINT, or the shell
# signal handler). The backend supervisor reads this so a worker exiting AS PART of that
# shutdown is treated as expected — no ERROR log, no "failed" latch. See run_backend_supervisor.
_SHUTTING_DOWN = threading.Event()
BACKEND_DEATH_EXIT_GRACE_S = 10.0
# The keys this process accepts (set by run_api_server from ServerArgs.api_keys
# before anything serves). Empty = auth disabled: the middleware below passes
# every request through, so the no-key default is byte-for-byte the old server.
_API_KEYS: tuple[str, ...] = ()


def get_global_state() -> FrontendManager:
    global _GLOBAL_STATE
    assert _GLOBAL_STATE is not None, "Global state is not initialized"
    return _GLOBAL_STATE


def set_api_keys(keys: object) -> None:
    """Record the configured keys (normalized). Called once, before serving."""
    global _API_KEYS
    _API_KEYS = auth.normalize_keys(keys)


def get_api_keys() -> tuple[str, ...]:
    return _API_KEYS


def _terminate_backend_workers(processes: List[Any]) -> None:
    """Best-effort, non-blocking teardown of the backend worker processes on an orderly stop.

    Called from the shutdown path AFTER ``_SHUTTING_DOWN`` is set, so the supervisor's liveness
    watch is guaranteed to observe the flag before it sees these deaths — the exits are then
    attributed to the stop, not misreported as a crash (the flag/death race, otherwise decided
    by OS signal-delivery order, is settled in our favor). Also ensures the non-daemon workers
    are actually torn down when an external stop signals only the main process.

    Never blocks (no join) and never raises: a worker already gone / an unqueryable handle is
    fine — this only nudges live ones toward exit."""
    for p in processes or []:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:  # noqa: BLE001 -- already-gone / unqueryable handle: nothing to do
            continue


def _exit_after_backend_death(server: uvicorn.Server, grace_s: float) -> threading.Timer:
    def _stop() -> None:
        if _SHUTTING_DOWN.is_set():
            return  # an external stop got here first
        logger.error("Backend worker is gone and cannot be restarted; stopping the API server")
        # An orderly uvicorn exit, not a signal: run_api_server then exits non-zero with the error.
        server.should_exit = True

    timer = threading.Timer(grace_s, _stop)
    timer.daemon = True
    timer.start()
    return timer


def _reap_backend_workers(processes: List[Any], timeout: float = 5.0) -> None:
    """Wait out a preceding ``_terminate_backend_workers`` and SIGKILL whatever is still
    standing. The API parent owns these multiprocessing children and must reap them before it
    returns; otherwise an external supervisor can observe the frontend exit while an orphaned
    scheduler still owns its CUDA context."""
    for p in processes or []:
        try:
            p.join(timeout=timeout)
            if p.is_alive():
                p.kill()
                p.join()
        except Exception:  # noqa: BLE001 -- already-gone / unqueryable handle: nothing to do
            continue


def _unwrap_msg(msg: BaseFrontendMsg) -> List[UserReply]:
    if isinstance(msg, BatchFrontendMsg):
        result = []
        for reply in msg.data:
            assert isinstance(reply, UserReply)
            result.append(reply)
        return result
    assert isinstance(msg, UserReply)
    return [msg]


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int
    ignore_eos: bool = False


@dataclass
class FrontendManager:
    config: ServerArgs
    send_tokenizer: ZmqAsyncPushQueue[BaseTokenizerMsg]
    recv_tokenizer: ZmqAsyncPullQueue[BaseFrontendMsg]
    uid_counter: int = 0
    initialized: bool = False
    ack_map: Dict[int, List[UserReply]] = field(default_factory=dict)
    event_map: Dict[int, asyncio.Event] = field(default_factory=dict)
    tool_decisions: ToolDecisions = field(default_factory=ToolDecisions)
    # Stable identity for this serve process. Generated before the backend is ready so every
    # /health state (loading/ok/error) and /v1/stats can identify the same engine generation.
    instance_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # Runtime cache-rebuild control plane (correlated by uuid request_id, separate from
    # the int-uid generation ack machinery).
    rebuild_futures: Dict[str, asyncio.Future] = field(default_factory=dict)
    # Lifecycle gate. Starts "loading" (uvicorn binds before weights finish; the three
    # API adapters 503 until this flips) -> "serving" once all workers ack ready ->
    # "rebuilding"/"failed" for runtime cache rebuilds.
    maintenance_state: str = "loading"
    last_rebuild: Dict[str, Any] | None = None
    load_progress: Any = None
    # Monotonic timestamp the server became ready; drives /health + /v1/stats uptime without
    # being affected by wall-clock adjustments.
    ready_at: float | None = None
    # Set when a backend worker dies (startup OR post-ready). /health reports status "error"
    # with this message; the API gate already blocks new work via maintenance_state="failed".
    fatal_error: str | None = None
    # Runtime metrics for /v1/stats: throughput sliding window + last-known kv/mamba/vram
    # snapshot, fed from every UserReply in listen().
    stats: Any = None
    # Optional backend metadata delivered once on the ack path at ready: per-unit cache VRAM
    # costs {"kv_bytes_per_token", "moe_bytes_per_expert", "mamba_bytes_per_slot"}. None until
    # the ("meta", …) ack arrives (or forever, on an engine build that doesn't emit one).
    unit_bytes: Dict[str, int] | None = None
    # Pool-budget baseline from the same ("meta", …) ack: free VRAM captured after the weights
    # loaded but BEFORE any cache pool (KV/MoE/GDN) was allocated (Engine._post_weights_free).
    # Constant for the engine's lifetime — the slider upper bounds derive from it directly,
    # so they don't drift with allocator caching or runtime allocations. 0 until meta arrives.
    free_vram_bytes: int = 0
    # Per-pool floor unit counts {"kv_tokens", "moe_experts", "mamba_slots"} the rebuild path
    # enforces, from the ("meta", …) ack. None until it arrives (older engine); limits fall back.
    cache_floors: Dict[str, int] | None = None
    # Actual pool sizes allocated at load {"num_pages", "page_size", "moe_cache_size",
    # "num_mamba_slots"}, from the same ack. Seeds geometry before the first generation reply
    # (the running snapshot channel) has anything. None until meta arrives.
    cache_pools: Dict[str, int] | None = None
    # GDN state storage by kind (compute_gdn_state_geometry): from the ack, then each rebuild.
    gdn_geometry: Dict[str, Any] | None = None
    dflash_geometry: Dict[str, Any] | None = None
    # Bound expert format and each TP rank's expert storage (Engine.expert_geometry).
    expert_geometry: Dict[str, Any] | None = None
    # one {index, name, uuid, total_bytes} per TP rank, from the same ack; /v1/stats gpus
    gpus: List[Dict[str, Any]] = field(default_factory=list)
    # one rank_status per TP rank, from the same ack, each TP1 rebuild, idle and wave open;
    # /v1/stats and /v1/cache/status ranks
    ranks: List[Dict[str, Any]] = field(default_factory=list)
    # Worker-resolved batching/SD settings from the ready ack (Engine.execution_status).
    execution: Dict[str, Any] | None = None
    safety: str | None = None  # Safety's delivery mode from the ("meta", …) ack
    # Backend worker Process handles (TP schedulers + tokenizer/detokenizer), captured from the
    # BackendHandle after start_backend(). The orderly-shutdown path (lifespan / shell signal
    # handler) tears these down itself, AFTER setting _SHUTTING_DOWN, so the supervisor observes
    # the shutdown flag before the ensuing deaths. See _terminate_backend_workers.
    backend_processes: List[Any] = field(default_factory=list)
    # Event loop the listener runs on, captured when the listener starts (_create_listener_once).
    # Lets a cross-thread caller — the supervisor thread's failure callback — marshal rebuild
    # future resolution back onto the loop (asyncio Futures are not thread-safe). None until the
    # first send_one starts the listener.
    _loop: Any = None
    # Frontend-side tokenizer for /v1/messages/count_tokens, built lazily on the first count
    # and cached for the process lifetime. It is the SAME TokenizeManager the engine's
    # tokenizer worker runs (chat template + generation prompt, DSV4/GGUF handling), so a
    # counted prompt tokenizes identically to a generated one. The engine's tokenizer lives in
    # another process — this is a deliberate second, read-only instance that keeps counting off
    # the generation path. The lock dedupes concurrent first builds.
    _frontend_tokenizer: Any = None
    _frontend_tokenizer_lock: Any = field(default_factory=threading.Lock)
    # One-shot guard for warm_frontend_tokenizer(); benign if two polls race it.
    _frontend_warm_started: bool = False

    def __post_init__(self) -> None:
        if self.stats is None:
            self.stats = StatsTracker()

    def frontend_tokenizer(self) -> Any:
        """Lazily build and cache the frontend-side tokenizer used by count_tokens (see the
        ``_frontend_tokenizer`` field). Called from a worker thread — never on the event loop."""
        with self._frontend_tokenizer_lock:
            if self._frontend_tokenizer is None:
                from bigrabbit.tokenizer.tokenize import TokenizeManager
                from bigrabbit.utils import load_tokenizer

                model_path = self.config.model_path
                settings = (getattr(self.config, "text_model_only", False), getattr(self.config, "mmproj", None))
                self._frontend_tokenizer = TokenizeManager(
                    load_tokenizer(model_path), model_path, *(settings if any(settings) else ()))
            return self._frontend_tokenizer

    def warm_frontend_tokenizer(self) -> None:
        """Build the frontend tokenizer and probe its thinking profile off-thread,
        once — /v1/cache/status polls call this so the gear picker self-populates
        without ever blocking the event loop on a tokenizer load."""
        if self._frontend_warm_started:
            return
        self._frontend_warm_started = True

        def _warm() -> None:
            try:
                self.frontend_tokenizer().thinking_profile()
            except Exception:  # noqa: BLE001 -- warmup only; real faults surface on use
                pass

        threading.Thread(target=_warm, daemon=True, name="frontend-tokenizer-warm").start()

    def new_user(self) -> int:
        if self.maintenance_state != "serving":
            raise AdmissionClosedError(
                f"server unavailable: engine is {self.maintenance_state}"
            )
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid] = []
        self.event_map[uid] = asyncio.Event()
        self.stats.on_new_user(uid, request_ring.current_request.get())
        return uid

    async def listen(self):
        while True:
            msg = await self.recv_tokenizer.get()
            if isinstance(msg, CacheRebuildReply):
                self._resolve_rebuild(msg)
                continue
            if isinstance(msg, CacheStatusReply):
                if msg.prefix_cache is not None:
                    self.stats.prefix_cache = msg.prefix_cache
                self.stats.observe_prefill(msg.prefill_tokens_delta)
                if msg.running_uids is not None:
                    self.stats.running_uids = set(msg.running_uids)
                if msg.speculative is not None:
                    self.stats.speculative.update(msg.speculative)
                if msg.cuda_graph is not None:
                    self.stats.cuda_graph = msg.cuda_graph
                if msg.gdn_replayssm is not None:
                    self.stats.gdn_replayssm = msg.gdn_replayssm
                if msg.scheduling is not None:
                    self.stats.scheduling = msg.scheduling
                if msg.ranks is not None:
                    self.ranks = msg.ranks
                if msg.engine is not None:
                    self.stats.observe_engine(msg.engine)
                if msg.gpu_mem_bytes:
                    self.stats.vram_bytes = msg.gpu_mem_bytes
                continue
            observed_at = time.monotonic()
            for msg in _unwrap_msg(msg):
                # Global accounting follows actual admitted/sampled work even after the HTTP
                # client disconnects and abort_user removes its ack queue. Delivery to a live
                # request remains gated below, but observation must happen first.
                if msg.error_code == "safety_halted":  # a failed generation, not a bad request
                    self.stats.on_failure(msg.uid)
                self.stats.observe(msg, observed_at)
                if msg.error:
                    self.tool_decisions.settle(msg.uid, halted=msg.error_code == "safety_halted")
                if msg.uid not in self.ack_map:
                    continue
                self.ack_map[msg.uid].append(msg)
                self.event_map[msg.uid].set()

    def _resolve_rebuild(self, msg: CacheRebuildReply) -> None:
        """Terminal transition for a rebuild: rebuilding -> serving | failed. This is the ONLY
        path that reopens the gate dispatch_rebuild latches to "rebuilding", so it must always
        land on a definite state — including for a reply that arrives after the HTTP wait timed
        out (its future is already gone) — so a rebuild can never wedge the server in
        "rebuilding" forever.

        Ordering matters. Wake any waiter and record the result first, then decide the gate:
          - A fatal worker death latched "failed" (the watchdog) OUTRANKS this reply. A reply
            that raced a crash (e.g. a buffered "ok") must not resurrect a dead engine to
            "serving" — a crashed backend cannot serve. Leave it latched.
          - Otherwise only a genuine destructive "failed" latches maintenance; "ok"/"busy"/
            "rejected"/"unsupported" all leave the prior cache intact, so the engine keeps
            serving."""
        self.cache_pools = pools = msg.pools
        self.last_rebuild = {
            "request_id": msg.request_id,
            "status": msg.status,
            "moe_cache_size": pools["moe_cache_size"],
            "num_pages": pools["num_pages"],
            "mamba_slots": pools["num_mamba_slots"],
            "num_swa_pages": pools["num_swa_pages"],
            "error": msg.error,
        }
        if msg.gdn_replayssm is not None:
            self.gdn_geometry = msg.gdn_replayssm
        if msg.dflash is not None:
            self.dflash_geometry = msg.dflash
        if msg.experts is not None:
            self.expert_geometry = msg.experts
        if msg.prefix_cache is not None:
            self.stats.prefix_cache = msg.prefix_cache
        if msg.execution is not None:
            self.execution = msg.execution
            self.stats.resources = None
        if msg.ranks is not None:
            self.ranks = msg.ranks
        fut = self.rebuild_futures.pop(msg.request_id, None)
        if fut is not None and not fut.done():
            fut.set_result(self.last_rebuild)
        if self.fatal_error is not None:
            # A dead backend stays failed regardless of any (possibly stale/buffered) reply.
            self.maintenance_state = "failed"
            return
        self.maintenance_state = "failed" if msg.status == "failed" else "serving"

    def fail_pending_rebuilds(self, message: str) -> None:
        """Resolve every in-flight rebuild waiter as failed. Called from the supervisor thread
        when a worker death latches a fatal error: no CacheRebuildReply will ever arrive, so a
        caller blocked in dispatch_rebuild's ``await`` would otherwise hang until its full
        timeout (up to 300s). Runs the resolution ON the event loop via call_soon_threadsafe —
        asyncio Futures are not thread-safe, and _resolve_rebuild only ever calls set_result
        from the loop thread (the listen() task), so we mirror that here from off-thread."""
        loop = self._loop
        if loop is None:
            return  # listener never started -> no futures could be pending
        result = {"status": "failed", "error": message}

        def _resolve_all() -> None:
            for request_id in list(self.rebuild_futures):
                fut = self.rebuild_futures.pop(request_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(dict(result))

        try:
            loop.call_soon_threadsafe(_resolve_all)
        except RuntimeError:
            # Loop already closed (shutdown racing the crash): nothing left to wake.
            pass

    def fail_pending_requests(self, message: str) -> None:
        """End every in-flight request with ``message``. A dead backend sends no more replies,
        so its streams and waits would hang, and the stop that follows waits on their
        connections. On the event loop, as fail_pending_rebuilds."""
        loop = self._loop
        if loop is None:
            return

        def _fail_all() -> None:
            for uid in self.stats.inflight_uids:
                self.stats.on_failure(uid)
                reply = UserReply(
                    uid=uid, incremental_output="", finished=True,
                    error=message, error_code=BACKEND_UNAVAILABLE,
                )
                self.stats.observe(reply)
                if uid in self.ack_map:
                    self.ack_map[uid].append(reply)
                    self.event_map[uid].set()

        try:
            loop.call_soon_threadsafe(_fail_all)
        except RuntimeError:
            pass  # loop already closed: nothing left to wake

    def _create_listener_once(self):
        if not self.initialized:
            self._loop = asyncio.get_running_loop()
            asyncio.create_task(self.listen())
            self.initialized = True

    async def send_one(self, msg: BaseTokenizerMsg):
        self._create_listener_once()
        await self.send_tokenizer.put(msg)

    async def check_admission(self, uid: int) -> None:
        """Leave a successful admission queued for streaming usage accounting."""
        from .generation import GenerationError

        await self.event_map[uid].wait()
        for ack in self.ack_map[uid]:
            if ack.error:
                self.ack_map.pop(uid)
                self.event_map.pop(uid)
                raise GenerationError(ack.error, ack.error_code)

    async def wait_for_ack(self, uid: int):
        event = self.event_map[uid]
        # finally, not a trailing statement: every consumer breaks out of its `async for` at
        # the terminal ack, leaving this generator suspended at the yield. Cleanup written
        # after the loop would then only run on paths nobody takes, leaking both maps once
        # per completed request. GeneratorExit runs the finally.
        try:
            while True:
                await event.wait()
                event.clear()

                pending = self.ack_map[uid]
                self.ack_map[uid] = []
                ack = None
                for ack in pending:
                    yield ack
                if ack and ack.finished:
                    break
        finally:
            self.ack_map.pop(uid, None)
            self.event_map.pop(uid, None)

    async def stream_generate(self, uid: int):
        async for ack in self.wait_for_ack(uid):
            if ack.incremental_output:
                # SSE: JSON-encode (so a newline inside a token can't break the frame)
                # and terminate every event with a blank line.
                yield f"data: {json.dumps({'text': ack.incremental_output}, ensure_ascii=False)}\n\n".encode()
            if ack.error:  # a failed request (e.g. a dead backend) must not end like a success
                yield f"data: {json.dumps({'error': ack.error}, ensure_ascii=False)}\n\n".encode()
                break
            if ack.finished:
                break
        yield b"data: [DONE]\n\n"
        logger.debug("Finished streaming response for user %s", uid)

    async def stream_with_cancellation(self, generator, uid: int):
        """A stream that did not run to its end leaves its request running: abort it. The
        response's own disconnect listener cancels the stream, or a stream left at a yield
        mid-send is only closed."""
        finished = False
        try:
            async for chunk in generator:
                yield chunk
            finished = True
        finally:
            if not finished:
                asyncio.create_task(self.abort_user(uid))

    @asynccontextmanager
    async def abort_on_disconnect(self, request: Request | None, uid: int):
        """Non-streaming: abort ``uid`` when its client hangs up while the reply is computed
        (nothing is written until then, and a prefill takes minutes). The wait ends through
        the error reply, so the route returns normally."""
        if request is None:
            yield
            return

        async def watch():
            # The body is read: what receive delivers next is the disconnect.
            while (await request.receive())["type"] != "http.disconnect":
                pass
            logger.info("Client disconnected for user %s", uid)
            asyncio.create_task(self.abort_user(uid))
            if uid in self.ack_map:
                self.ack_map[uid].append(UserReply(uid=uid, incremental_output="", finished=True,
                                                   error="client disconnected"))
                self.event_map[uid].set()

        watcher = asyncio.create_task(watch())
        try:
            yield
        finally:
            watcher.cancel()

    async def abort_user(self, uid: int):
        self.tool_decisions.settle(uid)
        await asyncio.sleep(0.1)
        if uid in self.ack_map:
            del self.ack_map[uid]
        if uid in self.event_map:
            del self.event_map[uid]
        self.stats.on_abort(uid)
        logger.warning("Aborting request for user %s", uid)
        await self.send_one(AbortMsg(uid=uid))

    def shutdown(self):
        self.send_tokenizer.stop()
        self.recv_tokenizer.stop()
        # Tear the workers down ourselves (best-effort). _SHUTTING_DOWN is already set by the
        # time shutdown() runs, so the supervisor attributes the ensuing deaths to the stop.
        _terminate_backend_workers(self.backend_processes)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    # Orderly shutdown (uvicorn traps SIGINT/SIGTERM and runs this on the way out). Flag it
    # BEFORE tearing anything down so the backend supervisor treats the workers' ensuing
    # exit as expected rather than a crash — no spurious ERROR / "failed" latch during stop.
    _SHUTTING_DOWN.set()
    global _GLOBAL_STATE
    if _GLOBAL_STATE is not None:
        _GLOBAL_STATE.shutdown()


def install_cors(app: FastAPI, origins_csv: str) -> None:
    """Attach CORS headers for browser/webview clients (e.g. the desktop app).

    No-op when the allow-list is empty; must run before the app starts serving."""
    origins = [o.strip() for o in origins_csv.split(",") if o.strip()]
    if not origins:
        return
    from starlette.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if "*" in origins else origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )


class ApiKeyAuthMiddleware:
    """401 every request to a protected path that presents no configured key.

    Pure ASGI (no BaseHTTPMiddleware): the decision itself lives in the
    dependency-free ``auth`` module, which the mirror test imports standalone.
    Installed inside CORS (a browser preflight carries no credentials and must
    stay answerable) and outside the request-metrics middleware (a rejected
    attempt should not consume a ring slot; uvicorn's access log still shows
    it). With no keys configured this is a pass-through, so the default server
    behaves exactly as before."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        keys = get_api_keys()
        if (
            scope["type"] != "http"
            or not keys
            or auth.is_public_path(scope.get("path", ""))
        ):
            await self.app(scope, receive, send)
            return
        # ASGI delivers header bytes; latin-1 round-trips them exactly, so the
        # auth module can recover the client's original bytes for comparison.
        headers = {
            name.decode("latin-1"): value.decode("latin-1")
            for name, value in scope.get("headers") or ()
        }
        decision = auth.check_auth(headers, keys)
        if not decision.ok:
            response = JSONResponse(
                auth.auth_error_body(decision),
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def install_api_key_auth(app: FastAPI) -> None:
    """Mount the API key gate. Must run before ``install_cors`` so CORS stays
    the outermost middleware (preflight handling); add_middleware puts the most
    recent entry outermost."""
    app.add_middleware(ApiKeyAuthMiddleware)


async def check_instance(request: Request) -> None:
    expected = request.headers.get("X-BigRabbit-Instance")
    if expected is not None:
        require_instance(get_global_state(), expected)


app = FastAPI(title="BigRabbit API Server", version=__version__, lifespan=lifespan,
              dependencies=[Depends(check_instance)])
register_openai_routes(app, get_global_state, lambda: _MODEL_SAMPLING)
register_anthropic_routes(app, get_global_state, lambda: _MODEL_SAMPLING)
register_responses_routes(app, get_global_state, lambda: _MODEL_SAMPLING)
register_control_routes(app, get_global_state, lambda: _MODEL_SAMPLING)
register_accounting_routes(app, get_global_state)


app.add_middleware(request_ring.RequestMetricsMiddleware, get_state=get_global_state)


class CacheRebuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    moe_cache_size: int | None = None
    runtime_cache_gib: float | None = None
    # Only "if_idle" (reject unless the scheduler is idle) is supported today. "drain" mode
    # is deferred (needs the drain-gate machinery); constraining the Literal makes an
    # unsupported value fail fast with a 422 at the API layer instead of a generic 503.
    mode: Literal["if_idle"] = "if_idle"
    timeout: float = 300.0


async def dispatch_rebuild(
    state: FrontendManager,
    *,
    moe_cache_size: int | None,
    runtime_cache_gib: float | None = None,
    mode: str = "if_idle",
    timeout: float = 300.0,
) -> Dict[str, Any]:
    """Send a cache-rebuild request to the scheduler and await its result, managing the
    maintenance gate. Returns the scheduler's result dict, or a synthesized
    ``{"status": "failed"|"timeout"}`` on dispatch error / timeout. Every caller reaches it
    through ``POST /v1/cache/rebuild`` (``br ctl cache``, the desktop panel, the shell's
    ``/cache``), which does the pre-flight maintenance_state checks (409/503 short-circuits)."""
    request_id = str(uuid.uuid4())
    fut = asyncio.get_running_loop().create_future()
    state.rebuild_futures[request_id] = fut
    state.maintenance_state = "rebuilding"
    try:
        await state.send_one(
            CacheRebuildMsg(
                request_id=request_id,
                moe_cache_size=moe_cache_size,
                runtime_cache_gib=runtime_cache_gib,
                mode=mode,
            )
        )
    except Exception as e:  # noqa: BLE001
        # The enqueue failed, so the scheduler never received the request and the engine is
        # untouched. Roll the gate back to serving (else a transient ZMQ error would latch
        # maintenance forever with no reply ever arriving to clear it) and surface the error.
        state.rebuild_futures.pop(request_id, None)
        state.maintenance_state = "serving"
        return {"status": "failed", "error": f"failed to dispatch rebuild: {e!r}"}
    try:
        return await asyncio.wait_for(fut, timeout=timeout)
    except asyncio.TimeoutError:
        # Do NOT reopen the maintenance gate here: the scheduler may still be mid-rebuild
        # (e.g. a slow CUDA-graph recapture) and the backend request was not cancelled.
        # Leave maintenance_state == "rebuilding" so new generation and new rebuilds stay
        # blocked; the eventual CacheRebuildReply flips it to serving/failed via
        # _resolve_rebuild. Drop the now-cancelled future so it does not linger.
        state.rebuild_futures.pop(request_id, None)
        return {"status": "timeout", "request_id": request_id}


@app.post("/v1/cache/rebuild")
async def cache_rebuild(req: CacheRebuildRequest):
    """Resize the shared cache budget or explicit expert slots. Blocks until the scheduler reports a result
    (or timeout). New generation is gated (503) while a rebuild is in flight."""
    state = get_global_state()
    if state.maintenance_state == "loading":
        return JSONResponse(
            {"status": "loading", "error": "model is still loading; cannot rebuild cache yet"},
            status_code=503,
        )
    if state.maintenance_state == "failed":
        return JSONResponse(
            {"status": "failed", "error": "server latched in maintenance; restart required"},
            status_code=503,
        )
    if state.maintenance_state == "rebuilding":
        return JSONResponse(
            {"status": "busy", "error": "a cache rebuild is already in progress"},
            status_code=409,
        )
    if state.maintenance_state == "stopping":
        return JSONResponse(
            {"status": "busy", "error": "engine stop is in progress"},
            status_code=409,
        )
    if state.config.tp_info.size > 1:
        # Refuse here, not in the scheduler: dispatch_rebuild closes admission until the
        # scheduler replies, which would 503 new generation for a rebuild that never runs.
        return JSONResponse(
            {"status": "unsupported", "error": "runtime rebuild unsupported under TP > 1"},
            status_code=503,
        )
    result = await dispatch_rebuild(
        state,
        moe_cache_size=req.moe_cache_size,
        runtime_cache_gib=req.runtime_cache_gib,
        mode=req.mode,
        timeout=req.timeout,
    )
    if result["status"] == "timeout":
        return JSONResponse(result, status_code=504)
    return JSONResponse(result, status_code=200 if result["status"] == "ok" else 503)


def _cache_limits(geo: dict, unit_bytes: dict, pool_budget: int, floors: dict) -> dict:
    """Estimated bounds for a fixed-size expert cache that can be resized while idle."""
    floor = int(floors.get("moe_experts") or 0)
    if not floor:
        return {}
    draft = geo.get("dflash") or {}
    available = pool_budget - sum(int(draft.get(key) or 0) for key in
                                  ("context_bytes", "metadata_bytes", "workspace_bytes"))
    unit = unit_bytes["moe_per_expert"]
    slots = max(0, available) // unit if unit > 0 else 0
    return {"moe_experts": {"min": floor, "max": min(slots, geo["num_experts"] * geo["num_moe_layers"])}}


def _reasoning_geometry(state: Any) -> dict | None:
    """The ``geometry.reasoning`` block, from the frontend tokenizer's probed
    thinking profile. Peeks rather than builds: a cold tokenizer only kicks the
    warmup thread (the profile itself is a handful of microsecond renders once
    the tokenizer exists, safe to run inline)."""
    manager = getattr(state, "_frontend_tokenizer", None)
    if manager is None:
        state.warm_frontend_tokenizer()
        return None
    from .model_meta import derive_think_gears

    profile = manager.thinking_profile()
    derived = derive_think_gears(
        profile,
        parser_configured=bool(getattr(state.config, "reasoning_parser", None)),
    )
    if derived is None:
        return None
    gears, default, kwargs = derived
    reasoning = {"gears": list(gears), "default": default, "kwargs": kwargs}
    if profile.efforts.budget is not None:
        reasoning["effort_budget"] = profile.efforts.budget.public()
    return reasoning


def cache_geometry(state: Any) -> dict:
    """The running pools, refreshed at readiness and whenever a rebuild finishes."""
    from .model_meta import moe_cache_size as configured_moe_cache_size

    config = state.config
    pools = getattr(state, "cache_pools", None) or {}
    page_size = int(pools.get("page_size") or getattr(config, "page_size", 1) or 1)
    moe_cache_size = pools.get("moe_cache_size")
    if moe_cache_size is None:
        moe_cache_size = configured_moe_cache_size(config)
    try:
        model_config = config.model_config
        num_experts = int(getattr(model_config, "num_experts", 0) or 0)
        num_moe_layers = int(getattr(model_config, "num_moe_layers", 0) or 0)
    except Exception:
        num_experts = 0
        num_moe_layers = 0
    # Per-unit VRAM costs from the backend's ("meta", …) ack (compute_cache_unit_bytes). All 0
    # when the meta never arrived (older engine build / still loading) or a dummy config is in
    # play; same defensive guard as num_experts so a missing/odd unit_bytes can't 500 the poll.
    try:
        ub = getattr(state, "unit_bytes", None) or {}
        unit_bytes = {
            "kv_per_token": int(ub.get("kv_bytes_per_token", 0) or 0),
            "moe_per_expert": int(ub.get("moe_bytes_per_expert", 0) or 0),
            "mamba_per_slot": int(ub.get("mamba_bytes_per_slot", 0) or 0),
            "swa_per_token": int(ub.get("swa_bytes_per_token", 0) or 0),
        }
    except Exception:
        unit_bytes = {"kv_per_token": 0, "moe_per_expert": 0, "mamba_per_slot": 0, "swa_per_token": 0}
    # Thinking control: the gears a client can offer and the chat_template_kwargs
    # each selects, derived from the checkpoint's own probed template (no
    # per-family registry). None until the frontend tokenizer is warm — the
    # first status poll kicks the warmup thread and later polls see the gears,
    # so the picker self-populates without ever blocking this route.
    try:
        reasoning = _reasoning_geometry(state)
    except Exception:
        reasoning = None
    geo = {
        "num_pages": 0,
        "page_size": page_size,
        "moe_cache_size": moe_cache_size,
        "num_mamba_slots": 0,
        "num_experts": num_experts,
        "num_moe_layers": num_moe_layers,
        # Eviction policy of the MoE slot cache ("lru"). Reported so a client can label the
        # pool without having to know how the server was started.
        "moe_cache_policy": getattr(config, "moe_cache_policy", None),
        "unit_bytes": unit_bytes,
        "swa_page_size": int(pools.get("swa_page_size", 0) or 0),
        "num_swa_pages": 0,
        # Engine's exact total cache VRAM budget (all pools), from the ("meta", …) ack. 0 when
        # unknown (pre-budget engine) — the desktop then reverse-derives it from the limits.
        "cache_budget_bytes": int(getattr(state, "cache_budget_bytes", 0) or 0),
        "reasoning": reasoning,
        "gdn_replayssm": getattr(state, "gdn_geometry", None),
        "dflash": getattr(state, "dflash_geometry", None),
        "experts": getattr(state, "expert_geometry", None),
    }
    # Per-pool slider bounds, sized against the cache budget the rebuild fit-check actually
    # enforces — NOT the raw post-weights free VRAM, which is larger by the (1-memory_ratio)
    # graph/activation headroom and would offer slider room every rebuild rejects. Both come
    # from the ("meta", …) ack and are constant for the engine's lifetime; the free-VRAM value
    # stays the fallback for an ack without a budget. 0 -> limits report 0 max and the desktop
    # keeps its own bounds.
    pool_budget = int(getattr(state, "cache_budget_bytes", 0) or 0) or int(
        getattr(state, "free_vram_bytes", 0) or 0
    )
    floors = getattr(state, "cache_floors", None) or {}
    # The drafter geometry is a load-time snapshot; free window slots come from the live ledger.
    window = (state.stats.prefix_cache or {}).get("window_slots")
    if window and "window_free_slots" in (geo["dflash"] or {}):
        geo["dflash"] = {**geo["dflash"], "window_free_slots": window["free"]}
    geo["limits"] = _cache_limits(geo, unit_bytes, pool_budget, floors)
    runtime = (state.stats.prefix_cache or {}).get("runtime")
    if runtime is not None:  # a shared runtime: page and slot counts are only address space
        geo.update(runtime_cache_bytes=runtime["budget_bytes"],
                   address_pages=int(pools.get("address_pages", 0)),
                   address_mamba_slots=int(pools.get("address_mamba_slots", 0)))
    return geo


@app.get("/v1/safety/tool-calls/{tool_call_id}")
async def tool_decision(tool_call_id: str):
    return await get_global_state().tool_decisions.lookup(tool_call_id)


@app.post("/v1/safety/tool-calls/{tool_call_id}/reject")
async def reject_tool_call(tool_call_id: str):
    return await get_global_state().tool_decisions.reject(tool_call_id)


@app.get("/v1/safety/responses/{response_id}")
async def reply_decision(response_id: str):
    return get_global_state().tool_decisions.response(response_id)


@app.get("/v1/safety/notices")
async def reply_notices(session_id: str):
    return {"notices": get_global_state().tool_decisions.notices(session_id)}


@app.get("/v1/cache/status")
async def cache_status():
    state = get_global_state()
    return {
        "state": state.maintenance_state,
        "last_rebuild": state.last_rebuild,
        "geometry": cache_geometry(state),
        "prefix_cache": state.stats.prefix_cache,
        "ranks": state.ranks,
    }


@app.post("/generate")
async def generate(req: GenerateRequest, request: Request):
    logger.debug("Received generate request %s", req)
    log_request("/generate", req, request)
    state = get_global_state()
    detail = unavailable_reason(state)
    if detail is not None:
        return JSONResponse({"error": detail}, status_code=503)
    if req.max_tokens < 1:
        return JSONResponse({"error": f"max_tokens must be at least 1, got {req.max_tokens}"}, status_code=400)
    uid = state.new_user()
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=req.prompt,
            sampling_params=SamplingParams(
                ignore_eos=req.ignore_eos,
                max_tokens=req.max_tokens,
            ),
        )
    )

    return StreamingResponse(
        state.stream_with_cancellation(state.stream_generate(uid), uid),
        media_type="text/event-stream",
    )


def _install_shell_stop_handlers() -> None:
    """Shell mode runs uvicorn off the main thread, where its own signal capture is a no-op, so
    an external stop would kill this process and orphan the non-daemon backend workers. Flag the
    orderly stop FIRST -- so the supervisor attributes the ensuing worker exits to the stop
    instead of reporting a crash -- terminate them, then chain to whatever handler was there
    before (SIG_DFL restored and re-raised when it isn't callable, so the signal still stops us).

    SIGHUP is handled for the same reason as SIGTERM, and it matters more here: the workers run
    outside our process group in shell mode (see launch.py:_detach_process_group), so a closed
    terminal no longer reaches them on its own and this handler is what tears them down.

    SIGINT is deliberately left alone: the shell binds it, per turn, to "cancel this turn"."""
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}

    def _flag_shutdown(signum, frame) -> None:
        _SHUTTING_DOWN.set()
        _terminate_backend_workers(_GLOBAL_STATE.backend_processes)
        prev = previous.get(signum)
        if callable(prev):
            prev(signum, frame)
        else:
            signal.signal(signum, prev if prev is not None else signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    for sig in previous:
        signal.signal(sig, _flag_shutdown)


def _serve_and_run_shell(host: str, port: int) -> None:
    """Shell mode: serve the API here, and attach the terminal client to it over the loopback.

    The shell is an ordinary API client (see ``bigrabbit.shell``), so shell mode is just
    ``br serve`` plus that client -- one generation path for every caller, none of it
    shell-private. uvicorn owns the HTTP surface on a worker thread and, through its lifespan,
    the orderly shutdown that flags ``_SHUTTING_DOWN`` before the workers exit; the main thread
    belongs to the TUI. Access logging is off because those lines would land in the middle of
    the chat as it streams -- ``/v1/requests`` still records every request for ``br ctl``.

    Signals: uvicorn's capture is a no-op off the main thread, so ^C stays with the shell, which
    binds it to "cancel this turn". That only works because the engine workers leave our process
    group in shell mode (launch.py:_detach_process_group) -- otherwise the terminal would deliver
    that same ^C to them and the shell would go on chatting with a dead engine. In exchange, the
    stop signals they no longer receive are relayed by _install_shell_stop_handlers below."""
    from bigrabbit.cli.launch import resolve_server_url
    from bigrabbit.shell.tui import run_shell

    # Resolved before anything is started, so a bad address fails while there is still nothing
    # to tear down. 0.0.0.0/:: are bind addresses, not destinations; resolve_server_url maps
    # them to loopback. An IPv6 bind host has to be bracketed before it can go into a URL.
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    origin = resolve_server_url(f"http://{netloc}").origin
    # The shell in this process is an ordinary API client: hand it the first configured key,
    # so `br shell --model ... --api-key ...` authenticates itself (ShellClient falls back
    # to the environment's key, then the placeholder, when no key was configured).
    api_keys = get_api_keys()

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, access_log=False))
    thread = threading.Thread(target=server.run, name="bigrabbit-uvicorn", daemon=True)
    thread.start()
    _install_shell_stop_handlers()
    try:
        # The engine is still loading here (uvicorn binds first, by design): the client waits on
        # /health and echoes the same load progress the desktop app polls for. A ^C during that
        # wait is a stop, not a crash -- exit through the teardown below, not a traceback.
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(run_shell(origin, connect_grace=30.0,
                                  api_key=api_keys[0] if api_keys else None))
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        # Belt and braces: if uvicorn's lifespan shutdown did not run (thread wedged), flag the
        # stop and tear the workers down here so nothing outlives the shell.
        _SHUTTING_DOWN.set()
        _terminate_backend_workers(_GLOBAL_STATE.backend_processes)
        _reap_backend_workers(_GLOBAL_STATE.backend_processes)


def run_api_server(config: ServerArgs, start_backend: Callable[[], "Any"], run_shell: bool) -> None:
    """
    Run the frontend API server (FastAPI + uvicorn) and wire it to the tokenizer process via ZMQ.

    Args:
        config: Server configuration (host/port, ZMQ IPC addresses, etc).
        start_backend: Callback that launches the backend worker processes (TP schedulers +
            tokenizer/detokenizer).
        run_shell: If True, also attach the interactive terminal shell to the served API.
    """

    global _GLOBAL_STATE, _MODEL_SAMPLING

    if config.sampling_defaults == "model" and not config.use_dummy_weight:
        _MODEL_SAMPLING = load_generation_sampling(config.model_path)
    # Always surface the effective default sampling (model-recommended where available,
    # else framework defaults), since unspecified request fields resolve to these.
    logger.info(
        "Default sampling config (source=%s): temperature=%s, top_k=%s, top_p=%s",
        "model" if _MODEL_SAMPLING else "framework",
        _MODEL_SAMPLING.get("temperature", 0.0),
        _MODEL_SAMPLING.get("top_k", -1),
        _MODEL_SAMPLING.get("top_p", 1.0),
    )

    if run_shell:
        assert not config.use_dummy_weight, "Shell mode does not support dummy weights."

    host = config.server_host
    port = config.server_port

    # API key auth: record the keys, then announce what they do (never the
    # keys themselves) — or warn once, plainly, that a keyless server on a
    # non-loopback address is open to anyone who can reach it. Warn, never
    # refuse: the no-key default keeps every existing deployment working.
    set_api_keys(config.api_keys)
    if keys := get_api_keys():
        logger.info(
            "API key auth enabled (%d key(s) configured); /v1/* and /generate require a key, "
            "/health and the metrics endpoints stay open",
            len(keys),
        )
    elif auth.should_warn_open_bind(host, config.api_keys):
        logger.warning(auth.open_bind_warning(host, port))

    install_api_key_auth(app)
    # Create/validate BIGRABBIT_API_LOG_DIR and start the writer thread up front, so a
    # bad path is reported at boot rather than silently on the first request.
    install_cors(app, config.cors_origins)
    init_request_logging()
    # Hide the frequent health/stats/requests/cache-status polling of the desktop app (and of
    # the shell's status bar) from uvicorn's access log; non-polling access lines are
    # unaffected. See access_log_filter.py; toggle back on with LOG_LEVEL=DEBUG.
    install_polling_access_log_filter()

    assert _GLOBAL_STATE is None, "Global state is already initialized"
    _GLOBAL_STATE = FrontendManager(
        config=config,
        recv_tokenizer=ZmqAsyncPullQueue(
            config.zmq_frontend_addr,
            create=True,
            decoder=BaseFrontendMsg.decoder,
        ),
        send_tokenizer=ZmqAsyncPushQueue(
            config.zmq_tokenizer_addr,
            create=config.frontend_create_tokenizer_link,
            encoder=BaseTokenizerMsg.encoder,
        ),
    )

    from .supervisor import LoadProgress, run_backend_supervisor

    _GLOBAL_STATE.load_progress = LoadProgress()
    handle = start_backend()
    # Hold the worker handles so the orderly-shutdown path can tear them down itself (after
    # setting _SHUTTING_DOWN) rather than relying on OS signal-delivery order.
    _GLOBAL_STATE.backend_processes = list(getattr(handle, "processes", None) or [])

    def _on_ready() -> None:
        # A stop requested while weights were loading has already sealed admission.  The backend
        # may finish its ready handshake before SIGTERM arrives; never reopen that gate after the
        # daemon has received a final accounting snapshot.
        if _GLOBAL_STATE.maintenance_state == "loading":
            _GLOBAL_STATE.maintenance_state = "serving"
            _GLOBAL_STATE.ready_at = time.monotonic()
            logger.info(f"API server is ready to serve on {host}:{port}")

    server = None if run_shell else uvicorn.Server(uvicorn.Config(app, host=host, port=port))

    def _on_failure(message: str) -> None:
        _GLOBAL_STATE.fatal_error = message
        _GLOBAL_STATE.maintenance_state = "failed"
        logger.error("Backend supervisor: %s", message)
        # No CacheRebuildReply will ever arrive from a dead backend, so wake any caller blocked
        # in dispatch_rebuild's await now — otherwise it strands until the full rebuild timeout.
        _GLOBAL_STATE.fail_pending_rebuilds(message)
        _GLOBAL_STATE.fail_pending_requests(message)
        # Then take the whole serve down (see _exit_after_backend_death). Shell mode is excluded:
        # a person is sitting at that TUI, the API is theirs alone, and its stop path is ^C.
        if not run_shell:
            _exit_after_backend_death(server, BACKEND_DEATH_EXIT_GRACE_S)

    def _on_meta(meta: dict) -> None:
        # Per-unit cache VRAM costs + the free-VRAM seed + per-pool floors + the actual pool
        # sizes allocated at load, delivered once on the ack path; surfaced by cache_geometry
        # (unit_bytes + the limits block + the pre-first-chat pool seed). Unpack the extras
        # aside so unit_bytes keeps its original three-key shape; unknown keys, if any, are inert.
        meta = dict(meta or {})
        _GLOBAL_STATE.free_vram_bytes = int(meta.pop("free_vram_bytes", 0) or 0)
        _GLOBAL_STATE.cache_floors = meta.pop("floors", None)
        _GLOBAL_STATE.cache_pools = meta.pop("pools", None)
        _GLOBAL_STATE.stats.cuda_graph = meta.pop("cuda_graph", _GLOBAL_STATE.stats.cuda_graph)
        _GLOBAL_STATE.gdn_geometry = meta.pop("gdn_replayssm", None)
        _GLOBAL_STATE.stats.prefix_cache = meta.pop("prefix_cache", None)
        _GLOBAL_STATE.dflash_geometry = meta.pop("dflash", None)
        _GLOBAL_STATE.expert_geometry = meta.pop("experts", None)
        _GLOBAL_STATE.cache_budget_bytes = int(meta.pop("cache_budget_bytes", 0) or 0)
        _GLOBAL_STATE.gpus = list(meta.pop("gpus", None) or [])
        _GLOBAL_STATE.ranks = list(meta.pop("ranks", None) or [])
        _GLOBAL_STATE.execution = meta.pop("execution", None)
        _GLOBAL_STATE.safety = meta.pop("safety", None)
        _GLOBAL_STATE.stats.scheduling = meta.pop("scheduling", None)
        _GLOBAL_STATE.stats.speculative.update(meta.pop("speculative", None) or {})
        _GLOBAL_STATE.unit_bytes = meta

    # Early-bind: supervise the backend on a daemon thread so uvicorn can bind
    # immediately and /health can report loading progress. Shell mode wants exactly the same
    # thing -- its client waits on /health and renders that progress -- so both paths share
    # this supervisor; only who runs uvicorn differs.
    threading.Thread(
        target=run_backend_supervisor,
        args=(handle, _GLOBAL_STATE.load_progress, _on_ready),
        kwargs={
            "on_failure": _on_failure,
            "on_meta": _on_meta,
            # uvicorn's lifespan shutdown sets this on SIGINT/SIGTERM, so the workers'
            # expected exit during stop is not reported as a crash.
            "is_shutting_down": _SHUTTING_DOWN.is_set,
        },
        name="bigrabbit-backend-supervisor",
        daemon=True,
    ).start()

    if run_shell:
        _serve_and_run_shell(host, port)
        return
    # uvicorn stays on the main thread (signal handling unchanged); ^C reaches the worker group.
    try:
        with contextlib.suppress(KeyboardInterrupt):  # as uvicorn.run: ^C is a clean stop
            server.run()
    finally:
        # Lifespan shutdown initiates worker termination but deliberately does not block the
        # event loop. Reap here, after uvicorn has stopped, so the API process cannot return to
        # its launcher while a scheduler still owns CUDA memory.
        _SHUTTING_DOWN.set()
        _terminate_backend_workers(_GLOBAL_STATE.backend_processes)
        _reap_backend_workers(_GLOBAL_STATE.backend_processes)
    if not server.started:
        sys.exit(3)  # uvicorn.run's startup-failure code: the address could not be bound
    if _GLOBAL_STATE.fatal_error is not None:
        print(f"[error] {_GLOBAL_STATE.fatal_error}", file=sys.stderr)
        sys.exit(1)
