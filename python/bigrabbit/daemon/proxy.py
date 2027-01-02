"""Aggregate the per-serve control API (``server/control_api.py``: ``/health``,
``/v1/stats``, ``/v1/admin/prepare-stop``) up to the daemon. The per-serve ``/health`` answers
"how is the model doing?" and dies with the serve; the daemon re-exposes it under
``/engine/health`` alongside
its own reachability, so a client has one control endpoint that OUTLIVES any single serve.

Blocking ``urllib`` (stdlib — no new dependency) run from the daemon's dedicated proxy executor
(kept off the lifecycle executor so a slow/loading serve can never starve
``/engine/stop``). Single-flight + short TTL cache: N concurrent pollers cost one upstream probe.
Serve docs are snake_case; they are transformed to the daemon's camelCase contract."""

from __future__ import annotations

import http.client
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
from functools import partial
from typing import Any, Callable

from bigrabbit.connection import resolve_api_key

from .accounting import AccountingPrepareError, PrepareStopUnavailable
from .identity import model_origin

_SNAKE_RE = re.compile(r"_([a-z0-9])")


def _server_api_key() -> str | None:
    """Env-tier fallback of the shared connection convention (bigrabbit.connection):
    used only when a ServeProbe has no per-instance credential source wired
    (single-server use). The daemon's lifecycle path supplies the instance's own
    credential via ServeProbe(api_key_for=...) — the daemon outlives individual
    serves, so its environment is not authoritative for any one of them."""
    return resolve_api_key()


def _camel_key(key: str) -> str:
    return _SNAKE_RE.sub(lambda m: m.group(1).upper(), key)


def to_camel(obj: Any) -> Any:
    """Recursively camelCase dict keys (uptime_s→uptimeS, done_bytes→doneBytes, …) so the daemon
    emits one casing convention everywhere."""
    if isinstance(obj, dict):
        return {_camel_key(k): to_camel(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_camel(v) for v in obj]
    return obj


class ServeProbe:
    def __init__(
        self,
        *,
        host: Callable[[], str] = lambda: "127.0.0.1",
        ttl_s: float = 0.25,
        timeout_s: float = 1.5,
        prepare_timeout_s: float = 15.0,
        now: Callable[[], float] = time.monotonic,
        opener: Callable[[str, float], dict] | None = None,
        prepare_opener: Callable[[str, float], dict] | None = None,
        api_key_for: Callable[[int], str | None] | None = None,
    ) -> None:
        self._host = host
        self._ttl = ttl_s
        self._timeout = timeout_s
        self._prepare_timeout = prepare_timeout_s
        self._now = now
        self._opener = opener or self._urlopen
        self._prepare_opener = prepare_opener or partial(self._urlopen, method="POST")
        # Port -> the credential the serve on that port accepted. The daemon wires
        # this to its per-instance connection (ServeManager.api_key_for); without
        # it the env tier stands in (legacy single-server behavior).
        self._api_key_for = api_key_for or (lambda port: _server_api_key())
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], tuple[float, dict]] = {}

    def health(self, port: int) -> dict:
        return self._cached("health", "/health", port)

    def stats(self, port: int) -> dict:
        return self._cached("stats", "/v1/stats", port)

    def fresh_stats(self, port: int) -> dict:
        """Fetch uncached stats for a legacy stop receipt."""
        return self._fetch(model_origin(self._host(), port) + "/v1/stats", self._api_key_for(port))

    def prepare_stop(self, port: int) -> dict:
        """Quiesce the engine and return its sealed final accounting snapshot."""
        url = model_origin(self._host(), port) + "/v1/admin/prepare-stop"
        api_key = self._api_key_for(port)
        try:
            # The instance's credential rides along when it has one; with none the
            # opener is called exactly as before (no header, same signature).
            doc = (
                self._prepare_opener(url, self._prepare_timeout, api_key=api_key)
                if api_key is not None
                else self._prepare_opener(url, self._prepare_timeout)
            )
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 405):
                raise PrepareStopUnavailable("legacy-engine") from exc
            raise AccountingPrepareError(f"prepare-stop returned HTTP {exc.code}") from exc
        except (http.client.HTTPException, OSError, ValueError) as exc:
            raise AccountingPrepareError(f"prepare-stop request failed: {exc}") from exc
        if not isinstance(doc, dict):
            raise AccountingPrepareError("prepare-stop returned a non-object response")
        return doc

    def _cached(self, kind: str, path: str, port: int) -> dict:
        origin = model_origin(self._host(), port)
        key = (kind, origin)
        # Hold the lock across the fetch so concurrent pollers collapse to a single upstream call
        # (true single-flight); the short timeout + TTL keep the critical section cheap.
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and (self._now() - hit[0]) < self._ttl:
                return hit[1]
            val = self._fetch(origin + path, self._api_key_for(port))
            self._cache[key] = (self._now(), val)
            return val

    def _fetch(self, url: str, api_key: str | None = None) -> dict:
        try:
            doc = (
                self._opener(url, self._timeout, api_key=api_key)
                if api_key is not None
                else self._opener(url, self._timeout)
            )
        except urllib.error.HTTPError as exc:
            return {"reachable": True, "status": "error", "httpStatus": exc.code}
        except (http.client.HTTPException, OSError, ValueError):
            return {"reachable": False, "status": "unreachable"}
        result = to_camel(doc) if isinstance(doc, dict) else {"value": doc}
        result["reachable"] = True
        return result

    def _urlopen(self, url: str, timeout: float, method: str = "GET", api_key: str | None = None) -> dict:
        # Keep management traffic local even if the engine only listens on a LAN IP.
        target = urllib.parse.urlsplit(url)
        family, _, _, _, addr = socket.getaddrinfo(target.hostname, target.port, type=socket.SOCK_STREAM)[0]
        source = "::1" if family == socket.AF_INET6 else "127.0.0.1"
        conn = http.client.HTTPConnection(addr[0], target.port, timeout, source_address=(source, 0))
        try:
            body = b"{}" if method == "POST" else None
            headers = {"Content-Type": "application/json"}
            if api_key is not None:
                headers["Authorization"] = f"Bearer {api_key}"
            conn.request(method, target.path, body, headers)
            with conn.getresponse() as response:
                if response.status >= 400:
                    raise urllib.error.HTTPError(url, response.status, response.reason, response.headers, None)
                return json.loads(response.read())
        finally:
            conn.close()
