#!/usr/bin/env python3
"""Mirror test for G02: server API key auth (bigrabbit.server.auth).

Runs under a bare ``python3`` — stdlib only, no pytest, no torch, no fastapi.
auth.py's configuration-input helpers (API_KEY_ENV / normalize_keys /
keys_from_env) now live in the shared torch-free ``bigrabbit.connection``
module and are re-exported here, so the test puts ``python/`` on the path and
asserts that loading auth pulls in NO heavy module and only the sanctioned
lightweight bigrabbit ones. It exercises exactly the dependency-free decision
logic the server's middleware wires in. The middleware itself
(api_server.ApiKeyAuthMiddleware) needs fastapi and is NOT imported here; the
tests simulate its header decode + decision call step for step, so a change to
either side that breaks the contract fails here.

Usage:  python3 tests/mirror/test_g02_auth_mirror.py   (exit 0 = all pass)
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTH_PATH = REPO_ROOT / "python" / "bigrabbit" / "server" / "auth.py"
# auth.py imports the shared connection convention (bigrabbit.connection —
# torch-free by design); the package path must resolve for the file-path load.
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

# The only bigrabbit modules loading auth.py may touch: the package marker,
# its version, and the shared connection convention. Anything heavier is a
# contract violation (the daemon and the CLI clients must stay torch-free).
ALLOWED_BIGRABBIT = {"bigrabbit", "bigrabbit.version", "bigrabbit.connection"}


def _load_auth():
    before = set(sys.modules)
    spec = importlib.util.spec_from_file_location("g02_auth_under_test", AUTH_PATH)
    assert spec is not None and spec.loader is not None, f"cannot load {AUTH_PATH}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The seam contract: auth.py must stay importable without heavy deps. Compare
    # the module diff (not sys.modules as a whole — this file may run inside a
    # session that already imported torch) and fail if loading pulled them in.
    imported = set(sys.modules) - before
    heavy = {"torch", "fastapi", "starlette", "uvicorn", "pydantic"}
    assert not (imported & heavy), f"auth.py dragged in heavy imports: {imported & heavy}"
    bigrabbit_loaded = {name for name in imported if name.split(".")[0] == "bigrabbit"}
    assert bigrabbit_loaded <= ALLOWED_BIGRABBIT, \
        f"auth.py imported non-lightweight bigrabbit modules: {bigrabbit_loaded - ALLOWED_BIGRABBIT}"
    return module


auth = _load_auth()


def middleware_headers(raw_headers: list[tuple[bytes, bytes]]) -> dict[str, str]:
    """Exactly what api_server.ApiKeyAuthMiddleware does with an ASGI scope's
    headers before calling check_auth (latin-1 round-trips the client's bytes)."""
    return {name.decode("latin-1"): value.decode("latin-1") for name, value in raw_headers}


TESTS: list[tuple[str, object]] = []


def _case(fn):
    TESTS.append((fn.__name__, fn))
    return fn


# ---------------------------------------------------------------- no key: auth off


@_case
def no_keys_configured_passes_everything():
    # Backward compat: unconfigured server behaves exactly as before — any
    # request, with or without credentials, is decided "disabled"/ok.
    for headers in ({}, {"Authorization": "Bearer anything"}, {"x-api-key": "junk"}):
        decision = auth.check_auth(headers, ())
        assert decision.ok is True, decision
        assert decision.code == "disabled", decision
    # Empty/whitespace configuration normalizes to "no keys" too.
    assert auth.normalize_keys(None) == ()
    assert auth.normalize_keys("") == ()
    assert auth.normalize_keys(["", "  ", ","]) == ()


# ---------------------------------------------------------------- happy paths


@_case
def bearer_key_is_accepted():
    decision = auth.check_auth({"Authorization": "Bearer secret123"}, ("secret123",))
    assert decision.ok and decision.code == "authorized", decision


@_case
def scheme_and_header_names_are_case_insensitive():
    for name in ("Authorization", "authorization", "AUTHORIZATION"):
        for scheme in ("Bearer", "bearer", "BEARER"):
            decision = auth.check_auth({name: f"{scheme} secret"}, ("secret",))
            assert decision.ok, (name, scheme, decision)


@_case
def extra_whitespace_around_key_is_tolerated():
    decision = auth.check_auth({"Authorization": "Bearer   secret  "}, ("secret",))
    assert decision.ok, decision


@_case
def x_api_key_header_is_accepted_as_fallback():
    decision = auth.check_auth({"x-api-key": "secret"}, ("secret",))
    assert decision.ok and decision.code == "authorized", decision
    decision = auth.check_auth({"X-API-KEY": "secret"}, ("secret",))
    assert decision.ok, decision


@_case
def authorization_wins_when_both_headers_present():
    # Correct Authorization + wrong x-api-key -> authorized (Authorization wins).
    decision = auth.check_auth(
        {"Authorization": "Bearer right", "x-api-key": "wrong"}, ("right",)
    )
    assert decision.ok, decision
    # Wrong Authorization + correct x-api-key -> rejected: the winning header
    # decides, the fallback is not consulted behind a present-but-wrong Bearer.
    decision = auth.check_auth(
        {"Authorization": "Bearer wrong", "x-api-key": "right"}, ("right",)
    )
    assert not decision.ok and decision.code == "invalid_key", decision


# ---------------------------------------------------------------- rejection paths


@_case
def wrong_key_is_rejected():
    decision = auth.check_auth({"Authorization": "Bearer nope"}, ("secret",))
    assert not decision.ok, decision
    assert decision.code == "invalid_key", decision
    assert "nope" not in decision.message, "the error must not echo the key back"


@_case
def missing_or_empty_credentials_are_rejected():
    for headers in (
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},          # scheme without credential
        {"Authorization": "Bearer   "},       # whitespace-only credential
        {"Authorization": "Basic dXNlcjpwdw=="},  # a different scheme is not auth
        {"x-api-key": ""},
        {"x-api-key": "   "},
    ):
        decision = auth.check_auth(headers, ("secret",))
        assert not decision.ok, (headers, decision)
        assert decision.code == "missing_key", (headers, decision)
    assert "Bearer" in auth.check_auth({}, ("s",)).message  # message names both spellings
    assert "x-api-key" in auth.check_auth({}, ("s",)).message


@_case
def near_miss_keys_are_rejected():
    # Prefix, suffix and case variants of the key must not pass. (Trailing
    # whitespace is HTTP-parser territory — OWSP never reaches the handler —
    # so stripping it is faithful, not lenient; see the tolerance test above.)
    for wrong in ("secre", "secret1", " Secret", "Secret", "secr3t", "sec ret"):
        decision = auth.check_auth({"Authorization": f"Bearer {wrong}"}, ("secret",))
        assert not decision.ok, (wrong, decision)


# ---------------------------------------------------------------- multi key


@_case
def multiple_keys_any_match_passes():
    keys = ("k1", "k2", "k3")
    for key in keys:
        assert auth.check_auth({"Authorization": f"Bearer {key}"}, keys).ok, key


@_case
def comma_separated_configuration_splits_and_dedupes():
    assert auth.normalize_keys("k1, k2 ,,k1") == ("k1", "k2")
    assert auth.normalize_keys(["a,b", "b,c"]) == ("a", "b", "c")  # order, first wins
    keys = auth.normalize_keys("alpha, beta")
    assert auth.check_auth({"Authorization": "Bearer beta"}, keys).ok
    assert auth.check_auth({"x-api-key": "gamma"}, keys).code == "invalid_key"


# ---------------------------------------------------------------- env convention


@_case
def env_keys_use_the_shared_name():
    assert auth.API_KEY_ENV == "BIGRABBIT_API_KEY"
    assert auth.keys_from_env({}) == ()
    assert auth.keys_from_env({"BIGRABBIT_API_KEY": "only"}) == ("only",)
    assert auth.keys_from_env({"BIGRABBIT_API_KEY": "a, b "}) == ("a", "b")
    # The live environment is honored too (restored afterwards).
    saved = os.environ.get("BIGRABBIT_API_KEY")
    try:
        os.environ["BIGRABBIT_API_KEY"] = "live-key"
        assert auth.keys_from_env() == ("live-key",)
    finally:
        if saved is None:
            os.environ.pop("BIGRABBIT_API_KEY", None)
        else:
            os.environ["BIGRABBIT_API_KEY"] = saved


# ---------------------------------------------------------------- public paths


@_case
def public_paths_stay_open_others_are_protected():
    for path in ("/health", "/v1/stats", "/v1/telemetry", "/v1/requests"):
        assert auth.is_public_path(path), path
    for path in (
        "/v1", "/v1/models", "/v1/chat/completions", "/v1/completions",
        "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
        "/v1/cache/status", "/v1/cache/rebuild", "/v1/admin/prepare-stop",
        "/v1/safety/notices", "/generate", "/health/",  # exact match: trailing slash is not public
    ):
        assert not auth.is_public_path(path), path


# ---------------------------------------------------------------- bind warning


@_case
def loopback_hosts_recognized():
    for host in ("127.0.0.1", "localhost", "LOCALHOST", "::1", "[::1]", "127.5.5.5", ""):
        assert auth.is_loopback_host(host), host
    for host in ("0.0.0.0", "::", "192.168.1.10", "10.0.0.1", "example.com"):
        assert not auth.is_loopback_host(host), host


@_case
def warn_never_refuse_decision():
    # No key + non-loopback bind -> warn (the one startup warning).
    assert auth.should_warn_open_bind("0.0.0.0", ()) is True
    assert auth.should_warn_open_bind("192.168.1.10", ("",)) is True
    # No key + loopback -> silent (the default deployment).
    assert auth.should_warn_open_bind("127.0.0.1", ()) is False
    assert auth.should_warn_open_bind("localhost", ()) is False
    # Key configured -> no warning, whatever the bind.
    assert auth.should_warn_open_bind("0.0.0.0", ("secret",)) is False
    warning = auth.open_bind_warning("0.0.0.0", 1919)
    assert "0.0.0.0:1919" in warning and "--api-key" in warning


# ---------------------------------------------------------------- 401 body


@_case
def error_body_matches_the_route_layer_envelope():
    # Same shape as openai_api._error_body: {"error": {message, type, code, param}}.
    for decision_code in ("missing_key", "invalid_key"):
        decision = auth.check_auth(
            {} if decision_code == "missing_key" else {"Authorization": "Bearer x"},
            ("secret",),
        )
        assert decision.code == decision_code
        body = auth.auth_error_body(decision)
        error = body["error"]
        assert set(error) == {"message", "type", "code", "param"}, error
        assert error["type"] == "authentication_error"
        assert error["code"] == decision_code
        assert error["message"] == decision.message


# ---------------------------------------------------------------- byte round-trip


@_case
def non_ascii_keys_survive_the_middleware_decode():
    # A UTF-8 key sent by the client arrives as bytes; the middleware decodes
    # latin-1; check_auth must still match the configured text key.
    key = "ключ-密钥-123"
    headers = middleware_headers([(b"authorization", f"Bearer {key}".encode("utf-8"))])
    assert auth.check_auth(headers, (key,)).ok
    # The reverse legacy form: a client that sent the key's latin-1 bytes.
    legacy = "café"
    headers = middleware_headers([(b"x-api-key", legacy.encode("latin-1"))])
    assert auth.check_auth(headers, (legacy,)).ok


@_case
def middleware_sim_end_to_end():
    """Simulate ApiKeyAuthMiddleware.__call__'s decision for whole scopes:
    public path -> pass; keyless config -> pass; protected + valid -> pass;
    protected + invalid/missing -> 401 decision."""
    def decide(scope_path, raw_headers, keys):
        if not keys or auth.is_public_path(scope_path):
            return auth.AuthDecision(True, "disabled", "")
        return auth.check_auth(middleware_headers(raw_headers), keys)

    health = (b"host", b"127.0.0.1:1919")
    assert decide("/health", [health], ("k",)).ok
    assert decide("/v1/stats", [health], ()).ok
    assert decide("/v1/chat/completions", [health], ()).ok  # auth off: unchanged server
    rejected = decide("/v1/chat/completions", [health], ("k",))
    assert not rejected.ok and rejected.code == "missing_key"
    granted = decide(
        "/v1/chat/completions",
        [(b"authorization", b"Bearer k")],
        ("k",),
    )
    assert granted.ok and granted.code == "authorized"


def main() -> int:
    failures = 0
    for name, fn in TESTS:
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001 -- a mirror test reports, never crashes
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {name}")
    total = len(TESTS)
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f", {failures} FAILED"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
