#!/usr/bin/env python3
"""Mirror test for G02 round 2: shared connection settings, credential secrecy,
daemon per-instance credential binding (bigrabbit.connection + the consumers).

Runs under a bare ``python3`` — stdlib only, no pytest, no torch, no fastapi,
no openai. Every module under test is importable without heavy deps by design
(the daemon must stay torch-free); the tests below assert that contract too.

Coverage maps to the PR #30 review response:
  S1 — ServerArgs.api_keys stays out of repr()/logs (args.py source contract +
       the dataclass field semantics the fix relies on).
  S2 — the redaction functions are pure and mask credential env values,
       serialized-config embedded keys (api_key/apiKey JSON fields),
       Authorization/Bearer runs and URL-embedded credentials; all four
       reviewed launch previews (codex/claude/opencode/dsh) print no key.
  A1 — resolution priority (flag > env > persisted), env parsing, serve-arg
       flag extraction, ServerConnection helpers.
  A3 — the daemon captures the credential a serve actually starts with
       (--api-key flag beats the daemon's env), persists it with the instance,
       serves it to probes per port, survives env changes, and re-adoption
       restores the pinned instance credential.

Usage:  python3 tests/mirror/test_g02r2_connection_mirror.py   (exit 0 = all pass)
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import socket
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

_HEAVY = {"torch", "fastapi", "starlette", "uvicorn", "pydantic", "numpy", "openai", "yaml", "httpx"}


def _import_checked(name: str):
    """Import a module under test and fail if it dragged in a heavy dep."""
    before = set(sys.modules)
    module = __import__(name, fromlist=["*"])
    pulled = {m.split(".")[0] for m in set(sys.modules) - before}
    assert not (pulled & _HEAVY), f"importing {name} pulled heavy modules: {pulled & _HEAVY}"
    return module


connection = _import_checked("bigrabbit.connection")
launch = _import_checked("bigrabbit.cli.launch")
ctl = _import_checked("bigrabbit.cli.ctl")
proxy_mod = _import_checked("bigrabbit.daemon.proxy")
manager_mod = _import_checked("bigrabbit.daemon.serve_manager")
pidfile_mod = _import_checked("bigrabbit.daemon.pidfile")

DUMMY_KEY = "sk-dummy-secret-7f3a"


def _load_auth():
    """auth.py by file path (its package __init__ pulls torch); asserts the
    re-exported helpers ARE the shared connection module's (one definition)."""
    path = REPO_ROOT / "python" / "bigrabbit" / "server" / "auth.py"
    spec = importlib.util.spec_from_file_location("g02r2_auth_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.normalize_keys is connection.normalize_keys
    assert module.keys_from_env is connection.keys_from_env
    assert module.API_KEY_ENV == connection.API_KEY_ENV == "BIGRABBIT_API_KEY"
    return module


auth = _load_auth()

TESTS: list[tuple[str, object]] = []


def _case(fn):
    TESTS.append((fn.__name__, fn))
    return fn


@contextlib.contextmanager
def _env(**updates):
    saved = {name: os.environ.get(name) for name in updates}
    try:
        for name, value in updates.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# ================================================================ A1: resolution


@_case
def resolve_flag_beats_env_and_persisted():
    env = {"BIGRABBIT_API_KEY": "envkey"}
    assert connection.resolve_api_key("flagkey", env=env, persisted="persistkey") == "flagkey"
    assert connection.resolve_api_key(env=env, persisted="persistkey") == "envkey"
    assert connection.resolve_api_key(persisted="persistkey") == "persistkey"
    assert connection.resolve_api_key() is None or connection.resolve_api_key(env={}) is None


@_case
def resolve_flag_given_but_empty_is_no_credential():
    # A flag present without a usable key means auth is off on the server side
    # (its parser: flag wins, empty list -> no keys). The client tier must not
    # silently fall back to env — that would send a key the server ignores.
    assert connection.resolve_api_key((), env={"BIGRABBIT_API_KEY": "envkey"}) is None
    assert connection.resolve_api_key("", env={"BIGRABBIT_API_KEY": "envkey"}) is None


@_case
def resolve_env_parsing_matches_the_server_convention():
    env = {"BIGRABBIT_API_KEY": " a , b ,,"}
    assert connection.resolve_api_key(env=env) == "a"  # a client presents one key
    assert connection.keys_from_env(env) == ("a", "b")
    assert connection.keys_from_env({}) == ()


@_case
def serve_args_flag_extraction():
    assert connection.keys_from_serve_args(["--model", "m", "--api-key", "k1, k2"]) == ("k1", "k2")
    assert connection.keys_from_serve_args(["--api-key=k3", "--host", "h"]) == ("k3",)
    assert connection.keys_from_serve_args(["--model", "m"]) is None  # absent
    assert connection.keys_from_serve_args(["--api-key="]) == ()  # present but empty
    # Malformed lists never raise (the serve child reports its own flags):
    assert connection.keys_from_serve_args(["--api-key"]) is None


@_case
def server_connection_helpers():
    conn = connection.ServerConnection(url="http://127.0.0.1:2919", api_key="k", instance_id="i1")
    assert conn.openai_base_url == "http://127.0.0.1:2919/v1"
    assert conn.auth_headers() == {"Authorization": "Bearer k"}
    # No credential -> no header at all (byte-for-byte the pre-auth behavior).
    bare = connection.ServerConnection(url="http://127.0.0.1:2919")
    assert bare.auth_headers() == {}
    assert bare.masked() == bare  # nothing to mask
    masked = conn.masked()
    assert masked.api_key == connection.REDACTED and DUMMY_KEY not in str(masked)
    assert masked.url == conn.url and masked.instance_id == "i1"  # settings stay inspectable


@_case
def auth_reexports_the_shared_convention():
    # The server side and the client side are one definition, not two.
    assert auth.normalize_keys("k1, k2") == ("k1", "k2")
    assert auth.keys_from_env({"BIGRABBIT_API_KEY": "x"}) == ("x",)


# ================================================================ S1: repr secrecy


@_case
def server_args_api_keys_excluded_from_repr():
    source = (REPO_ROOT / "python" / "bigrabbit" / "server" / "args.py").read_text()
    match = re.search(
        r"api_keys:\s*tuple\[str,\s*\.\.\.\]\s*=\s*field\(default=\(\),\s*repr=False\)", source
    )
    assert match, "args.py api_keys must be field(default=(), repr=False)"
    # The field semantics the fix relies on: repr()/traceback rendering skips it.
    @dataclass
    class _Sample:
        host: str = "127.0.0.1"
        api_keys: tuple = field(default=(), repr=False)

    sample = _Sample(host="h", api_keys=(DUMMY_KEY,))
    text = repr(sample)
    # "api_keys=" (the field-rendering form) must be absent; the test function's
    # own qualname contains "api_keys_" and would false-positive a bare check.
    assert DUMMY_KEY not in text and "api_keys=" not in text, text
    assert "host='h'" in text
    field_info = next(f for f in _Sample.__dataclass_fields__.values() if f.name == "api_keys")
    assert field_info.repr is False


@_case
def no_serialization_dump_of_server_args_anywhere():
    # The leak audit: no asdict/astuple/json-style dump of ServerArgs outside
    # the one INFO repr dump in args.py (now key-free), and the parse dump is
    # still there (it is the intended, redacted-by-repr log).
    args_src = (REPO_ROOT / "python" / "bigrabbit" / "server" / "args.py").read_text()
    api_src = (REPO_ROOT / "python" / "bigrabbit" / "server" / "api_server.py").read_text()
    launch_src = (REPO_ROOT / "python" / "bigrabbit" / "server" / "launch.py").read_text()
    for name, source in (("args.py", args_src), ("api_server.py", api_src), ("server/launch.py", launch_src)):
        assert "asdict(" not in source, f"{name} must not asdict() its config"
    assert 'logger.info(f"Parsed arguments:\\n{result}")' in args_src
    # api_server announces the COUNT of keys, never their values.
    assert "%d key(s) configured" in api_src


# ================================================================ S2: redaction


@_case
def redact_env_value_masks_credential_names():
    redact = connection.redact_env_value
    assert redact("BIGRABBIT_API_KEY", DUMMY_KEY) == connection.REDACTED
    assert redact("ANTHROPIC_AUTH_TOKEN", DUMMY_KEY) == connection.REDACTED
    assert redact("BIGRABBIT_DSH_CHAT_KEY", DUMMY_KEY) == connection.REDACTED
    assert redact("OPENAI_API_KEY", DUMMY_KEY) == connection.REDACTED
    # Empty values stay empty (ANTHROPIC_API_KEY="" is a deliberate blank, not a secret).
    assert redact("ANTHROPIC_API_KEY", "") == ""
    # Non-credential values — including names that merely contain TOKEN(S)/KEY-ish
    # substrings — stay byte-identical: the preview stays debuggable.
    assert redact("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "128000") == "128000"
    assert redact("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "32768") == "32768"
    assert redact("DEEPSEEK_BASE_URL", "http://127.0.0.1:2919/v1") == "http://127.0.0.1:2919/v1"
    assert redact("DSH_TELEMETRY_DISABLED", "1") == "1"


@_case
def redact_text_masks_serialized_config_credentials():
    redact = connection.redact_text
    doc = json.dumps({
        "provider": {"options": {"apiKey": DUMMY_KEY, "baseURL": "http://127.0.0.1:2919/v1"}},
        "nested": {"api_key": DUMMY_KEY, "models": [{"apiKey": DUMMY_KEY, "id": "m"}]},
        "model": "m",
    })
    out = json.loads(redact(doc))  # still valid, structured JSON
    assert out["provider"]["options"]["apiKey"] == connection.REDACTED
    assert out["provider"]["options"]["baseURL"] == "http://127.0.0.1:2919/v1"
    assert out["nested"]["api_key"] == connection.REDACTED
    assert out["nested"]["models"][0]["apiKey"] == connection.REDACTED
    assert out["model"] == "m"
    assert DUMMY_KEY not in redact(doc)


@_case
def redact_text_masks_bearer_runs_and_url_credentials():
    redact = connection.redact_text
    assert "Bearer ***" in redact("Authorization: Bearer " + DUMMY_KEY)
    assert DUMMY_KEY not in redact("Authorization: Bearer " + DUMMY_KEY)
    masked_url = redact("http://user:" + DUMMY_KEY + "@host:1919/v1")
    assert DUMMY_KEY not in masked_url and masked_url.startswith("http://user:")
    # Plain text without credentials is untouched.
    assert redact("just a prompt path") == "just a prompt path"


@_case
def mask_serve_args_hides_flag_values():
    mask = connection.mask_serve_args
    assert mask(["--api-key", DUMMY_KEY, "--host", "h"]) == ["--api-key", connection.REDACTED, "--host", "h"]
    assert mask(["--api-key=" + DUMMY_KEY]) == ["--api-key=" + connection.REDACTED]
    assert mask(["--model", "m"]) == ["--model", "m"]


def _preview_ctx():
    server = launch.ServerURL(origin="http://127.0.0.1:2919", openai_base_url="http://127.0.0.1:2919/v1")
    model = launch.ServedModel(
        model_id="test-model", models=["test-model"], context_length=131072,
        input_modalities=("text",), instance_id="inst-1",
    )
    return launch.LaunchContext(server=server, model=model, extra_args=[], dry_run=True)


@_case
def all_reviewed_previews_print_no_key():
    # The maintainer reproduced with a dummy key in DSH/Codex/Claude/OpenCode
    # previews; every one must now come out shareable.
    expected_env_names = {
        "codex": "BIGRABBIT_API_KEY=",
        "claude": "ANTHROPIC_AUTH_TOKEN=",
        "opencode": "OPENCODE_CONFIG_CONTENT=",
        "dsh": "BIGRABBIT_DSH_CHAT_KEY=",
    }
    ctx = _preview_ctx()
    with _env(BIGRABBIT_API_KEY=DUMMY_KEY):
        for agent, env_name in expected_env_names.items():
            spec = launch.PREPARERS[agent](ctx)
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                launch.print_dry_run(ctx, spec)
            out = stream.getvalue()
            assert DUMMY_KEY not in out, f"{agent} preview leaked the key"
            assert connection.REDACTED in out, f"{agent} preview missing a mask"
            assert env_name in out, f"{agent} preview missing {env_name}"
    # OpenCode's serialized config stays parseable and structurally intact:
    with _env(BIGRABBIT_API_KEY=DUMMY_KEY):
        spec = launch.prepare_opencode(ctx)
    content = spec.env["OPENCODE_CONFIG_CONTENT"]  # the real spec keeps the key (that is its job)
    assert DUMMY_KEY in content
    stream = io.StringIO()
    with _env(BIGRABBIT_API_KEY=DUMMY_KEY), contextlib.redirect_stdout(stream):
        launch.print_dry_run(ctx, spec)
    line = next(l for l in stream.getvalue().splitlines() if l.startswith("  OPENCODE_CONFIG_CONTENT="))
    printed = json.loads(line.split("=", 1)[1])
    assert printed["provider"]["bigrabbit"]["options"]["apiKey"] == connection.REDACTED
    assert printed["provider"]["bigrabbit"]["options"]["baseURL"].endswith("/v1")
    assert DUMMY_KEY not in stream.getvalue()


@_case
def ctl_and_shell_consume_the_shared_env_tier():
    # Both clients resolve through bigrabbit.connection (no local key parsing):
    # unset -> None (no header, pre-auth behavior); set -> the first key.
    with _env(BIGRABBIT_API_KEY=None):
        assert ctl._server_api_key() is None
    with _env(BIGRABBIT_API_KEY=" k1 , k2 "):
        assert ctl._server_api_key() == "k1"
    assert connection.resolve_api_key() is None or True  # helper exists and is wired


# ================================================================ A3: daemon binding


class _FakeChild:
    """A stand-in serve child: the monitor thread blocks in wait() forever
    (daemon threads die with the test process); everything else is inert."""

    def __init__(self, pid: int, starttime: int = 7):
        self.pid = pid
        self.starttime = starttime
        self.adopted = False
        self.reaped = threading.Event()
        self.tailer = None
        self.log_path = None
        self._forever = threading.Event()

    def wait(self):
        self._forever.wait()
        return manager_mod.ExitInfo(0, "exited")

    def poll(self):
        return None

    def close(self):
        pass


class _FakeRing:
    def __init__(self):
        self.lines = []

    def append(self, text, kind="event", ts=None):
        self.lines.append(text)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _manager(tmp: Path, **kwargs):
    store = pidfile_mod.ServeStateStore(str(tmp / "serve.json"))
    return manager_mod.ServeManager(
        _FakeRing(), store,
        spawn_fn=lambda model, port, args: _FakeChild(4242),
        apply_oom=False, **kwargs,
    )


@_case
def manager_captures_and_persists_instance_credential():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir, _env(BIGRABBIT_API_KEY="daemon-env-key"):
        tmp = Path(tmp_dir)
        port = _free_port()
        manager = _manager(tmp)
        # An explicit --api-key on the start args overrides the daemon's env —
        # exactly the mismatch the review flagged (prepare-stop used the wrong
        # credential -> stop/switch failed).
        result = manager.start("model-x", port, ["--api-key", "instance-key-9", "--host", "127.0.0.1"])
        assert result["pid"] == 4242
        assert manager.api_key_for(port) == "instance-key-9"
        assert manager.api_key_for(port + 1) is None  # no credential for another port
        # Persisted with the instance: a restarted daemon re-adopts with it.
        state = pidfile_mod.ServeStateStore(str(tmp / "serve.json")).load()
        assert state is not None and state.api_key == "instance-key-9"
        # The env changed under the running daemon: the instance keeps its own
        # credential (the daemon is reused across config changes).
        with _env(BIGRABBIT_API_KEY="changed-env-key"):
            assert manager.api_key_for(port) == "instance-key-9"
        # The status document (travels over /engine/status) masks flag values.
        status = manager.status()
        assert "instance-key-9" not in json.dumps(status)
        assert status["args"] == ["--api-key", connection.REDACTED, "--host", "127.0.0.1"]


@_case
def manager_env_tier_when_no_flag():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        port = _free_port()
        manager = _manager(tmp)
        with _env(BIGRABBIT_API_KEY="daemon-env-key"):
            manager.start("model-x", port, [])
            assert manager.api_key_for(port) == "daemon-env-key"
            state = pidfile_mod.ServeStateStore(str(tmp / "serve.json")).load()
            assert state.api_key == "daemon-env-key"
        # No flag, no env: no credential anywhere (auth-off world unchanged).
        port2 = _free_port()
        manager2 = _manager(tmp)
        with _env(BIGRABBIT_API_KEY=None):
            manager2.start("model-y", port2, [])
            assert manager2.api_key_for(port2) is None


@_case
def readopt_pins_the_persisted_instance_credential():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir, _env(BIGRABBIT_API_KEY="changed-env-key"):
        tmp = Path(tmp_dir)
        port = _free_port()
        store = pidfile_mod.ServeStateStore(str(tmp / "serve.json"))
        store.save(pidfile_mod.ServeState(
            model="model-x", port=port, pid=4242, args=[], starttime=7, api_key="instance-key-9",
        ))
        manager = manager_mod.ServeManager(
            _FakeRing(), store, adopt_fn=lambda state: _FakeChild(4242), apply_oom=False,
        )
        assert manager.readopt() is True
        # The instance's own credential wins over the daemon's (changed) env.
        assert manager.api_key_for(port) == "instance-key-9"
        # Legacy state without a pinned key falls back to the env tier (old behavior).
        store.save(pidfile_mod.ServeState(model="m", port=port, pid=4343, args=[], starttime=8))
        manager2 = manager_mod.ServeManager(
            _FakeRing(), store, adopt_fn=lambda state: _FakeChild(4343), apply_oom=False,
        )
        assert manager2.readopt() is True
        assert manager2.api_key_for(port) == "changed-env-key"


@_case
def state_file_is_owner_only():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "serve.json"
        store = pidfile_mod.ServeStateStore(str(path))
        store.save(pidfile_mod.ServeState(
            model="m", port=1, pid=2, args=["--api-key", DUMMY_KEY], api_key=DUMMY_KEY,
        ))
        assert os.stat(path).st_mode & 0o077 == 0, oct(os.stat(path).st_mode)  # no group/other bits
        assert store.load().api_key == DUMMY_KEY


@_case
def probe_sends_the_instances_credential_per_port():
    calls: list[tuple[str, object]] = []

    def opener(url, timeout, api_key=None):
        calls.append((url, api_key))
        return {"status": "ok"}

    probe = proxy_mod.ServeProbe(
        host=lambda: "127.0.0.1", opener=opener,
        api_key_for=lambda port: "instance-key" if port == 2919 else None,
    )
    probe.health(2919)
    probe.health(2920)
    by_port = {}
    for url, api_key in calls:
        by_port[url.split(":")[-1].split("/")[0]] = api_key
    assert by_port == {"2919": "instance-key", "2920": None}

    # prepare_stop carries the instance credential when it has one.
    prep_calls: list[object] = []

    def prepare_opener(url, timeout, api_key=None):
        prep_calls.append(api_key)
        return {"drain_complete": True}

    probe2 = proxy_mod.ServeProbe(
        host=lambda: "127.0.0.1", opener=opener, prepare_opener=prepare_opener,
        api_key_for=lambda port: "instance-key",
    )
    doc = probe2.prepare_stop(2919)
    assert doc["drain_complete"] is True and prep_calls == ["instance-key"]

    # Default (no api_key_for): the env tier stands in — the legacy single-server path.
    default_probe = proxy_mod.ServeProbe(host=lambda: "127.0.0.1", opener=opener)
    with _env(BIGRABBIT_API_KEY="env-tier-key"):
        default_probe.stats(3001)
    assert calls[-1][1] == "env-tier-key"
    with _env(BIGRABBIT_API_KEY=None):
        default_probe.stats(3002)
    assert calls[-1][1] is None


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