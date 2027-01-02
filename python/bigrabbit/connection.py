"""Connection settings for one BigRabbit server — the single place the endpoint,
the credential and the instance identity are resolved for every client.

Torch-free and stdlib-only on purpose, exactly like :mod:`bigrabbit.ports`:
``br ctl``, ``br shell``, the daemon and ``br launch`` all consume this module
without pulling the runtime, and the server side (``bigrabbit.server.auth``)
re-exports its configuration-input helpers, so the whole system shares one
convention. The design test a new client must pass: adding one means zero auth
code — resolve a connection, read :meth:`ServerConnection.auth_headers`, send.

One credential, one resolution order — :func:`resolve_api_key`:

1. **explicit** — a value the caller already resolved from a flag (the daemon
   reads ``--api-key`` out of the serve arguments it spawns; an explicit flag
   overrides whatever the daemon itself inherited from its environment).
   ``None`` means "no flag given"; a flag given with no usable key means auth
   is off and nothing is presented (no fallback — it mirrors the server's own
   flag-wins-over-env parsing).
2. **env** — :data:`API_KEY_ENV`, the ambient convention both ends of a
   connection read (the server accepts the key from it, clients send from it).
3. **persisted** — the per-instance configuration a managed server carries
   (the daemon's serve state). For an instance the daemon already started, the
   credential captured at start time (flag > env then) is pinned as that
   instance's explicit value: it stays authoritative for the instance's whole
   lifecycle — prepare-stop, shutdown, restart, model switch, daemon restart +
   re-adoption — even after the user changes the daemon's environment.

Clients present the key as ``Authorization: Bearer <key>``. Which keys the
server ACCEPTS, the public paths and the comparison details live in
``bigrabbit/server/auth.py`` (the decision logic); this module is the client
and lifecycle side of the same contract.

The module also owns credential **redaction** (:func:`redact_env_value`,
:func:`redact_text`, :func:`mask_serve_args`): the shared preview logic
(``br launch --dry-run``) and the daemon's status output run through it, so
connection settings are safe to inspect, log and share — a dry-run paste can
be posted for troubleshooting without leaking any key, including keys embedded
in serialized harness config (JSON ``api_key``/``apiKey`` fields, Authorization
headers, URL-embedded credentials).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

# The environment variable the server reads its key from AND every co-located
# client (``br launch``, ``br ctl``, ``br shell``, the daemon) sends its key
# from: one name, one meaning — "the API key of this BigRabbit server
# instance". Two ends of the same credential, never two different secrets.
API_KEY_ENV = "BIGRABBIT_API_KEY"

# The placeholder every masked credential becomes. Shareable by design.
REDACTED = "***"


def normalize_keys(values: object) -> tuple[str, ...]:
    """Configuration input -> the keys to accept.

    Accepts ``None``, one string or any iterable of strings; each value may
    hold several comma-separated keys (llama.cpp's ``--api-key`` form).
    Whitespace around a key is dropped, empty entries removed, duplicates
    collapsed (first occurrence wins). Order is preserved so the first key is
    the one a client that must pick one (the launcher) hands out."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = (values,)
    keys: list[str] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part and part not in keys:
                keys.append(part)
    return tuple(keys)


def keys_from_env(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The keys an environment mapping carries under :data:`API_KEY_ENV`
    (default: ``os.environ``). Comma-separated like the flag."""
    source = os.environ if env is None else env
    return normalize_keys([source.get(API_KEY_ENV, "")])


def resolve_api_key(
    explicit: object = None,
    *,
    env: Mapping[str, str] | None = None,
    persisted: object = None,
) -> str | None:
    """The credential to present to a BigRabbit server — flag > env > persisted.

    ``explicit`` is the flag tier: ``None`` = no flag given; an iterable
    (including empty) = a flag was given, so it decides (an empty result means
    auth is off and no credential is presented — no fallback to env, matching
    the server's own flag-wins parsing). A client that can present only one
    key presents the first configured one. ``env`` defaults to ``os.environ``;
    ``persisted`` is the per-instance configuration (the daemon's serve state).
    """
    if explicit is not None:
        keys = normalize_keys(explicit)
        return keys[0] if keys else None
    env_keys = keys_from_env(env)
    if env_keys:
        return env_keys[0]
    persisted_keys = normalize_keys(persisted) if persisted is not None else ()
    return persisted_keys[0] if persisted_keys else None


def keys_from_serve_args(args: Sequence[str]) -> tuple[str, ...] | None:
    """The ``--api-key`` flags in a ``br serve`` command line, exactly as the
    server's own parser would see them (repeatable, comma-separated values);
    ``None`` when the flag is absent, ``()`` when given without a usable key.
    Malformed argument lists never raise: the serve child is the authority on
    its own flags and will report them; here a bad list just means "no flag
    seen", and the env tier takes over."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--api-key", action="append", default=None)
    try:
        parsed, _ = parser.parse_known_args(list(args))
    except (argparse.ArgumentError, SystemExit):
        return None
    return None if parsed.api_key is None else normalize_keys(parsed.api_key)


@dataclass(frozen=True)
class ServerConnection:
    """How to reach one BigRabbit server: where it is, which credential to
    present, which instance it is (when known — a restarted server is a new
    instance even on the same port)."""

    url: str
    api_key: str | None = None
    instance_id: str | None = None

    @property
    def openai_base_url(self) -> str:
        return f"{self.url.rstrip('/')}/v1"

    def auth_headers(self) -> dict[str, str]:
        """The headers to present to this server. Empty when no credential is
        configured: a keyless server must see no header at all, byte for byte
        the pre-auth behavior."""
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def masked(self) -> "ServerConnection":
        """The same settings with the credential replaced by the shareable
        placeholder — safe to log, display or persist for debugging."""
        return replace(self, api_key=REDACTED if self.api_key else None)


# ------------------------------------------------------------------ redaction

# Environment variable NAMES whose values are credentials: mask the whole
# value in previews and logs. Deliberately broad — over-masking a non-secret
# (a variable merely ending in "_KEY") costs debuggability of nothing, while
# under-masking leaks.
_CREDENTIAL_ENV_NAME = re.compile(
    r"api[_-]?key|token(?:$|[_-])|secret|pass(?:word|wd)|credential|auth|key(?:$|[_-])",
    re.IGNORECASE,
)

# Serialized-config FIELD names whose string values are credentials. Matched
# after lowercasing and dropping separators, so api_key / apiKey / API_KEY /
# X-Api-Key / access_token / Authorization / ... all land.
_CREDENTIAL_FIELD = re.compile(
    r"(?:x)?(?:api|auth|access|refresh|client)?_?(?:key|token|secret|password|passwd|credentials?|authorization|bearer)$",
    re.IGNORECASE,
)

# "Bearer <credential>" runs inside a plain string value.
_BEARER_RE = re.compile(r"(?i)(bearer\s+)([^\s'\"]+)")
# "scheme://user:password@host" — the password is the secret.
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^/:@\s]*:)([^@\s/]+)(@)")


def is_credential_env_name(name: str) -> bool:
    """True when an environment variable name marks its value as a credential."""
    return bool(_CREDENTIAL_ENV_NAME.search(name))


def _redact_plain(text: str) -> str:
    """Mask credentials inside an arbitrary (non-JSON) string: Bearer runs and
    URL-embedded passwords."""
    text = _BEARER_RE.sub(lambda m: m.group(1) + REDACTED, text)
    return _URL_CRED_RE.sub(lambda m: m.group(1) + REDACTED + m.group(3), text)


def _is_credential_field(key: object) -> bool:
    if not isinstance(key, str):
        return False
    return bool(_CREDENTIAL_FIELD.fullmatch(re.sub(r"[\s\-]+", "_", key).lower()))


def _redact_node(node: object, depth: int = 0) -> tuple[object, bool]:
    """Credential-mask a parsed JSON tree. Returns (result, changed). Strings
    are scanned too: a string value may itself be a serialized JSON document
    (harness configs nest) or carry a Bearer/URL credential."""
    if depth > 8:  # pathological nesting: stop, keep the text as-is
        return node, False
    if isinstance(node, dict):
        changed = False
        out: dict[object, object] = {}
        for key, value in node.items():
            if isinstance(value, str) and value and _is_credential_field(key):
                out[key] = REDACTED
                changed = True
                continue
            masked, child_changed = _redact_node(value, depth + 1)
            out[key] = masked
            changed |= child_changed
        return out, changed
    if isinstance(node, list):
        changed = False
        out = []
        for value in node:
            masked, child_changed = _redact_node(value, depth + 1)
            out.append(masked)
            changed |= child_changed
        return out, changed
    if isinstance(node, str):
        stripped = node.lstrip()
        if stripped[:1] in ("{", "["):
            try:
                nested = json.loads(node)
            except ValueError:
                return _redact_plain(node), _redact_plain(node) != node
            masked, changed = _redact_node(nested, depth + 1)
            return (json.dumps(masked) if changed else node), changed
        masked = _redact_plain(node)
        return masked, masked != node
    return node, False


def redact_text(text: str) -> str:
    """Mask credentials inside an arbitrary string. A JSON document (the shape
    serialized harness configs travel in — e.g. the OPENCODE_CONFIG_CONTENT
    env value) is parsed and its credential fields masked, then re-serialized
    with the same separators its writers use, so everything else stays
    byte-identical and still diffable. Non-JSON text gets the Bearer / URL
    credential patterns. Pure and deterministic — the mirror test asserts it
    directly."""
    try:
        doc = json.loads(text)
    except ValueError:
        return _redact_plain(text)
    masked, changed = _redact_node(doc)
    return json.dumps(masked) if changed else text


def redact_env_value(name: str, value: str) -> str:
    """One env entry as it may be printed: a credential-named variable masks
    its whole (non-empty) value; any other value is scanned for embedded
    credentials (serialized config fields, Bearer runs, URL passwords)."""
    if value and is_credential_env_name(name):
        return REDACTED
    return redact_text(value)


def mask_serve_args(args: Sequence[str]) -> list[str]:
    """A serve argument list with every ``--api-key`` value replaced by the
    placeholder — for the daemon's status output and any log that echoes the
    launch arguments. The masked copy is for display only; the real list is
    what gets spawned."""
    out: list[str] = []
    mask_next = False
    for arg in args:
        if mask_next:
            out.append(REDACTED)
            mask_next = False
        elif arg == "--api-key":
            out.append(arg)
            mask_next = True
        elif arg.startswith("--api-key="):
            out.append("--api-key=" + REDACTED)
        else:
            out.append(arg)
    return out