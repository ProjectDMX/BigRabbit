"""Version registry, integrity manifests and switch decisions for installs.

This module is the stdlib-only core behind ``br versions`` and ``br rollback``.
It manages the versioned environments that ``install.sh`` creates under
``$BIGRABBIT_HOME/venvs/<version>.<suffix>/`` and the ``br`` link in
``$BIGRABBIT_BIN_DIR`` that selects which environment is active:

- a per-version ``manifest.json`` inside each venv records the version and
  sha256 digests of key artifacts (``bin/br``, ``pyvenv.cfg`` and every
  ``*.dist-info/METADATA``),
- a ``registry.json`` under the install home indexes the versions, their
  verification status and the currently linked version,
- retention keeps the most recent ``keep`` environments and never removes the
  current one or one with a running process.

Switching re-points the ``br`` symlink atomically (temporary link + ``os.replace``)
after the target passes manifest verification; ``rollback`` picks the most recent
verified version before the current one. Nothing here imports the runtime
dependencies, so the decisions can be exercised on their own.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1
REGISTRY_VERSION = 1
# Number of environments retained by default; override with BIGRABBIT_KEEP_VERSIONS.
DEFAULT_KEEP = 3

STATUS_VERIFIED = "verified"
STATUS_UNVERIFIED = "unverified"
STATUS_INVALID = "invalid"
STATUS_MISSING = "missing"


class InstallStateError(Exception):
    """Raised for user-facing failures; ``exit_code`` is what the CLI returns."""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class VersionRecord:
    """One registered environment under ``<home>/venvs``."""

    name: str  # venv directory name, e.g. "0.0.3.a1b2c3d4"
    version: str  # release version, e.g. "0.0.3"
    path: str  # absolute path of the venv directory
    created: str  # ISO-8601 UTC timestamp
    status: str  # verified | unverified | invalid | missing
    last_checked: str | None = None


@dataclass(frozen=True)
class SwitchDecision:
    """Outcome of a switch request: action, target, human-readable reason."""

    action: str  # switch | noop | reject
    target: str | None
    reason: str
    current: str | None


# --- paths and defaults ------------------------------------------------------


def default_home() -> Path:
    return Path(os.environ.get("BIGRABBIT_HOME") or Path.home() / ".bigrabbit")


def default_bin_dir() -> Path:
    return Path(os.environ.get("BIGRABBIT_BIN_DIR") or Path.home() / ".local" / "bin")


def default_keep() -> int:
    raw = os.environ.get("BIGRABBIT_KEEP_VERSIONS")
    if raw is None or raw == "":
        return DEFAULT_KEEP
    try:
        value = int(raw)
    except ValueError:
        raise InstallStateError(f"invalid keep count: {raw!r} (expected an integer)") from None
    if value < 0:
        raise InstallStateError(f"keep count must be >= 0, got {value}")
    return value


def venvs_dir(home: Path) -> Path:
    return Path(home) / "venvs"


def registry_path(home: Path) -> Path:
    return Path(home) / "registry.json"


def manifest_path(venv_path: Path) -> Path:
    return Path(venv_path) / "manifest.json"


# --- hashing and manifests ---------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def collect_artifacts(venv_path: Path) -> dict[str, str]:
    """Digest the key artifacts of a versioned environment.

    The set is intentionally small and fast: the ``br`` entry-point script,
    ``pyvenv.cfg`` (interpreter identity) and every installed distribution's
    METADATA (which packages/versions the environment actually holds).
    """
    venv_path = Path(venv_path)
    artifacts: dict[str, str] = {}
    for rel in ("bin/br", "pyvenv.cfg"):
        candidate = venv_path / rel
        if candidate.is_file():
            artifacts[rel] = sha256_file(candidate)
    for metadata in sorted(venv_path.glob("lib/python*/site-packages/*.dist-info/METADATA")):
        artifacts[metadata.relative_to(venv_path).as_posix()] = sha256_file(metadata)
    if not artifacts:
        raise InstallStateError(f"no key artifacts found under {venv_path} — not a versioned environment")
    return artifacts


def version_from_name(name: str) -> str:
    """Split the install.sh ``<version>.<suffix>`` directory name."""
    head, _, _tail = name.rpartition(".")
    return head or name


def build_manifest(name: str, venv_path: Path, *, created: str | None = None) -> dict[str, Any]:
    """Manifest dict for an environment; raises when artifacts are missing."""
    if created is None:
        created = utc_now()
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "version": version_from_name(name),
        "created": created,
        "artifacts": collect_artifacts(venv_path),
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_manifest(venv_path: Path, manifest: dict[str, Any]) -> None:
    _atomic_write_json(manifest_path(venv_path), manifest)


def read_manifest(venv_path: Path) -> dict[str, Any]:
    path = manifest_path(venv_path)
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise InstallStateError(f"no manifest at {path}") from None
    except (json.JSONDecodeError, OSError) as exc:
        raise InstallStateError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise InstallStateError(f"manifest {path} is not a JSON object")
    return manifest


def validate_manifest(venv_path: Path, manifest: dict[str, Any]) -> list[str]:
    """Re-check a manifest against disk; return a list of problems (empty = OK)."""
    venv_path = Path(venv_path)
    problems: list[str] = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append(f"unsupported manifest_version: {manifest.get('manifest_version')!r}")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        problems.append("manifest has no artifacts")
        return problems
    for rel, expected in sorted(artifacts.items()):
        candidate = venv_path / str(rel)
        if not candidate.is_file():
            problems.append(f"missing artifact: {rel}")
            continue
        actual = sha256_file(candidate)
        if actual != expected:
            problems.append(f"checksum mismatch: {rel} (expected {expected}, found {actual})")
    return problems


def verify_record(record: VersionRecord) -> tuple[str, list[str]]:
    """Status (verified/unverified/invalid/missing) and problems for a record."""
    if not Path(record.path).is_dir():
        return STATUS_MISSING, [f"environment directory is gone: {record.path}"]
    try:
        manifest = read_manifest(record.path)
    except InstallStateError as exc:
        # A missing manifest means never verified; a broken one means invalid.
        if "no manifest" in str(exc):
            return STATUS_UNVERIFIED, [str(exc)]
        return STATUS_INVALID, [str(exc)]
    problems = validate_manifest(record.path, manifest)
    if problems:
        return STATUS_INVALID, problems
    return STATUS_VERIFIED, []


# --- registry ----------------------------------------------------------------


def empty_registry() -> dict[str, Any]:
    return {"registry_version": REGISTRY_VERSION, "keep": DEFAULT_KEEP, "current": None, "versions": []}


def load_registry(home: Path) -> dict[str, Any]:
    path = registry_path(home)
    try:
        with open(path, encoding="utf-8") as handle:
            registry = json.load(handle)
    except FileNotFoundError:
        raise InstallStateError(
            f"no version registry at {path}; run 'br versions scan' first"
        ) from None
    except (json.JSONDecodeError, OSError) as exc:
        raise InstallStateError(f"cannot read registry {path}: {exc}") from exc
    if not isinstance(registry, dict) or not isinstance(registry.get("versions"), list):
        raise InstallStateError(f"registry {path} is malformed")
    return registry


def save_registry(home: Path, registry: dict[str, Any]) -> None:
    registry["registry_version"] = REGISTRY_VERSION
    _atomic_write_json(registry_path(home), registry)


def records_from_registry(registry: dict[str, Any]) -> list[VersionRecord]:
    records: list[VersionRecord] = []
    for entry in registry.get("versions", []):
        if not isinstance(entry, dict):
            continue
        try:
            records.append(
                VersionRecord(
                    name=str(entry["name"]),
                    version=str(entry.get("version") or version_from_name(str(entry["name"]))),
                    path=str(entry["path"]),
                    created=str(entry.get("created") or ""),
                    status=str(entry.get("status") or STATUS_UNVERIFIED),
                    last_checked=entry.get("last_checked"),
                )
            )
        except (KeyError, TypeError):
            continue
    return records


def sort_records(records: list[VersionRecord]) -> list[VersionRecord]:
    """Newest first; ties break on name so ordering is deterministic."""
    return sorted(records, key=lambda r: (r.created, r.name), reverse=True)


def find_record(records: list[VersionRecord], key: str) -> VersionRecord:
    """Match by exact venv directory name or by release version."""
    exact = [r for r in records if r.name == key or r.version == key]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        names = ", ".join(sorted(r.name for r in exact))
        raise InstallStateError(f"'{key}' matches several versions: {names}; use the venv directory name")
    known = ", ".join(sorted(r.name for r in records)) or "(none registered)"
    raise InstallStateError(f"unknown version '{key}'; registered: {known}")


# --- decisions (pure) ---------------------------------------------------------


def decide_switch(
    records: list[VersionRecord], target_key: str, current: str | None
) -> SwitchDecision:
    """Decide whether ``target_key`` may become the active version.

    Pure: verification status must already be reflected in the records (the CLI
    re-verifies the target on disk before calling this). Rejects carry the
    current state so the user knows what is active.
    """
    try:
        record = find_record(records, target_key)
    except InstallStateError as exc:
        state = f"currently active: {current or '(none)'}"
        return SwitchDecision("reject", None, f"{exc} {state}", current)
    if current is not None and record.name == current:
        return SwitchDecision("noop", record.name, f"{record.name} is already active", current)
    if record.status != STATUS_VERIFIED:
        return SwitchDecision(
            "reject",
            None,
            f"{record.name} is {record.status}, not verified; refusing to switch "
            f"(currently active: {current or '(none)'})",
            current,
        )
    if not Path(record.path).is_dir():
        return SwitchDecision(
            "reject",
            None,
            f"{record.name} environment is missing on disk at {record.path} "
            f"(currently active: {current or '(none)'})",
            current,
        )
    return SwitchDecision(
        "switch", record.name, f"switching from {current or '(none)'} to {record.name}", current
    )


def pick_rollback(records: list[VersionRecord], current: str | None) -> tuple[VersionRecord | None, str]:
    """Choose the most recent verified version before the current one."""
    candidates = [
        r
        for r in sort_records(records)
        if r.name != current
        and r.status == STATUS_VERIFIED
        and Path(r.path).is_dir()
    ]
    if candidates:
        return candidates[0], f"rolling back to {candidates[0].name}"
    others = [r for r in records if r.name != current]
    if not others:
        if not records:
            return None, (
                "nothing to roll back to: no versions are registered; run "
                "'br versions scan' after an install"
            )
        return None, "nothing to roll back to: only one version is registered"
    if current is None:
        return None, "no current version recorded; nothing to roll back from"
    return None, (
        f"no verified version to roll back to: none of the other {len(others)} registered "
        f"version(s) passed verification; run 'br versions verify' and inspect the failures"
    )


def prune_candidates(
    records: list[VersionRecord], keep: int, protected: set[str]
) -> list[str]:
    """Environment names that retention may delete.

    Keeps the ``keep`` newest environments by recency plus every protected name
    (the current version and any environment with a running process). ``keep=0``
    keeps only the protected ones. Protected names are never returned.
    """
    if keep < 0:
        raise InstallStateError(f"keep count must be >= 0, got {keep}")
    ordered = sort_records(records)
    retained = set(protected) | {r.name for r in ordered[:keep]}
    return [r.name for r in ordered if r.name not in retained]


# --- disk operations ----------------------------------------------------------


def resolve_current(home: Path, bin_dir: Path) -> str | None:
    """Name of the version whose venv the ``br`` link resolves into."""
    link = Path(bin_dir) / "br"
    if not link.is_symlink() and not link.exists():
        return None
    try:
        resolved = link.resolve()
    except OSError:
        return None
    venvs = Path(venvs_dir(home)).resolve()
    try:
        relative = resolved.relative_to(venvs)
    except ValueError:
        return None
    parts = relative.parts
    return parts[0] if parts else None


def scan_home(home: Path, bin_dir: Path) -> dict[str, Any]:
    """Rebuild the registry from what is on disk under ``home``."""
    home = Path(home)
    venvs = Path(venvs_dir(home))
    registry = empty_registry()
    if venvs.is_dir():
        for entry in sorted(venvs.iterdir()):
            if not entry.is_dir():
                continue
            name = entry.name
            created = utc_now()
            try:
                manifest = read_manifest(entry)
                created = str(manifest.get("created") or created)
            except InstallStateError:
                try:
                    manifest = build_manifest(name, entry)
                except InstallStateError:
                    manifest = None
                if manifest is not None:
                    write_manifest(entry, manifest)
            record = VersionRecord(
                name=name,
                version=version_from_name(name),
                path=str(entry),
                created=created,
                status=STATUS_UNVERIFIED,
            )
            status, problems = verify_record(record)
            registry["versions"].append(
                {
                    "name": record.name,
                    "version": record.version,
                    "path": record.path,
                    "created": record.created,
                    "status": status if status != STATUS_MISSING else STATUS_UNVERIFIED,
                    "last_checked": utc_now(),
                    "problems": problems,
                }
            )
    registry["current"] = resolve_current(home, bin_dir)
    return registry


def in_use_venvs(home: Path) -> set[str]:
    """Names of environments with a running process (best effort, Linux /proc)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return set()
    venvs = Path(venvs_dir(home)).resolve()
    in_use: set[str] = set()
    for pid_dir in proc.iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            exe = (pid_dir / "exe").resolve(strict=True)
        except OSError:
            continue
        try:
            relative = exe.relative_to(venvs)
        except ValueError:
            continue
        if relative.parts:
            in_use.add(relative.parts[0])
    return in_use


def atomic_symlink(link_path: Path, target: Path) -> None:
    """Point ``link_path`` at ``target`` atomically (temp link + os.replace)."""
    link_path = Path(link_path)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = link_path.parent / f".{link_path.name}.new.{os.getpid()}"
    try:
        os.symlink(target, tmp)
    except FileExistsError:
        os.unlink(tmp)
        os.symlink(target, tmp)
    os.replace(tmp, link_path)


def perform_switch(home: Path, bin_dir: Path, record: VersionRecord) -> None:
    """Re-point the ``br`` link at a verified environment and update the registry."""
    entry = Path(record.path) / "bin" / "br"
    if not entry.is_file():
        raise InstallStateError(f"{record.name} is missing its br entry point at {entry}")
    link = Path(bin_dir) / "br"
    atomic_symlink(link, entry)
    if resolve_current(home, bin_dir) != record.name:
        raise InstallStateError(
            f"the br link no longer resolves into {record.name}; check {link} manually"
        )


def remove_version(home: Path, registry: dict[str, Any], name: str) -> None:
    """Delete one environment directory and drop it from the registry."""
    records = records_from_registry(registry)
    record = find_record(records, name)
    target = Path(record.path)
    if target.is_dir():
        shutil.rmtree(target)
    registry["versions"] = [e for e in registry.get("versions", []) if e.get("name") != name]
    if registry.get("current") == name:
        registry["current"] = None