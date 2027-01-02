"""``br versions`` / ``br rollback`` — thin shell over :mod:`bigrabbit.install_state`.

Commands operate on the versioned environments ``install.sh`` creates under
``$BIGRABBIT_HOME/venvs`` and the ``br`` link in ``$BIGRABBIT_BIN_DIR``. All
decisions (retention, manifest verification, switch and rollback selection)
live in the stdlib-only ``bigrabbit.install_state`` module; this file only
parses arguments, prints results and maps errors to exit codes.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bigrabbit import install_state
from bigrabbit.install_state import InstallStateError, VersionRecord, sort_records


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--home",
        type=Path,
        default=None,
        help="install root holding venvs/ and registry.json (default: $BIGRABBIT_HOME or ~/.bigrabbit)",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=None,
        help="directory holding the br link (default: $BIGRABBIT_BIN_DIR or ~/.local/bin)",
    )


def _paths(args: argparse.Namespace) -> tuple[Path, Path]:
    home = args.home if args.home is not None else install_state.default_home()
    bin_dir = args.bin_dir if args.bin_dir is not None else install_state.default_bin_dir()
    return Path(home), Path(bin_dir)


def _load_or_scan(home: Path, bin_dir: Path) -> dict:
    try:
        return install_state.load_registry(home)
    except InstallStateError:
        # First use after an upgrade: derive the registry from what is on disk.
        registry = install_state.scan_home(home, bin_dir)
        install_state.save_registry(home, registry)
        return registry


def _refresh_statuses(home: Path, registry: dict) -> list[VersionRecord]:
    """Re-verify every registered environment on disk and update the registry."""
    records = install_state.records_from_registry(registry)
    checked = []
    for record in records:
        status, problems = install_state.verify_record(record)
        record = VersionRecord(
            name=record.name,
            version=record.version,
            path=record.path,
            created=record.created,
            status=status,
            last_checked=install_state.utc_now(),
        )
        entry = next((e for e in registry.get("versions", []) if e.get("name") == record.name), None)
        if entry is not None:
            entry["status"] = status
            entry["last_checked"] = record.last_checked
            entry["problems"] = problems
        checked.append(record)
    return checked


def _record_line(record: VersionRecord, current: str | None) -> str:
    marker = "*" if record.name == current else " "
    checked = record.last_checked or "never"
    return f"{marker} {record.name:<24} {record.version:<10} {record.status:<11} checked {checked}"


def _run_scan(args: argparse.Namespace) -> int:
    home, bin_dir = _paths(args)
    registry = install_state.scan_home(home, bin_dir)
    registry["keep"] = install_state.default_keep()
    install_state.save_registry(home, registry)
    records = install_state.records_from_registry(registry)
    print(f"registry: {install_state.registry_path(home)}")
    print(f"current:  {registry.get('current') or '(none)'}")
    for record in sort_records(records):
        print(_record_line(record, registry.get("current")))
    return 0


def _run_list(args: argparse.Namespace) -> int:
    home, bin_dir = _paths(args)
    registry = _load_or_scan(home, bin_dir)
    records = sort_records(install_state.records_from_registry(registry))
    current = registry.get("current")
    if not records:
        print(f"no versions registered under {home}")
        return 0
    print(f"home: {home}")
    print(f"current: {current or '(none)'}   (* marks the active version)")
    for record in records:
        print(_record_line(record, current))
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    home, bin_dir = _paths(args)
    registry = _load_or_scan(home, bin_dir)
    records = install_state.records_from_registry(registry)
    targets: list[VersionRecord]
    if args.name:
        targets = [install_state.find_record(records, args.name)]
    else:
        targets = sort_records(records)
    failures = 0
    for record in targets:
        status, problems = install_state.verify_record(record)
        entry = next((e for e in registry.get("versions", []) if e.get("name") == record.name), None)
        if entry is not None:
            entry["status"] = status
            entry["last_checked"] = install_state.utc_now()
            entry["problems"] = problems
        if status == install_state.STATUS_VERIFIED:
            print(f"OK   {record.name}")
        else:
            failures += 1
            print(f"FAIL {record.name} ({status})")
            for problem in problems:
                print(f"     {problem}")
    install_state.save_registry(home, registry)
    return 1 if failures else 0


def _switch_to(home: Path, bin_dir: Path, registry: dict, target_key: str) -> int:
    records = install_state.records_from_registry(registry)
    # Verify the target on disk before deciding, so the registry status is fresh.
    try:
        target = install_state.find_record(records, target_key)
    except InstallStateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(f"currently active: {registry.get('current') or '(none)'}", file=sys.stderr)
        return 1
    status, problems = install_state.verify_record(target)
    if status != install_state.STATUS_VERIFIED:
        # Persist the fresh status, then let the decision layer reject.
        for entry in registry.get("versions", []):
            if entry.get("name") == target.name:
                entry["status"] = status
                entry["last_checked"] = install_state.utc_now()
                entry["problems"] = problems
        records = install_state.records_from_registry(registry)
    decision = install_state.decide_switch(records, target_key, registry.get("current"))
    if decision.action == "noop":
        print(decision.reason)
        return 0
    if decision.action == "reject":
        print(f"error: {decision.reason}", file=sys.stderr)
        for problem in problems:
            print(f"       {problem}", file=sys.stderr)
        return 1
    record = install_state.find_record(records, decision.target or target_key)
    install_state.perform_switch(home, bin_dir, record)
    registry["current"] = record.name
    for entry in registry.get("versions", []):
        if entry.get("name") == record.name:
            entry["status"] = install_state.STATUS_VERIFIED
    install_state.save_registry(home, registry)
    print(decision.reason)
    return 0


def _run_switch(args: argparse.Namespace) -> int:
    home, bin_dir = _paths(args)
    registry = _load_or_scan(home, bin_dir)
    return _switch_to(home, bin_dir, registry, args.name)


def _run_rollback(args: argparse.Namespace) -> int:
    home, bin_dir = _paths(args)
    registry = _load_or_scan(home, bin_dir)
    records = install_state.records_from_registry(registry)
    # Refresh verification so rollback only trusts versions that pass on disk.
    _refresh_statuses(home, registry)
    install_state.save_registry(home, registry)
    records = install_state.records_from_registry(registry)
    record, reason = install_state.pick_rollback(records, registry.get("current"))
    if record is None:
        print(f"error: {reason}", file=sys.stderr)
        return 1
    return _switch_to(home, bin_dir, registry, record.name)


def _run_prune(args: argparse.Namespace) -> int:
    home, bin_dir = _paths(args)
    registry = _load_or_scan(home, bin_dir)
    records = install_state.records_from_registry(registry)
    keep = args.keep if args.keep is not None else registry.get("keep", install_state.DEFAULT_KEEP)
    try:
        keep = int(keep)
    except (TypeError, ValueError):
        raise InstallStateError(f"invalid keep count: {keep!r}") from None
    in_use = install_state.in_use_venvs(home)
    protected = set(in_use)
    if registry.get("current"):
        protected.add(registry["current"])
    try:
        candidates = install_state.prune_candidates(records, keep, protected)
    except InstallStateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not candidates:
        print(f"nothing to prune (keep={keep}, protected: {', '.join(sorted(protected)) or 'none'})")
        return 0
    if not args.yes:
        print("would delete (rerun with --yes):")
        for name in candidates:
            print(f"  {name}")
        return 0
    if not in_use and not Path("/proc").is_dir():
        print("warning: /proc is unavailable; running processes cannot be checked", file=sys.stderr)
    for name in candidates:
        install_state.remove_version(home, registry, name)
        print(f"deleted {name}")
    install_state.save_registry(home, registry)
    return 0


def _build_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="rebuild the registry from the environments on disk")
    _add_common(scan)
    scan.set_defaults(handler=_run_scan)

    list_parser = sub.add_parser("list", help="show registered versions and the active one")
    _add_common(list_parser)
    list_parser.set_defaults(handler=_run_list)

    verify = sub.add_parser("verify", help="re-check manifest hashes for one version or all")
    verify.add_argument("name", nargs="?", help="version or venv directory name (default: all)")
    _add_common(verify)
    verify.set_defaults(handler=_run_verify)

    switch = sub.add_parser("switch", help="verify a version, then re-point the br link at it")
    switch.add_argument("name", help="version or venv directory name to activate")
    _add_common(switch)
    switch.set_defaults(handler=_run_switch)

    rollback = sub.add_parser("rollback", help="switch to the previous verified version")
    _add_common(rollback)
    rollback.set_defaults(handler=_run_rollback)

    prune = sub.add_parser("prune", help="delete the oldest versions beyond --keep")
    prune.add_argument(
        "--keep",
        type=int,
        default=None,
        help=f"environments to retain (default: registry keep or {install_state.DEFAULT_KEEP})",
    )
    prune.add_argument("--yes", action="store_true", help="actually delete; without it, dry-run")
    _add_common(prune)
    prune.set_defaults(handler=_run_prune)

    return parser


def main(argv: Sequence[str] | None = None, *, prog: str = "br versions") -> int:
    parser = _build_parser(prog)
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    try:
        return int(args.handler(args))
    except InstallStateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code


def rollback_main(argv: Sequence[str] | None = None, *, prog: str = "br rollback") -> int:
    """Entry point for the top-level ``br rollback`` command."""
    return main(["rollback", *argv], prog=prog)
