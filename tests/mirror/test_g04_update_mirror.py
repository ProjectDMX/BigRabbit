"""Mirror-layer tests for G04 versioned installs: registry, manifests, switching, rollback.

Runs with a plain ``python3`` and the standard library only — no venv is built,
no dependency is installed and no real ``br`` link is touched. Everything runs
against throwaway directories under a temporary root (deliberately containing
spaces). Exit code 0 means all decisions behave; 1 means a regression.

Covers:
- version registration (scan; retention keeps N; never deletes the current or
  an in-use version),
- manifest verification (missing / corrupt / mismatched manifests refuse to
  switch),
- switch decisions (existing + verified target switches; otherwise refuses and
  reports the current state),
- rollback selection (previous verified version; clear error when there is
  none),
- boundaries (single version, keep=0, paths with spaces).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from bigrabbit import install_state  # noqa: E402
from bigrabbit.cli import versions as versions_cli  # noqa: E402
from bigrabbit.install_state import InstallStateError  # noqa: E402


def make_environment(home: Path, name: str, version: str, created: str) -> Path:
    """Create a fake versioned environment with manifest-able artifacts."""
    venv = home / "venvs" / name
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "bin" / "br").write_text(f"#!/bin/sh\nexec {venv / 'bin' / 'python'} $0 $@\n")
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\ninclude-system-site-packages = false\n")
    site = venv / "lib" / "python3.12" / "site-packages" / f"bigrabbit-{version}.dist-info"
    site.mkdir(parents=True, exist_ok=True)
    (site / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: bigrabbit\nVersion: {version}\n"
    )
    install_state.write_manifest(
        venv, install_state.build_manifest(name, venv, created=created)
    )
    return venv


def link_br(bin_dir: Path, venv: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    link = bin_dir / "br"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(venv / "bin" / "br", link)


class G04VersionInstallMirrorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="g04 mirror with spaces "))
        self.home = self.root / "install home"
        self.bin_dir = self.root / "bin dir"
        (self.home / "venvs").mkdir(parents=True)
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)

    def scan(self) -> dict:
        registry = install_state.scan_home(self.home, self.bin_dir)
        install_state.save_registry(self.home, registry)
        return registry

    def cli(self, *argv: str) -> int:
        return versions_cli.main([*argv, "--home", str(self.home), "--bin-dir", str(self.bin_dir)])

    def three_versions(self) -> tuple[Path, Path, Path]:
        a = make_environment(self.home, "0.0.1.aaaa1111", "0.0.1", "2026-01-01T00:00:00+00:00")
        b = make_environment(self.home, "0.0.2.bbbb2222", "0.0.2", "2026-02-01T00:00:00+00:00")
        c = make_environment(self.home, "0.0.3.cccc3333", "0.0.3", "2026-03-01T00:00:00+00:00")
        link_br(self.bin_dir, c)
        self.scan()
        return a, b, c

    # --- registration --------------------------------------------------------

    def test_scan_registers_versions_and_current(self):
        self.three_versions()
        registry = install_state.load_registry(self.home)
        names = sorted(entry["name"] for entry in registry["versions"])
        self.assertEqual(names, ["0.0.1.aaaa1111", "0.0.2.bbbb2222", "0.0.3.cccc3333"])
        self.assertEqual(registry["current"], "0.0.3.cccc3333")
        for entry in registry["versions"]:
            self.assertEqual(entry["status"], install_state.STATUS_VERIFIED)

    def test_prune_keeps_n_and_never_deletes_protected(self):
        self.three_versions()
        registry = install_state.load_registry(self.home)
        records = install_state.records_from_registry(registry)
        # keep=1 retains the newest (0.0.3) plus every protected name.
        candidates = install_state.prune_candidates(
            records, keep=1, protected={"0.0.3.cccc3333", "0.0.2.bbbb2222"}
        )
        self.assertEqual(candidates, ["0.0.1.aaaa1111"])
        # keep=0 retains only the protected ones — never the current version.
        candidates = install_state.prune_candidates(
            records, keep=0, protected={"0.0.3.cccc3333"}
        )
        self.assertEqual(sorted(candidates), ["0.0.1.aaaa1111", "0.0.2.bbbb2222"])
        with self.assertRaises(InstallStateError):
            install_state.prune_candidates(records, keep=-1, protected=set())

    def test_cli_prune_deletes_only_beyond_keep_and_protects_in_use(self):
        self.three_versions()
        # Pretend 0.0.2 has a running process: it must survive even though it
        # is older than the retained window.
        original = install_state.in_use_venvs
        install_state.in_use_venvs = lambda home: {"0.0.2.bbbb2222"}
        self.addCleanup(setattr, install_state, "in_use_venvs", original)
        rc = self.cli("prune", "--keep", "1", "--yes")
        self.assertEqual(rc, 0)
        self.assertFalse((self.home / "venvs" / "0.0.1.aaaa1111").exists())
        self.assertTrue((self.home / "venvs" / "0.0.2.bbbb2222").exists())
        self.assertTrue((self.home / "venvs" / "0.0.3.cccc3333").exists())
        registry = install_state.load_registry(self.home)
        self.assertNotIn(
            "0.0.1.aaaa1111", [entry["name"] for entry in registry["versions"]]
        )

    # --- manifest verification --------------------------------------------------

    def test_missing_manifest_refuses_switch(self):
        self.three_versions()
        (self.home / "venvs" / "0.0.2.bbbb2222" / "manifest.json").unlink()
        rc = self.cli("switch", "0.0.2.bbbb2222")
        self.assertEqual(rc, 1)

    def test_corrupt_manifest_refuses_switch(self):
        self.three_versions()
        (self.home / "venvs" / "0.0.2.bbbb2222" / "manifest.json").write_text("{not json")
        rc = self.cli("switch", "0.0.2.bbbb2222")
        self.assertEqual(rc, 1)

    def test_checksum_mismatch_refuses_switch_and_verify(self):
        self.three_versions()
        tampered = self.home / "venvs" / "0.0.2.bbbb2222" / "bin" / "br"
        tampered.write_text("#!/bin/sh\necho tampered\n")
        rc = self.cli("switch", "0.0.2.bbbb2222")
        self.assertEqual(rc, 1)
        # verify reports the mismatch and exits non-zero without switching.
        rc = self.cli("verify", "0.0.2.bbbb2222")
        self.assertEqual(rc, 1)
        registry = install_state.load_registry(self.home)
        self.assertEqual(registry["current"], "0.0.3.cccc3333")
        # The br link still resolves into the original version.
        self.assertEqual(install_state.resolve_current(self.home, self.bin_dir), "0.0.3.cccc3333")

    # --- switch decisions ------------------------------------------------------

    def test_switch_to_verified_version_succeeds(self):
        self.three_versions()
        rc = self.cli("switch", "0.0.2.bbbb2222")
        self.assertEqual(rc, 0)
        self.assertEqual(install_state.resolve_current(self.home, self.bin_dir), "0.0.2.bbbb2222")
        registry = install_state.load_registry(self.home)
        self.assertEqual(registry["current"], "0.0.2.bbbb2222")
        # Switching to the already-active version is a no-op success.
        self.assertEqual(self.cli("switch", "0.0.2.bbbb2222"), 0)

    def test_switch_rejects_unknown_and_reports_current(self):
        self.three_versions()
        stderr = StringIO()
        with redirect_stderr(stderr):
            rc = self.cli("switch", "9.9.9")
        self.assertEqual(rc, 1)
        # A refusal must state the current state.
        self.assertIn("unknown version", stderr.getvalue())
        self.assertIn("currently active: 0.0.3.cccc3333", stderr.getvalue())

    def test_switch_by_version_string_is_ambiguous_when_repeated(self):
        make_environment(self.home, "0.0.4.dddd4444", "0.0.4", "2026-04-01T00:00:00+00:00")
        make_environment(self.home, "0.0.4.eeee5555", "0.0.4", "2026-05-01T00:00:00+00:00")
        registry = install_state.scan_home(self.home, self.bin_dir)
        records = install_state.records_from_registry(registry)
        with self.assertRaises(InstallStateError):
            install_state.find_record(records, "0.0.4")
        # The exact directory name still resolves.
        record = install_state.find_record(records, "0.0.4.dddd4444")
        self.assertEqual(record.version, "0.0.4")

    def test_atomic_symlink_replaces_and_resolves(self):
        _, _, c = self.three_versions()
        link = self.bin_dir / "br"
        install_state.atomic_symlink(link, c / "bin" / "br")
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.resolve(), (c / "bin" / "br").resolve())
        install_state.atomic_symlink(link, c / "bin" / "br")  # replace an existing link
        self.assertTrue(link.exists())

    # --- rollback selection ------------------------------------------------------

    def test_rollback_picks_previous_verified_version(self):
        _, b, _c = self.three_versions()
        rc = self.cli("rollback")
        self.assertEqual(rc, 0)
        self.assertEqual(install_state.resolve_current(self.home, self.bin_dir), "0.0.2.bbbb2222")
        registry = install_state.load_registry(self.home)
        self.assertEqual(registry["current"], "0.0.2.bbbb2222")
        self.assertTrue(b.is_dir())

    def test_rollback_skips_unverified_versions(self):
        self.three_versions()
        # 0.0.2 (the immediate previous) fails verification: roll back to 0.0.1.
        tampered = self.home / "venvs" / "0.0.2.bbbb2222" / "pyvenv.cfg"
        tampered.write_text("corrupted\n")
        rc = self.cli("rollback")
        self.assertEqual(rc, 0)
        self.assertEqual(install_state.resolve_current(self.home, self.bin_dir), "0.0.1.aaaa1111")

    def test_rollback_with_no_candidate_fails_clearly(self):
        # Single version: nothing to roll back to.
        make_environment(self.home, "0.0.1.aaaa1111", "0.0.1", "2026-01-01T00:00:00+00:00")
        link_br(self.bin_dir, self.home / "venvs" / "0.0.1.aaaa1111")
        self.scan()
        stderr = StringIO()
        with redirect_stderr(stderr):
            rc = self.cli("rollback")
        self.assertEqual(rc, 1)
        self.assertIn("only one version", stderr.getvalue())
        # Two versions, the previous one unverified: still no valid target.
        make_environment(self.home, "0.0.2.bbbb2222", "0.0.2", "2026-02-01T00:00:00+00:00")
        link_br(self.bin_dir, self.home / "venvs" / "0.0.2.bbbb2222")
        self.scan()
        (self.home / "venvs" / "0.0.1.aaaa1111" / "manifest.json").unlink()
        registry = install_state.load_registry(self.home)
        # Mark 0.0.1 unverified in the registry (scan would rebuild its manifest).
        for entry in registry["versions"]:
            if entry["name"] == "0.0.1.aaaa1111":
                entry["status"] = install_state.STATUS_UNVERIFIED
        install_state.save_registry(self.home, registry)
        records = install_state.records_from_registry(registry)
        decision = install_state.decide_switch(
            records, "0.0.1.aaaa1111", registry.get("current")
        )
        self.assertEqual(decision.action, "reject")
        self.assertIn("currently active", decision.reason)
        record, reason = install_state.pick_rollback(records, "0.0.2.bbbb2222")
        self.assertIsNone(record)
        self.assertIn("no verified version", reason)

    # --- boundaries -------------------------------------------------------------

    def test_keep_zero_and_single_version_boundaries(self):
        # Single version, keep=0: the current version is protected, nothing goes.
        make_environment(self.home, "0.0.1.aaaa1111", "0.0.1", "2026-01-01T00:00:00+00:00")
        link_br(self.bin_dir, self.home / "venvs" / "0.0.1.aaaa1111")
        self.scan()
        self.assertEqual(self.cli("prune", "--keep", "0", "--yes"), 0)
        self.assertTrue((self.home / "venvs" / "0.0.1.aaaa1111").is_dir())

    def test_registry_round_trip_and_spaces(self):
        self.three_versions()
        path = install_state.registry_path(self.home)
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["registry_version"], install_state.REGISTRY_VERSION)
        self.assertIn(" ", str(self.home))
        # Every artifact path inside the manifests resolves under the spaced home.
        for entry in payload["versions"]:
            manifest = install_state.read_manifest(Path(entry["path"]))
            self.assertTrue(manifest["artifacts"])
            for rel in manifest["artifacts"]:
                self.assertTrue((Path(entry["path"]) / rel).is_file())

    def test_cli_registration_and_help(self):
        from bigrabbit.cli import COMMANDS

        self.assertIn("versions", COMMANDS)
        self.assertIn("rollback", COMMANDS)
        # argparse --help exits 0 through the SystemExit shim.
        self.assertEqual(versions_cli.main(["--help"]), 0)
        # An unknown subcommand exits non-zero.
        self.assertNotEqual(versions_cli.main(["nonsense"]), 0)

    def test_version_from_name(self):
        self.assertEqual(install_state.version_from_name("0.0.3.a1b2c3d4"), "0.0.3")
        self.assertEqual(install_state.version_from_name("0.0.3+cu130.x1"), "0.0.3+cu130")
        self.assertEqual(install_state.version_from_name("plain"), "plain")


if __name__ == "__main__":
    unittest.main(verbosity=2)
