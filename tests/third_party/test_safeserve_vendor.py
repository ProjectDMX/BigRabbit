"""The vendored SafeServe tree is pinned upstream source plus exactly ``bigrabbit.patch``."""
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

VENDOR = Path(__file__).resolve().parents[2] / "python/bigrabbit/third_party/safeserve"
# BigRabbit may only patch these upstream modules.
PATCHABLE = re.compile(r"safeserve/(types|policy|runtime|output_gate|actions|authority|signal_processor)\.py"
                       r"|policies/[^/]+\.py")


def upstream_path(path):
    """Vendored path -> upstream path: package modules live under ``safeserve/``."""
    rel = path.relative_to(VENDOR).as_posix()
    return rel if rel.startswith("policies/") else f"safeserve/{rel}"


def manifest():
    commit, *lines = (VENDOR / "UPSTREAM.sha256").read_text().splitlines()
    return commit, dict(line.split(" ") for line in lines)


def vendored():
    return sorted(p for p in VENDOR.rglob("*.py") if "__pycache__" not in p.parts)


def test_version_pins_a_commit():
    version = (VENDOR / "VERSION").read_text()
    assert re.fullmatch(r"https://github\.com/ProjectDMX/SafeServe/tree/[0-9a-f]{40}\n", version)
    commit, entries = manifest()
    assert version.rstrip().rsplit("/", 1)[1] == commit
    assert list(entries) == sorted(entries), "manifest must be sorted by path"
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in entries.values())


def test_patch_targets_are_allowed():
    targets = re.findall(r"^\+\+\+ b/(\S+)$", (VENDOR / "bigrabbit.patch").read_text(), re.M)
    assert targets and len(targets) == len(set(targets))
    assert [t for t in targets if not PATCHABLE.fullmatch(t)] == []


def test_reverse_patch_restores_upstream(tmp_path):
    if shutil.which("patch") is None:
        pytest.skip("GNU patch is not installed")
    _, entries = manifest()
    files = {upstream_path(p): p for p in vendored()}
    assert sorted(files) == sorted(entries), "every vendored module must be pinned, and nothing else"
    for rel, source in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, tmp_path / rel)
    result = subprocess.run(
        ["patch", "-R", "-p1", "--fuzz=0", "--no-backup-if-mismatch", "--reject-file=-", "--batch", "--force",
         "-i", str(VENDOR / "bigrabbit.patch")],
        cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "offset" not in result.stdout and "fuzz" not in result.stdout, result.stdout
    restored = {rel: hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest() for rel in files}
    assert restored == entries
    assert not [p for p in tmp_path.rglob("*") if p.suffix in (".rej", ".orig")]
