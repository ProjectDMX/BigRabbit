"""Exercise the standalone installer with offline substitutes for wheel downloads and uv."""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest


APP = "bigrabbit-0.1.0-cp312-cp312-linux_x86_64.whl"
CACHE = "bigrabbit_kernel_cache-0.1.0+cu130-py3-none-linux_x86_64.whl"

# Each fake wheel carries its origin. The installed command needs both to run.
TOOL = r"""
import os
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

root = Path(os.environ["HOME"])
args = sys.argv[1:]
if Path(sys.argv[0]).name != "uv":
    url = next(arg for arg in args if arg.startswith("http"))
    data = url
    if "astral.sh/uv/" in url:
        data = '''dir="${UV_INSTALL_DIR:-$HOME/.local/bin}"
mkdir -p "$dir"
cp "$HOME/tools/installer" "$dir/uv"
'''
    for flag in ("-o", "-O", "--output"):
        if flag in args:
            Path(args[args.index(flag) + 1]).write_text(data)
            break
    else:
        sys.stdout.write(data)
    sys.exit()

if "venv" in args or "--version" in args or "check" in args:
    os.execv(os.environ["REAL_UV"], ["uv", *args])

if "pip" not in args or "install" not in args:
    sys.exit()
if "--python" in args:
    dest = Path(args[args.index("--python") + 1])
    bin_dir = dest.parent if dest.name.startswith("python") else dest / "bin"
else:
    bin_dir = Path(os.environ.get("VIRTUAL_ENV", ".venv")) / "bin"
assert bin_dir.resolve().is_relative_to(root)

site = next(bin_dir.parent.glob("lib/python*/site-packages"))
for package in ("flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache"):
    version = "0.6.18.post1" + ("+cu130" if package.endswith("jit-cache") else "")
    info = site / f"{package.replace('-', '_')}-{version}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n")
    (info / "WHEEL").write_text("Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")

for spec in args:
    if ".whl" not in spec:
        continue
    asset = spec.partition(".whl")[0].rpartition("@")[2].strip() + ".whl"
    if asset.startswith("file:"):
        asset = unquote(urlsplit(asset).path)
    data = asset if asset.startswith("http") else Path(asset).read_text()
    if data == "missing dependency":
        sys.exit(1)
    if "kernel_cache" in Path(asset).name:
        (bin_dir / "cache").write_text(data)
        continue
    br = bin_dir / "br"
    br.write_text(f'''#!{sys.executable}
import sys
from pathlib import Path
if set(sys.argv[1:]) & {{"start", "serve", "launch"}}:
    Path("{root}/launched").touch()
if {data!r} == "broken":
    sys.exit(1)
print({data!r})
print(Path(__file__).resolve().with_name("cache").read_text())
''')
    br.chmod(0o755)
"""


@pytest.fixture
def install(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    tools.mkdir()
    cwd = tmp_path / "empty"
    cwd.mkdir()
    script = tmp_path / "install.sh"
    shutil.copyfile(Path(__file__).resolve().parents[2] / "install.sh", script)
    for tool in ("uv", "installer", "curl", "wget"):
        path = tools / tool
        path.write_text(f"#!{sys.executable}\n{TOOL}")
        path.chmod(0o755)
    (tools / "python3.12").symlink_to(sys.executable)
    env = dict(
        HOME=tmp_path,
        PATH=f"{tools}:{os.defpath}",
        REAL_UV=shutil.which("uv"),
        UV_OFFLINE="1",
        UV_PYTHON_DOWNLOADS="never",
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", env["PATH"])

    def run(*args, ok=True, **options):
        result = subprocess.run(
            ["bash", script, *args],
            cwd=cwd,
            env=env | options,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (result.returncode == 0) == ok, result.stdout + result.stderr
        assert not (tmp_path / "launched").exists()
        return result

    return run


def origins(br):
    return unquote(subprocess.check_output([br, "--help"], text=True)).splitlines()


def installed_br(home, bin_dir, config):
    assert home.is_dir()
    br = bin_dir / "br"
    conf = config / "50-bigrabbit.conf"
    assert f"BIGRABBIT_BR_BIN={br}" in shlex.split(conf.read_text(), comments=True)
    return br


def wheel_pair(directory, label):
    directory.mkdir(exist_ok=True)
    (directory / APP).write_text(label)
    (directory / CACHE).write_text(f"{label} cache")


def test_options_do_not_install(install, tmp_path):
    for flag in ("--help", "--unknown"):
        result = install(flag, ok=flag == "--help")
        assert result.stdout or result.stderr
    assert not (tmp_path / ".bigrabbit").exists()
    assert not (tmp_path / ".local/bin/br").exists()
    assert not (tmp_path / ".config/environment.d/50-bigrabbit.conf").exists()


def test_standalone_release_without_uv(install, tmp_path):
    (tmp_path / "tools/uv").unlink()
    install("--yes")
    br = installed_br(
        tmp_path / ".bigrabbit", tmp_path / ".local/bin", tmp_path / ".config/environment.d"
    )
    app, cache = origins(br)
    base = "https://github.com/ProjectDMX/BigRabbit/releases/download/"
    match = re.fullmatch(
        r"v([^/]+)/bigrabbit-\1-cp312-cp312-linux_x86_64.whl", app.removeprefix(base)
    )
    assert app.startswith(base) and match
    version = match.group(1)
    assert (
        cache
        == f"{base}v{version}/bigrabbit_kernel_cache-{version}+cu130-py3-none-linux_x86_64.whl"
    )


def test_custom_paths_and_sources(install, tmp_path):
    home, bin_dir, config = (tmp_path / name for name in ("app", "bin", "config"))
    options = dict(
        BIGRABBIT_HOME=home,
        BIGRABBIT_BIN_DIR=bin_dir,
        BIGRABBIT_ENV_DIR=config,
        BIGRABBIT_REPO="owner/repo",
    )
    install("-y", **options)
    br = installed_br(home, bin_dir, config)
    app, cache = origins(br)
    assert all(
        url.startswith("https://github.com/owner/repo/releases/download/") for url in (app, cache)
    )

    dist = tmp_path / "dist"
    wheel_pair(dist, "bundled")
    install("-y", **options)
    assert origins(br) == ["bundled", "bundled cache"]

    wheel_pair(tmp_path, "local")
    install("-y", BIGRABBIT_WHEEL=tmp_path / APP, **options)
    assert origins(br) == ["local", "local cache"]
    install(
        "-y", BIGRABBIT_WHEEL=tmp_path / APP, BIGRABBIT_KERNEL_CACHE_WHEEL=dist / CACHE, **options
    )
    assert origins(br) == ["local", "bundled cache"]

    urls = [f"https://example.org/{name}" for name in (APP, CACHE)]
    install("-y", BIGRABBIT_WHEEL=urls[0], BIGRABBIT_KERNEL_CACHE_WHEEL=urls[1], **options)
    assert origins(br) == urls


@pytest.mark.parametrize("existing", [False, True])
def test_failure_preserves_working_command_and_allows_retry(install, tmp_path, existing):
    dist = tmp_path / "dist"
    br = tmp_path / ".local/bin/br"
    if existing:
        wheel_pair(dist, "old")
        install("-y")
    else:
        br.parent.mkdir(parents=True)
        br.write_text("#!/bin/sh\necho original\n")
        br.chmod(0o755)
    before = origins(br)
    wheel_pair(dist, "new")
    for failure in ("missing dependency", "broken"):
        (dist / APP).write_text(failure)
        install("-y", ok=False)
        assert origins(br) == before

    (dist / APP).write_text("new")
    install("-y")
    assert origins(br) == ["new", "new cache"]
