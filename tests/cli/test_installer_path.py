"""Run the public installer with offline wheels in a disposable terminal."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


INSTALLER = Path(__file__).resolve().parents[2] / "install.sh"
SOURCE = 'source <(curl -fsSL "$URL") --yes'


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    root = tmp_path_factory.mktemp("wheels")
    for tool in ("uv", "python3.12"):
        (root / tool).symlink_to(shutil.which(tool) or pytest.skip(f"requires {tool}"))
    config = root / "uv.toml"
    config.write_text("no-index = true\n")
    env = dict(
        HOME=str(root),
        PATH=f"{root}:{os.defpath}",
        UV_CONFIG_FILE=str(config),
        UV_PYTHON_DOWNLOADS="never",
    )
    # Matching uv's bundled backend keeps the wheel builds offline.
    uv = subprocess.check_output(["uv", "--version"], env=env, text=True).split()[1]

    def build(name, version, extra=""):
        project = root / name
        module = project / "src" / name
        module.mkdir(parents=True)
        cli = 'import sys\ndef main(): print("test br", *sys.argv[1:])\n'
        (module / "__init__.py").write_text(cli if name == "bigrabbit" else "")
        (project / "pyproject.toml").write_text(
            f"""
[build-system]
requires = ["uv_build=={uv}"]
build-backend = "uv_build"
[project]
name = "{name}"
version = "{version}"
{extra}
"""
        )
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", root], cwd=project, env=env, check=True
        )
        return str(next(root.glob(f"{name}-*.whl")))

    accel = ["flashinfer_python", "flashinfer_cubin", "flashinfer_jit_cache"]
    for name in accel:
        build(name, "0.6.18.post1" + ("+cu130" if name == "flashinfer_jit_cache" else ""))
    env["BIGRABBIT_WHEEL"] = build(
        "bigrabbit",
        "0.1.0",
        f'scripts.br = "bigrabbit:main"\noptional-dependencies.accel = {accel}',
    )
    env["BIGRABBIT_KERNEL_CACHE_WHEEL"] = build("bigrabbit_kernel_cache", "0.1.0+cu130")
    return dict(env, UV_FIND_LINKS=str(root))


@pytest.fixture
def terminal(tmp_path, packages):
    home = tmp_path / "home"
    home.mkdir()
    return dict(
        packages,
        HOME=str(home),
        URL=INSTALLER.as_uri(),
        BIGRABBIT_HOME=str(home / "data"),
        BIGRABBIT_ENV_DIR=str(home / "env"),
    )


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("mode", ["default", "custom", "failure"])
def test_source_installer(tmp_path, terminal, shell, mode):
    if shell == "zsh" and not shutil.which(shell):
        pytest.skip("requires zsh")
    home = Path(terminal["HOME"])
    target = home / ".local/bin"
    if mode == "custom":
        target = home / "my bin"
        terminal["BIGRABBIT_BIN_DIR"] = str(target)
    if mode == "failure":
        terminal["BIGRABBIT_WHEEL"] = str(home / "missing.whl")

    script = rf"""
set -- original 'two words'
trap ':' INT
snapshot() {{
    printf '%s\n' "$PWD" "$#" "$@"
    set -o
    trap
    if [[ -n ${{BASH_VERSION-}} ]]; then compgen -v; compgen -A function
    else typeset +; typeset +f; fi
}}
snapshot "$@" >before
{SOURCE}
printf '%s\n' "$?" "$PATH" >result
snapshot "$@" >after
"""
    if mode != "failure":
        script += rf"""
[[ $(command -v br) == "$TARGET/br" ]] || exit 1
br --help >help && br start >start || exit 1
{SOURCE}
printf '%s\n' "$?" "$PATH" >>result
"""
    flags = ["--norc", "-ic"] if shell == "bash" else ["-fic"]
    subprocess.run(
        [shell, *flags, script], cwd=tmp_path, env=dict(terminal, TARGET=str(target)), check=True
    )
    assert (tmp_path / "before").read_text() == (tmp_path / "after").read_text()
    startup = (".profile", ".bashrc", ".bash_profile", ".zshrc", ".zprofile", ".zshenv")
    assert not any((home / f).exists() for f in startup)
    status, path, *repeat = (tmp_path / "result").read_text().splitlines()
    if mode == "failure":
        assert status != "0" and path == terminal["PATH"]
    else:
        assert status == "0" and repeat == ["0", path]
        assert path.split(":").count(str(target)) == 1
        assert (tmp_path / "help").read_text() == "test br --help\n"
        assert (tmp_path / "start").read_text() == "test br start\n"


@pytest.mark.parametrize(
    "command", ['bash "$SCRIPT" --yes', 'curl -fsSL "$URL" | bash -s -- --yes']
)
def test_legacy_installer(tmp_path, terminal, command):
    subprocess.run(
        ["bash", "-c", command], cwd=tmp_path, env=dict(terminal, SCRIPT=str(INSTALLER)), check=True
    )
    br = Path(terminal["HOME"]) / ".local/bin/br"
    output = subprocess.check_output([br, "--help"], cwd=tmp_path, env=terminal, text=True)
    assert output == "test br --help\n"
