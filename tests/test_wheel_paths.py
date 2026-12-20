import subprocess
import sys
from zipfile import ZipFile

import pytest


def compile_library(output, *flags, label="src/kernel.c"):
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-o", output, "-x", "c", "-", "-x", "none", *flags],
        input=f'extern int puts(const char *); int show(void) {{ return puts("{label}"); }}',
        text=True,
        check=True,
    )


def wheel(tmp_path, package, *flags, **kwargs):
    library = tmp_path / "kernel.so"
    compile_library(library, *flags, **kwargs)
    path = tmp_path / f"{package}-1.0-py3-none-linux_x86_64.whl"
    with ZipFile(path, "w") as archive:
        archive.write(library, f"{package}/nested/kernel.so")
        archive.writestr(f"{package}/README.txt", "/tmp/build/example.c")
    return path


def check(*wheels):
    return subprocess.run(
        [sys.executable, "scripts/ci/check-wheel-paths.py", *wheels],
        capture_output=True,
        text=True,
    )


def test_portable_wheels(tmp_path):
    runtime = wheel(tmp_path, "bigrabbit")
    cache = wheel(tmp_path, "bigrabbit_kernel_cache", "-Wl,-rpath,$ORIGIN:${ORIGIN}/../lib")
    result = check(runtime, cache)
    assert result.returncode == 0, result.stdout + result.stderr


def assert_rejected(result, bad, package):
    diagnostics = result.stdout + result.stderr
    assert result.returncode != 0
    assert bad.name in diagnostics
    assert f"{package}/nested/kernel.so" in diagnostics


@pytest.mark.parametrize("label", ["/home/builder/src/k.c", "/tmp/build/k.c"])
def test_rejects_runtime_build_path(tmp_path, label):
    runtime = wheel(tmp_path, "bigrabbit", label=label)
    assert_rejected(check(runtime), runtime, "bigrabbit")


@pytest.mark.parametrize("leak", ["RPATH", "RUNPATH", "NEEDED"])
def test_rejects_absolute_path_in_second_wheel(tmp_path, leak):
    runtime = wheel(tmp_path, "bigrabbit")
    package = "bigrabbit_kernel_cache"
    if leak == "NEEDED":
        dependency = tmp_path / "libvendor.so"
        compile_library(dependency, "-Wl,-soname,/opt/vendor/libvendor.so")
        bad = wheel(tmp_path, package, "-Wl,--no-as-needed", dependency)
    else:
        tags = "disable" if leak == "RPATH" else "enable"
        bad = wheel(tmp_path, package, f"-Wl,--{tags}-new-dtags,-rpath,$ORIGIN:/opt/vendor")
    assert_rejected(check(runtime, bad), bad, package)
