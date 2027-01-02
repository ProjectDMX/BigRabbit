"""G09 mirror tests: `br doctor` verdict logic, exit code and report format.

Stdlib only, no torch/NVML: bigrabbit/doctor.py is loaded straight from its
file and every check is fed an injected fake environment -- fake GPU dicts,
fake disk numbers, injected bind probes, fake manifests and hashers -- so the
verdicts run anywhere python3 does, on any machine:

    python3 tests/mirror/test_g09_doctor_mirror.py   # exit 0 = all pass, 1 = a failure

Covered here:
  * gpu: presence, model/memory reporting, driver floor (580 for CUDA 13,
    the same contract as hardware.gpu_problem), pre-Ampere rejection, and the
    unreadable-driver warn path
  * python: requires-python satisfaction, missing modules, out-of-range
    versions against the pyproject-style specifiers (packaging when present,
    the stdlib fallback otherwise -- both must agree on these clauses), and
    garbage-specifier robustness (no traceback, no false FAIL -- G09r2)
  * pyproject parser: the CLI-layer _pyproject_dependencies() fed REALISTIC
    pyproject text (trailing # comments, [extras], PEP 508 markers) and the
    repo's real pyproject.toml -- every specifier must come out clean
    (the regression test that catches the G09r2 parse defect)
  * disk: weights + KV reserve vs free space (pass / reserve-short warn /
    hard fail / skip without a model directory)
  * port: bind-probe verdicts with an injected probe (free, in use, out of
    range, and the engine port = port+1 rule from ports.check_serve_ports)
  * model integrity: readability, no-manifest checksum skip, manifest missing
    files, checksum mismatch with a fake hasher, --skip-checksum
  * cgroup: the SAME helpers the engine uses (#32, bigrabbit.utils.
    cgroup_mem_limit / cgroup_mem_headroom) on synthetic cgroup files -- the
    doctor report must show the numbers the engine will honor
  * aggregation: run_doctor verdict order, exit code (0 unless a FAIL), and
    the human/JSON report shapes

Not mirror-able by design: the real collectors (NVML/nvidia-smi queries,
importlib metadata, shutil.disk_usage, socket binds, file hashing) in
bigrabbit/cli/doctor.py -- they are the IO layer around these pure verdicts,
verified on a real machine per the window checklist in report.md.
"""
import json
import re
import sys
import tempfile
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def _load(name: str, rel: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec: python 3.14 dataclasses resolves the defining
    # module through sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


doctor = _load("g09_doctor", "python/bigrabbit/doctor.py")
# The engine-side cgroup helpers (#32): doctor must reuse them, not reimplement.
utils_misc = _load("g09_utils_misc", "python/bigrabbit/utils/misc.py")

PASS, WARN, FAIL, SKIP = doctor.PASS, doctor.WARN, doctor.FAIL, doctor.SKIP

GPU_4090 = {"name": "NVIDIA GeForce RTX 4090", "memory_total": 24 * GIB,
            "capability": (8, 9), "driver_version": "580.82.07"}
GPU_A100 = {"name": "NVIDIA A100-SXM4-80GB", "memory_total": 80 * GIB,
            "capability": (8, 0), "driver_version": "580.82.07"}


# --- gpu -------------------------------------------------------------------

def test_gpu_pass_reports_model_memory_and_driver():
    check = doctor.check_gpu([GPU_4090, GPU_A100], driver_version="580.82.07")
    assert check.verdict == PASS, check
    assert "2 GPU(s)" in check.summary
    assert any("RTX 4090" in d and "24.0 GiB" in d for d in check.details), check.details
    assert any("580.82.07" in d for d in check.details), check.details
    assert not check.hints


def test_gpu_absent_is_a_fail():
    check = doctor.check_gpu([], driver_version="580.82.07")
    assert check.verdict == FAIL and "No NVIDIA GPU" in check.summary
    assert any("580" in h for h in check.hints), check.hints
    check = doctor.check_gpu(None)
    assert check.verdict == FAIL


def test_gpu_old_driver_fails_with_cuda13_hint():
    check = doctor.check_gpu([dict(GPU_4090, driver_version="570.86.10")])
    assert check.verdict == FAIL
    assert any("580" in h and "CUDA 13" in h for h in check.hints), check.hints


def test_gpu_pre_ampere_fails():
    check = doctor.check_gpu([{"name": "Tesla T4", "memory_total": 16 * GIB,
                               "capability": (7, 5), "driver_version": "580.82.07"}])
    assert check.verdict == FAIL
    assert any("Ampere" in h for h in check.hints), check.hints


def test_gpu_unreadable_driver_warns_but_keeps_pass():
    check = doctor.check_gpu([{"name": "RTX 4090", "memory_total": 24 * GIB,
                               "capability": (8, 9)}])
    assert check.verdict == WARN
    assert any("driver version" in d for d in check.details), check.details


# --- python / dependency contract ------------------------------------------

def test_satisfies_agrees_on_pyproject_style_clauses():
    # Whatever backend (packaging or the stdlib fallback) must rank these.
    assert doctor.satisfies("2.11.0", ">=2.11,<2.12")
    assert not doctor.satisfies("2.10.0", ">=2.11,<2.12")
    assert not doctor.satisfies("2.12.1", ">=2.11,<2.12")
    assert doctor.satisfies("3.12.3", ">=3.10")
    assert not doctor.satisfies("3.9.18", ">=3.10")
    assert doctor.satisfies("0.6.18.post1", "==0.6.18.post1") or \
        doctor.satisfies("0.6.18.post1", ">=0.6.18,<0.7")  # packaging treats post1 > 0.6.18
    assert doctor._version_tuple("2.11.0+cu130") == (2, 11, 0)
    assert doctor._compatible_release((5, 18, 0), (5, 18))  # ~= floor satisfied


def test_python_env_all_satisfied():
    check = doctor.check_python("3.12.3", ">=3.10",
                                [("torch", ">=2.11,<2.12", "2.11.0"),
                                 ("numpy", ">=2.0,<2.5", "2.3.2")])
    assert check.verdict == PASS
    assert any("2 declared" in d for d in check.details), check.details


def test_python_too_old_fails():
    check = doctor.check_python("3.9.18", ">=3.10", [("numpy", ">=2.0,<2.5", "2.3.2")])
    assert check.verdict == FAIL
    assert any("3.9.18" in d for d in check.details), check.details


def test_missing_dependency_fails_with_install_hint():
    check = doctor.check_python("3.12.3", ">=3.10",
                                [("torch", ">=2.11,<2.12", None),
                                 ("numpy", ">=2.0,<2.5", "2.3.2")])
    assert check.verdict == FAIL
    assert any("not installed" in d and "torch" in d for d in check.details), check.details
    assert any("pip install" in h for h in check.hints), check.hints


def test_version_out_of_contract_fails():
    check = doctor.check_python("3.12.3", ">=3.10",
                                [("transformers", "==5.16.1", "4.56.0")])
    assert check.verdict == FAIL
    assert any("version mismatch" in d and "transformers" in d for d in check.details)


# --- disk ------------------------------------------------------------------

def test_disk_pass_with_kv_reserve():
    check = doctor.check_disk(20 * GIB, 4 * GIB, 100 * GIB)
    assert check.verdict == PASS
    assert any("free 100.0 GiB" in d for d in check.details), check.details


def test_disk_warn_when_only_the_reserve_is_short():
    check = doctor.check_disk(20 * GIB, 4 * GIB, 22 * GIB)
    assert check.verdict == WARN
    assert any("KV reserve short" in d for d in check.details), check.details


def test_disk_fail_below_weights():
    check = doctor.check_disk(20 * GIB, 4 * GIB, 10 * GIB)
    assert check.verdict == FAIL
    assert any("short by" in d for d in check.details), check.details
    assert check.hints


def test_disk_skip_without_model_size():
    check = doctor.check_disk(None, 4 * GIB, 100 * GIB)
    assert check.verdict == SKIP
    assert any("--model-dir" in h for h in check.hints), check.hints


# --- port ------------------------------------------------------------------

def _busy_bind(busy):
    def bind(host, port):
        return "Address already in use" if port in busy else None
    return bind


def test_port_free_passes_both_api_and_engine():
    check = doctor.check_port(1919, "127.0.0.1", _busy_bind(set()))
    assert check.verdict == PASS
    assert any("1919 is free" in d for d in check.details), check.details
    assert any("1920 is free" in d for d in check.details), check.details


def test_port_in_use_fails_and_names_the_role():
    check = doctor.check_port(1919, "127.0.0.1", _busy_bind({1919}))
    assert check.verdict == FAIL
    assert any("API 127.0.0.1:1919 is in use" in d for d in check.details), check.details
    assert any("--port" in h for h in check.hints), check.hints
    # The engine port (port+1) is checked too.
    check = doctor.check_port(1919, "127.0.0.1", _busy_bind({1920}))
    assert check.verdict == FAIL
    assert any("engine 127.0.0.1:1920 is in use" in d for d in check.details), check.details


def test_port_out_of_range_fails():
    check = doctor.check_port(70000, "127.0.0.1", _busy_bind(set()))
    assert check.verdict == FAIL
    assert any("1 and 65534" in d for d in check.details), check.details


def test_default_bind_probe_is_a_real_socket_bind():
    # The default probe must actually bind a socket: busy port -> error text,
    # free port -> None. No fakes involved.
    import socket
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        busy = held.getsockname()[1]
        assert doctor._default_bind("127.0.0.1", busy) is not None
    # After the socket is closed the port is bindable again (probe returns None).
    assert doctor._default_bind("127.0.0.1", busy) is None


# --- model integrity --------------------------------------------------------

def _file(path, size=1024, readable=True, weight=True):
    return {"path": path, "size": size, "readable": readable, "weight": weight}


def test_model_skip_without_directory():
    check = doctor.check_model_integrity(None)
    assert check.verdict == SKIP


def test_model_missing_directory_fails():
    check = doctor.check_model_integrity([], location="/nope", location_exists=False)
    assert check.verdict == FAIL
    assert any("--model-dir" in h for h in check.hints), check.hints


def test_model_unreadable_files_fail():
    check = doctor.check_model_integrity(
        [_file("/m/model.gguf"), _file("/m/bad.gguf", readable=False)], location="/m")
    assert check.verdict == FAIL
    assert any("unreadable" in d and "bad.gguf" in d for d in check.details), check.details
    assert any("chmod" in h or "permissions" in h for h in check.hints), check.hints


def test_model_no_weights_warns():
    check = doctor.check_model_integrity([_file("/m/readme.txt", weight=False)], location="/m")
    assert check.verdict == WARN
    assert any("no weight files" in d for d in check.details), check.details


def test_model_without_manifest_skips_checksum():
    check = doctor.check_model_integrity([_file("/m/model.gguf")], manifest=None,
                                         hasher=lambda p: "x", location="/m")
    assert check.verdict == PASS
    assert any("checksum verification skipped" in d for d in check.details), check.details


def test_model_manifest_missing_file_fails():
    check = doctor.check_model_integrity(
        [_file("/m/model-00001.gguf")],
        manifest={"files": {"model-00001.gguf": "ab", "model-00002.gguf": "cd"}},
        hasher=lambda p: "ab", location="/m")
    assert check.verdict == FAIL
    assert any("missing per manifest" in d and "model-00002.gguf" in d
               for d in check.details), check.details


def test_model_checksum_mismatch_fails_with_fake_hasher():
    check = doctor.check_model_integrity(
        [_file("/m/model.gguf")],
        manifest={"files": {"model.gguf": {"sha256": "deadbeef"}}},
        hasher=lambda p: "cafebabe", location="/m")
    assert check.verdict == FAIL
    assert any("checksum mismatch" in d and "model.gguf" in d for d in check.details)
    assert any("Re-download" in h for h in check.hints), check.hints


def test_model_checksum_match_passes_and_skip_flag_honored():
    ok = doctor.check_model_integrity(
        [_file("/m/model.gguf")],
        manifest={"files": {"model.gguf": "DEADBEEF"}},
        hasher=lambda p: "deadbeef", location="/m")
    assert ok.verdict == PASS
    assert any("checksums verified" in d for d in ok.details), ok.details
    skipped = doctor.check_model_integrity(
        [_file("/m/model.gguf")],
        manifest={"files": {"model.gguf": "deadbeef"}},
        hasher=lambda p: "wrong", location="/m", skip_checksum=True)
    assert skipped.verdict == PASS
    assert any("checksum verification skipped" in d for d in skipped.details), skipped.details


# --- cgroup (reuse the #32 helpers on synthetic files) ----------------------

def test_cgroup_no_limit_passes_and_reports_host_ram():
    check = doctor.check_cgroup(None, None, mem_total=128 * GIB)
    assert check.verdict == PASS
    assert any("no cgroup memory limit" in d for d in check.details), check.details
    assert any("128.0 GiB" in d for d in check.details), check.details


def test_cgroup_limit_and_headroom_reported_as_the_engine_sees_them():
    """Same synthetic files as the #32 mirror tests: doctor's numbers must be
    exactly what bigrabbit.utils.cgroup_mem_limit / cgroup_mem_headroom give,
    because the engine sizes its host KV tier with those helpers."""
    with tempfile.TemporaryDirectory() as d:
        limit_path, current_path = Path(d) / "memory.max", Path(d) / "memory.current"
        limit_path.write_text("17179869184\n")   # 16 GiB
        current_path.write_text("4294967296\n")  # 4 GiB used
        limit = utils_misc.cgroup_mem_limit(str(limit_path))
        headroom = utils_misc.cgroup_mem_headroom(str(limit_path), str(current_path))
        assert limit == 16 * GIB and headroom == 12 * GIB
        check = doctor.check_cgroup(limit, headroom, mem_total=128 * GIB)
        assert check.verdict == PASS
        joined = " ".join(check.details)
        assert "16.0 GiB" in joined and "12.0 GiB" in joined, check.details
        assert any("engine clamps" in d for d in check.details), check.details


def test_cgroup_unlimited_and_zero_headroom():
    with tempfile.TemporaryDirectory() as d:
        limit_path, current_path = Path(d) / "memory.max", Path(d) / "memory.current"
        limit_path.write_text("max\n")
        current_path.write_text("4294967296\n")
        assert utils_misc.cgroup_mem_limit(str(limit_path)) is None
        check = doctor.check_cgroup(None, None)
        assert check.verdict == PASS
    with tempfile.TemporaryDirectory() as d:
        limit_path, current_path = Path(d) / "memory.max", Path(d) / "memory.current"
        limit_path.write_text("8589934592\n")
        current_path.write_text("8589934592\n")  # limit fully used
        limit = utils_misc.cgroup_mem_limit(str(limit_path))
        headroom = utils_misc.cgroup_mem_headroom(str(limit_path), str(current_path))
        assert headroom == 0
        check = doctor.check_cgroup(limit, headroom)
        assert check.verdict == WARN
        assert any("zero" in h or "Free memory" in h for h in check.hints), check.hints


# --- pyproject parser + specifier robustness (G09r2 regression) -------------
#
# Lesson from the G09r2 probe: mirror tests must feed the parser REALISTIC
# input -- trailing `#` comments, [extras], PEP 508 markers, stray closing
# quotes -- not just clean fake lines. The old parser only stripped `;`
# markers, so `"textual>=8,<9",  # br monitor` leaked the comment into the
# specifier; satisfies() then either crashed (packaging InvalidSpecifier) or
# reported a false "version mismatch" on healthy machines.

def _load_cli_doctor():
    """Load python/bigrabbit/cli/doctor.py under a synthetic package so its
    relative `from ..doctor import ...` resolves to the already-loaded verdict
    module -- without importing the torch-laden bigrabbit/__init__.py."""
    pkg = types.ModuleType("g09_cli_pkg")
    pkg.__path__ = []
    sub = types.ModuleType("g09_cli_pkg.cli")
    sub.__path__ = []
    sys.modules["g09_cli_pkg"] = pkg
    sys.modules["g09_cli_pkg.cli"] = sub
    pkg.doctor = doctor
    sys.modules["g09_cli_pkg.doctor"] = doctor
    return _load("g09_cli_pkg.cli.doctor", "python/bigrabbit/cli/doctor.py")


cli_doctor = _load_cli_doctor()

# Four line shapes the real pyproject.toml uses: plain, comment tail, extras,
# marker -- plus the exact probe cases from the orchestrator's G09r2 report.
SIMULATED_PYPROJECT = '''\
[project]
requires-python = ">=3.10"
dependencies = [
    "apache-tvm-ffi[cpp]==0.1.16", # includes ninja for runtime compilation
    "einops>=0.8,<1",
    # slot_cache: a standalone comment line, no quotes to extract
    "flashlib==0.3.0", # pin it
    "nvidia-ml-py>=12",  # NVML: GPU telemetry and per-process device memory
    "textual>=8,<9",  # br monitor
    "triton==3.6.0; platform_system == 'Linux'",
    "foo>=1; python_version<'3.12'",
]
'''

def _assert_specifiers_clean(deps):
    """Every specifier is either empty or starts with a comparison operator
    and contains no comment/quote/bracket/semicolon debris."""
    for name, spec in deps:
        assert spec == "" or re.match(r"^[=<>!~]", spec), (name, spec)
        assert not set(spec) & set('#"[];'), (name, spec)


def test_parser_cleans_simulated_pyproject_lines():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "pyproject.toml").write_text(SIMULATED_PYPROJECT)
        saved = cli_doctor._REPO_ROOT
        try:
            cli_doctor._REPO_ROOT = Path(d)
            requires, deps = cli_doctor._pyproject_dependencies()
        finally:
            cli_doctor._REPO_ROOT = saved
    assert requires == ">=3.10"
    got = dict(deps)
    # The exact probe cases: clean specifiers, extras and comments gone.
    assert got["apache-tvm-ffi"] == "==0.1.16"
    assert got["einops"] == ">=0.8,<1"
    assert got["flashlib"] == "==0.3.0"
    assert got["nvidia-ml-py"] == ">=12"
    assert got["textual"] == ">=8,<9"
    assert got["triton"] == "==3.6.0"       # marker dropped
    assert got["foo"] == ">=1"              # marker with inner quotes dropped
    _assert_specifiers_clean(deps)


def test_parser_clean_on_real_repo_pyproject():
    """Regression test for the G09r2 defect: run the parser against the
    repository's REAL pyproject.toml (checkout-local) and assert every
    specifier is clean. This is the check that would have caught the bug."""
    requires, deps = cli_doctor._pyproject_dependencies()  # reads repo pyproject.toml
    assert len(deps) >= 20, deps  # the core contract parsed, not the fallback list
    assert requires  # e.g. ">=3.10"
    by_name = dict(deps)
    for name in ("apache-tvm-ffi", "einops", "flashlib", "nvidia-ml-py",
                 "textual", "torch", "transformers", "triton"):
        assert name in by_name, name
    _assert_specifiers_clean(deps)


def test_satisfies_garbage_specifiers_never_raise():
    # Whatever backend is present (packaging or stdlib), a malformed clause
    # must not traceback -- doctor runs on the broken environments it reports on.
    for junk in ('[cpp]==0.1.16"', '==0.3.0", # pin it', "nonsense!!", "",
                 ">=12\"  # NVML", "; python_version<'3.12'", "==="):
        try:
            result = doctor.satisfies("1.2.3", junk)
        except Exception:
            raise AssertionError(f"satisfies raised on {junk!r}")
        assert isinstance(result, bool)


def test_check_python_skips_unparseable_specifier_without_failing():
    # The G09r2 failure mode: a garbage specifier used to yield "version
    # mismatch" (false FAIL) or an InvalidSpecifier traceback. It must now be
    # skipped with a note in details -- the verdict stays PASS.
    check = doctor.check_python("3.12.3", ">=3.10",
                                [("apache-tvm-ffi", '[cpp]==0.1.16"', "0.1.16"),
                                 ("numpy", ">=2.0,<2.5", "2.3.2")])
    assert check.verdict == PASS, check
    assert any("skipped" in d and "apache-tvm-ffi" in d for d in check.details), check.details
    # A genuinely mismatched version still FAILs (skip must not mask real breaks).
    check = doctor.check_python("3.12.3", ">=3.10",
                                [("apache-tvm-ffi", '[cpp]==0.1.16"', "9.9.9"),
                                 ("numpy", ">=2.0,<2.5", "1.26.0")])
    assert check.verdict == FAIL
    assert any("numpy" in d for d in check.details), check.details


# --- aggregation, exit code, report ----------------------------------------

def _env(**over):
    base = dict(
        gpus=[GPU_4090], driver_version="580.82.07",
        python_version="3.12.3", requires_python=">=3.10",
        deps=[("numpy", ">=2.0,<2.5", "2.3.2")],
        free_bytes=100 * GIB, weights_bytes=20 * GIB, kv_reserve=4 * GIB,
        port=1919, host="127.0.0.1", bind=_busy_bind(set()),
        model_files=[_file("/m/model.gguf")], model_location="/m",
        cgroup_limit=None, cgroup_headroom=None, mem_total=128 * GIB,
    )
    base.update(over)
    return doctor.DoctorEnv(**base)


def test_run_doctor_check_order_and_all_pass_exit_zero():
    checks = doctor.run_doctor(_env())
    assert [c.name for c in checks] == ["gpu", "python", "disk", "port", "model", "cgroup"]
    assert all(c.verdict == PASS for c in checks), [(c.name, c.verdict) for c in checks]
    assert doctor.exit_code(checks) == 0


def test_exit_code_is_one_only_on_fail():
    warns = doctor.run_doctor(_env(model_files=[_file("/m/readme.txt", weight=False)]))
    assert any(c.verdict == WARN for c in warns)
    assert doctor.exit_code(warns) == 0
    skipped = doctor.run_doctor(_env(model_files=None, weights_bytes=None))
    assert any(c.verdict == SKIP for c in skipped)
    assert doctor.exit_code(skipped) == 0
    failed = doctor.run_doctor(_env(gpus=[]))
    assert doctor.exit_code(failed) == 1


def test_format_report_lists_verdicts_details_and_hints():
    text = doctor.format_report(doctor.run_doctor(_env(gpus=[])))
    assert "br doctor" in text and "[fail]" in text and "gpu" in text
    assert "fix:" in text
    assert "1 fail" in text and "exit code 1" in text
    ok = doctor.format_report(doctor.run_doctor(_env()))
    assert "0 fail" in ok and "exit code" not in ok.split("Summary:")[-1]


def test_format_report_json_shape():
    doc = json.loads(doctor.format_report_json(doctor.run_doctor(_env(gpus=[]))))
    assert doc["overall"] == "fail" and doc["exit_code"] == 1
    assert {c["name"] for c in doc["checks"]} == {"gpu", "python", "disk", "port", "model", "cgroup"}
    gpu = next(c for c in doc["checks"] if c["name"] == "gpu")
    assert gpu["verdict"] == FAIL and gpu["hints"]
    ok = json.loads(doctor.format_report_json(doctor.run_doctor(_env())))
    assert ok["overall"] == "ok" and ok["exit_code"] == 0


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
