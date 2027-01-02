"""`br doctor` environment self-check: read-only, report only, never repairs.

The verdict logic lives here so it is pure and stdlib-only (no torch, no NVML,
no filesystem): every check function takes an already-collected environment and
returns a :class:`Check`. The CLI collector (``bigrabbit.cli.doctor``) gathers
real readings -- GPU via NVML/nvidia-smi, dependencies via importlib, disk via
shutil, ports via a bind probe, cgroup limits via the same ``bigrabbit.utils``
helpers the engine uses -- and feeds them into these functions. That split is
what lets the mirror suite (tests/mirror/test_g09_doctor_mirror.py) exercise
every verdict against injected fake environments, on any machine.

Report-only contract:
  * nothing here writes, installs, downloads, or starts anything;
  * the GPU query path is driver-level and read-only (no CUDA context, no
    compute resource is touched);
  * each finding carries an actionable hint; the exit code is 1 only when a
    check FAILs, so scripts and CI can gate on ``br doctor``.
"""
from __future__ import annotations

import re
import socket
from dataclasses import dataclass, field

# Verdicts. FAIL blocks startup (exit code 1); WARN and SKIP do not.
PASS = "pass"
WARN = "warn"
FAIL = "fail"
SKIP = "skip"

# Engine contract, mirrored from bigrabbit.hardware.gpu_problem: CUDA 13 needs
# driver 580 or newer, and the runtime needs an Ampere-or-newer GPU.
MIN_DRIVER_MAJOR = 580
ENGINE_CUDA_MAJOR = 13
MIN_COMPUTE_CAPABILITY_MAJOR = 8

# Default disk headroom reserved for KV spill beyond the model weights.
DEFAULT_KV_RESERVE = 4 * 1024**3

# The serving default (br serve); the engine then uses the next port.
DEFAULT_PORT = 1919
DEFAULT_HOST = "127.0.0.1"


@dataclass(frozen=True)
class Check:
    """One check's verdict. ``hints`` are the executable repair suggestions;
    doctor itself never acts on them."""

    name: str
    verdict: str
    summary: str
    details: tuple[str, ...] = ()
    hints: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "verdict": self.verdict,
            "summary": self.summary,
            "details": list(self.details),
            "hints": list(self.hints),
        }


def _gib(size: int | None) -> str:
    if size is None:
        return "unknown"
    return f"{size / 1024**3:.1f} GiB"


def _version_tuple(version: str) -> tuple[int, ...]:
    """Numeric prefix of a version string, e.g. '2.11.0+cu130' -> (2, 11, 0).
    Local/build tags ('+cu130') and pre-release suffixes are dropped; the
    fallback checker only needs coarse ordering for the pyproject
    floor/ceiling ranges."""
    release = re.split(r"[+]", version, 1)[0]
    return tuple(int(part) for part in re.findall(r"\d+", release)[:4]) or (0,)


def _pad(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def _compatible_release(version: tuple[int, ...], spec: tuple[int, ...]) -> bool:
    """PEP 440 ``~=``: >= spec and < spec with the last component bumped."""
    if len(spec) < 2:
        return version >= spec
    upper = spec[:-1] + (spec[-1] + 1,)
    return version >= spec and version < upper


def evaluate(version: str, specifier: str) -> tuple[bool, tuple[str, ...]]:
    """Does ``version`` satisfy a PEP 440-style ``specifier``?

    Returns ``(satisfied, unparsed_clauses)``. ``packaging`` (exact) is used
    when importable; an ``InvalidSpecifier``/``InvalidVersion`` falls through
    to the stdlib checker instead of crashing -- doctor must not traceback on
    a malformed clause. Clauses neither backend can parse impose NO constraint: the check
    is skipped (treated as satisfied) and the unparsed text is returned so
    the report can say so. A false FAIL caused by doctor's own parsing limits
    is worse than a skipped check."""
    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
        from packaging.version import InvalidVersion

        try:
            return SpecifierSet(specifier).contains(version), ()
        except (InvalidSpecifier, InvalidVersion):
            # Malformed clause (InvalidSpecifier) or malformed version inside
            # an otherwise-valid clause (InvalidVersion, e.g. '==='): let the
            # stdlib checker try instead of crashing doctor.
            pass
    except ImportError:
        pass
    return _fallback_evaluate(version, specifier)


def _fallback_evaluate(version: str, specifier: str) -> tuple[bool, tuple[str, ...]]:
    """Stdlib checker: good enough for the pyproject floor/ceiling ranges
    BigRabbit declares. Unparseable clauses are skipped (no constraint),
    never turned into a failure."""
    got = _version_tuple(version)
    unparsed: list[str] = []
    ok = True
    for clause in specifier.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.match(r"^(==|!=|~=|>=|<=|>|<)\s*(.+)$", clause)
        if match is None:
            unparsed.append(clause)
            continue
        op, raw = match.groups()
        want = _version_tuple(raw)
        got, want = _pad(got, want)
        ok = {
            "==": got == want,
            "!=": got != want,
            ">=": got >= want,
            "<=": got <= want,
            ">": got > want,
            "<": got < want,
            "~=": _compatible_release(got, want),
        }[op]
        if not ok:
            break
    if unparsed:
        # The version contract for this dependency is (partly) unknown to us;
        # skip the check rather than guess or fail.
        return True, tuple(unparsed)
    return ok, ()


def satisfies(version: str, specifier: str) -> bool:
    """Boolean form of :func:`evaluate` (unparseable clauses count as no
    constraint, i.e. satisfied -- see there)."""
    return evaluate(version, specifier)[0]


def check_gpu(gpus: list[dict] | None, driver_version: str | None = None) -> Check:
    """GPU presence, model, memory, driver and CUDA support.

    ``gpus`` entries carry the collected fields: ``name``, ``memory_total``
    (bytes), ``capability`` (major, minor); None means the driver did not
    report it. ``driver_version`` is the host driver string. Verdicts mirror
    the startup contract in bigrabbit.hardware: no GPU, a driver older than
    580 (CUDA 13), or a pre-Ampere GPU all FAIL.
    """
    if not gpus:
        return Check(
            "gpu", FAIL,
            "No NVIDIA GPU detected",
            hints=(
                "Check that nvidia-smi lists a GPU.",
                f"Install NVIDIA driver {MIN_DRIVER_MAJOR} or newer (CUDA {ENGINE_CUDA_MAJOR}).",
            ),
        )
    driver_version = driver_version or next(
        (g.get("driver_version") for g in gpus if g.get("driver_version")), None)
    details = [f"{len(gpus)} GPU(s)"]
    hints: list[str] = []
    verdict = PASS
    for gpu in gpus:
        line = [str(gpu.get("name") or "unknown GPU")]
        if gpu.get("memory_total") is not None:
            line.append(f"VRAM {_gib(gpu['memory_total'])}")
        capability = gpu.get("capability")
        if capability is not None:
            line.append(f"compute capability {capability[0]}.{capability[1]}")
        details.append(", ".join(line))
        if capability is not None and capability[0] < MIN_COMPUTE_CAPABILITY_MAJOR:
            verdict = FAIL
            hints.append(
                f"{gpu.get('name', 'GPU')} is pre-Ampere; BigRabbit needs compute capability "
                f"{MIN_COMPUTE_CAPABILITY_MAJOR}.0 or newer.")
    if driver_version is None:
        if verdict is PASS:
            verdict = WARN
        details.append("driver version unreadable")
        hints.append("Could not read the driver version; check `nvidia-smi` output manually.")
    else:
        details.append(f"driver {driver_version}")
        major = int(driver_version.split(".")[0]) if driver_version.split(".")[0].isdigit() else 0
        if major < MIN_DRIVER_MAJOR:
            verdict = FAIL
            hints.append(
                f"NVIDIA driver {driver_version} is too old. Install driver "
                f"{MIN_DRIVER_MAJOR} or newer for CUDA {ENGINE_CUDA_MAJOR}.")
    return Check("gpu", verdict, details[0], tuple(details[1:]), tuple(hints))


def check_python(python_version: str, requires_python: str,
                 deps: list[tuple[str, str, str | None]]) -> Check:
    """Python version vs ``requires-python`` and every declared dependency
    (module, specifier, installed version or None when not importable).
    A too-old interpreter, a missing module or an out-of-range version all
    FAIL: the pyproject ranges are the runtime contract."""
    details: list[str] = [f"python {python_version} ({requires_python})"]
    hints: list[str] = []
    verdict = PASS
    if python_version:
        satisfied, unparsed = evaluate(python_version, requires_python)
        if unparsed:
            details.append(f"python version check skipped: {requires_python!r} "
                           f"not parseable (treated as no constraint)")
        elif not satisfied:
            verdict = FAIL
            details.append(f"python {python_version} does not satisfy {requires_python!r}")
            hints.append(f"Install a Python interpreter matching {requires_python!r}.")
    missing = []
    mismatched = []
    skipped = []
    checked = 0
    for module, specifier, installed in deps:
        if installed is None:
            missing.append(module)
            continue
        satisfied, unparsed = evaluate(installed, specifier)
        if unparsed:
            # The clause is beyond our parsers: skip this version check and
            # say so, rather than FAIL on doctor's own parsing limits.
            skipped.append(f"{module} ({specifier})")
            checked += 1
        elif not satisfied:
            mismatched.append(f"{module} {installed} (needs {specifier})")
        else:
            checked += 1
    if missing:
        verdict = FAIL
        details.append("not installed: " + ", ".join(sorted(missing)))
        hints.append("Install the missing dependencies, e.g. `pip install -e '.[accel]'` "
                     "in the BigRabbit checkout.")
    if mismatched:
        verdict = FAIL
        details.append("version mismatch: " + "; ".join(sorted(mismatched)))
        hints.append("Re-resolve the environment against pyproject.toml "
                     "(e.g. `uv pip install -e .`).")
    if skipped:
        details.append("version check skipped (unparseable specifier, treated as "
                       "no constraint): " + "; ".join(sorted(skipped)))
    if verdict is PASS:
        details.append(f"{checked}/{len(deps)} declared dependencies satisfied"
                       if skipped else
                       f"{len(deps)} declared dependencies satisfied")
    return Check("python", verdict,
                 f"python {python_version}" if python_version else "python environment",
                 tuple(details[1:]), tuple(hints))


def check_disk(weights_bytes: int | None, kv_reserve: int, free_bytes: int | None) -> Check:
    """Free disk vs model weights plus KV reserve. The reserve echoes the
    host-KV headroom idea from #32: weights alone are not enough, serving also
    spills KV/scratch to disk. ``weights_bytes=None`` (no model directory
    given) SKIPs the check."""
    if weights_bytes is None or free_bytes is None:
        why = ("no model weights size known" if weights_bytes is None
               else "no readable filesystem to measure")
        return Check("disk", SKIP, "disk space not checked",
                     details=(why,),
                     hints=("Pass --model-dir to check disk space against the model weights.",))
    required = weights_bytes + kv_reserve
    details = (f"free {_gib(free_bytes)}, weights {_gib(weights_bytes)}, "
               f"KV reserve {_gib(kv_reserve)}")
    if free_bytes >= required:
        return Check("disk", PASS, f"{_gib(free_bytes)} free", (details,))
    if free_bytes >= weights_bytes:
        return Check("disk", WARN, f"{_gib(free_bytes)} free",
                     (details, f"KV reserve short by {_gib(required - free_bytes)}"),
                     (f"Free space covers the weights but not the {_gib(kv_reserve)} KV "
                      "reserve. Clean up disk or lower the reserve with --kv-reserve.",))
    return Check("disk", FAIL, f"{_gib(free_bytes)} free",
                 (details, f"short by {_gib(required - free_bytes)} for weights + KV reserve"),
                 ("Free enough disk for the model weights plus KV reserve before serving "
                  "(download cache, temp files and the BRW fast-load format all consume disk).",))


def _default_bind(host: str, port: int) -> str | None:
    """Real bind probe: None when the port is bindable, else the error text."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, port))
    except OSError as exc:
        return str(exc)
    return None


def check_port(port: int, host: str = DEFAULT_HOST,
               bind=None) -> Check:
    """Availability of the serving port and the engine port (port+1), by
    binding -- the same reservation rule as ports.check_serve_ports, without
    touching any running server. ``bind`` is injectable for tests."""
    bind = bind or _default_bind
    if not 1 <= port <= 65534:
        return Check("port", FAIL, f"port {port} out of range",
                     details=("--port must be between 1 and 65534 to leave room for the "
                              "next port (the engine uses it).",),
                     hints=("Choose a --port between 1 and 65534.",))
    details = []
    verdict = PASS
    hints = []
    for role, number in (("API", port), ("engine", port + 1)):
        error = bind(host, number)
        if error is None:
            details.append(f"{role} {host}:{number} is free")
        else:
            verdict = FAIL
            details.append(f"{role} {host}:{number} is in use ({error})")
            hints.append(f"{role} port {number} is occupied. Stop the process holding it "
                         f"or choose another --port.")
    return Check("port", verdict, f"port {port}", tuple(details), tuple(hints))


def check_model_integrity(files: list[dict] | None, manifest: dict | None = None,
                          hasher=None, location: str = "model directory",
                          skip_checksum: bool = False,
                          location_exists: bool = True) -> Check:
    """Model weights presence and readability; checksums only when a manifest
    exists (kept S: no manifest, no hashing).

    ``files`` entries: {"path", "size", "readable"}. ``manifest``: {"files":
    {name: sha256}} (a bare hex string or {"sha256": ...}). ``hasher`` maps a
    path to its sha256 hex or None when unreadable."""
    if files is None:
        return Check("model", SKIP, "model files not checked",
                     details=("no model directory given",),
                     hints=("Pass --model-dir (or leave one configured) to check model files.",))
    if not location_exists:
        return Check("model", FAIL, "model directory not found",
                     details=(location,),
                     hints=(f"{location} does not exist. Point --model-dir at the model "
                            "directory, or fetch the model with `br start` first.",))
    unreadable = [f["path"] for f in files if not f.get("readable", True)]
    weights = [f for f in files if f.get("weight", True)]
    details = [f"{len(weights)} weight file(s) under {location}"]
    hints: list[str] = []
    if unreadable:
        details.append("unreadable: " + ", ".join(unreadable))
        hints.append("Fix permissions on the unreadable files (chmod/chown) or move them "
                     "to a readable directory.")
        return Check("model", FAIL, "model files not readable", tuple(details), tuple(hints))
    if not weights:
        details.append("no weight files found")
        return Check("model", WARN, "no model weights found", tuple(details),
                     ("No .gguf/.safetensors files here. Point --model-dir at the model "
                      "directory, or fetch the model with `br start` first.",))
    if manifest is None:
        details.append("no manifest found; checksum verification skipped")
        return Check("model", PASS, "model files present and readable", tuple(details))
    entries = manifest.get("files") or {}
    by_name = {f["path"].rsplit("/", 1)[-1]: f for f in files}
    missing = sorted(name for name in entries if name not in by_name)
    if missing:
        details.append("missing per manifest: " + ", ".join(missing))
        hints.append("Re-download the missing files listed in the manifest.")
        return Check("model", FAIL, "manifest files missing", tuple(details), tuple(hints))
    if skip_checksum or hasher is None:
        details.append("checksum verification skipped")
        return Check("model", PASS, "model files present (checksums skipped)", tuple(details))
    bad = []
    for name, entry in entries.items():
        expected = entry.get("sha256") if isinstance(entry, dict) else entry
        actual = hasher(by_name[name]["path"])
        if actual is None or (expected and actual.lower() != str(expected).lower()):
            bad.append(name)
    if bad:
        details.append("checksum mismatch: " + ", ".join(sorted(bad)))
        hints.append("Checksum mismatch means a truncated or corrupt download. "
                     "Re-download the affected files.")
        return Check("model", FAIL, "checksum mismatch", tuple(details), tuple(hints))
    details.append(f"all {len(entries)} manifest checksums verified")
    return Check("model", PASS, "model files present, checksums OK", tuple(details))


def check_cgroup(limit: int | None, headroom: int | None, mem_total: int | None = None) -> Check:
    """cgroup memory limit as the engine will see it. The numbers come from
    the very helpers the engine sizes its host KV tier with (#32:
    bigrabbit.utils.cgroup_mem_limit / cgroup_mem_headroom), so what doctor
    reports is what the engine honors."""
    details: list[str] = []
    hints: list[str] = []
    if limit is None:
        details.append("no cgroup memory limit (host or unlimited container)")
        if mem_total is not None:
            details.append(f"host RAM {_gib(mem_total)}")
        return Check("cgroup", PASS, "no memory limit", tuple(details))
    details.append(f"cgroup limit {_gib(limit)}")
    if headroom is not None:
        details.append(f"headroom {_gib(headroom)} (limit minus current usage)")
    if mem_total is not None:
        details.append(f"host RAM {_gib(mem_total)}")
    details.append("the engine clamps its host KV budget to these figures")
    verdict = PASS
    if headroom is not None and headroom == 0:
        verdict = WARN
        hints.append("The cgroup memory limit is fully used; the engine will size its host "
                     "KV tier to zero. Free memory or raise the container limit.")
    return Check("cgroup", verdict, f"limit {_gib(limit)}", tuple(details), tuple(hints))


@dataclass
class DoctorEnv:
    """Everything the checks need, already collected. Fields left at None are
    reported as SKIP rather than guessed."""

    gpus: list[dict] | None = None
    driver_version: str | None = None
    python_version: str = ""
    requires_python: str = ">=3.10"
    deps: list[tuple[str, str, str | None]] = field(default_factory=list)
    free_bytes: int | None = None
    weights_bytes: int | None = None
    kv_reserve: int = DEFAULT_KV_RESERVE
    port: int = DEFAULT_PORT
    host: str = DEFAULT_HOST
    bind: object = None
    model_files: list[dict] | None = None
    model_location: str = "model directory"
    model_location_exists: bool = True
    manifest: dict | None = None
    hasher: object = None
    skip_checksum: bool = False
    cgroup_limit: int | None = None
    cgroup_headroom: int | None = None
    mem_total: int | None = None


def run_doctor(env: DoctorEnv) -> list[Check]:
    """Run every check in report order. Pure: the environment was collected
    by the caller (or injected by a test)."""
    return [
        check_gpu(env.gpus, env.driver_version),
        check_python(env.python_version, env.requires_python, env.deps),
        check_disk(env.weights_bytes, env.kv_reserve, env.free_bytes),
        check_port(env.port, env.host, env.bind),
        check_model_integrity(env.model_files, env.manifest, env.hasher,
                              env.model_location, env.skip_checksum,
                              env.model_location_exists),
        check_cgroup(env.cgroup_limit, env.cgroup_headroom, env.mem_total),
    ]


def exit_code(checks: list[Check]) -> int:
    """0 when nothing FAILs (pass/warn/skip are fine), 1 on any fail."""
    return 1 if any(c.verdict == FAIL for c in checks) else 0


def format_report(checks: list[Check]) -> str:
    """Human-readable summary: one line per check plus details and hints."""
    lines = ["br doctor -- environment check (report only; nothing is modified)", ""]
    width = max((len(c.name) for c in checks), default=4)
    for check in checks:
        lines.append(f"  [{check.verdict:>4}] {check.name:<{width}}  {check.summary}")
        for detail in check.details:
            lines.append(f"          {detail}")
        for hint in check.hints:
            lines.append(f"          fix: {hint}")
    counts = {v: sum(1 for c in checks if c.verdict == v) for v in (PASS, WARN, FAIL, SKIP)}
    lines.append("")
    lines.append(f"Summary: {counts[PASS]} pass, {counts[WARN]} warn, "
                 f"{counts[FAIL]} fail, {counts[SKIP]} skip")
    if counts[FAIL]:
        lines.append("br doctor found problems that block serving (exit code 1). "
                     "It changes nothing; apply the fixes above and re-run.")
    return "\n".join(lines)


def format_report_json(checks: list[Check]) -> str:
    """Machine-readable report for scripts (same data as format_report)."""
    import json

    code = exit_code(checks)
    return json.dumps(
        {"overall": "fail" if code else "ok", "exit_code": code,
         "checks": [c.to_dict() for c in checks]},
        indent=2)
