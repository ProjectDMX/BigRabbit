"""Model choices and storage for the first-run picker. The catalog is not a support list."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from functools import cache, cached_property
from pathlib import Path

import pynvml as nv
from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from bigrabbit.daemon import client
from bigrabbit.gpu_select import parse_gpu_spec
from bigrabbit.hardware import gpu_problem, visible_mask
from bigrabbit.guards import offers_guard
from bigrabbit.hub import CHECKPOINT_FILES, pending_bytes
from bigrabbit.nvml import read

from .catalog import DEFAULT_MODEL, GIB, VERSIONS, Choice, Version, check_gguf, gguf_files, locate


@cache
def system_info() -> str:
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GIB
    driver = read(nv.nvmlSystemGetDriverVersion)
    header = f"{ram:.0f} GiB RAM  ·  driver {driver or 'unknown'}"
    mask = visible_mask()
    if mask is not None:
        # A numeric CUDA ordinal need not be the same card as that NVML index.
        mapping = "  ·  ".join(f"GPU {i} → {entry}" for i, entry in enumerate(mask))
        return f"{header}\nCUDA_VISIBLE_DEVICES ({len(mask)} visible)  {mapping}"
    cards = []
    for index in range(read(nv.nvmlDeviceGetCount) or 0):
        handle = read(nv.nvmlDeviceGetHandleByIndex, index)
        if handle is None:
            continue
        name = read(nv.nvmlDeviceGetName, handle) or "NVIDIA"
        memory = read(nv.nvmlDeviceGetMemoryInfo, handle)
        card = f"GPU {index}  {name.removeprefix('NVIDIA GeForce ')}"
        if memory:
            card += f"  {memory.free/GIB:.1f}/{memory.total/GIB:.0f} GiB free"
        cards.append(card)
    hardware = "  ·  ".join(cards) or "NVIDIA GPU not detected"
    return f"{header}\n{hardware}"


def available(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def _link_shards(folder: Path, parts: list[Path]) -> None:
    """Give the GGUF reader adjacent filenames without changing any source directory."""
    links = {Path(p.name): p for p in parts}
    for root in dict.fromkeys(d for p in parts for d in (p.parent, p.parent.parent)):
        for pattern in ("*mmproj*.gguf", "MTP/mtp-*.gguf"):
            for companion in root.glob(pattern):
                links.setdefault(companion.relative_to(root), companion)
    for name, source in links.items():
        target = folder / name
        if target.is_symlink():
            if target.readlink() == source:
                continue
            target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)


def _gguf_path(choice: Choice, cache: Path, local_only: bool) -> str:
    v = choice.version
    parts = choice.parts.copy()
    revision = choice.revision
    if choice.missing:
        root = Path(snapshot_download(v.repo, cache_dir=cache, local_files_only=local_only,
                                      allow_patterns=list(choice.missing), revision=revision))
        revision = root.name
        parts.update((name, root / name) for name in choice.missing)
    first = parts[v.first]
    if any(p.parent != first.parent for p in parts.values()):
        first = cache / ".bigrabbit" / v.repo / (revision or "local") / v.first
        if not local_only:
            _link_shards(first.parent, [parts[name] for name in v.files])
    try:
        check_gguf(first)
    except FileNotFoundError as exc:
        raise LocalEntryNotFoundError(str(exc)) from exc
    return str(first)


@dataclass
class Settings:
    model: str = DEFAULT_MODEL
    gguf_file: str = ""
    local_models: list[str] = field(default_factory=list)
    model_dir: str = ""
    port: int = 1919
    gpu: str = ""
    context: int | None = None
    kv_dtype: str = "auto"
    safety_config: str | None = None
    no_dsh: bool = False

    @property
    def cache(self) -> Path:
        return Path(self.model_dir or constants.HF_HUB_CACHE).expanduser().absolute()

    def validate(self) -> None:
        if not 1 <= self.port <= 65534:
            raise ValueError("Choose --port between 1 and 65534 to leave the next port free for communication.")
        if self.context is not None and self.context < 1:
            raise ValueError("Context length must be positive.")
        if self.gpu:
            parse_gpu_spec(self.gpu)
        if self.model_dir:
            self.model_dir = str(self.cache)
            if self.cache.is_file():
                raise ValueError(f"Expected a cache directory at {self.cache}")
        if not self.model:
            raise ValueError("Enter a model directory, GGUF file or Hugging Face ID.")
        # A catalog entry keeps its Hub identity even when there is a local copy.
        if not self.version:
            if self.gguf_file:
                raise ValueError(f"Unknown GGUF selection: {self.gguf_file}")
            path = Path(self.model).expanduser()
            if path.is_dir() or (path.is_file() and path.suffix.lower() == ".gguf"):
                if path.is_file():
                    check_gguf(path)
                self.model = str(path.absolute())
            elif path.exists() or path.is_absolute() or self.model.startswith(".") or path.suffix.lower() == ".gguf":
                raise ValueError(f"Model path not found or not a checkpoint directory or GGUF file: {path}")
        if self.safety_config not in (None, "off"):
            plan = Path(self.safety_config).expanduser()
            if not plan.is_file():
                raise ValueError(f"Safety configuration not found: {plan}")
            self.safety_config = str(plan.absolute())

    def serve_args(self) -> list[str]:
        args = []
        if self.gpu:
            devices = parse_gpu_spec(self.gpu)
            args += ["--gpu", ",".join(devices), "--tp-size", str(len(devices))]
        if self.context:
            args += ["--max-seq-len-override", str(self.context)]
        if self.kv_dtype != "auto":
            args += ["--kv-dtype", self.kv_dtype]
        if self.safety_config:
            args += ["--safety-config", self.safety_config]
        if not self.gguf_file and not Path(self.model).is_absolute():
            args += ["--served-model-name", self.model.rsplit("/", 1)[-1]]
        return args

    @property
    def version(self) -> Version | None:
        return VERSIONS.get((self.model, self.gguf_file))

    @cached_property
    def checkpoint(self) -> Choice | None:
        if self.version:
            return locate(self.version, self.cache, list(map(Path, self.local_models)))
        return None

    @property
    def local(self) -> Path | None:
        if self.checkpoint:
            return self.checkpoint.local
        return Path(self.model) if Path(self.model).is_absolute() else None

    def has_plan(self) -> bool:
        if self.version and self.local is None:
            return self.version.guarded
        return offers_guard(str(self.local or self.model))

    def model_path(self, *, local_only: bool) -> str:
        if self.local:
            return str(self.local)
        if self.gguf_file:
            return _gguf_path(self.checkpoint, self.cache, local_only)
        root = snapshot_download(self.model, cache_dir=self.cache, local_files_only=local_only,
                                 allow_patterns=CHECKPOINT_FILES)
        if self.version and (missing := self.version.missing_files(Path(root))):
            raise LocalEntryNotFoundError(f"Incomplete checkpoint at {root}. Missing: {', '.join(missing)}")
        return root


def _memory_hint(settings: Settings, pending: int | None) -> None:
    path = settings.local
    item = settings.checkpoint
    if item and item.parts and item.cached:
        size = sum(p.stat().st_size for p in item.parts.values())
    elif path and path.is_file():
        size = sum(path.with_name(name).stat().st_size for name in gguf_files(path.name))
    elif item:
        size = item.version.gib * GIB
    elif path:
        size = sum(p.stat().st_size for p in path.glob("*.safetensors") if p.is_file())
    else:
        size = pending
    if not size:
        return
    try:
        with open("/proc/meminfo") as info:
            free = next((int(line.split()[1]) * 1024 for line in info if line.startswith("MemAvailable:")), None)
    except OSError:
        return
    if free is not None and size > free:
        amount = "~" if path or item else "at least "
        print(f"Memory warning  ·  {amount}{size / GIB:.1f} GiB of model files, {free / GIB:.1f} GiB RAM available. "
              "Offloading weights may strain host RAM. Consider freeing memory or choosing a smaller quantization. "
              "A shorter --context can reduce VRAM use.")


def show_plan(settings: Settings, *, reuse: bool = False) -> int | None:
    print(system_info())
    source = f"{settings.model}/{settings.gguf_file}" if settings.gguf_file else settings.model
    print(f"Model    {settings.local or source}")
    print(f"GPU      {settings.gpu or 'auto'}    Context  {settings.context or 'auto'}    KV  {settings.kv_dtype}")
    safety = settings.safety_config or ("auto (bundled)" if settings.has_plan() else "configuration required")
    print(f"Safety   {safety}")
    print(f"API      http://127.0.0.1:{settings.port}    {'API only' if settings.no_dsh else 'DSH Web'}")
    if reuse:
        print("Running model  ·  no download", flush=True)
        return 0
    item = settings.checkpoint
    if item:
        print(f"Files    ~{item.version.gib:g} GiB on disk  ·  RAM and VRAM use depends on offload and context")
    if settings.local or (item and item.cached):
        print("Local model  ·  no download")
        return 0
    print(f"Cache    {settings.cache}  ·  {available(settings.cache) / GIB:.1f} GiB free", flush=True)
    if constants.HF_HUB_OFFLINE:
        if item and item.missing_files:
            raise ValueError(f"Offline: incomplete checkpoint. Go online to download {', '.join(item.missing_files)}.")
        if item and item.parts:
            raise ValueError(f"Offline: incomplete GGUF cache ({len(item.parts)}/{item.version.shards} shards). "
                             "Go online to download the missing files.")
        print("Offline  ·  using cached files only")
        return None
    if item and item.version.shards:
        size = pending_bytes(settings.model, str(settings.cache), files=item.missing,
                             existing=item.parts, revision=item.revision)
    else:
        size = pending_bytes(settings.model, str(settings.cache))
    print(f"Download {size / GIB:.2f} GiB remaining", flush=True)
    return size


def check_download(settings: Settings, size: int | None, *, preview: bool = False) -> None:
    problems = []
    if size and size > available(settings.cache):
        problems.append(f"Not enough free space for {size / GIB:.2f} GiB. Choose another --model-dir.")
    if client.local_url() is not None:
        _memory_hint(settings, size)
        if problem := gpu_problem(parse_gpu_spec(settings.gpu) if settings.gpu else ()):
            problems.append(problem)
    if problems:
        message = "Cannot start. " + " ".join(problems)
        if preview:
            print(message)
        else:
            raise RuntimeError(message)
