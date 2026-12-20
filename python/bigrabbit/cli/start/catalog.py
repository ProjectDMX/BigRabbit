"""Picker entries and checkpoint discovery. Manual model paths remain unrestricted."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from itertools import chain
from pathlib import Path

from huggingface_hub import constants

from bigrabbit.guards import offers_gguf_guard, offers_guard

GIB = 1 << 30


def gguf_files(first: str) -> tuple[str, ...]:
    """List the required siblings without parsing the tokenizer or mapping any weights."""
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", first)
    if not split:
        return (first,)
    stem, part, total = split.groups()
    if int(part) != 1 or not int(total):
        raise ValueError("Choose the first GGUF shard (-00001-of-...).")
    return tuple(f"{stem}-{i:05d}-of-{total}.gguf" for i in range(1, int(total) + 1))


def check_gguf(first: Path) -> None:
    names = gguf_files(first.name)
    for name in names:
        file = first.with_name(name)
        if not file.is_file() or (len(names) > 1 and not file.stat().st_size):
            raise FileNotFoundError(f"Missing GGUF shard: {file}")


@dataclass(frozen=True)
class Version:
    name: str
    repo: str
    gib: float
    shards: int = 0
    revision: str | None = None
    nowag_bits: int = 0
    required: tuple[str, ...] = ()

    def missing_files(self, root: Path) -> tuple[str, ...]:
        return tuple(name for name in self.required
                     if not (root / name).is_file() or not (root / name).stat().st_size)

    @property
    def hub_folder(self) -> str:
        return "models--" + self.repo.replace("/", "--")

    @property
    def first(self) -> str:
        if not self.shards:
            return ""
        stem = self.repo.split("/")[-1].removesuffix("-GGUF")
        return f"{self.name}/{stem}-{self.name}-00001-of-{self.shards:05d}.gguf"

    @property
    def files(self) -> tuple[str, ...]:
        return gguf_files(self.first) if self.shards else ()

    @property
    def label(self) -> str:
        return f"{self.name}  GGUF ×{self.shards}" if self.shards else self.name

    @cached_property
    def guarded(self) -> bool:
        if self.shards:
            return offers_gguf_guard(self.repo, self.name, self.shards)
        return offers_guard(self.repo)


FLASH = "unsloth/Qwen3.8-Flash-Next-GGUF"
QWEN = "unsloth/Qwen4-35B-A3B-GGUF"
TOKENIZER_COMPAT = ("tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json")
DEFAULT_MODEL = "Samfisheryu/Qwen3.8-flash-next-nowag-2bit"

# Different releases of the same quantization can have incompatible tensor layouts.
CATALOG = {
    "Qwen3.8-Flash-Next": (
        Version("2-bit", DEFAULT_MODEL, 91.6, nowag_bits=2),
        Version("UD-Q4_K_XL", FLASH, 103.7, 4),
        Version("UD-IQ3_XXS", FLASH, 77.9, 4, "681a69fde6ae9334a7f9405718a21fd4c85dc79a"),
        Version("UD-IQ3_XXS", FLASH, 76.3, 3, "f4286609079916ed607e9516f511070ab987430d"),
        Version("NVFP4", "RadixArk/Qwen3.8-Flash-Next-NVFP4", 126),
        Version("IQ2_XS", "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", 63.4, 2,
                "ed59f92082b1e93c0e96d60a8b11aab089b52f09"),
    ),
    "Qwen4-35B-A3B": (
        Version("UD-Q4_K_XL", QWEN, 33.8, 2),
        Version("UD-IQ3_XXS", QWEN, 26.8, 2),
        Version("FP8", "Qwen/Qwen4-35B-A3B-FP8", 56.1, required=TOKENIZER_COMPAT),
        Version("NVFP4", "RadixArk/Qwen4-35B-A3B-NVFP4", 43.7, required=TOKENIZER_COMPAT),
        Version("BF16", "Qwen/Qwen4-35B-A3B", 105.9, required=TOKENIZER_COMPAT),
    ),
    "GLM-5.3-Flash": (
        Version("UD-Q4_K_XL", "unsloth/GLM-5.3-Flash-GGUF", 186, 6),
        Version("NVFP4", "RadixArk/GLM-5.3-Flash-NVFP4", 189),
    ),
}
VERSIONS = {(v.repo, v.first): v for family in CATALOG.values() for v in family}


@dataclass(frozen=True)
class Choice:
    version: Version
    local: Path | None = None
    parts: dict[str, Path] = field(default_factory=dict)
    snapshot: str | None = None
    missing_files: tuple[str, ...] = ()

    @property
    def revision(self) -> str | None:
        return self.version.revision or self.snapshot

    @cached_property
    def missing(self) -> tuple[str, ...]:
        return tuple(name for name in self.version.files if name not in self.parts)

    @property
    def cached(self) -> bool:
        return self.local is not None or bool(self.parts and not self.missing)

    @cached_property
    def remaining(self) -> float:
        return self.version.gib - sum(p.stat().st_size for p in self.parts.values()) / GIB


def _caches(cache: Path):
    return dict.fromkeys((cache, Path(constants.HF_HUB_CACHE)))


def _roots(cache: Path, version: Version):
    repo = version.repo
    yield Path(repo).absolute()
    for base in _caches(cache):
        if version.nowag_bits:
            pattern = "nowag/manifest.json"
            for manifest in (base / pattern, *base.glob(f"*/{pattern}")):
                if manifest.is_file():
                    yield manifest.parent.parent
        if base.name == repo.split("/")[-1]:
            yield base
        yield base / repo
        yield base / repo.split("/")[-1]
        store = base / version.hub_folder
        reference = store / "refs" / "main"
        if reference.is_file():
            yield store / "snapshots" / reference.read_text().strip()
        yield from (store / "snapshots").glob("*")


def _has_weights(root: Path, version: Version) -> bool:
    if not (root / "config.json").is_file():
        return False
    index = root / "model.safetensors.index.json"
    try:
        names = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if not names:
            return False
        if version.nowag_bits:
            folder = root / "nowag"
            manifest = json.loads((folder / "manifest.json").read_text())
            if manifest["n_bits"] != version.nowag_bits:
                return False
            names.add(folder / manifest["codebook"]["file"])
            names.update(folder / layer[k] for layer in manifest["layers"] for k in ("file", "index"))
        return all((root / name).stat().st_size for name in names)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _gguf_dirs(version: Version, cache: Path, previous: list[Path]):
    first = Path(version.first).name
    for path in previous:
        if path.name == first:
            yield path.parent
        if path.is_symlink() and (target := path.resolve()).name == first:
            yield target.parent
    for base in _caches(cache):
        yield base
        yield base / version.name
        yield from base.glob(f"*/{version.name}")
    for root in _roots(cache, version):
        yield root / version.name
        yield root


def _snapshot_revision(directory: Path, version: Version) -> str | None:
    # A remembered path can point inside a Hub snapshot outside the current cache.
    folder = directory.resolve()
    root = folder.parent if folder.name == version.name else folder
    if root.parent.name == "snapshots" and root.parent.parent.name == version.hub_folder:
        return root.name
    return None


def _locate_gguf(version: Version, cache: Path, previous: list[Path]) -> Choice:
    files = {f: Path(f).name for f in version.files}
    manual, snapshots = {}, {}
    for directory in dict.fromkeys(_gguf_dirs(version, cache, previous)):
        found = {key: path.absolute() for key, name in files.items()
                 if (path := directory / name).is_file() and path.stat().st_size}
        if not found:
            continue
        if len(found) == len(files):
            return Choice(version, found[version.first], found)
        revision = _snapshot_revision(directory, version)
        if revision and version.revision and revision != version.revision:
            continue
        parts = snapshots.setdefault(revision, {}) if revision else manual
        for key, path in found.items():
            parts.setdefault(key, path)
    # Match loose files with one Hub revision. Identical filenames can span incompatible releases.
    best = Choice(version, parts=manual)
    for revision, stored in snapshots.items():
        parts = manual | stored
        if len(parts) > len(best.parts):
            best = Choice(version, parts=parts, snapshot=revision)
    return best


def locate(version: Version, cache: Path, previous: list[Path]) -> Choice:
    if version.shards:
        return _locate_gguf(version, cache, previous)
    remembered = (p for p in previous if version.nowag_bits or p.name == version.repo.split("/")[-1])
    missing = ()
    for folder in chain(remembered, _roots(cache, version)):
        if _has_weights(folder, version):
            missing = version.missing_files(folder)
            if not missing:
                return Choice(version, folder.absolute())
    return Choice(version, missing_files=missing)


def discover(cache: Path, previous: list[Path]) -> dict[str, list[Choice]]:
    return {
        name: sorted((locate(v, cache, previous) for v in versions), key=lambda c: not c.cached)
        for name, versions in CATALOG.items()
    }
