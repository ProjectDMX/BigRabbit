"""Hugging Face checkpoint files shared by the launcher and weight loaders."""

from pathlib import Path

from huggingface_hub import snapshot_download
from tqdm.asyncio import tqdm

CHECKPOINT_FILES = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "*.py"]


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def pending_bytes(repo: str, cache: str, *, files: tuple[str, ...] = (), revision=None,
                  existing: dict[str, Path] | None = None) -> int:
    # Check the sizes of loose shards against Hub metadata without fetching their contents.
    existing = existing or {}
    patterns = [*files, *existing] or CHECKPOINT_FILES
    items = snapshot_download(repo, cache_dir=cache, allow_patterns=patterns, revision=revision,
                              tqdm_class=DisabledTqdm, dry_run=True)
    if files:
        missing = set(files).difference(item.filename for item in items)
        if missing:
            raise ValueError(f"Missing GGUF shards on the Hub: {', '.join(sorted(missing))}")
    size = 0
    for item in items:
        path = existing.get(item.filename)
        if path and item.file_size and path.stat().st_size != item.file_size:
            raise ValueError(f"Unexpected size for GGUF shard {path}. Expected {item.file_size} bytes.")
        if not path and item.will_download:
            size += item.file_size or 0
    return size
