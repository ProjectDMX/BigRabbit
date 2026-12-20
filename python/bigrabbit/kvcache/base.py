from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch
from bigrabbit.utils import div_even


class CacheRebuildRejected(Exception):
    """A runtime cache rebuild was rejected BEFORE any destructive free (e.g. the
    requested geometry does not fit). The old caches are intact and serving continues --
    this is recoverable, unlike a failure after the free."""


def spec_kv_bytes_per_token(spec, config) -> int:
    """One paged-KV group's bytes per token: (1|2 slabs) x head_dim x local kv heads x dtype
    x layers, plus the bf16 DSA index-key slab when the spec carries indexer dims. Pure
    per-spec arithmetic -- pool families compose it over THEIR OWN groups; no family
    branching here. (2 bytes/elem == the bf16 index slab the QSA pools
    allocate; keep the two in lockstep if the slab dtype ever changes.)"""
    per_token = (
        (1 if spec.mla else 2)  # MLA latent groups store one slab (V aliases K)
        * spec.head_dim
        * div_even(spec.num_kv_heads, config.tp_info.size, allow_replicate=True)
        * config.dtype.itemsize
        * spec.num_layers
    )
    # QSA (index_ratio > 1) stores one index key per token group.
    return per_token + spec.rope_axes * 4 + spec.index_head_dim * spec.num_index_layers * 2 // spec.index_ratio


class BaseKVCachePool(ABC):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used.
    """

    # Pools whose buffers are bound into per-forward model scratch (DSV4's tiers) need the
    # model re-bound after a rebuild; the engine asks before it resizes.
    needs_rebind_on_rebuild: ClassVar[bool] = False
    # K/V encodings this family can store (bigrabbit.quant.kv); the first is its native one.
    kv_codecs: ClassVar[tuple[str, ...]] = ("bf16",)
    shared_runtime: ClassVar[bool] = False
    kv_placements: ClassVar[tuple[str, ...]] = ("gpu",)

    @classmethod
    def config_overrides(cls, config) -> dict:
        """Engine settings this pool family requires, as ``{attr: value}``; applied by the
        engine before the backend and graph setup resolve."""
        return {}

    @classmethod
    def runtime_write_banks(cls, config) -> list[tuple[int, int]]:
        """Writable tail-page storage when history payload can live on the host."""
        return []

    @classmethod
    def runtime_metadata_bytes(cls, config, pages: int) -> int:
        """Device storage for the page address space outside the shared pool."""
        return 0

    @classmethod
    def runtime_scratch_banks(cls, config) -> list[tuple[int, int]]:
        """Permanent per-request scratch banks, separate from reclaimable history pages."""
        return []

    @classmethod
    def runtime_window_banks(cls, config) -> list[tuple[int, int]]:
        """(banks, bytes of one unit in each) of a window kept apart from the pages; a window
        unit holds one page."""
        return []

    @classmethod
    def runtime_request_window(cls, config) -> int:
        """Window units one running request holds."""
        return 0

    def window_pages(self) -> tuple[int, int] | None:
        """``(page size in tokens, usable pages)`` of a separately paged window pool, as the
        rebuild snapshot and the status report it; None without one."""
        return None

    def attach_page_table(self, page_table: torch.Tensor) -> None:
        """Called once at engine init and again on every page-table realloc. Pools routed by
        the shared table but deriving reads through their own mapping (DSV4) re-point here."""

    @abstractmethod
    def unit_bytes(self) -> tuple[int, int]:
        """``(kv_bytes_per_token, swa_bytes_per_token)`` of the live pool -- the per-unit VRAM
        cost the cache sliders denominate in. 0 for a tier this pool does not own."""

    @abstractmethod
    def k_cache(self, index: int) -> torch.Tensor: ...

    @abstractmethod
    def v_cache(self, index: int) -> torch.Tensor: ...

    @abstractmethod
    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
    ) -> None: ...

    @property
    @abstractmethod
    def device(self) -> torch.device: ...

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype: ...

    @property
    @abstractmethod
    def num_layers(self) -> int: ...
