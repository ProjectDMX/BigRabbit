from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from bigrabbit.distributed import get_tp_info
from bigrabbit.models.config import KVCacheGroupSpec
from bigrabbit.quant.kv import SCALE_DTYPE
from bigrabbit.utils import div_even

from .base import BaseKVCachePool
from .runtime_pool import upload


@dataclass(frozen=True)
class _LayerRef:
    group: str
    index: int


@dataclass(frozen=True)
class _KVGroupStorage:
    buffer: torch.Tensor
    k_buffer: torch.Tensor
    v_buffer: torch.Tensor
    storage_shape: tuple[int, int, int]
    banks: list | None = None  # shared runtime banks of the buffer
    scales: torch.Tensor | None = None  # [K|V, layer, page, token, head] of an int8/int4 buffer

    def views(self) -> list[torch.Tensor]:
        """Per-layer views ``[pages, 2, tokens per page, heads, ...]``, for copying whole pages
        between tiers."""
        return [buffer[:, layer].movedim(1, 0) for buffer in (self.buffer, self.scales)
                if buffer is not None for layer in range(buffer.shape[1])]

    def token_bytes(self) -> int:
        return sum(view[0].numel() * view.element_size() for view in self.views()) // self.buffer.shape[3]


class HybridSWAKVCache(BaseKVCachePool):
    """Full-history KV pages and separately reclaimable sliding-window KV pages."""

    shared_runtime = True
    kv_codecs = ("bf16", "int8", "int4")

    @staticmethod
    def _storage_dtype(kv_dtype: str, model_dtype: torch.dtype) -> torch.dtype:
        """The buffer dtype a ``--kv-dtype`` codec stores in: int8 codes, packed uint8
        (two int4 nibbles per byte, ``head_dim // 2`` per head row), or the model dtype."""
        return {"int8": torch.int8, "int4": torch.uint8}.get(kv_dtype, model_dtype)

    def __init__(
        self,
        groups: Sequence[KVCacheGroupSpec],
        num_layers: int,
        num_full_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        num_swa_tokens: int | None = None,
        runtime=None,
        window_page_size: int = 1,
        region_prefix: str = "",
        kv_dtype: str = "bf16",
        draft_window: KVCacheGroupSpec | None = None,
    ) -> None:
        # A drafter whose layers are all windowed still brings an empty full group.
        specs = {group.name: group for group in groups if group.num_layers > 0 or group.name == "full"}
        if set(specs) != {"full", "swa"}:
            raise ValueError(f"HybridSWAKVCache requires full and swa groups, got {sorted(specs)}")

        self._num_layers = num_layers
        self._device = device
        self._dtype = dtype
        self._kv_dtype = self._storage_dtype(kv_dtype, dtype)
        self._page_size = page_size
        self._window_page_size = window_page_size
        self._region_prefix = region_prefix
        self._specs = specs
        self._draft_window = draft_window  # a drafter's layers, stored under the same window slots
        self.layers_mapping = self._build_layers_mapping(num_layers, specs)
        self._allocate(num_full_pages, num_swa_tokens, runtime)

    @staticmethod
    def _page_banks(spec, tp_size, page_size, dtype) -> list[tuple[int, int]]:
        """(banks, bytes of one page in each) of K and V -- int4 stores ``head_dim // 2``
        packed uint8 per head row -- and of their scales in BF16 for the int8/int4 codecs."""
        heads = 2 * spec.num_layers * div_even(spec.num_kv_heads, tp_size, allow_replicate=True)
        dim = spec.head_dim // 2 if dtype == torch.uint8 else spec.head_dim
        banks = [(1, heads * page_size * dim * dtype.itemsize)]
        if dtype in (torch.int8, torch.uint8):
            banks.append((1, heads * page_size * SCALE_DTYPE.itemsize))
        return banks

    @classmethod
    def _group_banks(cls, config, name):
        dtype = cls._storage_dtype(getattr(config, "kv_dtype", "bf16"), config.dtype)
        return [bank for spec in config.model_config.kv_cache_group_specs() if spec.name == name
                for bank in cls._page_banks(spec, config.tp_info.size, config.page_size, dtype)]

    @classmethod
    def runtime_banks(cls, config):
        return cls._group_banks(config, "full")

    @classmethod
    def runtime_window_banks(cls, config):
        return cls._group_banks(config, "swa")

    @classmethod
    def runtime_request_window(cls, config):
        from bigrabbit.kvcache.window import request_window

        spec = next(spec for spec in config.model_config.kv_cache_group_specs() if spec.is_swa)
        return request_window(spec.sliding_window, config.page_size,
                              (config.speculative_num_steps or 0) + 1) // config.page_size

    @classmethod
    def runtime_metadata_bytes(cls, config, pages):
        # Full-token to window-slot mapping, including dummy page, padding and -1 sentinel.
        return 8 * ((pages + 2) * config.page_size + 1)

    def _allocate(self, num_full_pages, num_swa_tokens, runtime):
        p, wp = self._page_size, self._window_page_size
        self._full_num_tokens = num_full_pages * p
        tp_size = get_tp_info().size
        if num_swa_tokens is None:
            num_swa_tokens = self._full_num_tokens
            if runtime is not None:
                window_bytes = sum(size for _, size in self._page_banks(
                    self._specs["swa"], tp_size, wp, self._kv_dtype))
                num_swa_tokens = min(num_swa_tokens, (runtime.capacity_bytes // window_bytes + 1) * wp)
        self._swa_num_tokens = num_swa_tokens
        self.full_kv_pool = self._allocate_group(
            self._specs["full"], tp_size, num_full_pages, p, self._kv_dtype, self._device, runtime)
        self.swa_kv_pool = self._allocate_group(
            self._specs["swa"], tp_size, num_swa_tokens // wp, wp, self._kv_dtype, self._device, runtime)
        self.draft_window = (self._allocate_group(self._draft_window, 1, num_swa_tokens // wp, wp, self._dtype,
                                                  self._device, runtime) if self._draft_window is not None else None)
        self._storages = {"full": self.full_kv_pool, "swa": self.swa_kv_pool}
        self.banks = self.page_banks = self.full_kv_pool.banks
        self.slot_units = None
        if runtime is not None:
            from .runtime_pool import Units

            self.slot_units = Units(self.swa_kv_pool.banks + (self.draft_window.banks if self.draft_window else []))
            self.slot_units.pin([0])  # Missing window entries point at the sentinel.
        self._init_swa_paged_state()

    def _allocate_group(
        self,
        spec: KVCacheGroupSpec,
        tp_size: int,
        outer_size: int,
        inner_size: int,
        dtype: torch.dtype,
        device: torch.device,
        runtime=None,
    ) -> _KVGroupStorage:
        local_kv_heads = div_even(spec.num_kv_heads, tp_size, allow_replicate=True)
        dim = spec.head_dim // 2 if dtype == torch.uint8 else spec.head_dim
        shape = (2, spec.num_layers, outer_size, inner_size, local_kv_heads, dim)
        banks = []

        def allocate(name, shape, dtype):
            if runtime is None or spec.num_layers == 0:
                return torch.empty(shape, device=device, dtype=dtype)
            from .runtime_pool import banked

            view, own = banked(runtime, f"{self._region_prefix}{name}", shape, dtype)
            banks.extend(own)
            return view

        buffer = allocate(spec.name, shape, dtype)
        return _KVGroupStorage(
            buffer=buffer,
            k_buffer=buffer[0],
            v_buffer=buffer[1],
            storage_shape=(outer_size * inner_size, local_kv_heads, dim),
            scales=(allocate(f"{spec.name}_scale", shape[:-1], SCALE_DTYPE)
                    if dtype in (torch.int8, torch.uint8) else None),
            banks=banks,
        )

    @staticmethod
    def _build_layers_mapping(
        num_layers: int, specs: dict[str, KVCacheGroupSpec]
    ) -> tuple[_LayerRef, ...]:
        mapping: list[_LayerRef | None] = [None] * num_layers
        for group_name in ("full", "swa"):
            for local_index, layer_id in enumerate(specs[group_name].layer_ids):
                if layer_id < 0 or layer_id >= num_layers:
                    raise ValueError(f"KV layer id {layer_id} is outside [0, {num_layers})")
                if mapping[layer_id] is not None:
                    raise ValueError(f"KV layer id {layer_id} appears in more than one group")
                mapping[layer_id] = _LayerRef(group=group_name, index=local_index)

        missing = [layer_id for layer_id, ref in enumerate(mapping) if ref is None]
        if missing:
            raise ValueError(f"KV layer ids missing from full/swa groups: {missing}")
        return tuple(ref for ref in mapping if ref is not None)

    def is_full_layer(self, layer_id: int) -> bool:
        return self.layers_mapping[layer_id].group == "full"

    def is_swa_layer(self, layer_id: int) -> bool:
        return self.layers_mapping[layer_id].group == "swa"

    def group_of(self, layer_id: int) -> str:
        return self.layers_mapping[layer_id].group

    def protect_capture(self, tokens: int):
        mapping = self.full_to_swa_index_mapping[:tokens]
        saved = mapping.clone()
        mapping.zero_()
        return lambda: mapping.copy_(saved)

    def translate_loc_from_full_to_swa(self, out_loc: torch.Tensor) -> torch.Tensor:
        # Global-paged SWA: a full slot's swa slot is read from the dense mapping (0 = no live
        # swa slot). Computed/reused full slots' swa entries are written by alloc_swa before any
        # store/gather; out-of-window slots map back to 0.
        return self.full_to_swa_index_mapping[out_loc.to(torch.int64)].to(torch.int32)

    # ---- Global-paged SWA allocator (sglang SWATokenToKVPoolAllocator) ----

    def _init_swa_paged_state(self) -> None:
        """(Re)build the global-paged SWA allocator state: the dense full->swa slot mapping
        (slot 0 = 'no live SWA slot' sentinel) and the ring of free swa slots. Called from
        __init__ and from rebuild() so both always match the freshly (re)allocated swa buffer
        (idle-only on rebuild)."""
        n = self._full_num_tokens
        ps = self._page_size
        dev = self._device
        # Every full slot maps to 0 (= no live swa slot) until alloc_swa writes it. The
        # trailing -1 lets a -1 "last_loc" map to -1 (matches sglang allocator/swa.py).
        self.full_to_swa_index_mapping = torch.zeros(n + ps + 1, dtype=torch.int64, device=dev)
        self.full_to_swa_index_mapping[-1] = -1
        # Window page 0 is the reserved sentinel. The
        # free slots are the ``_swa_count`` ring entries from ``_swa_head``: the host knows how
        # many it takes and returns, so no call reads the device.
        if self.slot_units is None:
            self._swa_free = torch.arange(1, self._swa_num_tokens // self._window_page_size, dtype=torch.int64,
                                          device=dev)
            self._swa_head = 0
            self._swa_count = self._swa_free.numel()
        else:
            # The host's copy of the mapping and its free slots (tail first: low, then reused).
            self._swa_host = torch.zeros(n + ps + 1, dtype=torch.int64)
            self._swa_host[-1] = -1
            self._swa_free_host = list(range(self._swa_num_tokens // self._window_page_size - 1, 0, -1))

    def _ring(self, start: int, n: int) -> list[torch.Tensor]:
        """The ring entries [start, start + n), as at most two contiguous slices."""
        start %= self._swa_free.numel()
        first = self._swa_free[start : start + n]
        return [first] if first.numel() == n else [first, self._swa_free[: n - first.numel()]]

    def alloc_swa(self, full_indices: torch.Tensor) -> None:
        """Bind one free swa slot to each full slot. The caller must check
        ``swa_available_size()`` first. Granularity-agnostic: at page_size>1 the caller hands
        whole pages (allocate_paged's _page_to_token expansion)."""
        p = self._window_page_size
        n = int(full_indices.numel()) // p
        if n == 0:
            return
        if self.slot_units is not None:
            raise RuntimeError("a shared runtime binds window slots through a claim")
        if n > self._swa_count:
            raise RuntimeError(f"SWA pool exhausted: need {n}, have {self._swa_count}")
        parts = self._ring(self._swa_head, n)
        pages = parts[0] if len(parts) == 1 else torch.cat(parts)
        slots = (pages[:, None] * p + torch.arange(p, device=self._device)).flatten()
        self.full_to_swa_index_mapping.index_copy_(
            0, full_indices.to(torch.int64), slots)
        self._swa_head = (self._swa_head + n) % self._swa_free.numel()
        self._swa_count -= n

    def free_swa(self, full_indices: torch.Tensor) -> None:
        """Return the swa slots bound to ``full_indices`` and reset their mapping entries to the
        0 sentinel. Every index must hold a live binding the caller owns. Never touches the
        full pool."""
        p = self._window_page_size
        n = int(full_indices.numel()) // p
        if n == 0:
            return
        fi = full_indices.to(torch.int64)
        if self.slot_units is not None:
            return self._unbind_host(fi)
        pages = self.full_to_swa_index_mapping[fi[::p]] // p
        offset = 0
        for part in self._ring(self._swa_head + self._swa_count, n):
            part.copy_(pages[offset : offset + part.numel()])
            offset += part.numel()
        # index_fill_ takes the 0 as a kernel argument; ``mapping[fi] = 0`` would first copy a
        # host scalar to the device and wait for it.
        self.full_to_swa_index_mapping.index_fill_(0, fi, 0)
        self._swa_count += n

    def swa_available_size(self) -> int:
        if self.slot_units is not None:  # free ids; their memory is taken when bound
            return len(self._swa_free_host) * self._window_page_size
        return self._swa_count * self._window_page_size

    def next_slots(self, n: int) -> torch.Tensor | None:
        """The window pages the next binding takes (not yet held)."""
        free = self._swa_free_host
        return torch.tensor(free[len(free) - n:], dtype=torch.int64) if n <= len(free) else None

    def bind_slots(self, full: torch.Tensor, slots: torch.Tensor) -> None:
        """Record ``next_slots`` as bound to ``full`` once their memory is held."""
        del self._swa_free_host[len(self._swa_free_host) - len(slots):]
        p = self._window_page_size
        tokens = (slots[:, None] * p + torch.arange(p)).flatten()
        self._swa_host[full] = tokens
        self.full_to_swa_index_mapping.index_copy_(
            0, upload(full, self._device), upload(tokens, self._device))

    def _unbind_host(self, full: torch.Tensor) -> None:
        slots = self._swa_host[full[::self._window_page_size]] // self._window_page_size
        slots = slots[slots > 0]  # positions never bound, or released already
        self.full_to_swa_index_mapping.index_fill_(0, upload(full, self._device), 0)
        self._swa_host[full] = 0
        self._swa_free_host.extend(slots.tolist())
        self._swa_free_host.sort(reverse=True)  # lowest slot next: windows pack into few blocks
        self.slot_units.release(slots.numpy())

    def paged_views(self) -> list[torch.Tensor]:
        return self.full_kv_pool.views()

    def window_views(self) -> list[torch.Tensor]:
        return self.swa_kv_pool.views() + self.draft_window_views()

    def draft_window_views(self) -> list[torch.Tensor]:
        return self.draft_window.views() if self.draft_window is not None else []

    def window_units(self, full_locs: torch.Tensor) -> torch.Tensor:
        """Window page for each complete page of locations, on the locations' device."""
        mapping = self.full_to_swa_index_mapping
        if not full_locs.is_cuda and self.slot_units is not None:
            mapping = self._swa_host
        p = self._window_page_size
        return mapping[full_locs[::p].to(torch.int64)] // p

    @property
    def swa_paged(self) -> bool:
        return True

    def k_cache(self, index: int) -> torch.Tensor:
        ref = self.layers_mapping[index]
        return self._storages[ref.group].k_buffer[ref.index]

    def v_cache(self, index: int) -> torch.Tensor:
        ref = self.layers_mapping[index]
        return self._storages[ref.group].v_buffer[ref.index]

    def k_scale(self, layer_id: int) -> torch.Tensor | None:
        ref = self.layers_mapping[layer_id]
        scales = self._storages[ref.group].scales
        return None if scales is None else scales[0, ref.index]

    def v_scale(self, layer_id: int) -> torch.Tensor | None:
        ref = self.layers_mapping[layer_id]
        scales = self._storages[ref.group].scales
        return None if scales is None else scales[1, ref.index]

    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
    ) -> None:
        from bigrabbit.kernel import store_cache

        ref = self.layers_mapping[layer_id]
        storage = self._storages[ref.group]
        indices = out_loc
        if ref.group == "swa":
            indices = self.translate_loc_from_full_to_swa(out_loc)
        k_cache = storage.k_buffer[ref.index].view(storage.storage_shape)
        v_cache = storage.v_buffer[ref.index].view(storage.storage_shape)
        if storage.scales is None:
            return store_cache(k_cache=k_cache, v_cache=v_cache, indices=indices, k=k, v=v)
        k_scale, v_scale = storage.scales[:, ref.index].flatten(1, 2)
        if storage.buffer.dtype == torch.int8:
            from bigrabbit.kernel.triton.kv_int8 import store_kv_int8

            store_kv_int8(k, v, indices, k_cache, v_cache, k_scale, v_scale)
        else:
            from bigrabbit.kernel.triton.kv_int4 import store_kv_int4

            store_kv_int4(k, v, indices, k_cache, v_cache, k_scale, v_scale)

    @property
    def full_num_tokens(self) -> int:
        return self._full_num_tokens

    @property
    def swa_num_tokens(self) -> int:
        return self._swa_num_tokens

    def window_pages(self) -> tuple[int, int]:
        return self._window_page_size, self.swa_num_tokens // self._window_page_size - 1

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def rebuild(self, num_full_pages: int, num_swa_tokens: int | None = None, *, runtime=None) -> None:
        """Replace the buffers in place so layer and scheduler references keep working."""
        self._storages.clear()
        self.full_to_swa_index_mapping = None
        self.full_kv_pool = self.swa_kv_pool = self.draft_window = self.slot_units = None
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()
        self._allocate(num_full_pages, num_swa_tokens, runtime)

    def unit_bytes(self) -> tuple[int, int]:
        return self.full_kv_pool.token_bytes(), self.swa_kv_pool.token_bytes()
