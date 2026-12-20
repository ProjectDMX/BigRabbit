"""QSA compressed-block sparse KV pools: paged history + the compressed index-key slab.

Qwen3.8-Flash-Next scores whole ``index_ratio``-token groups, so the indexer slab holds ONE
compressed key row per group at row ``slot // index_ratio``. ``page_size % index_ratio == 0``
keeps a group inside one page, so the compressed rows are a 1/ratio shadow of the K/V pages
and follow page sharing and eviction for free. The raw keys of a request's open group live
on its linear-state slot (``models/qwen4_exp/config.py`` declares that slot state), not here.

K/V are stored in the compute dtype or, with the ``int8`` codec (``bigrabbit.quant.kv``), as
int8 plus one BF16 scale per token and KV head for K and for V. The compressed index keys
stay in the compute dtype under both codecs.

Rows from ``cmp_scratch_base`` on are per-request-slot sinks: a token whose group does not
close in its forward scatters there, so the compress kernel never needs a negative index.
The slab is amortized into the per-token KV price; the scratch rows are the fixed term.

``MLAQSAKVCache`` keeps the same index slab beside a latent-KV MLA history (GLM-5.3) in place
of the GQA K/V: one latent row per token and layer, read as both K and V.
"""

from __future__ import annotations

import math
from typing import ClassVar, Sequence

import torch
from bigrabbit.kernel.triton.kv_int8 import store_kv_int8

from .mha_pool import MHAKVCache
from .residency import HOST_PLACEMENTS, HostKV

_INDEX_DTYPE_BYTES = 2  # spec_kv_bytes_per_token budgets the slab in the 2-byte compute dtype
_SCALE_DTYPE = torch.bfloat16


class QSAKVCache(MHAKVCache):
    kv_codecs: ClassVar[tuple[str, ...]] = ("bf16", "int8")
    kv_placements = ("gpu", *HOST_PLACEMENTS)

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        index_head_dim: int,
        num_index_layers: int,
        index_ratio: int,
        num_req_slots: int,
        layer_ids: Sequence[int] | None = None,
        kv_dtype: str = "bf16",
        kv_placement: str = "gpu",
        runtime=None,
        rope_axes: int = 0,
    ) -> None:
        if index_ratio < 1 or page_size % index_ratio:
            raise ValueError(
                f"QSA needs page_size ({page_size}) divisible by index_ratio ({index_ratio})"
            )
        assert dtype.itemsize == _INDEX_DTYPE_BYTES, (
            f"QSA index slab budgets 2 bytes/token (spec_kv_bytes_per_token); got {dtype}"
        )
        if kv_dtype not in self.kv_codecs:
            raise ValueError(f"QSA K/V codec must be one of {self.kv_codecs}, got {kv_dtype!r}")
        self._index_head_dim = index_head_dim
        self._num_index_layers = num_index_layers
        self._index_ratio = index_ratio
        self._num_req_slots = num_req_slots
        self._index_dtype = dtype
        self._page_size = page_size
        self._rope_axes = rope_axes
        self.rope_positions = None
        self._int8 = kv_dtype == "int8"
        self._placement = kv_placement
        self.residency = None
        super().__init__(
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=torch.int8 if self._int8 else dtype,
            device=device,
            layer_ids=layer_ids,
            runtime=runtime,
        )
        self._alloc_side_buffers(num_pages, runtime)

    def _alloc_side_buffers(self, num_pages: int, runtime=None) -> None:
        if runtime is not None:
            self._alloc_runtime_side_buffers(num_pages, runtime)
        if self._rope_axes:
            shape = (1, 1, num_pages, self._page_size, self._rope_axes)
            if runtime is None:
                storage = torch.empty(shape, device=self._device, dtype=torch.int32)
            else:
                from .runtime_pool import banked

                storage, banks = banked(runtime, "qsa_positions", shape, torch.int32)
                self.banks += banks
            self.rope_positions = storage.view(-1, self._rope_axes)
        if runtime is not None:
            return
        # Index slab zero-initialized: the score kernel reads whole rows of blocks unmasked and
        # relies on never-written tail rows dotting to a finite 0; it clamps the visible blocks
        # to kvlen // index_ratio, so stale rows are never selected.
        self._cmp_scratch_base = num_pages * self._page_size // self._index_ratio
        self._cmp_k_buffer = torch.zeros(
            self._num_index_layers,
            self._cmp_scratch_base + self._num_req_slots,
            self._index_head_dim,
            dtype=self._index_dtype,
            device=self._device,
        )
        # [K|V, layer, page, token, head] scales of the int8 codec; None under the bf16 codec.
        self._scale_buffer = (
            torch.empty(self._kv_buffer.shape[:-1], dtype=_SCALE_DTYPE, device=self._device)
            if self._int8 else None
        )

    def _alloc_runtime_side_buffers(self, num_pages: int, runtime) -> None:
        from bigrabbit.utils import align_ceil

        from .runtime_pool import Units, banked

        payload_banks = self.banks.copy()
        rows = self._page_size // self._index_ratio
        row_bytes = self._num_index_layers * self._index_head_dim * self._index_dtype.itemsize
        # Scratch starts on its own physical block so history reclamation cannot unmap it.
        alignment = runtime.granularity // math.gcd(runtime.granularity, row_bytes)
        self._cmp_scratch_base = align_ceil(num_pages * rows, alignment)
        slab, banks = banked(runtime, "qsa_index", (
            1, self._num_index_layers, self._cmp_scratch_base + self._num_req_slots,
            self._index_head_dim), self._index_dtype)
        self._cmp_k_buffer = slab[0]
        index_banks = [(region, offset, stride * rows, length * rows)
                       for region, offset, stride, length in banks]
        scratch_bytes = self._num_req_slots * row_bytes
        self._index_scratch = Units([
            (region, offset + self._cmp_scratch_base * row_bytes, scratch_bytes, scratch_bytes)
            for region, offset, _, _ in banks])
        self._index_scratch.pin([0])
        self._scale_buffer = None
        if self._int8:
            self._scale_buffer, scales = banked(
                runtime, "kv_scale", self._kv_buffer.shape[:-1], _SCALE_DTYPE)
            payload_banks += scales
        if self._placement in HOST_PLACEMENTS:
            if self.residency is None:
                self.residency = HostKV(self, runtime, payload_banks,
                                        concurrent=self._placement == "tiered")
            else:
                self.residency.rebuild(runtime, payload_banks)
            self.banks = index_banks + self.residency.banks
        else:
            self.banks = payload_banks + index_banks

    def rebuild(self, num_pages: int, runtime=None) -> None:
        self._cmp_k_buffer = self._scale_buffer = self.rope_positions = None
        self._index_scratch = None
        super().rebuild(num_pages, runtime)
        try:
            self._alloc_side_buffers(num_pages, runtime)
        except Exception:
            # a pool with a grown K/V slab and no index slab would mis-serve silently
            self._kv_buffer = self._k_buffer = self._v_buffer = None
            raise

    @classmethod
    def _runtime_payload_banks(cls, config) -> list[tuple[int, int]]:
        from bigrabbit.utils import div_even

        banks = []
        int8 = getattr(config, "kv_dtype", "bf16") == "int8"
        for spec in config.model_config.kv_cache_group_specs():
            heads = div_even(spec.num_kv_heads, config.tp_info.size, allow_replicate=True)
            cells = config.page_size * heads
            banks.append((1, (1 if cls.latent else 2) * spec.num_layers * cells * spec.head_dim
                          * (1 if int8 else config.dtype.itemsize)))
            if int8:
                banks.append((1, 2 * spec.num_layers * cells * _SCALE_DTYPE.itemsize))
        return banks

    @classmethod
    def _runtime_index_banks(cls, config) -> list[tuple[int, int]]:
        banks = []
        for spec in config.model_config.kv_cache_group_specs():
            banks.append((1, spec.num_index_layers * (config.page_size // spec.index_ratio)
                          * spec.index_head_dim * config.dtype.itemsize))
            if spec.rope_axes:
                banks.append((1, config.page_size * spec.rope_axes * 4))
        return banks

    @classmethod
    def runtime_banks(cls, config) -> list[tuple[int, int]]:
        specs = config.model_config.kv_cache_group_specs()
        banks = cls._runtime_index_banks(config)
        if getattr(config, "kv_placement", "gpu") in HOST_PLACEMENTS:
            families = sum(s.num_layers for s in specs) * (2 if config.kv_dtype == "int8" else 1)
            return banks + [(1, (families + 2) * 8)]
        return cls._runtime_payload_banks(config) + banks

    @classmethod
    def runtime_write_banks(cls, config) -> list[tuple[int, int]]:
        return (cls._runtime_payload_banks(config)
                if getattr(config, "kv_placement", "gpu") in HOST_PLACEMENTS else [])

    @classmethod
    def runtime_scratch_banks(cls, config) -> list[tuple[int, int]]:
        return [(1, spec.num_index_layers * spec.index_head_dim * config.dtype.itemsize)
                for spec in config.model_config.kv_cache_group_specs()]

    @classmethod
    def page_bytes(cls, config) -> int:
        return sum(banks * unit for banks, unit in
                   cls._runtime_payload_banks(config) + cls._runtime_index_banks(config))

    def unit_bytes(self) -> tuple[int, int]:
        kv, swa = super().unit_bytes()
        tokens = int(self._kv_buffer.shape[2]) * int(self._kv_buffer.shape[3])
        slab = (
            self._num_index_layers
            * (tokens // self._index_ratio)
            * self._index_head_dim
            * self._index_dtype.itemsize
        )
        if self._scale_buffer is not None:
            kv += int(self._scale_buffer.numel() * self._scale_buffer.element_size()) // tokens
        return kv + slab // tokens + self._rope_axes * 4, swa

    def paged_views(self) -> list[torch.Tensor]:
        """K/V pages, the INT8 scales, and each page's compressed index rows (scratch rows
        excluded): a page copied without its index rows would score as all-zero blocks."""
        return self.payload_views() + self.index_views()

    def payload_views(self) -> list[torch.Tensor]:
        views = super().paged_views()
        if self._scale_buffer is not None:
            views += [self._scale_buffer[:, layer].movedim(1, 0)
                      for layer in range(self._scale_buffer.shape[1])]
        return views

    def index_views(self) -> list[torch.Tensor]:
        views = [self.cmp_k_pages(slot) for slot in range(self._num_index_layers)]
        if self.rope_positions is not None:
            views.append(self.rope_positions.view(-1, self._page_size, self._rope_axes))
        return views

    def prefix_components(self):
        from .prefix_store import Component

        if self.residency is None:
            return [Component("paged_kv", "paged", self.paged_views)]
        return [Component("paged_kv", "paged", self.payload_views, self.residency),
                Component("qsa_index", "paged", self.index_views)]

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int) -> None:
        if not self._int8:
            return super().store_kv(k, v, out_loc, layer_id)
        dense = self._dense(layer_id)
        heads, dim = self._kv_buffer.shape[4:]
        store_kv_int8(k, v, out_loc,
                      self._kv_buffer[0, dense].view(-1, heads, dim),
                      self._kv_buffer[1, dense].view(-1, heads, dim),
                      self._scale_buffer[0, dense].view(-1, heads),
                      self._scale_buffer[1, dense].view(-1, heads))

    def k_scale(self, layer_id: int) -> torch.Tensor | None:
        """INT8 codec: ``[pages, page_size, heads]`` K scales of ``layer_id``; None under bf16."""
        return None if self._scale_buffer is None else self._scale_buffer[0, self._dense(layer_id)]

    def v_scale(self, layer_id: int) -> torch.Tensor | None:
        return None if self._scale_buffer is None else self._scale_buffer[1, self._dense(layer_id)]

    def cmp_k_cache(self, slot: int) -> torch.Tensor:
        """Compressed index keys of one sparse layer (sparse-layer order): ``[rows, dim]``."""
        return self._cmp_k_buffer[slot]

    def cmp_k_pages(self, slot: int) -> torch.Tensor:
        """History pages only: shared-runtime alignment and permanent scratch are excluded."""
        rows = self._page_size // self._index_ratio
        pages = self._kv_buffer.shape[2]
        return self._cmp_k_buffer[slot, :pages * rows].view(pages, rows, self._index_head_dim)

    @property
    def cmp_scratch_base(self) -> int:
        """First scratch row; row ``cmp_scratch_base + table_idx`` sinks a non-closing token."""
        return self._cmp_scratch_base

    @property
    def index_dtype(self) -> torch.dtype:
        return self._index_dtype

    @property
    def index_ratio(self) -> int:
        return self._index_ratio

    @property
    def index_head_dim(self) -> int:
        return self._index_head_dim


class MLAQSAKVCache(QSAKVCache):
    """The compressed index slab beside a latent-KV MLA history: one ``head_dim``-wide latent
    row per token and layer, read as both K and V. The latent attention reads plain rows from
    GPU memory, so the history keeps the compute dtype and stays on the GPU."""

    latent = True
    kv_codecs = ("bf16",)
    kv_placements = ("gpu",)

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor,
                 layer_id: int) -> None:
        """``k`` is the latent; ``v``, the same latent, is not written again."""
        from bigrabbit.kernel.triton.qsa import qsa_store_rows

        qsa_store_rows(self.k_cache(layer_id).squeeze(2), out_loc, k)


__all__ = ["MLAQSAKVCache", "QSAKVCache"]
