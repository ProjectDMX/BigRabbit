from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from bigrabbit.models import ModelConfig

from .base import BaseKVCachePool

# "radix" shares committed prefixes across requests; "naive" never shares.
CACHE_TYPES = ("naive", "radix")


def resolve_pool_class(model_config: ModelConfig) -> type[BaseKVCachePool]:
    """attn_type -> KV pool family, the dispatch shared by ``create_kv_pool`` and the
    engine's pre-pool sizing calls (the classmethod cost/solve surface). Driven by the
    group-spec walk (same source as the backend capability matrix); a duck-typed test
    config without it gets the plain MHA family."""
    from bigrabbit.attention import AttnType

    specs_fn = getattr(model_config, "kv_cache_group_specs", None)
    if specs_fn is None:
        from .mha_pool import MHAKVCache

        return MHAKVCache
    types = {spec.attn_type for spec in specs_fn()}
    if AttnType.DSV4 in types:
        from .dsv4_paged_pool import DSV4PagedKVCache

        return DSV4PagedKVCache
    if AttnType.SWA in types:
        from .hybrid_swa_pool import HybridSWAKVCache

        return HybridSWAKVCache
    if AttnType.QSA in types:
        from .qsa_pool import QSAKVCache

        return QSAKVCache
    if AttnType.MLA_QSA in types:
        from .qsa_pool import MLAQSAKVCache

        return MLAQSAKVCache
    from .mha_pool import MHAKVCache

    return MHAKVCache


def create_kv_pool(config, num_pages: int, device: torch.device, dtype: torch.dtype,
                   runtime):
    """Build the engine's KV pool for ``num_pages`` USABLE pages (the dummy page and every
    secondary tier -- window pool, index slab, state rings -- are derived here or inside
    the pool). Single factory entry for all pool families, DSV4 included. A shared
    ``runtime`` backs pools that declare shared-runtime storage."""
    from .dsv4_paged_pool import DSV4PagedKVCache

    model_config = config.model_config
    family = resolve_pool_class(model_config)
    if family is DSV4PagedKVCache:
        # Driven by the generic CacheManager over the shared page table; the pool is the
        # swa_pool plug-in (window tier + the compressed/indexer/carry shadows), laid out
        # from the model's DSV4 attention group.
        group = model_config.dsv4_group()
        pool = DSV4PagedKVCache(
            sizes=family.runtime_sizes(group, num_pages + 1, runtime),
            group=group,
            device=device,
            dtype=dtype,
            n_scratch=config.max_running_req + 1,
            runtime=runtime,
        )
        pool._init_paged_state(config.max_running_req, config.cache_type != "naive")
        return pool

    return create_kvcache_pool(
        model_config=model_config,
        num_pages=num_pages + 1,  # +1 for dummy page
        page_size=config.page_size,
        device=device,
        dtype=dtype,
        num_req_slots=config.max_running_req + 1,  # + 1 for the dummy request row
        kv_dtype=getattr(config, "kv_dtype", "bf16"),
        kv_placement=getattr(config, "kv_placement", "gpu"),
        runtime=runtime,
    )


def create_kvcache_pool(
    model_config: ModelConfig,
    num_pages: int,
    page_size: int,
    dtype: torch.dtype,
    device: torch.device,
    num_swa_tokens: int | None = None,
    num_req_slots: int | None = None,
    kv_dtype: str = "bf16",
    kv_placement: str = "gpu",
    runtime=None,
) -> BaseKVCachePool:
    if model_config.has_swa_attention:
        from .hybrid_swa_pool import HybridSWAKVCache

        return HybridSWAKVCache(
            groups=model_config.kv_cache_group_specs(),
            num_layers=model_config.num_layers,
            num_full_pages=num_pages,
            page_size=page_size,
            num_swa_tokens=num_swa_tokens,
            runtime=runtime,
            window_page_size=page_size if runtime is not None else 1,
            device=device,
            dtype=dtype,
        )

    from .mha_pool import MHAKVCache

    # Hybrid linear-attention models (e.g. Qwen3.5 GatedDeltaNet) only store paged KV
    # for their full-attention layers; the linear layers keep a separate recurrent
    # state. Back just those layers and remap their global ids to dense storage slots
    # so we don't over-allocate slabs for the (majority) linear layers.
    layer_ids: tuple[int, ...] | None = None
    num_kv_heads = model_config.num_kv_heads
    head_dim = model_config.head_dim
    if model_config.has_linear_attention:
        specs = [s for s in model_config.kv_cache_group_specs() if s.num_layers > 0]
        assert len(specs) == 1, f"expected one paged-KV group, got {[s.name for s in specs]}"
        spec = specs[0]
        layer_ids = spec.layer_ids
        num_kv_heads = spec.num_kv_heads
        head_dim = spec.head_dim

    # Latent-KV MLA models declare it on their single full-attention group: they get
    # the latent pool (one slab, V aliases K), plus the DSA index-key slab when the
    # spec carries indexer dims. The same spec fields drive the KV cost model, so the
    # factory and the budget can never disagree.
    kv_specs = model_config.kv_cache_group_specs()

    from bigrabbit.attention import AttnType as _AttnType

    # QSA: the attention group of a hybrid-linear model -- GQA K/V (Qwen3.8-Flash-Next) or an
    # MLA latent (GLM-5.3) -- with one index key per index_ratio tokens plus per-request scratch
    # rows sized by the concurrency.
    if len(kv_specs) == 1 and kv_specs[0].attn_type in (_AttnType.QSA, _AttnType.MLA_QSA):
        from .qsa_pool import MLAQSAKVCache, QSAKVCache

        spec = kv_specs[0]
        if num_req_slots is None:
            raise ValueError("QSA pools need num_req_slots (max_running_req + 1)")
        return (MLAQSAKVCache if spec.mla else QSAKVCache)(
            num_kv_heads=spec.num_kv_heads,
            num_layers=max(spec.layer_ids) + 1,  # an MTP layer's history follows the target's
            head_dim=spec.head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            index_head_dim=spec.index_head_dim,
            num_index_layers=spec.num_index_layers,
            index_ratio=spec.index_ratio,
            rope_axes=spec.rope_axes,
            num_req_slots=num_req_slots,
            layer_ids=spec.layer_ids,
            kv_dtype=kv_dtype,
            kv_placement=kv_placement,
            runtime=runtime,
        )

    return MHAKVCache(
        num_kv_heads=num_kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        num_layers=model_config.num_layers,
        head_dim=head_dim,
        device=device,
        dtype=dtype,
        layer_ids=layer_ids,
        runtime=runtime,
    )


__all__ = [
    "create_kv_pool",
    "create_kvcache_pool",
    "resolve_pool_class",
    "BaseKVCachePool",
    "CACHE_TYPES",
]
