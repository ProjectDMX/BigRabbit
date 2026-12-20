from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from bigrabbit.utils import Registry, init_logger

from .base import AttentionSpec, AttnType, BaseAttnBackend, BaseAttnMetadata, HybridBackend

if TYPE_CHECKING:
    from bigrabbit.models import ModelConfig

logger = init_logger(__name__)


class BackendCreator(Protocol):
    def __call__(self, config: ModelConfig) -> BaseAttnBackend: ...


@dataclass(frozen=True)
class BackendInfo:
    """Declarative capability matrix entry for one backend. The engine's config-time
    validation interprets the requirement flags through its own (monkeypatch-able)
    availability probes; this stays pure data so registration never imports kernels."""

    supported_types: frozenset[AttnType]
    requires_flashinfer: bool = False
    requires_sgl_kernel: bool = False
    requires_sm100: bool = False
    # Allowed page sizes (None -> any). Config-time resolution coerces to the last
    # entry when the resolved page_size is not in the list.
    page_sizes: tuple[int, ...] | None = None
    # Whether forward() honors a per-call AttentionSpec (window/sm_scale/sinks).
    # Non-consumers raise on a non-None spec instead of silently dropping it.
    consumes_attn_spec: bool = False
    # Whether this backend coexists with hybrid-linear (GDN/mamba) models. The
    # linear layers bypass the backend entirely, but a backend whose metadata or
    # graph machinery assumes layer 0 is an attention layer can opt out here.
    hybrid_linear_ok: bool = True
    # Speculative decoding: the attention types it verifies drafts over, whether the target may
    # also draft from its own state there (self drafting), SD graph capture, and whether its
    # verify and SD graphs run at tp > 1.
    verify_types: frozenset[AttnType] = frozenset()
    self_draft: bool = False
    speculative_graphs: bool = False
    speculative_tp: bool = False


SUPPORTED_ATTENTION_BACKENDS = Registry[BackendCreator]("Attention Backend")


@SUPPORTED_ATTENTION_BACKENDS.register(
    "trtllm",
    BackendInfo(
        supported_types=frozenset({AttnType.FULL}),
        requires_flashinfer=True,
        requires_sm100=True,
        page_sizes=(16, 32, 64),
        verify_types=frozenset({AttnType.FULL}),
        self_draft=True,
    ),
)
def create_trtllm_backend(config: ModelConfig):
    from .trtllm import TensorRTLLMBackend

    return TensorRTLLMBackend(config)


@SUPPORTED_ATTENTION_BACKENDS.register(
    "fi",
    BackendInfo(
        supported_types=frozenset({AttnType.FULL}),
        requires_flashinfer=True,
        verify_types=frozenset({AttnType.FULL}),
        self_draft=True,
        speculative_graphs=True,
    ),
)
def create_fi_backend(config: ModelConfig):
    from .fi import FlashInferBackend

    return FlashInferBackend(config)


@SUPPORTED_ATTENTION_BACKENDS.register(
    "fa",
    BackendInfo(
        supported_types=frozenset({AttnType.FULL}),
        requires_sgl_kernel=True,
        verify_types=frozenset({AttnType.FULL}),
        self_draft=True,
    ),
)
def create_fa_backend(config: ModelConfig):
    from .fa import FlashAttentionBackend

    return FlashAttentionBackend(config)


@SUPPORTED_ATTENTION_BACKENDS.register(
    "triton",
    BackendInfo(
        supported_types=frozenset({AttnType.FULL, AttnType.SWA}),
        consumes_attn_spec=True,
        verify_types=frozenset({AttnType.FULL}),
        self_draft=True,
    ),
)
def create_triton_backend(config: ModelConfig):
    from .triton import TritonAttentionBackend

    return TritonAttentionBackend(config)


@SUPPORTED_ATTENTION_BACKENDS.register(
    "dsv4_sparse",
    BackendInfo(
        supported_types=frozenset({AttnType.DSV4}),
        # The KV page is the 128-token window page: the window ring, the per-page compress
        # carry and the radix reuse unit all address whole pages.
        page_sizes=(128,),
    ),
)
def create_dsv4_sparse_backend(config: ModelConfig):
    from .dsv4_sparse import DSV4SparseAttnBackend

    return DSV4SparseAttnBackend(config)



@SUPPORTED_ATTENTION_BACKENDS.register(
    "qsa_sparse",
    BackendInfo(
        supported_types=frozenset({AttnType.QSA}),
        # 64-token pages: a 4-token compress group never straddles a page, so the compressed
        # row of a group is page_base // 4 + group-in-page.
        page_sizes=(64,),
        verify_types=frozenset({AttnType.QSA}),
        speculative_graphs=True,
        # Every rank holds whole index keys and selects the same blocks; heads are TP-local.
        speculative_tp=True,
    ),
)
def create_qsa_sparse_backend(config: ModelConfig):
    from .qsa_sparse import QSASparseAttnBackend

    return QSASparseAttnBackend(config)


@SUPPORTED_ATTENTION_BACKENDS.register(
    "glm_mla",
    # The QSA group addressing over an MLA latent: 64-token pages as for qsa_sparse.
    BackendInfo(supported_types=frozenset({AttnType.MLA_QSA}), page_sizes=(64,),
                verify_types=frozenset({AttnType.MLA_QSA}), speculative_graphs=True,
                speculative_tp=True),
)
def create_glm_mla_backend(config: ModelConfig):
    from .glm_mla import GlmMlaAttnBackend

    return GlmMlaAttnBackend(config)


def attention_backend_info(name: str) -> BackendInfo:
    return SUPPORTED_ATTENTION_BACKENDS.info(name)


def validate_attn_backend(backend: str, allow_auto: bool = True):
    if backend != "auto":
        parts = backend.split(",")
        if len(parts) > 2:
            from argparse import ArgumentTypeError

            raise ArgumentTypeError(
                f"At most two comma-separated attention backends are allowed "
                f"(prefill,decode), got {backend!r}"
            )
        SUPPORTED_ATTENTION_BACKENDS.assert_supported(parts)
    else:
        assert allow_auto, "auto is not allowed here"
    return backend


def create_attention_backend(
    backend: str,
    config: ModelConfig,
) -> BaseAttnBackend:
    validate_attn_backend(backend, allow_auto=False)
    if "," in backend:
        p_backend, d_backend = backend.split(",", 1)
        if p_backend != d_backend:
            logger.info(f"Using hybrid attention backend: prefill={p_backend}, decode={d_backend}")
            p_backend = create_attention_backend(p_backend, config)
            d_backend = create_attention_backend(d_backend, config)
            return HybridBackend(p_backend, d_backend)
        backend = p_backend  # both are the same, fall through to single backend
        logger.warning(f"P/D attention backends are the same: {backend}, using single backend.")

    return SUPPORTED_ATTENTION_BACKENDS[backend](config)


__all__ = [
    "AttnType",
    "BackendInfo",
    "BaseAttnMetadata",
    "BaseAttnBackend",
    "AttentionSpec",
    "attention_backend_info",
    "create_attention_backend",
    "SUPPORTED_ATTENTION_BACKENDS",
    "validate_attn_backend",
]
