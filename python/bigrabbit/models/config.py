from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Dict, List, Literal, Tuple, TypeAlias

from bigrabbit.attention.base import AttnType
from bigrabbit.utils import div_even

VISION_KEY_PREFIXES = ("visual.", "vision_tower.", "embed_vision.")


def _quant_accessor(hf_config: Any):
    """A ``get(key, default=None)`` accessor over the HF ``quantization_config`` (dict or
    object), or ``None`` when the model has no quant config."""
    quant = getattr(hf_config, "quantization_config", None)
    if quant is None:
        return None
    return quant.get if isinstance(quant, dict) else (lambda k, d=None: getattr(quant, k, d))


def detect_fp8_block_quant(hf_config: Any) -> tuple[str, tuple[int, int] | None]:
    """Detect DeepSeek-V3-style 128x128 block-fp8 from HF ``quantization_config``.

    Returns ``("fp8_block", (block_n, block_k))`` for a block-fp8 checkpoint (weights
    fp8-e4m3 + per-block ``weight_scale_inv``, dynamic activation), else ``("none", None)``.
    The quantization_config sits on the top-level hf_config (not ``text_config``).
    """
    get = _quant_accessor(hf_config)
    if get is None:
        return "none", None
    method = str(get("quant_method") or get("quant_algo") or "").lower()
    block = get("weight_block_size")
    if method == "fp8" and block:
        bs = tuple(int(x) for x in block)
        assert bs == (128, 128), f"only 128x128 block-fp8 is supported, got {bs}"
        return "fp8_block", bs
    return "none", None


def detect_expert_quant(hf_config: Any) -> str:
    """Routed-expert quantization from a checkpoint's ``quantization_config``: ``"nvfp4"`` for
    a ModelOpt FP4 build, else the lowercased algo string (``"none"`` when unquantized). Models
    with mixed-precision configs (e.g. qwen3_5_moe) need their own detector."""
    quant = getattr(hf_config, "quantization_config", None)
    if quant is None:
        return "none"
    if isinstance(quant, dict):
        algo = quant.get("quant_algo") or quant.get("quant_method")
    else:
        algo = getattr(quant, "quant_algo", None) or getattr(quant, "quant_method", None)
    if algo is None:
        return "none"
    return "nvfp4" if "fp4" in str(algo).lower() else str(algo).lower()


def detect_compressed_tensors_nvfp4(hf_config: Any) -> bool:
    """Detect a compressed-tensors NVFP4 (W4A16) checkpoint (dense Qwen3.6-27B, ...).

    llm-compressor stores ``quant_method == "compressed-tensors"`` with a ``config_groups``
    map whose ``weights`` are ``num_bits=4, type="float", group_size=16,
    strategy="tensor_group"`` -- the NVFP4 layout (``weight_packed`` uint8 +
    ``weight_scale`` fp8 block + scalar ``weight_global_scale``). All ``targets:
    ["Linear"]`` are NVFP4 except the per-module ``ignore`` list. A 4-bit float scheme
    with a DIFFERENT geometry (MXFP4: group_size 32, real since LLM Compressor 0.9)
    raises instead of routing into the NVFP4 loader and dying in a shape assert."""
    quant = getattr(hf_config, "quantization_config", None)
    if quant is None:
        return False
    get = quant.get if isinstance(quant, dict) else (lambda k, d=None: getattr(quant, k, d))
    if str(get("quant_method") or "").lower() != "compressed-tensors":
        return False
    groups = get("config_groups") or {}
    # Verdicts are collected across ALL groups before returning: an early return on
    # the first NVFP4 group would accept a mixed {nvfp4, mxfp4} checkpoint (and the
    # error would depend on the groups' key order).
    saw_nvfp4 = False
    for g in (groups.values() if isinstance(groups, dict) else []):
        w = (g or {}).get("weights") or {}
        if int(w.get("num_bits", 0) or 0) != 4 or str(w.get("type", "")).lower() != "float":
            continue
        # vLLM's _is_nvfp4_format gates on the same two fields.
        group_size = int(w.get("group_size", 0) or 0)
        strategy = str(w.get("strategy", "")).lower()
        if group_size == 16 and strategy == "tensor_group":
            saw_nvfp4 = True
            continue
        raise ValueError(
            "unsupported compressed-tensors 4-bit float scheme "
            f"(group_size={group_size}, strategy={strategy!r}); BigRabbit serves "
            "NVFP4 (group_size=16, strategy=tensor_group) only"
        )
    return saw_nvfp4


@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None
    mrope_section: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class KVCacheGroupSpec:
    name: str
    layer_ids: Tuple[int, ...]
    num_kv_heads: int
    head_dim: int
    sliding_window: int | None
    # Latent-KV MLA group: the pool stores ONE latent slab per token (no separate V)
    # and the cost model budgets 1x instead of 2x per token. ``index_head_dim`` /
    # ``num_index_layers`` size the index-key slab, so the pool factory and the cost
    # model derive the same bytes from the same spec.
    mla: bool = False
    index_head_dim: int = 0
    num_index_layers: int = 0
    # QSA: one index-key row per ``index_ratio`` tokens.
    index_ratio: int = 1
    rope_axes: int = 0  # QSA also keeps each token's rotary coordinates with its KV page
    # Attention-type taxonomy value for this group; drives the backend capability
    # matrix and (with the pool factory) selects the KV pool family.
    attn_type: AttnType = AttnType.FULL

    @property
    def num_layers(self) -> int:
        return len(self.layer_ids)

    @property
    def is_swa(self) -> bool:
        return self.name == "swa"


@dataclass(frozen=True)
class BaseAttentionGroupConfig:
    name: str
    layer_ids: Tuple[int, ...]

    def owns_layer(self, layer_id: int) -> bool:
        return layer_id in self.layer_ids


@dataclass(frozen=True)
class FullAttentionGroupConfig(BaseAttentionGroupConfig):
    kind: ClassVar[Literal["full"]] = "full"
    cache_kind: ClassVar[Literal["paged_kv"]] = "paged_kv"

    num_kv_heads: int
    head_dim: int
    rotary_config: RotaryConfig
    k_eq_v: bool = False
    # Latent-KV MLA (single latent slab, V aliases K). With DSA, ``index_head_dim`` /
    # ``num_index_layers`` size the index-key slab -- the pool factory and the KV cost
    # model both read these, so they can never disagree.
    mla: bool = False
    index_head_dim: int = 0
    num_index_layers: int = 0
    # Compression ratio of the index (> 1 -> AttnType.QSA, or MLA_QSA with mla): index keys
    # are stored per token group.
    index_ratio: int = 1
    # The indexer's query heads and the history tokens each query attends.
    index_heads: int = 0
    index_topk: int = 0


@dataclass(frozen=True)
class SWAAttentionGroupConfig(BaseAttentionGroupConfig):
    kind: ClassVar[Literal["swa"]] = "swa"
    cache_kind: ClassVar[Literal["swa_kv"]] = "swa_kv"

    num_kv_heads: int
    head_dim: int
    rotary_config: RotaryConfig
    sliding_window: int


@dataclass(frozen=True)
class LinearGatedDeltaGroupConfig(BaseAttentionGroupConfig):
    kind: ClassVar[Literal["linear_gated_delta"]] = "linear_gated_delta"
    speculative_replay: ClassVar[bool] = True
    cache_kind: ClassVar[Literal["linear_state"]] = "linear_state"
    # SD verifies over these layers: they keep a state per draft and verify position.
    speculative_verify: ClassVar[bool] = True

    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_dim: int
    # Output-gate activation of the gated norm ("silu" for Qwen3.5/3.6, "sigmoid" for Qwen3.8).
    output_gate: str

    def state_shapes(self, tp_size: int) -> tuple[tuple[int, int], tuple[int, int, int]]:
        """One request's TP-local ``(conv history, recurrent state)`` shapes in one layer."""
        local_k_heads = div_even(self.num_key_heads, tp_size, allow_replicate=True)
        local_v_heads = div_even(self.num_value_heads, tp_size, allow_replicate=True)
        local_conv_dim = 2 * local_k_heads * self.key_head_dim + local_v_heads * self.value_head_dim
        return ((local_conv_dim, self.conv_kernel_dim - 1),
                (local_v_heads, self.key_head_dim, self.value_head_dim))

    @property
    def capture_chunk(self) -> int:
        """Token interval at which the chunked prefill emits states."""
        from bigrabbit.kernel.fla.chunk import CHUNK_SIZE

        return CHUNK_SIZE


@dataclass(frozen=True)
class LinearKimiDeltaGroupConfig(BaseAttentionGroupConfig):
    """KDA layers (GLM-5.3): ``num_heads`` heads of ``head_dim`` for q, k and v alike."""

    kind: ClassVar[Literal["linear_kimi_delta"]] = "linear_kimi_delta"
    cache_kind: ClassVar[Literal["linear_state"]] = "linear_state"
    # chunk_kda takes only an fp32 initial state, whatever BIGRABBIT_MAMBA_SSM_DTYPE says.
    recurrent_dtype: ClassVar[str] = "float32"
    # Verify leaves the state after each position in a scratch slot (DeltaRuleLayer).
    speculative_verify: ClassVar[bool] = True

    num_heads: int
    head_dim: int
    conv_kernel_dim: int

    def state_shapes(self, tp_size: int) -> tuple[tuple[int, int], tuple[int, int, int]]:
        """One request's TP-local ``(conv history, recurrent state)`` shapes in one layer: the
        conv runs over q|k|v and the state is [V, K] per head, as GDN's kernels keep it."""
        heads = div_even(self.num_heads, tp_size)
        return ((3 * heads * self.head_dim, self.conv_kernel_dim - 1),
                (heads, self.head_dim, self.head_dim))

    @property
    def capture_chunk(self) -> int:
        """Token interval at which the chunked prefill emits states."""
        from bigrabbit.kernel.fla.kda import CHUNK_SIZE

        return CHUNK_SIZE


@dataclass(frozen=True)
class CompressedTier:
    """Compressed history one layer owns in the DSV4-family paged pool: one ``dim``-wide row
    per ``ratio`` tokens, stored as ``format`` (a ``kernel.triton.dsv4.kv_format`` row format),
    plus -- ``carry`` > 0 -- an fp32 compress-carry ring of ``carry`` slots per window page
    holding a partial block (``overlap``: two interleaved blocks, CSA)."""

    layer: int
    ratio: int
    dim: int
    carry: int = 0
    overlap: bool = False
    format: str = "bf16"


@dataclass(frozen=True)
class DSV4AttentionGroupConfig(BaseAttentionGroupConfig):
    """DeepSeek-V4-family sparse attention: every layer's sliding window plus the compressed
    tiers the model's layers own (``compressed`` attention KV, ``index`` indexer keys).
    Standalone class on purpose: subclassing SWAAttentionGroupConfig would flip
    has_swa_attention and reroute it through the SWA gates. The pool and its cost model are
    laid out from this spec."""

    kind: ClassVar[Literal["dsv4"]] = "dsv4"
    cache_kind: ClassVar[Literal["dsv4_paged"]] = "dsv4_paged"

    num_kv_heads: int
    head_dim: int
    sliding_window: int  # the P-token window page
    compressed: Tuple[CompressedTier, ...] = ()
    index: Tuple[CompressedTier, ...] = ()
    window_format: str = "bf16"  # the sliding-window rows' storage format
    # Tokens before each decode row the model reads (Engram n-grams); staged for graph replay.
    token_history: int = 0


AttentionGroupConfig: TypeAlias = (
    FullAttentionGroupConfig
    | SWAAttentionGroupConfig
    | LinearGatedDeltaGroupConfig
    | LinearKimiDeltaGroupConfig
    | DSV4AttentionGroupConfig
)


def _full_group_attn_type(group: FullAttentionGroupConfig) -> AttnType:
    # Mirrors the pool-factory split by storage geometry: one index row per index_ratio tokens
    # -> QSAKVCache (GQA) / MLAQSAKVCache (MLA latent, GLM-5.3); no index -> MHAKVCache.
    if group.mla:
        return AttnType.MLA_QSA
    if group.index_head_dim > 0 and group.num_index_layers > 0:
        return AttnType.QSA
    return AttnType.FULL


@dataclass(frozen=True)
class SlotStateSpec:
    """One extra per-request tensor riding the LinearStatePool slots, allocated as
    ``[max(1, len(layer_ids)), num_slots, *shape]`` and cleared, copied, snapshot and
    rebuilt with the GDN state (read back through ``pool.slot_state(name, layer_id)``)."""

    name: str
    shape: Tuple[int, ...]
    layer_ids: Tuple[int, ...] = ()
    dtype: Any | None = None  # torch dtype; None -> the pool's compute dtype
    fill_value: float = 0.0
    # A drafter's own state: the target's verify neither records nor commits it.
    draft: bool = False


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    model_type: str
    architectures: list[str]
    max_tensor_parallel_size: int | None = None
    moe_backend: str = "fused"
    # ----- optional, model-specific extensions (default keeps other models intact) -----
    moe_enabled: bool = False
    # Actual routing component used by the shared MoE layer; None for model-owned routing.
    moe_router: str | None = None
    # Weight quantization of the MoE experts only. "none" keeps the default BF16
    # offload/fused path; "nvfp4" stores experts as packed FP4 + block scales;
    # "fp8_block" is DeepSeek-V3-style 128x128 block-fp8 (weight fp8-e4m3 +
    # weight_scale_inv per block). "nowag"
    # stores routed experts as codebook + assignment + normalizer weights.
    expert_quant: str = "none"
    # Directory containing the expert-only NoWAG output selected by EngineConfig.
    nowag_expert_path: str | None = None
    # NVFP4 routed-expert GEMM backend (--nvfp4-backend); injected from EngineConfig.
    nvfp4_backend: str = "triton"
    # Block size (out, in) for block-wise weight quantization (fp8_block: (128, 128)).
    weight_block_size: tuple[int, int] | None = None
    # Weight quantization of the *dense* attention / GatedDeltaNet projections (separate
    # from the routed experts above). "fp8_block" keeps block scales; "fp8_pertensor"
    # keeps them fp8-e4m3 + a per-output-row
    # scale and runs a W8A16 kernel (modelopt MIXED_PRECISION); "none" leaves them bf16
    # (dequant-at-load for any other dense quant, e.g. NVFP4 shared_expert/lm_head).
    attn_quant: str = "none"
    # Weight quantization of the dense MLP projections -- the shared expert, and dense
    # (non-MoE) MLP layers. "fp8_block" keeps block scales. NVFP4 checkpoints store packed FP4 like the routed
    # experts. "nvfp4" keeps them packed and runs the W4A16 dense kernels (quartering their
    # decode weight traffic); "none" dequantizes them to bf16 at load. Set independently of the
    # routed experts and lm_head: e.g. pure-NVFP4 Qwen3.5 has bf16 attn + bf16 lm_head but FP4
    # shared experts, so this is "nvfp4" while attn_quant / lm_head_quant are "none".
    dense_quant: str = "none"
    # Weight quantization of the lm_head. "nvfp4" keeps the (untied) FP4 head native (W4A16) --
    # the bf16 dequant of this ~1 GB matrix was the single largest decode kernel; "none" leaves
    # it bf16. Separate from dense_quant because only some NVFP4 checkpoints quantize lm_head
    # (modelopt MIXED_PRECISION does; pure NVFP4 leaves it bf16).
    lm_head_quant: str = "none"
    # The shared expert's own scheme where it differs from dense_quant (GLM-5.3 keeps it bf16
    # beside NVFP4 dense layers); None follows dense_quant.
    shared_expert_quant: str | None = None
    shared_expert_intermediate_size: int = 0
    use_qk_norm: bool = False
    # ----- DeepSeek/GLM-style MoE extensions (default keeps other models intact) -----
    # The first ``first_k_dense_replace`` decoder layers use a dense MLP instead of the
    # sparse MoE block (GLM-4: 3). Experts (and the offload cache) therefore only exist
    # for layers ``[first_k_dense_replace, num_layers)``.
    first_k_dense_replace: int = 0
    # Always-on shared expert(s) added to every MoE layer's output (GLM-4: 1).
    n_shared_experts: int = 0
    # Selected-expert weights are multiplied by this after renormalization (GLM-4: 2.5).
    routed_scaling_factor: float = 1.0
    # Group-limited routing (DeepSeek-V3 noaux_tc); GLM-4 uses n_group=topk_group=1 so the
    # grouping is a no-op, but we keep the knobs for completeness.
    n_group: int = 1
    topk_group: int = 1
    attn_sm_scale: float | None = None  # None -> 1/sqrt(head_dim)
    max_image_block_tokens: int = 0  # largest indivisible bidirectional image block
    vision_config: Any | None = None
    image_token_id: int | None = None
    mmproj_path: str | None = None
    attention_groups: Tuple[AttentionGroupConfig, ...] = ()
    preferred_kv_placement: str | None = None
    has_attn_bias: bool = False
    moe_weight_format: str | None = None
    swiglu_limit: float | None = None
    hidden_act_alpha: float = 1.702
    # Full DeepseekV4Args payload for the DSV4-specific machinery (MLA sparse attention,
    # CSA/HCA compressors, Lightning Indexer, manifold-constrained Hyper-Connections,
    # hash routing). Opaque to model-agnostic engine code; None for non-DSV4 models.
    dsv4_args: Any | None = None
    # Qwen3.8-Flash-Next (qwen4_exp) payload (Qwen4ExpArgs): hyper-connection widths, PLE
    # n-gram geometry and the QSA indexer geometry. Opaque to model-agnostic code.
    qwen4_args: Any | None = None
    # GLM-5.3-Flash (glm5_next) payload (Glm5NextArgs): the KDA/MLA layer schedule and the KDA,
    # MLA, DSA indexer and mHC geometry. Opaque to model-agnostic code.
    glm5_args: Any | None = None
    # DeepSeek-V4.1-Flash (deepseek_v41) payload (DeepseekV41Args): CSA2 source layers, Engram
    # and mHC geometry. Opaque to model-agnostic code.
    dsv41_args: Any | None = None
    # Extra per-request tensors riding the LinearStatePool slots; () for models without any.
    slot_states: Tuple[SlotStateSpec, ...] = ()
    # Native MTP draft layers the model's code serves (--speculative-method mtp); 0 for none.
    mtp_layers: int = 0
    # Resolved public dense-projection plan ("source" | "bf16" | "fp8", bigrabbit.quant.dense);
    # injected from EngineConfig.dense_quantization. Under "source" every operator keeps the
    # scheme its checkpoint declares; an explicit value overrides it in the quant_linear
    # factories and the loaders of models whose ModelSpec declares dense_plan.
    dense_precision: str = "source"
    # The checkpoint reader applies that plan (ModelSpec.dense_plan); set by EngineConfig.
    dense_plan: bool = False
    # Generic execution-path capability flags (set by a model's parse_config) so the engine and
    # factories stay model-agnostic instead of branching on dsv4_args:
    single_stream_only: bool = False  # model runs one sequence at a time -> force bs=1

    @property
    def is_moe(self) -> bool:
        return "moe" in self.model_type or self.moe_enabled

    @property
    def moe_layer_ids(self) -> tuple[int, ...]:
        """The model layer of each expert layer: expert layer ``i`` is model layer
        ``moe_layer_ids[i]``. Models with leading dense layers (``first_k_dense_replace`` > 0,
        e.g. GLM-4) only store experts for the trailing layers; everything else has all layers MoE.
        """
        return tuple(range(self.first_k_dense_replace, self.num_layers))

    @property
    def num_moe_layers(self) -> int:
        """Number of layers that own a sparse MoE block (and offload-cache expert slots)."""
        return len(self.moe_layer_ids)

    @property
    def is_multimodal(self) -> bool:
        return self.vision_config is not None

    @property
    def has_hybrid_attention(self) -> bool:
        return len(self.attention_groups) > 1

    @property
    def has_swa_attention(self) -> bool:
        return any(isinstance(group, SWAAttentionGroupConfig) for group in self.attention_groups)

    @property
    def has_linear_attention(self) -> bool:
        return any(group.cache_kind == "linear_state" for group in self.attention_groups)

    def default_full_attention_group(self) -> FullAttentionGroupConfig:
        return FullAttentionGroupConfig(
            name="full",
            layer_ids=tuple(range(self.num_layers)),
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rotary_config=self.rotary_config,
        )

    def with_mtp_history(self) -> "ModelConfig":
        """This config with the MTP layers' attention history kept beside the target's: their
        ids follow the target's layers in its full-attention group, whose geometry they share."""
        mtp = tuple(range(self.num_layers, self.num_layers + self.mtp_layers))
        groups = tuple(
            replace(group, layer_ids=group.layer_ids + mtp,
                    num_index_layers=group.num_index_layers + len(mtp) * bool(group.num_index_layers))
            if isinstance(group, FullAttentionGroupConfig) else group
            for group in self.attention_groups)
        return replace(self, attention_groups=groups)

    def attention_group_for_layer(self, layer_id: int) -> AttentionGroupConfig:
        groups = self.attention_groups or (self.default_full_attention_group(),)
        matches = [group for group in groups if group.owns_layer(layer_id)]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one attention group for layer {layer_id}, "
                f"got {len(matches)}"
            )
        return matches[0]

    def dsv4_group(self) -> DSV4AttentionGroupConfig | None:
        """The DeepSeek-V4-family attention group (its paged window + compressed tiers)."""
        groups = [g for g in self.attention_groups if isinstance(g, DSV4AttentionGroupConfig)]
        return groups[0] if groups else None

    def swa_attention_group(self) -> SWAAttentionGroupConfig | None:
        groups = [
            group
            for group in self.attention_groups
            if isinstance(group, SWAAttentionGroupConfig)
        ]
        if len(groups) > 1:
            raise ValueError("Expected at most one SWA attention group")
        return groups[0] if groups else None

    def linear_attention_group(self) -> LinearGatedDeltaGroupConfig | LinearKimiDeltaGroupConfig | None:
        groups = [group for group in self.attention_groups if group.cache_kind == "linear_state"]
        if len(groups) > 1:
            raise ValueError("Expected at most one linear attention group")
        return groups[0] if groups else None

    def is_swa_layer(self, layer_id: int) -> bool:
        return isinstance(self.attention_group_for_layer(layer_id), SWAAttentionGroupConfig)

    def is_linear_layer(self, layer_id: int) -> bool:
        return self.attention_group_for_layer(layer_id).cache_kind == "linear_state"

    def attn_type_for_layer(self, layer_id: int) -> AttnType:
        """Canonical per-layer attention-type lookup (the taxonomy is declared
        top-down on the attention groups; this is the layer-granular view)."""
        group = self.attention_group_for_layer(layer_id)
        if group.cache_kind == "linear_state":
            return AttnType.LINEAR
        if isinstance(group, SWAAttentionGroupConfig):
            return AttnType.SWA
        if isinstance(group, DSV4AttentionGroupConfig):
            return AttnType.DSV4
        return _full_group_attn_type(group)

    def kv_cache_group_specs(self) -> Tuple[KVCacheGroupSpec, ...]:
        if not self.attention_groups:
            return (
                KVCacheGroupSpec(
                    name="full",
                    layer_ids=tuple(range(self.num_layers)),
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    sliding_window=None,
                ),
            )

        specs: list[KVCacheGroupSpec] = []
        for group in self.attention_groups:
            if isinstance(group, FullAttentionGroupConfig):
                specs.append(
                    KVCacheGroupSpec(
                        name=group.name,
                        layer_ids=group.layer_ids,
                        num_kv_heads=group.num_kv_heads,
                        head_dim=group.head_dim,
                        sliding_window=None,
                        mla=group.mla,
                        index_head_dim=group.index_head_dim,
                        num_index_layers=group.num_index_layers,
                        index_ratio=group.index_ratio,
                        rope_axes=len(getattr(group.rotary_config, "mrope_section", None) or ()) if group.index_ratio > 1 else 0,
                        attn_type=_full_group_attn_type(group),
                    )
                )
            elif isinstance(group, SWAAttentionGroupConfig):
                specs.append(
                    KVCacheGroupSpec(
                        name=group.name,
                        layer_ids=group.layer_ids,
                        num_kv_heads=group.num_kv_heads,
                        head_dim=group.head_dim,
                        sliding_window=group.sliding_window,
                        attn_type=AttnType.SWA,
                    )
                )
            elif isinstance(group, DSV4AttentionGroupConfig):
                # Matrix/taxonomy entry only: the pool prices itself from the group's
                # tiers, and is_swa/mla stay False so no generic spec walker treats it
                # as SWA or MLA.
                specs.append(
                    KVCacheGroupSpec(
                        name=group.name,
                        layer_ids=group.layer_ids,
                        num_kv_heads=group.num_kv_heads,
                        head_dim=group.head_dim,
                        sliding_window=group.sliding_window,
                        attn_type=AttnType.DSV4,
                    )
                )
        return tuple(specs)

    def kv_cache_groups(self) -> List[Tuple[int, int, int]]:
        """Return ``[(num_layers, num_kv_heads, head_dim), ...]`` per KV group.

        This legacy memory-accounting helper is derived from the SGLang-style
        group specs used by hybrid full/SWA KV cache storage.
        """
        return [
            (group.num_layers, group.num_kv_heads, group.head_dim)
            for group in self.kv_cache_group_specs()
            if group.num_layers > 0
        ]
