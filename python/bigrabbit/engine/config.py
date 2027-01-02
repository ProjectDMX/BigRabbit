from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, List, Literal, get_args

import torch
from bigrabbit.distributed import DistributedInfo
from bigrabbit.env import ENV
from bigrabbit.kvcache.host_budget import (
    validate_disk_gib,
    validate_disk_min_tokens,
    validate_host_gib,
)
from bigrabbit.models.gguf.reader import is_gguf_path
from bigrabbit.models.register import _load_attr, get_model_spec

if TYPE_CHECKING:
    from bigrabbit.models import ModelConfig


DEFAULT_MEMORY_RATIO = 0.9
AUTO_RUNTIME = object()  # internal, only between backend selection and runtime sizing
MAX_DFLASH_STEPS = 15  # draft tokens per round; a drafter's own block may allow fewer
# The class drafting for each EngineConfig.speculative_drafter.
_DRAFTERS = {"mtp": ("bigrabbit.speculative.mtp", "MTPDrafter"),
             "dflash": ("bigrabbit.speculative.dflash", "DFlashDrafter"),
             "self": ("bigrabbit.speculative.self_draft", "SelfDrafter")}


def _selected_backends(name: str) -> list:
    """The prefill and decode backends ``--attention-backend`` selects; none while it is auto,
    as the engine checks SD again once it has resolved auto."""
    from bigrabbit.attention import attention_backend_info, validate_attn_backend

    if name == "auto":
        return []
    validate_attn_backend(name)
    return [attention_backend_info(part) for part in name.split(",")]


def _layer_types(model) -> set:
    return {model.attn_type_for_layer(i) for i in range(model.num_layers)}


BatchingPolicy = Literal["auto", "legacy", "wave"]
BATCHING_POLICIES = get_args(BatchingPolicy)
MAX_AUTO_RUNNING = 64  # upper bound of a derived --max-running-requests


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    text_model_only: bool = field(default=False, kw_only=True)
    mmproj: str | None = field(default=None, kw_only=True)
    # None: 4, or with --runtime-cache-gib what the runtime and execution budgets can run.
    max_running_req: int | None = None
    # Without max_running_req: as many request rows as the default plan's shared runtime holds
    # requests of 8K tokens (up to MAX_AUTO_RUNNING), for a component that sets
    # the running count itself; the default plan's count stays public as default_running_requests.
    wide_admission: bool = False
    # For a component that models decode step time: the expert prices (Engine.expert_prices),
    # measured into the `br bench bw` profile at startup when it lacks them.
    expert_prices: bool = False
    # None uses the checkpoint's default drafter and block length.
    speculative_num_steps: int | None = None
    # Optional cutoff for drafting. An adaptive drafter can choose a zero-length round.
    speculative_max_requests: int | None = None
    # Where layered batching may run SD: outside prefill waves, in both, or only inside.
    speculative_phase: str = "outwave"
    speculative_draft_model_path: str | None = None
    model_dir: str | None = field(default=None, kw_only=True)  # Hub cache for companion weights
    local_files_only: bool = field(default=False, kw_only=True)
    speculative_method: str | None = None
    # MTP drafts over the first N token ids only (BPE ids follow merge order, so these are the
    # frequent tokens; the verify scores the full vocabulary, so this changes what gets
    # proposed, never the output distribution). None: on one rank the drafter's own default
    # (Qwen's MTP: 151936, its base vocabulary; GLM-5.3's: the whole vocabulary), else the
    # whole head.
    speculative_draft_vocab: int | None = None
    # The MTP layer's routed experts: "source" as stored (BF16 in a HF checkpoint, where "bf16"
    # means the same; the packed ggml types in a GGUF), or "nvfp4" quantized at load (HF only).
    mtp_experts: str | None = None  # None: the drafter's quantized format when it has one
    # Where the MTP layer's weights are, if not in the model itself (a GGUF model's MTP file is
    # otherwise found beside it).
    mtp_model: str | None = None
    speculative_draft_experts: int = 3
    # DFlash: windowed drafter layers keep only their window on the GPU (same attention math);
    # a positive window also bounds the history the drafter's full-attention layers read.
    dflash_compact_kv: bool = True
    dflash_attention_window: int = 0
    dflash_control: str = "adaptive"
    dflash_dense_quant: str = "bf16"
    # GDN ReplaySSM: target AR, draft and verify read checkpoint + per-position update records.
    enable_gdn_replayssm: bool = False
    gdn_replay_buffer_len: int = 32  # records per active request (ring), incl. the draft/verify tail
    attention_backend: str = "auto"
    moe_backend: str = "auto"
    # Omitted keeps native NVFP4 rows. Explicit auto can also choose a repacked layout.
    nvfp4_backend: str | None = None
    # Dense projection precision (--dense-quant): auto|bf16|fp8, see bigrabbit.quant.dense.
    dense_quantization: str = "auto"
    # Input table: GPU, or pinned host rows gathered by the GPU. None: host for a GGUF,
    # whose expert cache takes the freed memory, else GPU.
    embedding_placement: str | None = None
    # Model-declared large lookup tables (PLE): pinned host memory, or read per batch from disk.
    host_table_backend: str = "pinned"
    # K/V cache encoding (--kv-dtype): auto|bf16|int8, resolved against the pool family's
    # codecs (bigrabbit.quant.kv); auto is int8 where the pool stores it, else native.
    kv_dtype: str = "auto"
    kv_placement: str = "auto"
    kv_soft_limit: int | None = None
    # Expert-bank host load (--expert-load): auto|serial|parallel. "auto" reads scattered
    # experts in parallel but falls back to serial when free RAM can't cover the banks + the
    # parallel reader's extra (non-reclaimable) whole-shard buffer; "serial" forces the
    # low-memory reclaimable read; "parallel" forces the fast read.
    expert_load: str = "auto"
    # Expert-only NoWAG output. The base model path still supplies every
    # non-routed-expert weight.
    nowag_expert_path: str | None = None
    moe_cache_size: int = 0
    moe_cache_rate: float | None = None
    moe_cache_auto: bool = False
    moe_cache_policy: str = "lrfu"
    moe_prefill_overlap: bool = True
    # Prefill hit/miss split: serve cache-resident experts D2D during prefill
    # prefetch instead of re-streaming the full layer over PCIe. Needs CUDA >= 12.8
    # (cudaMemcpyBatchAsync); no-op unless moe_cache_size > 2 * num_experts.
    moe_prefill_hit_d2d: bool = False
    # CPU MoE backend (--moe-backend cpu): number of CPU worker threads computing
    # the decode experts. 0 = auto (physical cores). Ignored by other backends.
    moe_cpu_threads: int = 0
    # Hybrid CPU/GPU decode (--moe-backend offload only): which MoE layers decode on
    # the CPU executor instead of the GPU offload/PCIe path. Spec is an explicit id
    # list ("3,7,11"), a count ("8" -> 8 layers evenly strided across depth), or a
    # fraction ("0.5"). None/"" = all layers on GPU (plain offload). --moe-backend cpu
    # already means all layers on CPU and ignores this.
    moe_cpu_layers: str | None = None
    # Hybrid MoE backend (--moe-backend hybrid): max experts fetched over PCIe per
    # (layer, decode step); the rest of that step's misses are computed on the CPU.
    # -1 (default) = auto: fetch the count the benched fetch and CPU costs say finishes
    # soonest; falls back to a fixed cap of 1 without a usable `br bench bw` profile.
    moe_hybrid_max_fetch: int = -1
    # Hybrid MoE backend: a short prefill chunk computes the missing experts few of its rows
    # pick on the CPU instead of copying every routed expert over PCIe.
    moe_hybrid_prefill_cpu: bool = True
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float | None = None
    # Offline Engine/Scheduler/LLM callers choose this port when several independent
    # processes run on one host. ServerArgs overrides distributed_addr with server_port + 1.
    distributed_port: int = 2333
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    # Host memory (GiB) for idle prefix-cache data per engine worker; 0 keeps it off.
    # None: auto sizing (kvcache/host_budget.py), one formula on every machine:
    # min(40% of the host memory available once the model is loaded, 25% of the RAM,
    # 64 GiB), computed host-wide and divided by the TP workers sharing the host.
    prefix_cache_host_gib: float | None = None
    # Persistent disk prefix cache (GiB per engine worker); 0 keeps it off (opt-in).
    prefix_cache_disk_gib: float = 0.0
    prefix_cache_disk_dir: str | None = None
    prefix_cache_disk_min_tokens: int = 1024
    # GiB per GPU worker shared by target KV, GDN states and records, and drafter history.
    # None sizes the shared pool automatically.
    runtime_cache_gib: float | None = None
    max_extend_tokens: int = 8192
    # auto: wave when the model's components support it, else legacy. The same default holds
    # for a bare EngineConfig and the server's configs.
    batching_policy: BatchingPolicy = "auto"
    # Consecutive expert layers a wave keeps resident per group.
    prefill_layer_group_size: int = 2
    cache_type: str = "radix"
    # None uses BIGRABBIT_SAFETY_CONFIG or the matching bundled plan.
    safety_config: str | None = field(default=None, kw_only=True)

    # Stream the last N decoder layers from pinned host memory or disk.
    stream_backend: str = field(default="pinned", kw_only=True)
    stream_layers: int = field(default=0, kw_only=True)
    # 256-channel groups of every feed-forward in pinned host memory: (copied to the GPU when
    # needed, computed by the CPU). None: as few as the start needs, usually none.
    dense_split: tuple[int, int] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.max_running_req is not None and self.max_running_req < 1:
            raise ValueError("--max-running-requests must be >= 1")
        if self.stream_backend not in ("pinned", "disk"):
            raise ValueError("--stream-backend must be pinned or disk")
        if self.stream_backend == "disk" and not self.stream_layers:
            raise ValueError("--stream-backend disk requires --stream-layers > 0")
        if self.stream_layers < 0:
            raise ValueError(f"--stream-layers must be >= 0, got {self.stream_layers}")
        if self.max_extend_tokens < 1:
            raise ValueError("max_extend_tokens must be >= 1")
        if self.prefill_layer_group_size < 1:
            raise ValueError("prefill_layer_group_size must be >= 1")
        if self.tp_info.size > 1:
            model = self.model_config
            limit = model.max_tensor_parallel_size
            if limit is not None and self.tp_info.size > limit:
                supported = "/".join(f"TP{n}" for n in range(1, limit + 1))
                raise ValueError(
                    f"{model.model_type} supports {supported}; TP{self.tp_info.size} is unsupported"
                )
        if self.mtp_model is not None and not os.path.isfile(self.mtp_model):
            raise ValueError(f"--mtp-model {self.mtp_model}: no such file")
        if ((self.moe_backend == "fused" or self.dense_quantization != "auto" or self.mtp_experts not in (None, "source"))
                and self.model_config.expert_quant == "gguf"):
            if self.moe_backend == "fused":
                raise ValueError("GGUF routed experts serve through --moe-backend offload, hybrid or "
                                 "cpu, not fused")
            if self.dense_quantization != "auto":
                raise ValueError(f"GGUF dense layers serve in the types the file stores; --dense-quant "
                                 f"{self.dense_quantization} is not available")
            if self.mtp_experts not in (None, "source"):
                raise ValueError(f"GGUF MTP experts serve in the types the file stores; --mtp-experts "
                                 f"{self.mtp_experts} is not available")
        if self.memory_ratio is None:
            object.__setattr__(self, "memory_ratio", DEFAULT_MEMORY_RATIO)
        if self.embedding_placement not in (None, "gpu", "host"):
            raise ValueError("--embedding-placement must be gpu or host")
        if self.host_table_backend not in ("pinned", "disk"):
            raise ValueError("--host-table-backend must be pinned or disk")
        if self.runtime_cache_gib is not None and self.runtime_cache_gib is not AUTO_RUNTIME:
            if self.runtime_cache_gib <= 0:
                raise ValueError(f"--runtime-cache-gib must be > 0, got {self.runtime_cache_gib}")
        if self.prefix_cache_host_gib is not None:
            validate_host_gib(self.prefix_cache_host_gib)
        validate_disk_gib(self.prefix_cache_disk_gib)
        validate_disk_min_tokens(self.prefix_cache_disk_min_tokens)
        if self.prefix_cache_disk_dir is not None and not self.prefix_cache_disk_dir.strip():
            raise ValueError("--prefix-cache-disk-dir must be a non-empty path")
        if self.prefix_cache_disk_gib > 0:
            if self.cache_type == "naive":
                raise ValueError("--prefix-cache-disk-gib needs prefix reuse (--cache-type radix)")
            if self.prefix_cache_host_gib == 0:
                raise ValueError("--prefix-cache-disk-gib requires a nonzero host cache budget (--prefix-cache-host-gib)")
        if self.speculative_phase not in ("outwave", "all", "inwave"):
            raise ValueError("--speculative-phase must be outwave, all or inwave")
        ring = self.gdn_replay_buffer_len
        if ring < 4 or ring & (ring - 1):
            raise ValueError("--gdn-replay-buffer-len must be a power of two >= 4")
        if self.speculative_method not in (None, "mtp", "none", "dflash"):
            raise ValueError(f"--speculative-method must be mtp, dflash or none, got {self.speculative_method!r}")
        if self.dflash_control not in ("adaptive", "fixed"):
            raise ValueError("--dflash-control must be adaptive or fixed")
        if self.dflash_control == "fixed" and self.speculative_method != "dflash":
            raise ValueError("--dflash-control fixed requires --speculative-method dflash "
                             "and --speculative-draft-model-path")
        if self.dflash_dense_quant not in ("bf16", "fp8", "nvfp4"):
            raise ValueError("--dflash-dense-quant must be bf16, fp8 or nvfp4")
        if self.dflash_dense_quant != "bf16" and self.speculative_method != "dflash":
            raise ValueError(f"--dflash-dense-quant {self.dflash_dense_quant} requires --speculative-method dflash")
        if self.dflash_dense_quant != "bf16" and is_gguf_path(self.speculative_draft_model_path):
            raise ValueError("--dflash-dense-quant does not apply to a GGUF drafter, which keeps its own types")
        if self.speculative_method == "none" and self.speculative_num_steps:
            raise ValueError("--speculative-method none turns speculative decoding off; "
                             "drop --speculative-num-steps")
        if self.speculative_draft_vocab is not None:
            # No method yet is mtp by default when the checkpoint ships an MTP head.
            if self.speculative_method not in (None, "mtp") or self.speculative_draft_vocab < 1:
                raise ValueError("--speculative-draft-vocab needs MTP drafting and a positive count")
            if self.tp_info.size > 1:
                raise ValueError("--speculative-draft-vocab needs a single rank: the head is sharded by vocabulary")
        if (self.speculative_num_steps != 0 and self.speculative_method != "none"
                and (self.speculative_draft_model_path is not None)
                != (self.speculative_method == "dflash")):
            raise ValueError("--speculative-draft-model-path needs --speculative-method dflash, "
                             "and --speculative-method dflash needs --speculative-draft-model-path")
        if self.speculative_max_requests is not None and self.speculative_max_requests < 1:
            raise ValueError("--speculative-max-requests must be >= 1")
        if self.dflash_attention_window < 0:
            raise ValueError("--dflash-attention-window must be >= 0")
        if self.speculative_num_steps is None:
            return  # the engine resolves it against the model's components, then validates
        if (self.speculative_num_steps and self.speculative_method is None
                and self.speculative_draft_model_path is None
                and (getattr(self.model_config, "mtp_layers", 0) or getattr(self.model_config, "default_dflash", None))):
            return  # validate after the engine chooses the checkpoint's default drafter
        # An explicit 0 turns SD off even beside a draft path, which is then ignored.
        external_draft = self.speculative_draft_model_path is not None and self.speculative_num_steps != 0
        # With SD off the DFlash-only settings are ignored along with the draft path.
        if self.dflash_attention_window and self.speculative_num_steps and not external_draft:
            raise ValueError("--dflash-attention-window requires --speculative-draft-model-path")
        if external_draft:
            if not 1 <= self.speculative_num_steps <= MAX_DFLASH_STEPS:
                raise ValueError(f"DFlash requires 1..{MAX_DFLASH_STEPS} draft tokens")
            if self.dtype != torch.bfloat16:
                raise ValueError("DFlash requires BF16 activations")
        elif not 0 <= self.speculative_num_steps <= 8:
            raise ValueError("--speculative-num-steps must be 0 (off) or 1..8")
        if self.speculative_draft_experts < 1:
            raise ValueError("speculative_draft_experts must be >= 1")
        if not self.speculative_num_steps:
            return
        if self.speculative_drafter == "self" and not ENV.EXPERIMENTAL:
            raise ValueError("set BIGRABBIT_EXPERIMENTAL=1 to use self drafting "
                             "(speculative decoding without --speculative-method)")
        if self.speculative_drafter == "mtp" and self.dtype != torch.bfloat16:
            # the native MTP heads are built in BF16 (models/*/mtp.py)
            raise ValueError(f"native MTP drafts with BF16 activations, not {self.dtype}; use "
                             "--dtype bfloat16, or --speculative-method none to turn MTP off")
        backends = _selected_backends(self.attention_backend)
        # tp > 1: the drafter takes rank 0's decisions and the selected backends verify (and
        # capture their SD graphs) there.
        if self.tp_info.size != 1 and not (self.drafter_class.tensor_parallel
                                           and all(info.speculative_tp for info in backends)):
            raise ValueError("speculative decoding requires a single GPU (tp_size=1)")
        if self.batching_policy == "legacy" and self.speculative_phase != "outwave":
            raise ValueError(f"--speculative-phase {self.speculative_phase} requires "
                             "--batching-policy wave")
        from bigrabbit.attention.base import AttnType
        from bigrabbit.moe.routing import ROUTERS

        model = self.model_config
        self_draft = self.speculative_drafter == "self"
        if self_draft and (not model.num_experts or model.moe_router not in ROUTERS):
            raise ValueError("self-speculative decoding requires a shared MoE router component")

        def verifies(attn_type) -> bool:
            # Linear layers keep their states without a backend: their group declares it.
            if attn_type is AttnType.LINEAR:
                return model.linear_attention_group().speculative_verify
            return all(attn_type in info.verify_types and (info.self_draft or not self_draft)
                       for info in backends)

        unsupported = {t for t in _layer_types(model) if not verifies(t)}
        if unsupported:
            action = "draft from its own state" if self_draft else "verify drafts"
            raise ValueError(f"the target cannot {action} over {unsupported} attention yet")
        if self_draft and self.speculative_draft_experts > self.model_config.num_experts_per_tok:
            raise ValueError(
                "speculative_draft_experts must not exceed the target's experts per token "
                f"({self.model_config.num_experts_per_tok})"
            )
        if self.has_cpu_expert_layers:
            raise ValueError(
                "speculative decoding does not support all-CPU expert layers; use "
                "--moe-backend offload, hybrid or fused without --moe-cpu-layers"
            )

    @property
    def has_cpu_expert_layers(self) -> bool:
        return self.moe_backend == "cpu" or bool(self.moe_cpu_layers)

    @cached_property
    def hf_config(self):
        from bigrabbit.models.register import image_model_config

        return image_model_config(self.model_path, self.text_model_only, self.mmproj)

    @cached_property
    def supports_images(self) -> bool:
        from bigrabbit.models.register import image_processor_cls

        return not self.text_model_only and image_processor_cls(self.model_path, self.mmproj) is not None

    @cached_property
    def bundled_expert_path(self) -> str | None:
        """Keep a checkpoint's own expert weights distinct from an explicit replacement."""
        if self.nowag_expert_path is not None:
            return None
        manifest = "nowag/manifest.json"
        if os.path.isabs(self.model_path) or os.path.exists(self.model_path):
            path = os.path.join(self.model_path, manifest)
            return os.path.dirname(path) if os.path.isfile(path) else None

        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            return os.path.dirname(hf_hub_download(self.model_path, manifest))
        except EntryNotFoundError:
            return None

    @cached_property
    def model_config(self) -> ModelConfig:
        spec = get_model_spec(self.hf_config.architectures[0])
        parse_config = _load_attr(spec.module, spec.parse_config)
        config = parse_config(self.hf_config)
        object.__setattr__(config, "dense_plan", getattr(spec, "dense_plan", False))
        from bigrabbit.checkpoint.brw import brw_quant_format

        experts = self.nowag_expert_path if self.nowag_expert_path is not None else self.bundled_expert_path
        if experts is not None:
            # The routed experts come from the NoWAG output; the base checkpoint
            # supplies everything else.
            object.__setattr__(config, "expert_quant", "nowag")
            object.__setattr__(config, "nowag_expert_path", experts)
        elif brw_quant_format(self.model_path) == "nowag":
            # Without an explicit replacement, the checkpoint supplies its own experts.
            object.__setattr__(config, "expert_quant", "nowag")
        return config

    @property
    def speculative_drafter(self) -> str | None:
        """What drafts when SD is on: mtp, dflash or self (no method); None for AR."""
        if not self.speculative_num_steps:
            return None
        return self.speculative_method or "self"

    def draft_steps(self, requests: int) -> int:
        """Most drafts per request in a round of ``requests``, 0 above the drafting limit. Beyond
        8 requests it is 8: the scores of longer blocks take memory and brought no speed in
        simulation."""
        if not self.speculative_num_steps or (
                self.speculative_max_requests is not None and requests > self.speculative_max_requests):
            return 0
        # The anchor and every draft must fit the same context, including during capture.
        steps = min(self.speculative_num_steps, self.max_seq_len - 1)
        return steps if requests <= 8 else min(steps, 8)

    def verify_rows(self, requests: int) -> int:
        """Rows of the largest round of up to ``requests`` requests."""
        drafting = min(requests, self.speculative_max_requests or requests)
        return max(n * (self.draft_steps(n) + 1) for n in (min(drafting, 8), drafting, requests))

    @property
    def drafter_class(self) -> type:
        """The class of ``speculative_drafter``, whose static capabilities gate this config."""
        return _load_attr(*_DRAFTERS[self.speculative_drafter])

    @property
    def supports_speculative_graphs(self) -> bool:
        from bigrabbit.attention import attention_backend_info

        backend = self.attention_backend
        info = attention_backend_info(backend) if backend != "auto" and "," not in backend else None
        # A backend with its own fixed page size captures at it; the others need single tokens.
        # At tp > 1 the drafter's support is already required by SD itself (__post_init__).
        graph_attention = (info is not None and info.speculative_graphs
                           and (self.page_size == 1 or info.page_sizes is not None)
                           and (self.tp_info.size == 1 or info.speculative_tp))
        return bool(
            self.dtype == torch.bfloat16
            and graph_attention
            and (not self.model_config.is_moe or self.moe_backend in ("offload", "hybrid"))
        )

    @property
    def speculative_graphs(self) -> bool:
        return bool(
            self.speculative_num_steps
            and self.batching_policy in ("legacy", "wave")
            and self.cuda_graph_max_bs != 0 and self.cuda_graph_bs != []
            and self.supports_speculative_graphs
        )

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def image_prefill_bound(self) -> int:
        rows, page = getattr(self.model_config, "max_image_block_tokens", 0), self.page_size
        return min(self.max_seq_len, (rows + page - 1) // page * page)

    @property
    def running_bound(self) -> int:
        """Running requests to size for: the set limit, or the most a shared runtime derives."""
        return MAX_AUTO_RUNNING if self.max_running_req is None else self.max_running_req

    @property
    def max_forward_len(self) -> int:
        if self.batching_policy == "wave":
            # One physical tile plus at most one decode row per running request.
            return self.max_extend_tokens + self.running_bound
        return self.max_extend_tokens

    @property
    def offload_cache_options(self) -> dict:
        return dict(
            prefill_group_size=self.prefill_layer_group_size if self.batching_policy == "wave" else 0,
        )

    @property
    def distributed_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.distributed_port}"
