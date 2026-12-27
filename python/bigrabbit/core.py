from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple

import torch

if TYPE_CHECKING:
    from bigrabbit.attention import BaseAttnBackend, BaseAttnMetadata
    from bigrabbit.attention.linear import FLAMetadata
    from bigrabbit.mm import ImagePrompt, MMItem
    from bigrabbit.kvcache import BaseKVCachePool
    from bigrabbit.kvcache.radix_cache import CacheHandle, PrefixData
    from bigrabbit.kvcache.linear_state_pool import LinearStatePool
    from bigrabbit.moe import BaseMoeBackend
    from bigrabbit.moe.offload_cache import OffloadMoeCache
    from bigrabbit.engine.observations import Observations


@dataclass(frozen=True)
class Ledger:
    """Bytes of the GPU pool requests and experts share; zeros without a shared pool."""
    pool_bytes: int
    request_bytes: int  # held for requests, cached prefixes not counted
    floor_bytes: int  # the experts' execution minimum
    slot_bytes: float  # one expert slot


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024
    # Stop strings (OpenAI `stop` / Anthropic `stop_sequences`). Generation finishes when one
    # appears in the decoded output; the matched substring (and anything after) is trimmed.
    stop_strs: list[str] = field(default_factory=list)
    # Thinking tokens before the answer is forced; None: the server's share of max_tokens.
    thinking_budget: int | None = None

    @property
    def is_greedy(self) -> bool:
        return self.temperature <= 0.0 or self.top_k == 1


@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor  # cpu tensor
    table_idx: int
    cached_len: int
    output_len: int
    uid: int
    sampling_params: SamplingParams
    cache_handle: CacheHandle
    mm_input: ImagePrompt | None = None

    # --- hybrid-radix (GDN linear-state) per-request slots; None for non-hybrid models or
    # until allocated from LinearStatePool. Set by the scheduler. ---
    linear_slot_idx: int | None = None              # live GDN state slot (sglang mamba_pool_idx)
    # States to freeze for the prefix cache (engine.cache.StateCapture), shared by every
    # prefill chunk of the request and published when its prefix is committed.
    state_captures: list = field(default_factory=list)
    # This round's public states: the state it restored from (or None), then each one it
    # published. The continuation policy keeps them when pruning the chain above.
    round_states: list = field(default_factory=lambda: [None])
    mamba_restore_src: int | None = None            # on a prefix hit: tree snapshot slot to COW into the live slot (first chunk only)
    swa_evicted_seqlen: int = 0                      # SWA radix: positions < this had their swa KV freed (slid out of window) during decode
    decode_batch_idx: int = 0                        # SWA radix: # of decode forwards done; the proactive free_swa skips the first (overlap guard)
    swa_next_reclaim: int = 0                        # SWA radix: committed length at which its out-of-window windows are next released
    # Set once, at the first sampled tool-call opener token (scheduler detection): the state
    # length just after that token (its index + 1). A client-side rewrite of the echoed tool
    # call diverges strictly after this point, so it is the deepest reuse boundary that
    # survives such a rewrite. GDN: the state is frozen into a capture when cached_len
    # reaches it (snapshot_toolcall_anchor) and donated at finish. SWA: caps the proactive
    # out-of-window eviction so the window ending here stays resumable.
    toolcall_anchor_len: int | None = None
    # Abort arrived while this request's forward was in flight (overlap scheduling). The abort
    # handler must not free resources under an in-flight forward; it sets this flag and
    # _process_last_data frees the request when the batch drains (after copy_done.synchronize).
    aborted: bool = False
    cache_group: str = ""
    # Tokens of the original prompt; a resumed request's input_ids also hold its outputs.
    prompt_len: int = -1
    arrival: int = 0  # order the scheduler received it in
    reused_prefix: list[PrefixData] | None = None
    prefix_data: PrefixData | None = None
    # Thinking budget (scheduler): tokens left to think (None: not thinking), and the forced
    # end-of-thinking tokens with how many of them launched forwards have taken.
    thinking_left: int | None = None
    forced_ids: tuple[int, ...] = ()
    forced_taken: int = 0

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        if self.prompt_len < 0:
            self.prompt_len = len(self.input_ids)
        self.device_len = len(self.input_ids)
        self.max_device_len = len(self.input_ids) + self.output_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len
        self._alloc_ids_buf()

    def _alloc_ids_buf(self) -> None:
        self._ids_buf = torch.empty(self.max_device_len, dtype=self.input_ids.dtype)
        self._ids_buf[: self.device_len] = self.input_ids
        self.input_ids = self._ids_buf[: self.device_len]

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        self.cached_len = self.device_len
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        n = self.input_ids.numel()
        m = n + next_token.numel()
        assert m <= self.max_device_len
        self._ids_buf[n:m] = next_token
        self.input_ids = self._ids_buf[:m]

    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )



@dataclass
class Batch:
    reqs: List[Req]
    # Real requests are kept in one stable layout: decode first, then prefill. This
    # separates each request's lifecycle role from the execution path selected for the
    # whole forward. A batch containing any prefill rows uses the ragged extend path;
    # only a decode-only batch is eligible for the specialized decode/CUDA-graph path.
    decode_size: int = 0
    draft_experts: int | None = None
    is_speculative_verify: bool = False
    fetch_all_experts: bool = field(default=False, init=False)
    # Speculative verify on a GDN model: per request (live state slot, one scratch slot per
    # verified position). Set by the state component; None elsewhere.
    speculative_states: "list[tuple[int, list[int]]] | None" = None
    # Speculative verify: per verified position, the record of the model's declared slot states
    # (index tensors for LinearStatePool.write_verify). Set by the state component.
    verify_records: "tuple[torch.Tensor, ...] | None" = None
    # The target's features of every row this forward ran, for a drafter that keeps its own
    # history from them (native MTP: the final streams). Set by the model.
    draft_features: torch.Tensor | None = None
    # A captured graph reuses its observation shapes, but each replay has its own request rows.
    observations: list = field(default_factory=list, init=False)
    observation_layout: object | None = field(default=None, init=False)
    num_token_non_padded: torch.Tensor | None = None
    query_starts_device: torch.Tensor | None = None
    query_lengths_device: torch.Tensor | None = None
    # The starts and lengths above on the host, when the round has already read them.
    query_rows: tuple[list[int], list[int]] | None = None
    query_indptr_device: torch.Tensor | None = None
    query_requests_device: torch.Tensor | None = None
    speculative_anchor_device: torch.Tensor | None = None
    speculative_reserved_ends: list[int] | None = None
    replay_shapes: dict[tuple[str, int, int, int], int] | None = None
    # Forced token per request of this step, taken once (None: not taken yet), see thinking.py.
    forced: list[int] | None = None
    graph_replayed: bool = False  # whether the target forward replayed a captured CUDA graph
    rider: bool = False  # decode rows that rode a prefill wave
    pages_allocated: bool = field(default=False, init=False)
    # On a completed wave's first output: the wave's (computed rows, seconds), so its phase
    # counts commit together with its riders' tokens.
    wave_done: tuple[int, float] | None = None
    # these fields should be set by scheduler
    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    out_loc: torch.Tensor | None = field(init=False)
    # Per-(padded-)request table_idx as a GPU int64 tensor, used by GatedDeltaNet
    # decode to gather/scatter recurrent+conv state without host-side loops (so the
    # decode step is CUDA-graph capturable). Set by the scheduler / graph buffer.
    linear_table_idx: torch.Tensor | None = field(default=None, init=False)
    # Per-forward GatedDeltaNet metadata (cu_seqlens / cache_indices / continuation
    # flags), built once and shared by all GDN layers. Lazily built by the GDN op if
    # the scheduler/graph didn't set it.
    fla_metadata: "FLAMetadata | None" = field(default=None, init=False)
    padded_reqs: List[Req] = field(init=False)
    # DSV4 paged-KV out-locations for this batch (None for non-DSV4 models). Set by the scheduler.
    # This decode batch's padded per-row page-table rows. Attention backends that must read
    # positions anywhere in a request's history snapshot those rows before a captured replay
    # (DSV4), since the next batch's allocate_paged mutates the live table.
    active_table_idx: "torch.Tensor | None" = None
    # this field should be set by attention backend
    attn_metadata: BaseAttnMetadata = field(init=False)
    # concatenated multimodal soft-token embeddings for this batch's prefill subset (or None)
    mm_embeds: torch.Tensor | None = field(default=None, init=False)
    mm_rows: torch.Tensor | None = None
    mm_block_ends: torch.Tensor | None = None
    mm_slices: list[tuple[MMItem, int, int]] | None = None
    mrope_positions: torch.Tensor | None = None

    def get_attn_positions(self) -> torch.Tensor:
        return self.positions if self.mrope_positions is None else self.mrope_positions

    # Prefill log stats snapshotted at schedule time (before forward's complete_one()
    # advances cached_len), so the prefill log reports the tokens actually forwarded and
    # the prefix-cache hit -- matching SGLang's #new-token / #cached-token. Set by the
    # PrefillManager; 0 when the batch has no prefill requests.
    log_new_tokens: int = field(default=0, init=False)
    log_cached_tokens: int = field(default=0, init=False)
    # (uid, complete prompt length, prefix-cache hit) for requests entering their first
    # prepared prefill batch. The scheduler turns these into PromptAdmittedMsg only AFTER
    # batch preparation succeeds. Continuation chunks leave this empty, so accounting is
    # exactly-once.
    prompt_admissions: List[Tuple[int, int, int]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        assert 0 <= self.decode_size <= len(self.reqs)

    @property
    def has_pending_ar(self) -> bool:
        return self.speculative_anchor_device is None and any(
            req.device_len > req.input_ids.numel() for req in self.reqs)

    @property
    def decode_reqs(self) -> List[Req]:
        return self.reqs[: self.decode_size]

    @property
    def prefill_reqs(self) -> List[Req]:
        return self.reqs[self.decode_size :]

    @property
    def has_decode(self) -> bool:
        return self.decode_size > 0

    @property
    def has_prefill(self) -> bool:
        return self.decode_size < len(self.reqs)

    @property
    def is_mixed(self) -> bool:
        return self.has_decode and self.has_prefill

    @property
    def is_decode_only(self) -> bool:
        return self.has_decode and not self.has_prefill

    @property
    def uses_extend_path(self) -> bool:
        return self.has_prefill

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)


@dataclass
class Context:
    page_size: int
    observer: Observations | None = None
    # NOTE: this table always treat page_size = 1
    page_table: torch.Tensor = field(init=False)
    attn_backend: BaseAttnBackend = field(init=False)
    moe_backend: BaseMoeBackend = field(init=False)
    moe_offload_cache: OffloadMoeCache | None = None
    draft_context: object | None = None
    mtp_runtime: object | None = None
    kv_cache: BaseKVCachePool = field(init=False)
    # Per-request recurrent state for GatedDeltaNet layers; set by the engine for
    # hybrid linear-attention models, otherwise None.
    linear_state_pool: LinearStatePool | None = None
    # The scheduler's token ids per page-table row and position; set by the scheduler. A model
    # that reads its own token history (DeepSeek-V4.1's Engram n-grams) reads it here.
    token_pool: torch.Tensor | None = None
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch):
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None


_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX


def try_get_current_batch() -> Batch | None:
    return _GLOBAL_CTX._batch if _GLOBAL_CTX is not None else None
