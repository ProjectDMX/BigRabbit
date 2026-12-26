from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from bigrabbit.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseTokenizerMsg:
    @staticmethod
    def encoder(msg: BaseTokenizerMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseTokenizerMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchTokenizerMsg(BaseTokenizerMsg):
    data: List[BaseTokenizerMsg]


@dataclass
class DetokenizeMsg(BaseTokenizerMsg):
    uid: int
    next_token: int
    finished: bool
    finish_reason: str | None = None
    # The stop string that ended generation (if any), so the detokenizer can trim it
    # and everything after it from the final output.
    matched_stop: str | None = None
    # The request's stop strings (None when it has none), so the detokenizer can hold back
    # a trailing partial-stop prefix instead of streaming it and then needing to retract.
    stop_strs: list[str] | None = None
    # KV page-pool usage snapshot at this step (not-evictable used/total), passed
    # through to the frontend for the shell status bar. 0/0 for owned-KV models.
    kv_used_pages: int = 0
    kv_total_pages: int = 0
    # GDN (mamba) state-pool slot usage (used/total) for hybrid models, else 0/0.
    mamba_used_slots: int = 0
    mamba_total_slots: int = 0
    # Window (swa) pool token usage (used/total) for SWA models, else 0/0.
    swa_used_tokens: int = 0
    swa_total_tokens: int = 0
    # Bytes this engine process holds on the GPU (torch reserved pool). 0 on CPU.
    gpu_mem_bytes: int = 0
    speculative: dict | None = None
    cuda_graph: dict | None = None
    resources: dict | None = None
    gdn_replayssm: dict | None = None
    prefix_cache: dict | None = None
    scheduling: dict | None = None  # the wave policy counters
    sampled_at_s: float | None = None
    prefill_tokens: int | None = None
    assessment: dict | None = None
    engine_record: dict | None = None  # on the terminal message: the request's engine record


@dataclass
class PromptAdmittedMsg(BaseTokenizerMsg):
    """Scheduler -> tokenizer accounting signal for an admitted prompt.

    Emitted exactly once, after the request's first prefill batch has been prepared
    successfully. ``prompt_tokens`` is the complete prompt length, even when the
    prefill itself is chunked. ``cached_tokens`` is the prefix-cache hit — the subset
    of ``prompt_tokens`` served from cache instead of recomputed.
    """

    uid: int
    prompt_tokens: int
    cached_tokens: int = 0
    prefill_started_at_s: float | None = None


@dataclass
class TokenizeMsg(BaseTokenizerMsg):
    uid: int
    text: str | List[Dict[str, Any]]
    sampling_params: SamplingParams
    chat_template_kwargs: Dict[str, Any] | None = None
    tools: List[Dict[str, Any]] | None = None
    cache_group: str = ""
    replay: dict | None = None
    parser_tools: List[Dict[str, Any]] | None = None
    context_messages: list[int] | None = None


@dataclass
class AbortMsg(BaseTokenizerMsg):
    uid: int


@dataclass
class CacheRebuildMsg(BaseTokenizerMsg):
    # api server -> tokenizer worker (pure passthrough to CacheRebuildBackendMsg).
    request_id: str
    moe_cache_size: int | None = None
    runtime_cache_gib: float | None = None
    mode: str = "if_idle"


@dataclass
class CacheRebuildResultMsg(BaseTokenizerMsg):
    # scheduler -> detokenizer worker (passthrough to CacheRebuildReply).
    request_id: str
    status: str  # "ok" | "busy" | "failed"
    pools: dict
    error: str | None = None
    gdn_replayssm: dict | None = None  # GDN state geometry after the rebuild
    dflash: dict | None = None
    prefix_cache: dict | None = None
    execution: dict | None = None  # Engine.execution_status after the rebuild
    experts: dict | None = None  # Engine.expert_geometry after the rebuild
    ranks: list | None = None  # rank_status after a TP1 rebuild


@dataclass
class CacheStatusMsg(BaseTokenizerMsg):
    # scheduler -> detokenizer worker -> api server: prefix_cache status after a host-copy
    # phase change or at idle, where no reply carries it (passthrough to CacheStatusReply), with the
    # speculative and Graph counters that settled after the last reply.
    prefix_cache: dict | None = None
    speculative: dict | None = None
    scheduling: dict | None = None
    ranks: list | None = None  # every TP rank's rank_status, at idle and wave open
    cuda_graph: dict | None = None
    gdn_replayssm: dict | None = None  # the ReplaySSM counters, at idle
    prefill_tokens_delta: int = 0
    running_uids: list[int] | None = None
    engine: dict | None = None  # TextStatus.engine_counters, about once a second and at idle
    gpu_mem_bytes: int = 0  # PyTorch's reserved bytes, with the periodic engine counters


@dataclass
class ErrorReplyMsg(BaseTokenizerMsg):
    # scheduler -> tokenizer/detokenizer worker -> frontend: a request the scheduler cannot
    # serve (e.g. its prompt exceeds the KV budget). The worker translates it into a terminal
    # UserReply(error=...) so the client gets a prompt error instead of hanging on a `finished`
    # reply that will never come. Mirrors the CacheRebuildResultMsg passthrough pattern.
    uid: int
    error: str
    # Stable machine-readable reason, mirrored onto the wire as OpenAI's error `code` so a client
    # can react to "context_length_exceeded" or "monitoring_failed" without parsing prose.
    code: str | None = None
    engine_record: dict | None = None


# Stable machine-readable ErrorReplyMsg code: this request's prefill exhausted the shared
# activation arena, and only this request was rejected. The worker and every other request
# keep running, so the failure is retryable; the API adapters answer it with 503 (see
# server.generation.RETRYABLE_ERROR_CODES) instead of the usual 400 for a client error.
PREFILL_MEMORY_EXHAUSTED = "prefill_memory_exhausted"
