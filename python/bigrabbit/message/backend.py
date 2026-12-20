from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from bigrabbit.core import SamplingParams
from bigrabbit.mm import ImagePrompt, MMItem

from .utils import deserialize_type, serialize_type


@dataclass
class BaseBackendMsg:
    def encoder(self) -> Dict:
        return serialize_type(self)

    @staticmethod
    def decoder(json: Dict) -> BaseBackendMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchBackendMsg(BaseBackendMsg):
    data: List[BaseBackendMsg]


@dataclass
class ExitMsg(BaseBackendMsg):
    pass


@dataclass
class UserMsg(BaseBackendMsg):
    uid: int
    input_ids: torch.Tensor  # CPU 1D int32 tensor
    sampling_params: SamplingParams
    cache_group: str = ""
    mm_input: ImagePrompt | None = None
    # Raw and offline inputs have no structured message roles.
    prompt_roles: list[tuple[int, int, str]] | None = None
    tool_spans: list[tuple[int, int]] | None = None
    rejected_calls: dict | None = None
    tools: list[dict] | None = None


@dataclass
class AbortBackendMsg(BaseBackendMsg):
    uid: int


@dataclass
class CacheRebuildBackendMsg(BaseBackendMsg):
    # tokenizer worker -> scheduler: request a shared cache or expert slot resize.
    request_id: str
    moe_cache_size: int | None = None
    runtime_cache_gib: float | None = None  # a shared runtime's new total
    mode: str = "if_idle"  # only "if_idle" is supported; "drain" is deferred (rejected)
