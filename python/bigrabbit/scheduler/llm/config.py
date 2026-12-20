from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from bigrabbit.engine import EngineConfig


def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"


@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    prefix_cache_policy: str = "baseline"
    offline_mode: bool = False
    decode_log_interval: int = 40
    special_token_ckpt: bool = False
    thinking_budget_ratio: float = 0.75  # of max_tokens, see scheduler/llm/thinking.py; 0: off
    concurrency_control: str = "aimd"  # off, or a strategy bigrabbit.concurrency names
    prefill_ahead: Literal["on", "off"] = "on"

    # networking config
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.thinking_budget_ratio < 0:
            raise ValueError("thinking_budget_ratio must be >= 0")

    @property
    def zmq_backend_addr(self) -> str:
        return "ipc:///tmp/bigrabbit_0" + self._unique_suffix

    @property
    def zmq_detokenizer_addr(self) -> str:
        return "ipc:///tmp/bigrabbit_1" + self._unique_suffix

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        return "ipc:///tmp/bigrabbit_2" + self._unique_suffix

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return True
