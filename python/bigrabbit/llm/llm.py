from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import Dict, List

import torch
from bigrabbit.core import SamplingParams
from bigrabbit.distributed import DistributedInfo
from bigrabbit.message import (
    BaseBackendMsg,
    BaseTokenizerMsg,
    CacheStatusMsg,
    DetokenizeMsg,
    ErrorReplyMsg,
    PromptAdmittedMsg,
    UserMsg,
)
from bigrabbit.mm.processor import get_mm_processor
from bigrabbit.scheduler.llm import Scheduler, SchedulerConfig


_NO_MM_INPUTS = ("preprocessed image tensors (mm_inputs) are not supported; "
                 "pass raw image files through images=")


class RequestAllFinished(Exception):
    pass


@dataclass
class RequestStatus:
    output_ids: List[int] = field(default_factory=list)
    error: str | None = None


class LLM(Scheduler):
    def __init__(
        self,
        model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        distributed_port: int = 2333,
        **kwargs,
    ):
        config = SchedulerConfig(
            model_path=model_path,
            tp_info=DistributedInfo(0, 1),
            dtype=dtype,
            offline_mode=True,
            distributed_port=distributed_port,
            **kwargs,
        )
        super().__init__(config)
        self.pending_requests: deque[UserMsg] = deque()
        self.statuses: list[RequestStatus] = []

    def encode_images(
        self, pixel_values: torch.Tensor, image_position_ids: torch.Tensor
    ) -> torch.Tensor:
        """Not supported: no registered vision model encodes preprocessed tensors. Pass raw
        image files to ``generate(images=...)``."""
        raise NotImplementedError(_NO_MM_INPUTS)

    def _tokenize_one(self, prompt: List[int] | str) -> torch.Tensor:
        if isinstance(prompt, str):
            ids = self.tokenizer.encode(prompt, return_tensors="pt").view(-1)
        else:
            try:
                ids = torch.as_tensor(prompt, device="cpu")
            except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("expected a sequence of integer token IDs") from exc
        if ids.ndim != 1 or not ids.numel():
            raise ValueError("prompt must be a nonempty one-dimensional sequence of token IDs")
        if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
            raise ValueError("prompt token IDs must be integers")
        vocab_size = self.config.model_config.vocab_size
        min_id, max_id = torch.aminmax(ids.long())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(f"prompt token IDs must be in [0, {vocab_size})")
        return ids.int()

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        if blocking and not self.pending_requests:
            raise RequestAllFinished()
        results: List[BaseBackendMsg] = []
        sum_input_len = 0
        while self.pending_requests and sum_input_len < self.prefill_budget:
            msg = self.pending_requests.popleft()
            sum_input_len += len(msg.input_ids)
            results.append(msg)
        return results

    def offline_send_result(self, reply: List[BaseTokenizerMsg]) -> None:
        for msg in reply:
            if isinstance(msg, (PromptAdmittedMsg, CacheStatusMsg)):
                # These feed the online server's accounting and status. Offline generation
                # already owns its inputs and has no FrontendManager stats sink.
                continue
            status = self.statuses[msg.uid]
            if isinstance(msg, ErrorReplyMsg):
                status.error = msg.error
                continue
            assert isinstance(msg, DetokenizeMsg)
            if not (msg.finish_reason == "stop" and msg.next_token in self.eos_token_ids):
                status.output_ids.append(msg.next_token)

    def _prepare_requests(self, prompts, sampling_params, mm_inputs, images) -> deque[UserMsg]:
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        if mm_inputs is not None and images is not None:
            raise ValueError("supply either images or mm_inputs")
        for name, entries in (("sampling_params", sampling_params), ("images", images),
                              ("mm_inputs", mm_inputs)):
            if entries is not None and len(entries) != len(prompts):
                raise ValueError(f"supply one {name} entry per prompt")
        processor = None
        if images is not None and any(images):
            processor = get_mm_processor(
                self.config.model_path, self.config.text_model_only, self.config.mmproj
            )
            if processor is None:
                raise ValueError("this model does not accept images")

        prepared = deque()
        for uid, (prompt, params) in enumerate(zip(prompts, sampling_params)):
            try:
                if not isinstance(params.max_tokens, Integral) or params.max_tokens < 1:
                    raise ValueError(f"max_tokens must be a positive integer, got {params.max_tokens}")
                input_ids = self._tokenize_one(prompt)
                media = None
                if images is not None and images[uid]:
                    input_ids, media = processor.apply(input_ids, images[uid])
                elif mm_inputs is not None and mm_inputs[uid] is not None:
                    raise ValueError(_NO_MM_INPUTS)
            except ValueError as exc:
                raise ValueError(f"request {uid}: {exc}") from exc
            prepared.append(UserMsg(uid, input_ids, replace(params), mm_input=media))
        return prepared

    def generate(
        self,
        prompts: List[str] | List[List[int]],
        sampling_params: List[SamplingParams] | SamplingParams,
        mm_inputs: List[Dict[str, torch.Tensor] | None] | None = None,
        *, images: list[list[bytes] | None] | None = None,
    ) -> List[Dict[str, str | List[int]]]:
        """Offline generation. Pass raw image files in placeholder order through ``images``.

        ``mm_inputs``, if given, is aligned with ``prompts`` and may only hold ``None``
        entries: preprocessed image tensors are not supported, and any other entry raises a
        request-indexed ValueError that points to ``images``. Prompt and image preparation
        completes for the entire batch before admission. Invalid token IDs raise a
        request-indexed ValueError. Image decoding can raise OSError.
        """
        self.pending_requests = self._prepare_requests(prompts, sampling_params, mm_inputs, images)
        self.statuses = [RequestStatus() for _ in prompts]
        del prompts, images, mm_inputs
        try:
            self.run_forever()
        except RequestAllFinished:
            self.flow.cache.drain()
            self.flow.results.drain()  # the next call numbers its requests from zero again
        results: List[Dict[str, str | List[int]]] = []
        for i, status in enumerate(self.statuses):
            if status.error is not None:
                raise ValueError(f"request {i}: {status.error}")
            output_text = self.tokenizer.decode(status.output_ids)
            results.append({"text": output_text, "token_ids": status.output_ids})
        return results
