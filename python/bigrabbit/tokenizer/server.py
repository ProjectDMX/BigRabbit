from __future__ import annotations

import multiprocessing as mp
from typing import Any, List

import torch

from bigrabbit.message import (
    AbortBackendMsg,
    AbortMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchFrontendMsg,
    BatchTokenizerMsg,
    CacheRebuildBackendMsg,
    CacheRebuildMsg,
    CacheRebuildReply,
    CacheRebuildResultMsg,
    CacheStatusMsg,
    CacheStatusReply,
    DetokenizeMsg,
    ErrorReplyMsg,
    PromptAdmittedMsg,
    TokenizeMsg,
    UserReply,
)
from bigrabbit.utils import (
    ZmqPullQueue,
    ZmqPushQueue,
    init_logger,
    load_eos_token_ids,
    load_tokenizer,
)


def _unwrap_msg(msg: BaseTokenizerMsg) -> List[BaseTokenizerMsg]:
    if isinstance(msg, BatchTokenizerMsg):
        return msg.data
    return [msg]


def _prompt_admitted_reply(msg: PromptAdmittedMsg) -> UserReply:
    """Translate the scheduler's admission signal onto the existing frontend usage path."""
    return UserReply(
        uid=msg.uid,
        incremental_output="",
        finished=False,
        prompt_tokens_delta=msg.prompt_tokens,
        cached_tokens=msg.cached_tokens,
        prefill_started_at_s=msg.prefill_started_at_s,
    )


def _error_reply(msg: ErrorReplyMsg) -> UserReply:
    return UserReply(
        uid=msg.uid, incremental_output="", finished=True, error=msg.error, error_code=msg.code,
        engine_record=msg.engine_record,
    )


def _put_user_replies(send_frontend: Any, replies: List[UserReply]) -> None:
    if replies:
        send_frontend.put(
            replies[0] if len(replies) == 1 else BatchFrontendMsg(data=replies)
        )


def _send_generation_replies(
    send_frontend: Any,
    admitted: List[UserReply],
    sampled: List[UserReply],
    terminal_errors: List[UserReply],
) -> None:
    """Preserve the accounting barrier within one tokenizer queue drain.

    Scheduler abort acknowledgements are terminal: every already-sampled DetokenizeMsg
    drained alongside them must reach FrontendManager first. Admission messages remain
    first so per-request usage precedes that request's sampled completion.
    """
    _put_user_replies(send_frontend, admitted)
    _put_user_replies(send_frontend, sampled)
    _put_user_replies(send_frontend, terminal_errors)


def _tokenize_requests(
    tokenize_manager: Any,
    messages: List[TokenizeMsg],
    logger: Any,
    prepared: dict | None = None,
) -> tuple[List[TokenizeMsg], List[torch.Tensor], List[UserReply]]:
    """Tokenize independently, returning backend work plus terminal frontend errors.

    Successful tokenization deliberately emits no prompt-token reply: accounting starts
    only when the scheduler later confirms first-prefill admission.
    """
    ok_msgs: List[TokenizeMsg] = []
    ok_tensors: List[torch.Tensor] = []
    errors: List[UserReply] = []
    for msg in messages:
        try:
            if prepared is not None:
                encoded = tokenize_manager.encode(msg)
                tokens = encoded.input_ids
                prepared[msg.uid] = encoded
            else:
                tokens = tokenize_manager.tokenize([msg])[0]
        except Exception as exc:  # noqa: BLE001 — isolate, never crash the worker
            logger.warning(f"tokenization failed for request {msg.uid}: {exc!r}")
            errors.append(
                UserReply(
                    uid=msg.uid,
                    incremental_output="",
                    finished=True,
                    error=f"could not encode request: {exc}",
                )
            )
            continue
        # A zero-token prompt would trip the scheduler's input_len > 0 invariant and
        # crash the worker; reject it here as a terminal error instead.
        if tokens.numel() == 0:
            errors.append(
                UserReply(
                    uid=msg.uid,
                    incremental_output="",
                    finished=True,
                    error="prompt must contain at least one token",
                )
            )
            continue
        ok_msgs.append(msg)
        ok_tensors.append(tokens)
    return ok_msgs, ok_tensors, errors


@torch.inference_mode()
def tokenize_worker(
    *,
    tokenizer_path: str,
    addr: str,
    create: bool,
    backend_addr: str,
    frontend_addr: str,
    local_bs: int,
    tokenizer_id: int = -1,
    text_model_only: bool = False,
    mmproj: str | None = None,
    model_source: str = "huggingface",
    ack_queue: mp.Queue[str] | None = None,
) -> None:
    send_backend = ZmqPushQueue(backend_addr, create=False, encoder=BaseBackendMsg.encoder)
    send_frontend = ZmqPushQueue(frontend_addr, create=False, encoder=BaseFrontendMsg.encoder)
    recv_listener = ZmqPullQueue(addr, create=create, decoder=BatchTokenizerMsg.decoder)
    assert local_bs > 0
    tokenizer = load_tokenizer(tokenizer_path)
    logger = init_logger(__name__, f"tokenizer_{tokenizer_id}")

    from .detokenize import DetokenizeManager
    from .tokenize import TokenizeManager

    settings = (text_model_only, mmproj) if text_model_only or mmproj else ()
    tokenize_manager = TokenizeManager(tokenizer, tokenizer_path, *settings)
    detokenize_manager = DetokenizeManager(
        tokenizer, load_eos_token_ids(tokenizer_path, tokenizer),
        getattr(tokenize_manager.encoder, "output_control_tokens", ()),
    )

    if ack_queue is not None:
        ack_queue.put(f"Tokenize server {tokenizer_id} is ready")

    try:
        while True:
            pending_msg = _unwrap_msg(recv_listener.get())
            while len(pending_msg) < local_bs and not recv_listener.empty():
                pending_msg.extend(_unwrap_msg(recv_listener.get()))

            logger.debug(f"Received {len(pending_msg)} messages")

            detokenize_msg = [m for m in pending_msg if isinstance(m, DetokenizeMsg)]
            tokenize_msg = [m for m in pending_msg if isinstance(m, TokenizeMsg)]
            abort_msg = [m for m in pending_msg if isinstance(m, AbortMsg)]
            prompt_admitted_msg = [m for m in pending_msg if isinstance(m, PromptAdmittedMsg)]
            error_reply_msg = [m for m in pending_msg if isinstance(m, ErrorReplyMsg)]
            # Cache-rebuild control messages are pure passthrough (no tokenization):
            # CacheRebuildMsg (api -> scheduler) and CacheRebuildResultMsg (scheduler -> api).
            for m in pending_msg:
                if isinstance(m, CacheRebuildMsg):
                    send_backend.put(
                        CacheRebuildBackendMsg(
                            request_id=m.request_id,
                            moe_cache_size=m.moe_cache_size,
                            runtime_cache_gib=m.runtime_cache_gib,
                            mode=m.mode,
                        )
                    )
                elif isinstance(m, CacheStatusMsg):
                    send_frontend.put(CacheStatusReply(prefix_cache=m.prefix_cache,
                                                       speculative=m.speculative,
                                                       scheduling=m.scheduling, ranks=m.ranks,
                                                       cuda_graph=m.cuda_graph,
                                                       gdn_replayssm=m.gdn_replayssm,
                                                       prefill_tokens_delta=m.prefill_tokens_delta,
                                                       running_uids=m.running_uids,
                                                       engine=m.engine,
                                                       gpu_mem_bytes=m.gpu_mem_bytes))
                elif isinstance(m, CacheRebuildResultMsg):
                    send_frontend.put(
                        CacheRebuildReply(
                            request_id=m.request_id,
                            status=m.status,
                            pools=m.pools,
                            error=m.error,
                            gdn_replayssm=m.gdn_replayssm,
                            dflash=m.dflash,
                            prefix_cache=m.prefix_cache,
                            execution=m.execution,
                            experts=m.experts,
                            ranks=m.ranks,
                        )
                    )
            n_control = sum(
                isinstance(
                    m,
                    (CacheRebuildMsg, CacheRebuildResultMsg, CacheStatusMsg, ErrorReplyMsg,
                     PromptAdmittedMsg),
                )
                for m in pending_msg
            )
            assert (
                len(detokenize_msg) + len(tokenize_msg) + len(abort_msg) + n_control
                == len(pending_msg)
            )
            sampled_replies: List[UserReply] = []
            if len(detokenize_msg) > 0:
                replies = detokenize_manager.detokenize_with_controls(detokenize_msg)
                sampled_replies = [
                    UserReply(
                        uid=msg.uid,
                        incremental_output=reply,
                        control_tokens=controls,
                        assessment=msg.assessment,
                        finished=msg.finished,
                        finish_reason=msg.finish_reason,
                        matched_stop=msg.matched_stop,
                        completion_tokens_delta=1,
                        kv_used_pages=msg.kv_used_pages,
                        kv_total_pages=msg.kv_total_pages,
                        mamba_used_slots=msg.mamba_used_slots,
                        mamba_total_slots=msg.mamba_total_slots,
                        swa_used_tokens=msg.swa_used_tokens,
                        swa_total_tokens=msg.swa_total_tokens,
                        gpu_mem_bytes=msg.gpu_mem_bytes,
                        speculative=msg.speculative,
                        cuda_graph=msg.cuda_graph,
                        resources=msg.resources,
                        gdn_replayssm=msg.gdn_replayssm,
                        prefix_cache=msg.prefix_cache,
                        scheduling=msg.scheduling,
                        sampled_at_s=msg.sampled_at_s,
                        prefill_tokens=msg.prefill_tokens,
                        engine_record=msg.engine_record,
                    )
                    for msg, (reply, controls) in zip(detokenize_msg, replies, strict=True)
                ]

            # An error reply and a client abort are both terminal for their uid, and neither
            # produces the finished DetokenizeMsg that would release the decode state.
            for msg in error_reply_msg:
                detokenize_manager.discard(msg.uid)
            for msg in abort_msg:
                detokenize_manager.discard(msg.uid)

            _send_generation_replies(
                send_frontend,
                [_prompt_admitted_reply(msg) for msg in prompt_admitted_msg],
                sampled_replies,
                [_error_reply(msg) for msg in error_reply_msg],
            )

            if len(tokenize_msg) > 0:
                # Tokenize per-message so a single un-renderable request (e.g. a chat template
                # that rejects the message layout) becomes a terminal error reply for THAT uid
                # instead of an uncaught exception that kills the worker and bricks the server.
                prepared = {}
                ok_msgs, _, errors = _tokenize_requests(tokenize_manager, tokenize_msg, logger, prepared)
                backend = [prepared[msg.uid] for msg in ok_msgs]
                if errors:
                    send_frontend.put(
                        errors[0] if len(errors) == 1 else BatchFrontendMsg(data=errors)
                    )
                if backend:
                    send_backend.put(backend[0] if len(backend) == 1 else BatchBackendMsg(data=backend))
            if len(abort_msg) > 0:
                batch_output = BatchBackendMsg(
                    data=[AbortBackendMsg(uid=msg.uid) for msg in abort_msg]
                )
                if len(batch_output.data) == 1:
                    batch_output = batch_output.data[0]
                send_backend.put(batch_output)
    except KeyboardInterrupt:
        pass
