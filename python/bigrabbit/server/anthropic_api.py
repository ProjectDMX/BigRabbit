"""Anthropic Messages API (`/v1/messages`) — the endpoint Claude Code talks to.

Adapted from vLLM's ``AnthropicServingMessages``. BigRabbit's serving layer is
function-based, so instead of subclassing the chat server this module drives the
shared protocol-neutral generation primitive
(:func:`bigrabbit.server.openai_api.submit_generation` + ``generate_events`` /
``generate_full``) and formats its semantic events into the Anthropic wire shape.
It consumes typed events, not a re-parsed OpenAI stream.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from itertools import groupby
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from bigrabbit.tokenizer.tokenize import text_content
from bigrabbit.mm.media import anthropic_image, check_media_type

from .anthropic_models import (
    AnthropicContentBlock,
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicDelta,
    AnthropicError,
    AnthropicErrorResponse,
    AnthropicMessage,
    AnthropicMessageDelta,
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    AnthropicStreamEvent,
    AnthropicUsage,
)
from .failure_class import service_unavailable_payload
from .generation import (
    SERVICE_UNAVAILABLE_CODES,
    FORCED_TOOL_CALLS,
    KEEPALIVE,
    SINGLE_TOOL_CALL,
    ContentDelta,
    GenDone,
    GenerationError,
    GenResult,
    GenSpec,
    ReasoningDelta,
    ToolCallArgsDelta,
    ToolCallsDelta,
    ToolCallStart,
    bound_encoder,
    check_effort_budget,
    count_prompt_tokens,
    fold_system_messages,
    generate_events,
    generate_full,
    resolve_sampling,
    split_tool_lists,
    submit_generation,
    with_keepalive,
)
from .request_logger import log_request
from .request_ring import correlate
from .segments import check_tool, is_segmented, keep_effort, mark_progress, reply_segments
from .tool_decisions import ResponseTools

# Emit a protocol-native `ping` event after this many seconds of stream silence,
# bridging long queue/prefill/decode gaps for clients with stream-idle timeouts.
KEEPALIVE_INTERVAL_S = 15.0

# OpenAI finish_reason -> Anthropic stop_reason (vLLM's stop_reason_map).
STOP_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
}


def _anthropic_stop(finish_reason: str | None, matched_stop: str | None) -> tuple[str | None, str | None]:
    """(stop_reason, stop_sequence). A stop-string hit is reported as 'stop_sequence'
    with the matched string, otherwise the finish_reason is mapped normally."""
    if matched_stop is not None:
        return "stop_sequence", matched_stop
    return STOP_REASON_MAP.get(finish_reason or "stop"), None


def register_anthropic_routes(
    app: FastAPI,
    get_state: Callable[[], Any],
    get_model_sampling: Callable[[], dict[str, Any]],
) -> None:
    @app.post("/v1/messages")
    async def v1_messages(req: AnthropicMessagesRequest, request: Request):
        log_request("/v1/messages", req, request)
        state = get_state()
        payload = service_unavailable_payload(state)
        if payload is not None:
            return _anthropic_unavailable_response(payload)
        return await handle_anthropic_messages(req, request, state, get_model_sampling())

    @app.post("/v1/messages/count_tokens")
    async def v1_messages_count_tokens(req: AnthropicCountTokensRequest, request: Request):
        log_request("/v1/messages/count_tokens", req, request)
        return await handle_anthropic_count_tokens(req, get_state())

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        # Anthropic clients parse errors as {"type": "error", "error": {...}}; FastAPI's
        # default 422 {"detail": [...]} is unreadable to them. Scoped to /v1/messages*
        # so the OpenAI-protocol routes keep their existing wire behavior.
        if request.url.path.startswith("/v1/messages"):
            return _anthropic_error_response(
                400, "invalid_request_error", _validation_error_message(exc)
            )
        return await request_validation_exception_handler(request, exc)


async def handle_anthropic_messages(
    req: AnthropicMessagesRequest,
    request: Request | None,
    state: Any,
    model_sampling: dict[str, Any],
):
    if (unapplied := _unapplied_control(req)) is not None:
        return _anthropic_error_response(400, "invalid_request_error", unapplied)
    encoder = await bound_encoder(state)
    try:
        spec = convert_anthropic_to_genspec(
            req, model_sampling, encoder.system_in_place, is_segmented(encoder))
        spec.chat_template_kwargs = keep_effort(encoder, _native_effort(req), spec.chat_template_kwargs)
        check_effort_budget(encoder, spec.chat_template_kwargs.get("reasoning_effort"))
        uid = await submit_generation(spec, state, stream=bool(req.stream), request=request)
    except GenerationError as exc:
        return _anthropic_error_response(*_generation_error(exc), str(exc))
    except ValueError as exc:
        return _anthropic_error_response(400, "invalid_request_error", str(exc))

    correlate(f"msg_{uid}")
    cache_report = getattr(state.config, "enable_cache_report", False)
    tools = ResponseTools(f"msg_{uid}", getattr(state, "tool_decisions", None), spec)
    if req.stream:
        events = anthropic_event_stream(
            generate_events(uid, spec, state),
            req.model, uid, cache_report=cache_report, tools=tools,
        )
        events = state.stream_with_cancellation(events, uid)
        return StreamingResponse(events, media_type="text/event-stream")

    try:
        async with state.abort_on_disconnect(request, uid):
            result = await generate_full(uid, spec, state)
    except GenerationError as exc:
        return _anthropic_error_response(*_generation_error(exc), str(exc))
    response = anthropic_full_response(result, req.model, uid, cache_report=cache_report)
    tools.finish(result.assessment, ((b.id, b.name) for b in response.content if b.type == "tool_use"))
    return JSONResponse(content=response.model_dump(exclude_none=True))


async def handle_anthropic_count_tokens(req: AnthropicCountTokensRequest, state: Any):
    if not req.messages:
        return _anthropic_error_response(
            400, "invalid_request_error", "messages: at least one message is required"
        )
    # Client-input validation (400) is kept strictly separate from tokenizer execution (500):
    # a checkpoint whose chat template raises ValueError is a server fault, not a bad request,
    # so it must not fall into the convert/empty-prompt ValueError branch.
    try:
        encoder = await bound_encoder(state)
    except Exception as exc:  # noqa: BLE001 — tokenizer init failure -> server error
        return _anthropic_error_response(500, "api_error", f"token counting failed: {exc}")
    try:
        messages, template_tools, _, ctk = convert_anthropic_prompt(
            req, encoder.system_in_place, is_segmented(encoder))
        ctk = keep_effort(encoder, _native_effort(req), ctk)
        check_effort_budget(encoder, ctk.get("reasoning_effort"))
    except ValueError as exc:
        return _anthropic_error_response(400, "invalid_request_error", str(exc))
    if not messages:
        # Non-empty on the wire but nothing survived conversion (e.g. only redacted_thinking
        # blocks) — a client error, not a tokenizer fault.
        return _anthropic_error_response(
            400, "invalid_request_error", "messages: no tokenizable content"
        )
    try:
        n_tokens = await count_prompt_tokens(messages, template_tools, ctk, state)
    except GenerationError as exc:
        # The chat template could not render this conversation (bad role ordering, an unmatched
        # tool_result, ...) — a client error, exactly as /v1/messages classifies the same failure.
        return _anthropic_error_response(400, "invalid_request_error", str(exc))
    except Exception as exc:  # noqa: BLE001 — tokenizer init / other failure -> server error
        return _anthropic_error_response(500, "api_error", f"token counting failed: {exc}")
    response = AnthropicCountTokensResponse(input_tokens=n_tokens)
    return JSONResponse(content=response.model_dump())


# --------------------------------------------------------------------------- #
# Request conversion: Anthropic Messages -> GenSpec (the neutral generation spec;
# built directly, like vLLM's Responses path — no ChatCompletionRequest pivot).
# --------------------------------------------------------------------------- #
def convert_anthropic_prompt(
    req: AnthropicMessagesRequest | AnthropicCountTokensRequest,
    system_in_place: bool,
    segmented: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, list[dict[str, Any]] | None, dict[str, Any]]:
    """(messages, template_tools, parser_tools, chat_template_kwargs) — the prompt
    side of the conversion, shared by /v1/messages and /v1/messages/count_tokens so
    a counted prompt is exactly the prompt a generation would tokenize. System
    content (top-level `system` and the system-role messages Claude Code
    interleaves) keeps its place unless the bound protocol renders a system message
    only at the start (``system_in_place`` False): then it folds into one. ``segmented``
    keeps an assistant turn's blocks as separate messages in their order."""
    if segmented:
        for tool in req.tools or ():
            check_tool(None, tool.defer_loading)
    messages: list[dict[str, Any]] = []
    if req.system:
        messages.append({"role": "system", "content": _text_parts(req.system)})

    for msg in _segment_messages(req.messages) if segmented else req.messages:
        if msg.role == "system":
            messages.append({"role": "system", "content": _text_parts(msg.content)})
            continue

        if isinstance(msg.content, str):
            messages.append({"role": msg.role, "content": msg.content})
            continue

        content_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        thinking_parts: list[str] = []
        for block in msg.content:
            check_media_type(block.type)
            if block.type == "text" and block.text:
                content_parts.append({"type": "text", "text": block.text})
            elif block.type == "thinking" and block.thinking:
                # -> reasoning_content; redacted_thinking stays skipped (opaque payload).
                thinking_parts.append(block.thinking)
            elif block.type == "image":
                content_parts.append(anthropic_image(block.source))
            elif block.type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.id or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": block.name or "",
                            "arguments": json.dumps(block.input or {}),
                        },
                    }
                )
            elif block.type == "tool_result":
                parts = _tool_result_parts(block.content)
                if msg.role == "user":
                    messages.append({"role": "tool", "tool_call_id": block.tool_use_id or block.id or "",
                                     "content": parts})
                elif isinstance(parts, list) and any(part["type"] == "image" for part in parts):
                    raise ValueError("a tool_result with images belongs in a user message")
                else:
                    content_parts.append({"type": "text", "text": f"Tool result: {text_content(parts)}"})

        openai_msg: dict[str, Any] = {"role": msg.role}
        if thinking_parts:
            openai_msg["reasoning_content"] = "\n\n".join(thinking_parts)
        if tool_calls:
            openai_msg["tool_calls"] = tool_calls
        if content_parts:
            if len(content_parts) == 1 and content_parts[0]["type"] == "text":
                openai_msg["content"] = content_parts[0]["text"]
            else:
                openai_msg["content"] = content_parts
        elif not tool_calls and not thinking_parts:
            # Nothing usable in this message (e.g. only redacted_thinking) — skip it.
            continue
        messages.append(openai_msg)
    if segmented:
        mark_progress(messages)
    if not system_in_place:
        messages = fold_system_messages(messages)

    raw_tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in (req.tools or [])
    ]
    # Anthropic tool_choice: "none" hides the tools from the model entirely;
    # "auto"/"any" parse all tools, "tool" forces one.
    if req.tool_choice and req.tool_choice.type == "none":
        template_tools, parser_tools = None, None
    else:
        selected = req.tool_choice.name if (req.tool_choice and req.tool_choice.type == "tool") else None
        template_tools, parser_tools = split_tool_lists(raw_tools, selected)

    # Native extended-thinking toggle -> template kwargs, broadcast in every
    # spelling the ecosystem's templates read (a bare enable_thinking bool is
    # inert for templates that read a different knob, e.g. M3's thinking_mode).
    # Explicit chat_template_kwargs (reasoning_effort, clear_thinking, ...) ride
    # along and win, exactly as on the OpenAI routes.
    from .model_meta import effort_toggle_kwargs

    ctk = dict(req.chat_template_kwargs)
    thinking_type = (req.thinking or {}).get("type")
    if thinking_type in ("enabled", "disabled"):
        ctk = effort_toggle_kwargs(None, ctk, thinking_type=thinking_type)

    return messages, template_tools, parser_tools, ctk


def convert_anthropic_to_genspec(
    req: AnthropicMessagesRequest,
    model_sampling: dict[str, Any],
    system_in_place: bool,
    segmented: bool = False,
) -> GenSpec:
    messages, template_tools, parser_tools, ctk = convert_anthropic_prompt(req, system_in_place, segmented)
    thinking = req.thinking or {}
    budget = thinking.get("budget_tokens") if segmented and thinking.get("type") == "enabled" else None
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("thinking.budget_tokens must be a non-negative integer")
    return GenSpec(
        messages=messages,
        sampling_params=resolve_sampling(
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
            ignore_eos=False,
            model_sampling=model_sampling,
            stop=req.stop_sequences,
            thinking_budget=budget,
        ),
        chat_template_kwargs=ctk,
        template_tools=template_tools,
        parser_tools=parser_tools,
    )


def _native_effort(req: AnthropicMessagesRequest | AnthropicCountTokensRequest) -> Any:
    return req.output_config.get("effort") if isinstance(req.output_config, dict) else None


def _segment_messages(messages: list[AnthropicMessage]) -> Iterator[AnthropicMessage]:
    """Each run of same-type blocks in an assistant message as its own message."""
    for msg in messages:
        if msg.role != "assistant" or isinstance(msg.content, str):
            yield msg
            continue
        for _, run in groupby(msg.content, key=lambda block: block.type):
            yield AnthropicMessage(role=msg.role, content=list(run))


def _text_parts(content) -> str | list[dict[str, Any]]:
    """An Anthropic content (str or blocks) with its text blocks as text parts."""
    if isinstance(content, str):
        return content
    for block in content:
        check_media_type(block.type)
        if block.type == "image":
            raise ValueError("system messages accept text; send the image in a user message")
    return [{"type": "text", "text": b.text} for b in content if b.type == "text" and b.text]


def _tool_result_parts(content) -> str | list[dict[str, Any]]:
    """The text and image parts returned by a tool."""
    if not isinstance(content, list):
        return content or ""
    parts: list[dict[str, Any]] = []
    for item in content:
        check_media_type(item.get("type"))
        if item.get("type") == "image":
            parts.append(anthropic_image(item.get("source")))
        if item.get("text"):
            parts.append({"type": "text", "text": item["text"]})
    return parts


# --------------------------------------------------------------------------- #
# Output formatting: GenResult / GenEvent -> Anthropic response / events
# --------------------------------------------------------------------------- #
def anthropic_full_response(
    result: GenResult, model: str, uid: int, cache_report: bool = False
) -> AnthropicMessagesResponse:
    content: list[AnthropicContentBlock] = []
    calls = 0
    for segment in reply_segments(result):
        if isinstance(segment, ReasoningDelta):
            content.append(AnthropicContentBlock(type="thinking", thinking=segment.text, signature=""))
        elif isinstance(segment, ContentDelta):
            content.append(AnthropicContentBlock(type="text", text=segment.text))
        else:
            content.append(
                AnthropicContentBlock(
                    type="tool_use",
                    id=_tool_use_id(segment.name, calls),
                    name=segment.name,
                    input=_parse_json_args(segment.parameters),
                )
            )
            calls += 1
    stop_reason, stop_sequence = _anthropic_stop(result.finish_reason, result.matched_stop)
    return AnthropicMessagesResponse(
        id=f"msg_{uid}",
        content=content,
        model=model,
        stop_reason=stop_reason,
        stop_sequence=stop_sequence,
        usage=_anthropic_usage(
            result.prompt_tokens, result.completion_tokens, result.cached_tokens, cache_report
        ),
    )


def _anthropic_usage(
    prompt_tokens: int, completion_tokens: int, cached_tokens: int, cache_report: bool
) -> AnthropicUsage:
    """Anthropic billing semantics with cache reporting on (the default): input_tokens
    EXCLUDES the cached prefix and cache_read_input_tokens carries it, 0 included. Under
    --no-enable-cache-report, input_tokens is the full prompt and cache_read_input_tokens absent."""
    if not cache_report:
        return AnthropicUsage(input_tokens=prompt_tokens, output_tokens=completion_tokens)
    return AnthropicUsage(
        input_tokens=max(prompt_tokens - cached_tokens, 0),
        output_tokens=completion_tokens,
        cache_read_input_tokens=cached_tokens,
    )


async def anthropic_event_stream(
    events: AsyncIterator[Any], model: str, uid: int, cache_report: bool = False,
    tools: ResponseTools | None = None,
) -> AsyncIterator[str]:
    """Format the protocol-neutral GenEvent stream into Anthropic SSE events.

    No re-parsing of an OpenAI stream: this consumes ReasoningDelta / ContentDelta /
    ToolCallsDelta / GenDone directly. Only GenDone triggers message_delta + message_stop.
    """
    block_index = 0
    block_open: str | None = None  # "text" | "thinking" | "tool"
    text_phase: str | None = None

    def _open_text(phase: str | None) -> str:
        nonlocal block_open, text_phase
        block_open = "text"
        text_phase = phase
        return _event(AnthropicStreamEvent(
            type="content_block_start", index=block_index,
            content_block=AnthropicContentBlock(type="text", text=""),
        ))

    def _open_thinking() -> str:
        nonlocal block_open
        block_open = "thinking"
        return _event(AnthropicStreamEvent(
            type="content_block_start", index=block_index,
            content_block=AnthropicContentBlock(type="thinking", thinking="", signature=""),
        ))

    def _stop_block() -> list[str]:
        nonlocal block_open, block_index
        frames: list[str] = []
        if block_open == "thinking":
            # Real thinking blocks end with a signature_delta; emit an empty one for
            # shape compliance (this server has no signing key and never verifies
            # signatures on replayed thinking blocks).
            frames.append(_event(AnthropicStreamEvent(
                type="content_block_delta", index=block_index,
                delta=AnthropicDelta(type="signature_delta", signature=""),
            )))
        frames.append(_event(AnthropicStreamEvent(type="content_block_stop", index=block_index)))
        block_open = None
        block_index += 1
        return frames

    # message_start (input_tokens filled in by the terminal message_delta).
    yield _event(AnthropicStreamEvent(
        type="message_start",
        message=AnthropicMessagesResponse(
            id=f"msg_{uid}", content=[], model=model,
            usage=AnthropicUsage(input_tokens=0, output_tokens=0),
        ),
    ))

    def _open_tool(name: str | None, ordinal: int | None, stable: bool = True) -> list[str]:
        nonlocal block_open, tool_args_sent, tool_ordinal, tool_stable
        frames: list[str] = []
        if block_open:
            frames.extend(_stop_block())
        call_id = _tool_use_id(name, block_index)
        if tools:
            tools.issue(call_id, name)
        frames.append(_event(AnthropicStreamEvent(
            type="content_block_start", index=block_index,
            content_block=AnthropicContentBlock(
                type="tool_use", id=call_id, name=name, input={},
            ),
        )))
        block_open = "tool"
        tool_args_sent = ""
        tool_ordinal = ordinal
        tool_stable = stable
        return frames

    def _tool_args_delta(fragment: str) -> str:
        nonlocal tool_args_sent
        tool_args_sent += fragment
        return _event(AnthropicStreamEvent(
            type="content_block_delta", index=block_index,
            delta=AnthropicDelta(type="input_json_delta", partial_json=fragment),
        ))

    tool_args_sent = ""
    tool_ordinal: int | None = None
    tool_stable = True
    events = with_keepalive(tools.observe(events) if tools else events, KEEPALIVE_INTERVAL_S)
    try:
        async for ev in events:
            if ev is KEEPALIVE:
                yield _event(AnthropicStreamEvent(type="ping"))

            elif isinstance(ev, ReasoningDelta):
                # Streamed as a native thinking block (Claude Code renders these).
                if ev.text == "":
                    continue
                if block_open != "thinking":
                    if block_open:
                        for f in _stop_block():
                            yield f
                    yield _open_thinking()
                yield _event(AnthropicStreamEvent(
                    type="content_block_delta", index=block_index,
                    delta=AnthropicDelta(type="thinking_delta", thinking=ev.text),
                ))

            elif isinstance(ev, ContentDelta):
                if ev.text == "":
                    continue
                if block_open != "text" or text_phase != ev.phase:
                    if block_open:
                        for f in _stop_block():
                            yield f
                    yield _open_text(ev.phase)
                yield _event(AnthropicStreamEvent(
                    type="content_block_delta", index=block_index,
                    delta=AnthropicDelta(type="text_delta", text=ev.text),
                ))

            elif isinstance(ev, ToolCallStart):
                for f in _open_tool(ev.name, ev.tool_index, ev.args_prefix_stable):
                    yield f

            elif isinstance(ev, ToolCallArgsDelta):
                if block_open != "tool":
                    continue  # defensive: fragment without an open tool block
                if not tool_stable:
                    continue  # fragments don't concatenate cleanly: full args at close
                yield _tool_args_delta(ev.fragment)

            elif isinstance(ev, ToolCallsDelta):
                for call in ev.calls:
                    if block_open == "tool" and tool_ordinal == call.tool_index:
                        # Close of a ToolCallStart-opened block: top up whatever of
                        # the final (authoritative) arguments wasn't streamed yet.
                        final = call.parameters or ""
                        if final.startswith(tool_args_sent):
                            remainder = final[len(tool_args_sent):]
                            if remainder:
                                yield _tool_args_delta(remainder)
                        for f in _stop_block():
                            yield f
                        continue
                    # Standalone complete call (buffered fallback path).
                    for f in _open_tool(call.name, call.tool_index):
                        yield f
                    yield _tool_args_delta(call.parameters or "")
                    for f in _stop_block():
                        yield f

            elif isinstance(ev, GenDone):
                if block_open:
                    for f in _stop_block():
                        yield f
                stop_reason, stop_sequence = _anthropic_stop(ev.finish_reason, ev.matched_stop)
                yield _event(AnthropicStreamEvent(
                    type="message_delta",
                    delta=AnthropicMessageDelta(stop_reason=stop_reason, stop_sequence=stop_sequence),
                    usage=_anthropic_usage(
                        ev.prompt_tokens, ev.completion_tokens, ev.cached_tokens, cache_report
                    ),
                ))
                yield _event(AnthropicStreamEvent(type="message_stop"))
                # Anthropic streams terminate on message_stop — no OpenAI-style
                # `data: [DONE]` sentinel (it would be an unknown event to strict clients).
    except Exception as exc:  # noqa: BLE001 — never complete an interrupted content block
        kind = _generation_error(exc)[1] if isinstance(exc, GenerationError) else "internal_error"
        yield _event(AnthropicStreamEvent(
            type="error", error=AnthropicError(type=kind, message=str(exc)),
        ))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _event(event: AnthropicStreamEvent) -> str:
    """Encode an event as a named Anthropic SSE frame: ``event: <type>\\ndata: <json>``."""
    return f"event: {event.type}\ndata: {event.model_dump_json(exclude_none=True)}\n\n"


def _tool_use_id(name: str | None, index: int) -> str:
    prefix = (name or "tool").replace("_", "-")[:24]
    return f"toolu_{prefix}_{index}_{uuid.uuid4().hex[:24]}"


def _parse_json_args(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str) and arguments:
        try:
            parsed = json.loads(arguments)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _unapplied_control(req: AnthropicMessagesRequest) -> str | None:
    """Why the request asks for a control the server would accept but not apply."""
    if req.tool_choice is not None and req.tool_choice.type in ("any", "tool"):
        return f"tool_choice.type {req.tool_choice.type!r}: {FORCED_TOOL_CALLS}"
    if req.tool_choice is not None and req.tool_choice.disable_parallel_tool_use:
        return f"tool_choice.disable_parallel_tool_use: {SINGLE_TOOL_CALL}"
    return None


def _validation_error_message(exc: RequestValidationError) -> str:
    """First pydantic error as an Anthropic-style 'field.path: message' line."""
    try:
        err = exc.errors()[0]
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
        msg = err.get("msg") or "invalid request"
        return f"{loc}: {msg}" if loc else msg
    except Exception:  # noqa: BLE001 — never let error formatting raise
        return "invalid request"


def _generation_error(exc: GenerationError) -> tuple[int, str]:
    if exc.code in SERVICE_UNAVAILABLE_CODES:
        return 503, "overloaded_error"
    return 400, "invalid_request_error"


def _anthropic_error_response(
    status_code: int, err_type: str, message: str
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=AnthropicErrorResponse(
            error=AnthropicError(type=err_type, message=message)
        ).model_dump(),
    )


def _anthropic_unavailable_response(payload: dict) -> JSONResponse:
    """Gate 503 in the Anthropic envelope (G12 G-b): ``type``/``message`` keep their
    historical shape for existing parsers; ``code``, ``retryable`` and (while loading)
    the load-progress snapshot are additive siblings inside the error object, so an
    Anthropic client can tell "loading, 1/2 workers ready, back off" from "backend
    died, wait for the restart" without parsing prose."""
    error = {
        "type": "overloaded_error",
        "message": payload["error"],
        "code": payload["code"],
        "retryable": payload["retryable"],
    }
    for key in ("loading", "failure"):
        if key in payload:
            error[key] = payload[key]
    return JSONResponse(status_code=503, content={"type": "error", "error": error})
