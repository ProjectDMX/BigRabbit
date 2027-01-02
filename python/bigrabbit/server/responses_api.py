"""OpenAI Responses API (`/v1/responses`) — the endpoint codex talks to.

Adapted from vLLM's ``OpenAIServingResponses`` (the *simple* rail; the gpt-oss
Harmony rail is not ported). Like the Anthropic adapter, this drives the shared
protocol-neutral primitive (:func:`bigrabbit.server.openai_api.submit_generation` +
``generate_events`` / ``generate_full``) and formats its semantic events into
Responses typed items + stream events using the real ``openai.types.responses``
SDK models. It consumes typed events, not a re-parsed OpenAI stream.

Scope: a STATELESS subset (``store``/``previous_response_id``/``background`` are
ignored; ``GET /v1/responses/{id}`` and ``/cancel`` are stubbed) — enough to drive
codex, which resends full context as ``input`` when not storing. Reasoning streams
as a first-class ``reasoning`` item (``response.reasoning_text.delta``, the shape
vLLM emits and codex renders); reasoning items replayed as ``input`` are folded
back into their assistant turn as ``reasoning_content``.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseError,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCall,
    ResponseInProgressEvent,
    ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningTextDeltaEvent,
    ResponseReasoningTextDoneEvent,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
)
from openai.types.responses.response import IncompleteDetails
from openai.types.responses.response_reasoning_item import Content as ReasoningTextContent
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)
from pydantic import BaseModel, ConfigDict

from bigrabbit.mm.media import image_url, check_media_type
from .failure_class import service_unavailable_payload
from .generation import (
    SERVICE_UNAVAILABLE_CODES,
    WIRE_RETRY_HINTS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    FORCED_TOOL_CALLS,
    KEEPALIVE,
    SINGLE_TOOL_CALL,
    default_max_output_tokens,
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

# Seconds of event silence before a keep-alive frame is emitted on the stream.
# codex's stream-idle timeout (default 300s) only resets on a data-bearing SSE
# frame, so long queue/prefill or decode gaps must be bridged with real events.
KEEPALIVE_INTERVAL_S = 15.0

class ResponsesRequest(BaseModel):
    """The subset of the Responses request BigRabbit honors (extra fields allowed)."""

    model_config = ConfigDict(extra="allow")

    model: str
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    reasoning: dict[str, Any] | None = None
    # Stateful features are accepted but ignored in this subset.
    store: bool = False
    previous_response_id: str | None = None
    background: bool = False
    metadata: dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None


def register_responses_routes(
    app: FastAPI,
    get_state: Callable[[], Any],
    get_model_sampling: Callable[[], dict[str, Any]],
) -> None:
    @app.post("/v1/responses")
    async def v1_responses(req: ResponsesRequest, request: Request):
        log_request("/v1/responses", req, request)
        state = get_state()
        payload = service_unavailable_payload(state)
        if payload is not None:
            return _error_response(503, payload["error"], code=payload["code"],
                                   extra={"retryable": payload["retryable"],
                                          **({k: payload[k]} for k in ("loading", "failure") if k in payload)})
        if req.background:
            return _error_response(400, "background mode is not supported")
        if req.previous_response_id:
            return _error_response(
                400,
                "previous_response_id is not supported (stateless server); "
                "resend full context in 'input'",
            )
        return await handle_responses(req, request, state, get_model_sampling())

    @app.get("/v1/responses/{response_id}")
    async def v1_responses_get(response_id: str):
        return _error_response(404, f"response {response_id!r} not found (stateless server)")

    @app.post("/v1/responses/{response_id}/cancel")
    async def v1_responses_cancel(response_id: str):
        return _error_response(404, f"response {response_id!r} not found (stateless server)")


async def handle_responses(
    req: ResponsesRequest,
    request: Request | None,
    state: Any,
    model_sampling: dict[str, Any],
):
    response_id = correlate(f"resp_{uuid.uuid4().hex}")
    created = int(time.time())
    if req.max_output_tokens is not None and req.max_output_tokens < 1:
        return _error_response(400, "max_output_tokens must be a positive integer")
    if (unapplied := _unapplied_control(req)) is not None:
        return _error_response(400, unapplied)
    default_max = default_max_output_tokens(state)
    encoder = await bound_encoder(state)
    try:
        spec = convert_responses_to_genspec(
            req, model_sampling, encoder.system_in_place, default_max_tokens=default_max,
            bare_reasoning_thinks=encoder.bare_reasoning_thinks,
            segmented=is_segmented(encoder),
        )
        spec.chat_template_kwargs = keep_effort(
            encoder, (req.reasoning or {}).get("effort"), spec.chat_template_kwargs)
        # The effort as sent -- before reasoning.effort's on/off mapping consumes it --
        # and the one the protocol will render.
        check_effort_budget(
            encoder,
            (req.reasoning or {}).get("effort"),
            spec.chat_template_kwargs.get("reasoning_effort"),
        )
        uid = await submit_generation(spec, state, stream=bool(req.stream), request=request)
    except GenerationError as exc:
        return _error_response(400, str(exc), exc.code)
    except ValueError as exc:
        return _error_response(400, str(exc))

    cache_report = getattr(state.config, "enable_cache_report", False)
    tools = ResponseTools(response_id, getattr(state, "tool_decisions", None), spec)
    if req.stream:
        events = responses_stream_generator(
            generate_events(uid, spec, state), req, response_id, created,
            cache_report=cache_report, tools=tools,
        )
        events = state.stream_with_cancellation(events, uid)
        return StreamingResponse(events, media_type="text/event-stream")

    try:
        async with state.abort_on_disconnect(request, uid):
            result = await generate_full(uid, spec, state)
    except GenerationError as exc:
        return _error_response(400, str(exc), exc.code)
    response = build_responses_response(result, req, response_id, created, cache_report=cache_report)
    tools.finish(result.assessment,
                 ((c.call_id, c.name) for c in response.output if c.type == "function_call"))
    return JSONResponse(content=response.model_dump(mode="json"))


# --------------------------------------------------------------------------- #
# Request conversion: Responses -> GenSpec (the neutral generation spec; built
# directly with the Responses' OWN max-tokens default — so the OpenAI-chat 16-token
# floor can never leak in, exactly as vLLM keeps a per-protocol to_sampling_params).
# --------------------------------------------------------------------------- #
def convert_responses_to_genspec(
    req: ResponsesRequest,
    model_sampling: dict[str, Any],
    system_in_place: bool,
    default_max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    bare_reasoning_thinks: bool = True,
    segmented: bool = False,
) -> GenSpec:
    if segmented:
        for tool in req.tools or ():
            check_tool(tool.get("type"), tool.get("defer_loading"),
                       (tool.get("function") or {}).get("defer_loading"))
    # The top-level `instructions` lead; system/developer-role input items (codex sends a
    # `developer` permissions message) keep their place unless the bound protocol renders a
    # system message only at the start (strict templates such as Qwen3.5 reject a second
    # one): then all fold into one leading system message, as on the Anthropic route.
    messages: list[dict[str, Any]] = []
    if req.instructions:
        messages.append({"role": "system", "content": req.instructions})
    if isinstance(req.input, str):
        messages.append({"role": "user", "content": req.input})
    else:
        for item in req.input:
            messages.extend(_convert_input_item(item, segmented))
    if not system_in_place:
        messages = fold_system_messages(messages)
    if segmented:
        mark_progress(messages)
    else:
        messages = _merge_assistant_run(messages)

    raw_tools = _convert_tools(req.tools) or []
    if req.tool_choice == "none":
        template_tools, parser_tools = None, None
    else:
        template_tools, parser_tools = split_tool_lists(raw_tools)

    from .model_meta import effort_toggle_kwargs

    ctk = dict(getattr(req, "chat_template_kwargs", None) or {})
    effort = (req.reasoning or {}).get("effort")
    if req.reasoning and (effort is not None or bare_reasoning_thinks):
        ctk = effort_toggle_kwargs(effort, ctk)

    return GenSpec(
        messages=messages,
        sampling_params=resolve_sampling(
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            max_tokens=req.max_output_tokens or default_max_tokens,
            ignore_eos=False,
            model_sampling=model_sampling,
        ),
        chat_template_kwargs=ctk,
        template_tools=template_tools,
        parser_tools=parser_tools,
    )


_PHASE_RECIPIENT = {"commentary": "commentary", "final_answer": "user"}


def _convert_input_item(item: dict[str, Any], segmented: bool = False) -> list[dict[str, Any]]:
    itype = item.get("type", "message")
    check_media_type(itype)
    if itype == "message" or ("role" in item and "type" not in item):
        message = {"role": item.get("role", "user"), "content": _input_parts(item.get("content"))}
        if segmented:
            if recipient := _PHASE_RECIPIENT.get(item.get("phase")):
                message["recipient"] = recipient
        elif message["role"] == "developer":
            # codex sends a "developer" role (Responses instructions). Other chat templates
            # only know system/user/assistant/tool, so fold developer -> system.
            message["role"] = "system"
        return [message]
    if itype == "function_call":
        return [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments", "") or "",
                        },
                    }
                ],
            }
        ]
    if itype == "function_call_output":
        # A list output is input content parts (text or image), read like a message's.
        output = item.get("output")
        content = _input_parts(output) if isinstance(output, list) else _stringify(output)
        return [{"role": "tool", "tool_call_id": item.get("call_id", ""), "content": content}]
    if itype == "reasoning":
        # Folded into its assistant turn by _merge_assistant_run; summary-only /
        # encrypted items carry no recoverable text.
        text = "".join(
            c.get("text") or ""
            for c in (item.get("content") or [])
            if isinstance(c, dict) and c.get("type") == "reasoning_text"
        )
        if text:
            return [{"role": "assistant", "reasoning_content": text}]
        return []
    return []


def _merge_assistant_run(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Coalesce one assistant turn's items (reasoning / message / function_call)
    into a single message — separate messages would render as extra assistant
    turns. Slot conflicts start a new message: a reasoning item always opens a
    turn, a message item only fills a turn with no content/tool_calls yet, so
    distinct assistant messages never merge."""
    merged: list[dict[str, Any]] = []
    for m in messages:
        prev = merged[-1] if merged else None
        mergeable = (
            prev is not None
            and m.get("role") == "assistant"
            and prev.get("role") == "assistant"
            and not m.get("reasoning_content")
            and (
                m.get("tool_calls")
                or (m.get("content") and not prev.get("content") and not prev.get("tool_calls"))
            )
        )
        if not mergeable:
            merged.append(dict(m))
            continue
        if m.get("content"):
            prev["content"] = m["content"]
        if m.get("tool_calls"):
            prev["tool_calls"] = (prev.get("tool_calls") or []) + m["tool_calls"]
    return merged


def _input_parts(content: Any) -> str | list[dict[str, Any]]:
    """Convert Responses text and image parts in their original order."""
    if content is None or isinstance(content, str):
        return content or ""
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, dict):
            check_media_type(part.get("type"))
            if part.get("type") == "input_image":
                parts.append(image_url(part.get("image_url")))
                continue
            if part.get("type") in ("input_text", "output_text", "text") or "text" in part:
                parts.append({"type": "text", "text": part.get("text") or ""})
        else:
            parts.append({"type": "text", "text": str(part)})
    return parts


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _convert_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") not in (None, "function"):
            # Built-in tools (web_search, code_interpreter, ...) are unsupported; skip.
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "description": fn.get("description"),
                    "parameters": fn.get("parameters") or {"type": "object"},
                },
            }
        )
    return converted or None


# --------------------------------------------------------------------------- #
# Non-streaming response assembly (GenResult -> Response)
# --------------------------------------------------------------------------- #
def build_responses_response(
    result: GenResult,
    req: ResponsesRequest,
    response_id: str,
    created: int,
    cache_report: bool = False,
) -> Response:
    truncated = result.finish_reason == "length"
    output: list[Any] = []
    segments = reply_segments(result)
    for segment in segments:
        if isinstance(segment, ReasoningDelta):
            output.append(
                ResponseReasoningItem(
                    id=f"rs_{uuid.uuid4().hex}",
                    type="reasoning",
                    summary=[],
                    content=[ReasoningTextContent(type="reasoning_text", text=segment.text)],
                    status="completed",
                )
            )
        elif isinstance(segment, ContentDelta):
            if not segment.text:
                continue
            # As in the stream, only a message still open at the cut is incomplete.
            cut = truncated and (result.output is None or segment is segments[-1])
            output.append(
                ResponseOutputMessage(
                    id=f"msg_{uuid.uuid4().hex}",
                    role="assistant",
                    status="incomplete" if cut else "completed",
                    type="message",
                    content=[ResponseOutputText(type="output_text", text=segment.text, annotations=[])],
                    phase=segment.phase,
                )
            )
        else:
            output.append(
                ResponseFunctionToolCall(
                    type="function_call",
                    id=f"fc_{uuid.uuid4().hex}",
                    call_id=f"call_{uuid.uuid4().hex[:24]}",
                    name=segment.name or "",
                    arguments=segment.parameters or "",
                    status="completed",
                )
            )

    return _response_obj(
        response_id, created, req.model, output,
        status="incomplete" if truncated else "completed",
        usage=_usage(
            result.prompt_tokens, result.completion_tokens,
            result.cached_tokens if cache_report else 0,
        ),
        incomplete_reason="max_output_tokens" if truncated else None,
    )


def _response_obj(
    response_id: str, created: int, model: str, output: list[Any],
    *, status: str, usage: ResponseUsage | None, error: ResponseError | None = None,
    incomplete_reason: str | None = None,
) -> Response:
    return Response(
        id=response_id,
        created_at=created,
        model=model,
        object="response",
        output=output,
        status=status,
        usage=usage,
        error=error,
        incomplete_details=IncompleteDetails(reason=incomplete_reason) if incomplete_reason else None,
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )


def _usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> ResponseUsage:
    # input_tokens stays inclusive of the cached prefix (OpenAI semantics);
    # cached_tokens stays 0 under --no-enable-cache-report.
    return ResponseUsage(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        input_tokens_details=InputTokensDetails(cached_tokens=cached_tokens, cache_write_tokens=0),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
    )


# --------------------------------------------------------------------------- #
# Streaming: GenEvent stream -> Responses semantic events
# --------------------------------------------------------------------------- #
async def responses_stream_generator(
    events: AsyncIterator[Any],
    req: ResponsesRequest,
    response_id: str,
    created: int,
    cache_report: bool = False,
    tools: ResponseTools | None = None,
) -> AsyncIterator[str]:
    seq = _Seq()

    def snapshot(status, output, usage=None, incomplete_reason=None):
        return _response_obj(
            response_id, created, req.model, output,
            status=status, usage=usage, incomplete_reason=incomplete_reason,
        )

    yield _sse(ResponseCreatedEvent(
        type="response.created", sequence_number=seq.next(), response=snapshot("in_progress", []),
    ))
    yield _sse(ResponseInProgressEvent(
        type="response.in_progress", sequence_number=seq.next(), response=snapshot("in_progress", []),
    ))

    output_items: list[Any] = []
    output_index = 0
    current: dict[str, Any] | None = None
    finish_reason = "stop"
    usage = None  # a failure before the engine's final counts reports none

    def close_current() -> list[str]:
        nonlocal current, output_index
        frames: list[str] = []
        if current is None:
            return frames
        if current["kind"] == "reasoning":
            item_id, text = current["id"], current["text"]
            frames.append(_sse(ResponseReasoningTextDoneEvent(
                type="response.reasoning_text.done", sequence_number=seq.next(),
                item_id=item_id, output_index=output_index, content_index=0, text=text,
            )))
            done_item = ResponseReasoningItem(
                id=item_id, type="reasoning", summary=[],
                content=[ReasoningTextContent(type="reasoning_text", text=text)],
                status="completed",
            )
        elif current["kind"] == "message":
            item_id, text = current["id"], current["text"]
            frames.append(_sse(ResponseTextDoneEvent(
                type="response.output_text.done", sequence_number=seq.next(),
                item_id=item_id, output_index=output_index, content_index=0, text=text, logprobs=[],
            )))
            frames.append(_sse(ResponseContentPartDoneEvent(
                type="response.content_part.done", sequence_number=seq.next(),
                item_id=item_id, output_index=output_index, content_index=0,
                part=ResponseOutputText(type="output_text", text=text, annotations=[]),
            )))
            # finish_reason is only non-"stop" once GenDone has arrived, so only the final
            # (truncated) message item is marked incomplete; items closed mid-stream stay completed.
            done_item = ResponseOutputMessage(
                id=item_id, role="assistant",
                status="incomplete" if finish_reason == "length" else "completed",
                type="message",
                content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
                phase=current["phase"],
            )
        else:  # function_call
            item_id, args = current["id"], current["args"]
            frames.append(_sse(ResponseFunctionCallArgumentsDoneEvent(
                type="response.function_call_arguments.done", sequence_number=seq.next(),
                item_id=item_id, output_index=output_index, name=current["name"], arguments=args,
            )))
            done_item = ResponseFunctionToolCall(
                type="function_call", id=item_id, call_id=current["call_id"],
                name=current["name"], arguments=args, status="completed",
            )
        frames.append(_sse(ResponseOutputItemDoneEvent(
            type="response.output_item.done", sequence_number=seq.next(),
            output_index=output_index, item=done_item,
        )))
        output_items.append(done_item)
        output_index += 1
        current = None
        return frames

    def open_function_call(name: str, ordinal: int | None) -> list[str]:
        nonlocal current
        frames = close_current()
        item_id = f"fc_{uuid.uuid4().hex}"
        call_id = f"call_{uuid.uuid4().hex[:24]}"
        if tools:
            tools.issue(call_id, name)
        current = {
            "kind": "function_call", "id": item_id,
            "call_id": call_id, "name": name, "args": "", "ordinal": ordinal,
        }
        frames.append(_sse(ResponseOutputItemAddedEvent(
            type="response.output_item.added", sequence_number=seq.next(),
            output_index=output_index,
            item=ResponseFunctionToolCall(
                type="function_call", id=item_id, call_id=call_id,
                name=name, arguments="", status="in_progress",
            ),
        )))
        return frames

    def args_delta_frame(fragment: str) -> str:
        return _sse(ResponseFunctionCallArgumentsDeltaEvent(
            type="response.function_call_arguments.delta", sequence_number=seq.next(),
            item_id=current["id"], output_index=output_index, delta=fragment,
        ))

    events = with_keepalive(tools.observe(events) if tools else events, KEEPALIVE_INTERVAL_S)
    try:
        async for ev in events:
            if ev is KEEPALIVE:
                # Data-bearing frame codex ignores but whose arrival resets its
                # stream-idle countdown (SSE comments would not).
                yield _sse(ResponseInProgressEvent(
                    type="response.in_progress", sequence_number=seq.next(),
                    response=snapshot("in_progress", output_items),
                ))

            elif isinstance(ev, ReasoningDelta):
                # Streamed as a first-class reasoning item (codex renders
                # response.reasoning_text.delta natively).
                if ev.text == "":
                    continue
                if current is None or current["kind"] != "reasoning":
                    for f in close_current():
                        yield f
                    item_id = f"rs_{uuid.uuid4().hex}"
                    current = {"kind": "reasoning", "id": item_id, "text": ""}
                    yield _sse(ResponseOutputItemAddedEvent(
                        type="response.output_item.added", sequence_number=seq.next(),
                        output_index=output_index,
                        item=ResponseReasoningItem(
                            id=item_id, type="reasoning", summary=[], status="in_progress",
                        ),
                    ))
                current["text"] += ev.text
                yield _sse(ResponseReasoningTextDeltaEvent(
                    type="response.reasoning_text.delta", sequence_number=seq.next(),
                    item_id=current["id"], output_index=output_index, content_index=0,
                    delta=ev.text,
                ))

            elif isinstance(ev, ContentDelta):
                if ev.text == "":
                    continue
                if current is None or current["kind"] != "message" or current["phase"] != ev.phase:
                    for f in close_current():
                        yield f
                    item_id = f"msg_{uuid.uuid4().hex}"
                    current = {"kind": "message", "id": item_id, "text": "", "phase": ev.phase}
                    yield _sse(ResponseOutputItemAddedEvent(
                        type="response.output_item.added", sequence_number=seq.next(),
                        output_index=output_index,
                        item=ResponseOutputMessage(
                            id=item_id, role="assistant", status="in_progress", type="message", content=[],
                            phase=ev.phase,
                        ),
                    ))
                    yield _sse(ResponseContentPartAddedEvent(
                        type="response.content_part.added", sequence_number=seq.next(),
                        item_id=item_id, output_index=output_index, content_index=0,
                        part=ResponseOutputText(type="output_text", text="", annotations=[]),
                    ))
                current["text"] += ev.text
                yield _sse(ResponseTextDeltaEvent(
                    type="response.output_text.delta", sequence_number=seq.next(),
                    item_id=current["id"], output_index=output_index, content_index=0,
                    delta=ev.text, logprobs=[],
                ))

            elif isinstance(ev, ToolCallStart):
                for f in open_function_call(ev.name or "", ev.tool_index):
                    yield f

            elif isinstance(ev, ToolCallArgsDelta):
                if current is None or current["kind"] != "function_call":
                    continue  # defensive: fragment without an open call
                current["args"] += ev.fragment
                yield args_delta_frame(ev.fragment)

            elif isinstance(ev, ToolCallsDelta):
                for call in ev.calls:
                    if (
                        current is not None
                        and current["kind"] == "function_call"
                        and current.get("ordinal") == call.tool_index
                    ):
                        # Close of a ToolCallStart-opened call: the final arguments
                        # are authoritative — top up whatever wasn't streamed yet.
                        final = call.parameters or ""
                        if final.startswith(current["args"]):
                            remainder = final[len(current["args"]):]
                            if remainder:
                                yield args_delta_frame(remainder)
                        current["args"] = final
                        for f in close_current():
                            yield f
                        continue
                    # Standalone complete call (buffered fallback path): open,
                    # deliver the whole arguments, close immediately so codex
                    # persists the item even if the stream dies later.
                    for f in open_function_call(call.name or "", call.tool_index):
                        yield f
                    args = call.parameters or ""
                    current["args"] = args
                    yield args_delta_frame(args)
                    for f in close_current():
                        yield f

            elif isinstance(ev, GenDone):
                finish_reason = ev.finish_reason
                usage = _usage(ev.prompt_tokens, ev.completion_tokens,
                               ev.cached_tokens if cache_report else 0)
                for f in close_current():
                    yield f
                if finish_reason == "length":
                    yield _sse(ResponseIncompleteEvent(
                        type="response.incomplete", sequence_number=seq.next(),
                        response=snapshot(
                            "incomplete", output_items,
                            usage=usage,
                            incomplete_reason="max_output_tokens",
                        ),
                    ))
                else:
                    yield _sse(ResponseCompletedEvent(
                        type="response.completed", sequence_number=seq.next(),
                        response=snapshot(
                            "completed", output_items,
                            usage=usage,
                        ),
                    ))
    except Exception as exc:  # noqa: BLE001 — never complete an interrupted output item
        # Responses has a closed error-code set. Keep context errors distinct for Codex.
        code = exc.code if isinstance(exc, GenerationError) else None
        if not code or code in SERVICE_UNAVAILABLE_CODES:
            code = "server_error"
        yield _sse(ResponseFailedEvent(
            type="response.failed", sequence_number=seq.next(),
            response=_response_obj(
                response_id, created, req.model, output_items, status="failed",
                usage=usage,
                error=ResponseError.model_construct(code=code, message=str(exc)),
            ),
        ))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class _Seq:
    def __init__(self):
        self._n = -1

    def next(self) -> int:
        self._n += 1
        return self._n


def _sse(event) -> str:
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"


def _unapplied_control(req: ResponsesRequest) -> str | None:
    """Why the request asks for a control the server would accept but not apply."""
    if req.tool_choice not in (None, "auto", "none"):
        return f"tool_choice: {FORCED_TOOL_CALLS}"
    if req.parallel_tool_calls is False:
        return f"parallel_tool_calls: {SINGLE_TOOL_CALL}"
    return None


def _error_response(status_code: int, message: str, code: str | None = None,
                    extra: dict | None = None) -> JSONResponse:
    if code in SERVICE_UNAVAILABLE_CODES:
        status_code = 503
    kind = "server_error" if status_code == 503 else "invalid_request_error"
    error = {"message": message, "type": kind, "code": code}
    if code in WIRE_RETRY_HINTS:
        error["retryable"] = WIRE_RETRY_HINTS[code]
    if extra:
        error.update(extra)
    return JSONResponse(
        status_code=status_code,
        content={"error": error},
    )
