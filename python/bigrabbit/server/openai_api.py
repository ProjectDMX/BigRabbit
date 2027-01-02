import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from bigrabbit.core import SamplingParams
from bigrabbit.message import TokenizeMsg
from bigrabbit.mm.media import image_url
from bigrabbit.protocol.function_call_parser import ToolCallItem
from bigrabbit.readouts import LogitsReadout, readouts
from bigrabbit.tokenizer.effort import EFFORT_SCALE, KNOWN_REASONING_EFFORTS

from .control_api import require_instance
from .api_models import (
    ChatCompletionRequest,
    CompletionRequest,
    ModelCard,
    ModelList,
    ReadoutResponse,
)
from .request_logger import log_request
from .request_ring import correlate, track_generation
from .segments import check_tool, is_segmented, keep_effort
from .tool_decisions import ResponseTools
from .stats import enforced_context, input_modalities
from .failure_class import service_unavailable_payload
from .generation import (
    SERVICE_UNAVAILABLE_CODES,
    WIRE_RETRY_HINTS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    FORCED_TOOL_CALLS,
    SINGLE_TOOL_CALL,
    ContentDelta,
    GenDone,
    KEEPALIVE,
    GenerationError,
    GenSpec,
    ReasoningDelta,
    ToolCallArgsDelta,
    ToolCallsDelta,
    ToolCallStart,
    bound_encoder,
    check_effort_budget,
    default_max_output_tokens,
    generate_events,
    generate_full,
    prerender_error,
    resolve_sampling,
    submit_generation,
    with_keepalive,
)

# An SSE comment after this many seconds of stream silence: a request waiting in the queue or
# paused under memory pressure keeps its connection, which clients ignore otherwise.
KEEPALIVE_INTERVAL_S = 15.0
_KEEPALIVE_SSE = b": keepalive\n\n"

#: The wire superset plus "off", DeepSeek's disable synonym that
#: effort_toggle_kwargs has always honored.
_ACCEPTED_EFFORTS = (*KNOWN_REASONING_EFFORTS, "off")


def _thinking_type(req: Any) -> str | None:
    """The DeepSeek-wire thinking toggle, or None for absent/foreign shapes
    (which stay ignored, as extra="allow" ignored them before the field existed)."""
    if isinstance(req.thinking, dict):
        value = req.thinking.get("type")
        if value in ("enabled", "disabled"):
            return value
    return None



def chat_request_to_genspec(
    req: ChatCompletionRequest,
    model_sampling: dict[str, Any],
    default_max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    segmented: bool = False,
) -> GenSpec:
    """OpenAI ChatCompletionRequest -> GenSpec (the OpenAI 'to_sampling_params')."""
    from .model_meta import effort_toggle_kwargs

    if segmented:
        for tool in req.tools or ():
            check_tool(tool.type, tool.defer_loading, tool.function.defer_loading)
    ctk = req.chat_template_kwargs
    thinking_type = _thinking_type(req)
    if req.reasoning_effort or thinking_type:
        ctk = effort_toggle_kwargs(req.reasoning_effort, ctk, thinking_type=thinking_type)
    unread = None if segmented else {"recipient"}
    messages = [m.model_dump(exclude_none=True, exclude=unread) for m in req.messages]
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for index, part in enumerate(content):
                if part["type"] == "image_url":
                    ref = part.get("image_url")
                    content[index] = image_url(ref.get("url") if isinstance(ref, dict) else ref)
                elif part["type"] != "text":
                    raise ValueError(f"Unsupported content part type: {part['type']}")
    return GenSpec(
        messages=messages,
        context_messages=req.bigrabbit_context_messages,
        sampling_params=_resolve_sampling(req, model_sampling, default_max_tokens),
        chat_template_kwargs=ctk,
        template_tools=_tools_for_template(req),
        parser_tools=(_all_tool_dicts(req.tools) if _should_parse_tools(req) else None),
        cache_group=req.cache_group,
    )


def _reads_protocol_fields(req: ChatCompletionRequest) -> bool:
    """Only these fields are handled per protocol; other requests need no tokenizer here."""
    return (
        req.reasoning_effort is not None
        or req.chat_template_kwargs.get("reasoning_effort") is not None
        or any(m.recipient for m in req.messages)
        or any(t.defer_loading or t.function.defer_loading for t in req.tools or ())
    )


def _all_tool_dicts(tools) -> list[dict[str, Any]]:
    return [t.model_dump(exclude_none=True) for t in (tools or [])]


def _maintenance_gate(state: Any) -> JSONResponse | None:
    """503 while the engine is not serving. Distinguishes the startup "loading" phase from a
    runtime cache "rebuild"/"failed" so clients (and the desktop) get an actionable message.
    None when serving.

    The body is the structured payload from failure_class: the historical ``error`` prose
    string stays for existing parsers, beside a machine-readable ``code``, a ``retryable``
    hint, and (while loading) phase / byte / worker-ack progress so clients back off on
    information instead of storm-retrying a bare 503."""
    payload = service_unavailable_payload(state)
    return None if payload is None else JSONResponse(payload, status_code=503)


def register_openai_routes(
    app: FastAPI,
    get_state: Callable[[], Any],
    get_model_sampling: Callable[[], dict[str, Any]],
) -> None:
    @app.api_route("/v1", methods=["GET", "POST", "HEAD", "OPTIONS"])
    async def v1_root():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(req: ChatCompletionRequest, request: Request):
        state = get_state()
        require_instance(state, req.bigrabbit_instance_id)
        log_request("/v1/chat/completions", req, request)
        # Before any rejection, the 503 gate included, so the client can find its attempt.
        correlate(None, req.bigrabbit_client_id)
        if (gate := _maintenance_gate(state)) is not None:
            return gate
        return await handle_chat_completion(req, request, state, get_model_sampling())

    @app.post("/v1/completions")
    async def v1_completions(req: CompletionRequest, request: Request):
        log_request("/v1/completions", req, request)
        state = get_state()
        if (gate := _maintenance_gate(state)) is not None:
            return gate
        return await handle_completion(req, request, state, get_model_sampling())

    def add_readout(name: str, schema: type[LogitsReadout]):
        path = schema.path or f"/v1/readouts/{name}"
        track_generation(path)

        @app.post(path, name=name, description=schema.__doc__, responses={
            200: {"model": ReadoutResponse[schema.result_schema], "description": "One result per prompt, in order."},
            400: {"description": "Invalid prompt or readout arguments."},
            500: {"description": "Readout computation failed."},
            503: {"description": "Server unavailable or insufficient inference memory."},
        })
        async def readout(req: schema, request: Request):
            log_request(path, req, request)
            state = get_state()
            if (gate := _maintenance_gate(state)) is not None:
                return gate
            return await handle_readout(name, req, request, state)

    for name, schema in readouts().items():
        add_readout(name, schema)

    @app.get("/v1/models")
    async def v1_models():
        state = get_state()
        model_id = _served_model_name(state)
        ctx = _model_context_length(state)
        efforts, default_effort, budget = await _effort_fields(state)
        return ModelList(instance_id=getattr(state, "instance_id", None), data=[ModelCard(
            id=model_id,
            root=state.config.model_path,
            input_modalities=input_modalities(state),
            max_model_len=ctx,
            context_length=ctx,
            supported_reasoning_efforts=efforts,
            default_reasoning_effort=default_effort,
            reasoning_effort_budget=budget,
        )])


async def handle_chat_completion(
    req: ChatCompletionRequest,
    request: Request | None,
    state: Any,
    model_sampling: dict[str, Any],
):
    if req.function_call is not None:
        return create_error_response("function_call is not supported; use tools/tool_choice instead")
    if req.logit_bias is not None:
        return create_error_response("logit_bias is not supported")
    if _response_format_unsupported(req.response_format):
        return create_error_response(
            "response_format json_object/json_schema is not supported (no constrained decoding)",
            param="response_format",
        )
    if (error := _unapplied_error(req)) is not None:
        return error
    encoder = await bound_encoder(state) if _reads_protocol_fields(req) else None
    if encoder is not None and (error := _effort_error(req, encoder)) is not None:
        return create_error_response(error, param="reasoning_effort")
    if isinstance(req.thinking, dict):
        thinking_type = req.thinking.get("type")
        if thinking_type is not None and thinking_type not in ("enabled", "disabled"):
            return create_error_response(
                f"thinking.type must be 'enabled' or 'disabled'; got {thinking_type!r}",
                param="thinking",
            )

    try:
        spec = chat_request_to_genspec(
            req, model_sampling, default_max_output_tokens(state), is_segmented(encoder))
    except ValueError as exc:
        return create_error_response(str(exc))
    spec.chat_template_kwargs = keep_effort(encoder, req.reasoning_effort, spec.chat_template_kwargs)

    if req.stream:
        # Non-stream requests already surface render failures as a clean 400
        # through GenerationError; only the stream path needs the pre-check.
        err = await prerender_error(spec, state)
        if err is not None:
            return create_error_response(str(err), code=err.code)

    try:
        uid = await submit_generation(spec, state, stream=bool(req.stream), request=request)
    except GenerationError as exc:
        return create_error_response(str(exc), code=exc.code)
    except ValueError as exc:
        return create_error_response(str(exc))
    correlate(f"chatcmpl-{uid}", req.bigrabbit_client_id)

    if req.stream:
        chunks = state.stream_with_cancellation(stream_chat_completion_chunks(uid, req, state, spec), uid)
        return StreamingResponse(chunks, media_type="text/event-stream")

    try:
        async with state.abort_on_disconnect(request, uid):
            result = await generate_full(uid, spec, state)
    except GenerationError as exc:
        return create_error_response(str(exc), code=exc.code)
    message: dict[str, Any] = {"role": "assistant", "content": result.content}
    if result.reasoning:
        message["reasoning_content"] = result.reasoning
    if result.tool_calls:
        message["tool_calls"] = _tool_calls_to_openai(result.tool_calls)
    tools = ResponseTools(f"chatcmpl-{uid}", getattr(state, "tool_decisions", None), spec)
    tools.finish(result.assessment, ((c["id"], c["function"]["name"]) for c in message.get("tool_calls", ())))

    return {
        "id": f"chatcmpl-{uid}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": _usage(
            result.prompt_tokens,
            result.completion_tokens,
            _reported_cached(state, result.cached_tokens),
        ),
    }


async def stream_chat_completion_chunks(
    uid: int,
    req: ChatCompletionRequest,
    state: Any,
    spec: GenSpec | None = None,
) -> AsyncIterator[bytes]:
    """Format generate_events() into the OpenAI chat.completion.chunk SSE stream."""
    if spec is None:
        spec = chat_request_to_genspec(req, {})
    yield _sse(
        _chat_chunk(
            req,
            uid,
            [{"delta": {"role": "assistant", "content": ""}, "index": 0, "finish_reason": None}],
        )
    )

    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    tool_calls_sent = 0
    tools = ResponseTools(f"chatcmpl-{uid}", getattr(state, "tool_decisions", None), spec)
    open_tool: dict[str, Any] | None = None
    events = with_keepalive(tools.observe(generate_events(uid, spec, state)), KEEPALIVE_INTERVAL_S)
    while True:
        try:
            ev = await events.__anext__()
        except StopAsyncIteration:
            break
        except GenerationError as exc:
            yield _sse(_error_body(str(exc), exc.code))
            # No usage chunk: like a failed Completions stream, the error is the last event.
            yield b"data: [DONE]\n\n"
            return
        if ev is KEEPALIVE:
            yield _KEEPALIVE_SSE
        elif isinstance(ev, ReasoningDelta):
            yield _sse(
                _chat_chunk(
                    req,
                    uid,
                    [{"delta": {"reasoning_content": ev.text}, "index": 0, "finish_reason": None}],
                )
            )
        elif isinstance(ev, ContentDelta):
            yield _sse(
                _chat_chunk(
                    req,
                    uid,
                    [{"delta": {"content": ev.text}, "index": 0, "finish_reason": None}],
                )
            )
        elif isinstance(ev, ToolCallStart):
            call_id = _tool_call_id(ev.name, tool_calls_sent)
            tools.issue(call_id, ev.name)
            open_tool = {
                "index": tool_calls_sent,
                "ordinal": ev.tool_index,
                "sent": "",
                "stable": ev.args_prefix_stable,
            }
            yield _sse(
                _chat_chunk(
                    req, uid,
                    [{
                        "delta": {"tool_calls": [{
                            "index": open_tool["index"],
                            "id": call_id,
                            "type": "function",
                            "function": {"name": ev.name, "arguments": ""},
                        }]},
                        "index": 0, "finish_reason": None,
                    }],
                )
            )
        elif isinstance(ev, ToolCallArgsDelta):
            # Clients concatenate argument fragments, so only prefix-stable
            # fragments stream; otherwise the full arguments arrive at close.
            if open_tool is not None and open_tool["stable"] and ev.fragment:
                open_tool["sent"] += ev.fragment
                yield _sse(
                    _chat_chunk(
                        req, uid,
                        [{
                            "delta": {"tool_calls": [{
                                "index": open_tool["index"],
                                "function": {"arguments": ev.fragment},
                            }]},
                            "index": 0, "finish_reason": None,
                        }],
                    )
                )
        elif isinstance(ev, ToolCallsDelta):
            for call in ev.calls:
                if open_tool is not None and open_tool["ordinal"] == call.tool_index:
                    # Close of a ToolCallStart-opened call: send whatever of the
                    # final (authoritative) arguments wasn't streamed yet.
                    final = call.parameters or ""
                    remainder = (
                        final[len(open_tool["sent"]):]
                        if final.startswith(open_tool["sent"])
                        else final if not open_tool["sent"] else ""
                    )
                    if remainder:
                        yield _sse(
                            _chat_chunk(
                                req, uid,
                                [{
                                    "delta": {"tool_calls": [{
                                        "index": open_tool["index"],
                                        "function": {"arguments": remainder},
                                    }]},
                                    "index": 0, "finish_reason": None,
                                }],
                            )
                        )
                    open_tool = None
                    tool_calls_sent += 1
                    continue
                # Standalone complete call (buffered fallback path).
                for delta in _tool_call_deltas([call], start_index=tool_calls_sent):
                    if "id" in delta:
                        tools.issue(delta["id"], call.name)
                    yield _sse(
                        _chat_chunk(
                            req, uid,
                            [{"delta": {"tool_calls": [delta]}, "index": 0, "finish_reason": None}],
                        )
                    )
                tool_calls_sent += 1
        elif isinstance(ev, GenDone):
            prompt_tokens = ev.prompt_tokens
            completion_tokens = ev.completion_tokens
            cached_tokens = ev.cached_tokens
            yield _sse(_chat_chunk(req, uid, [{"delta": {}, "index": 0, "finish_reason": ev.finish_reason}]))

    if req.stream_options and req.stream_options.include_usage:
        yield _sse(
            {
                "id": f"chatcmpl-{uid}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": req.model,
                "choices": [],
                "usage": _usage(
                    prompt_tokens, completion_tokens, _reported_cached(state, cached_tokens)
                ),
            }
        )

    yield b"data: [DONE]\n\n"


async def handle_completion(
    req: CompletionRequest,
    request: Request | None,
    state: Any,
    model_sampling: dict[str, Any],
):
    unsupported = _completion_unsupported_reason(req)
    if unsupported is not None:
        return create_error_response(unsupported)
    if (error := _unapplied_error(req)) is not None:
        return error
    default_max = default_max_output_tokens(state)
    try:  # surfaces an out-of-range max_tokens as a 400 rather than a 500 from the worker
        _resolve_sampling(req, model_sampling, default_max)
    except ValueError as exc:
        return create_error_response(str(exc), param="max_tokens")

    prompts = [req.prompt] if isinstance(req.prompt, str) else req.prompt
    assert isinstance(prompts, list)
    if req.stream:
        if len(prompts) != 1:
            return create_error_response("Streaming completions only support a single text prompt")
        uid = state.new_user()
        correlate(f"cmpl-{uid}")
        await state.send_one(
            TokenizeMsg(uid=uid, text=prompts[0], sampling_params=_resolve_sampling(req, model_sampling, default_max),
                        cache_group=req.cache_group)
        )
        chunks = state.stream_with_cancellation(stream_completion_chunks(uid, req, state), uid)
        return StreamingResponse(chunks, media_type="text/event-stream")

    choices: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    for index, prompt in enumerate(prompts):
        uid = state.new_user()
        await state.send_one(TokenizeMsg(uid=uid, text=prompt,
                                        sampling_params=_resolve_sampling(req, model_sampling, default_max),
                                        cache_group=req.cache_group))
        text = ""
        finish_reason = "stop"
        async with state.abort_on_disconnect(request, uid):
            async for ack in state.wait_for_ack(uid):
                if getattr(ack, "error", None):
                    return create_error_response(ack.error, code=getattr(ack, "error_code", None))
                prompt_tokens += ack.prompt_tokens_delta
                completion_tokens += ack.completion_tokens_delta
                cached_tokens += ack.cached_tokens
                text += ack.incremental_output
                if ack.finished:
                    finish_reason = getattr(ack, "finish_reason", None) or "stop"
                    break
        choices.append({"index": index, "text": text, "finish_reason": finish_reason, "logprobs": None})

    return {
        "id": correlate(f"cmpl-{uuid.uuid4().hex}"),
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": choices,
        "usage": _usage(prompt_tokens, completion_tokens, _reported_cached(state, cached_tokens)),
    }


def _readout_error(name: str, req: LogitsReadout, exc: Exception) -> JSONResponse:
    if isinstance(exc, ValueError):
        return create_error_response(str(exc), param=req.error_param)
    return create_error_response(f"{name} readout failed: {exc}", 500, "server_error", code="readout_failed")


async def handle_readout(name: str, req: LogitsReadout, request: Request, state: Any):
    if _is_token_prompt(req.prompt):
        return create_error_response("Pass text prompt strings instead of token IDs", param="prompt")
    prompts = [req.prompt] if isinstance(req.prompt, str) else req.prompt
    if not 1 <= len(prompts) <= 64 or not all(prompts):
        return create_error_response("provide 1 to 64 non-empty text prompts", param="prompt")
    try:
        rows = req.arguments(len(prompts), state.config.model_config.vocab_size)
        if len(rows) != len(prompts):
            raise RuntimeError("expected one set of arguments per prompt")
    except Exception as exc:
        return _readout_error(name, req, exc)

    results = []
    prompt_tokens = 0
    for index, (prompt, args) in enumerate(zip(prompts, rows, strict=True)):
        uid = state.new_user()
        params = SamplingParams(max_tokens=0, readout=(name, args))
        await state.send_one(TokenizeMsg(uid=uid, text=prompt, sampling_params=params,
                                         cache_group=req.cache_group))
        async with state.abort_on_disconnect(request, uid):
            async for ack in state.wait_for_ack(uid):
                if ack.error_code == "readout_failed":
                    return create_error_response(ack.error, 500, "server_error", code=ack.error_code)
                if ack.error:
                    return create_error_response(ack.error, code=ack.error_code)
                prompt_tokens += ack.prompt_tokens_delta
                if ack.finished:
                    break
        try:
            results.append({**req.result(ack.readout, **args), "index": index})
        except Exception as exc:
            return _readout_error(name, req, exc)
    return {
        "model": _served_model_name(state),
        "results": results,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


async def stream_completion_chunks(uid: int, req: CompletionRequest, state: Any) -> AsyncIterator[bytes]:
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    finish_reason = "stop"
    # The admission reply carries only usage counts and writes nothing.
    async for ack in with_keepalive(state.wait_for_ack(uid), KEEPALIVE_INTERVAL_S,
                                    silent=lambda ack: not ack.incremental_output and not ack.finished):
        if ack is KEEPALIVE:
            yield _KEEPALIVE_SSE
            continue
        if getattr(ack, "error", None):
            yield _sse(_error_body(ack.error, getattr(ack, "error_code", None)))
            yield b"data: [DONE]\n\n"
            return
        prompt_tokens += ack.prompt_tokens_delta
        completion_tokens += ack.completion_tokens_delta
        cached_tokens += ack.cached_tokens
        if ack.incremental_output:
            yield _sse(
                {
                    "id": f"cmpl-{uid}",
                    "object": "text_completion.chunk",
                    "created": int(time.time()),
                    "model": req.model,
                    "choices": [
                        {
                            "text": ack.incremental_output,
                            "index": 0,
                            "finish_reason": None,
                            "logprobs": None,
                        }
                    ],
                }
            )
        if ack.finished:
            finish_reason = getattr(ack, "finish_reason", None) or "stop"
            break

    yield _sse(
        {
            "id": f"cmpl-{uid}",
            "object": "text_completion.chunk",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{"text": "", "index": 0, "finish_reason": finish_reason, "logprobs": None}],
        }
    )
    if req.stream_options and req.stream_options.include_usage:
        yield _sse(
            {
                "id": f"cmpl-{uid}",
                "object": "text_completion.chunk",
                "created": int(time.time()),
                "model": req.model,
                "choices": [],
                "usage": _usage(
                    prompt_tokens, completion_tokens, _reported_cached(state, cached_tokens)
                ),
            }
        )
    yield b"data: [DONE]\n\n"


def _error_body(message: str, code: str | None, kind: str = "invalid_request_error") -> dict:
    if code in SERVICE_UNAVAILABLE_CODES:
        kind = "server_error"
    body = {"error": {"message": message, "type": kind, "code": code}}
    # Retry hint for the service-unavailable classes (G12 G-b): retryable=True means the
    # same request shape may succeed on a later attempt (memory freed); False means wait
    # for the restart. Absent for every other code — clients must not read it as a hint.
    if code in WIRE_RETRY_HINTS:
        body["error"]["retryable"] = WIRE_RETRY_HINTS[code]
    return body


def create_error_response(
    message: str,
    status_code: int = 400,
    err_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    body = _error_body(message, code, err_type)
    body["error"]["param"] = param
    return JSONResponse(status_code=503 if code in SERVICE_UNAVAILABLE_CODES else status_code, content=body)


def _resolve_sampling(
    req: ChatCompletionRequest | CompletionRequest,
    model_sampling: dict[str, Any],
    default_max_tokens: int,
) -> SamplingParams:
    return resolve_sampling(
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        ignore_eos=req.ignore_eos,
        model_sampling=model_sampling,
        stop=req.stop,
        thinking_budget=req.thinking_budget,
        default_max_tokens=default_max_tokens,
    )


def _effort_error(req: ChatCompletionRequest, encoder: Any) -> str | None:
    """Why the request's reasoning_effort is invalid, or None. A protocol that declares
    its values (DeepSeek-V4.1's budget) checks the value as sent. A probed vocabulary
    takes the wire names with case/whitespace and the "off" disable synonym, because
    effort_toggle_kwargs normalizes and honors them downstream."""
    effort = req.reasoning_effort
    try:
        check_effort_budget(encoder, effort)
        if encoder.effort_budget is not None:
            return None  # rendering checks a budget sent as a template kwarg
        check_effort_budget(encoder, req.chat_template_kwargs.get("reasoning_effort"))
    except ValueError as exc:
        return str(exc)
    if effort is None or isinstance(effort, str) and effort.strip().lower() in ("", *_ACCEPTED_EFFORTS):
        return None
    return f"reasoning_effort must be one of {', '.join(_ACCEPTED_EFFORTS)}; got {effort!r}"


def _tools_for_template(req: ChatCompletionRequest) -> list[dict[str, Any]] | None:
    if not _should_parse_tools(req):
        return None

    return [tool.model_dump(exclude_none=True) for tool in req.tools or []]


def _should_parse_tools(req: ChatCompletionRequest) -> bool:
    return bool(req.tools) and req.tool_choice != "none"


def _tool_calls_to_openai(calls: list[ToolCallItem]) -> list[dict[str, Any]]:
    result = []
    for index, call in enumerate(calls):
        result.append(
            {
                "id": _tool_call_id(call.name, index),
                "index": index,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.parameters,
                },
            }
        )
    return result


def _tool_call_deltas(calls: list[ToolCallItem], start_index: int = 0) -> list[dict[str, Any]]:
    """OpenAI tool_calls stream deltas. ``start_index`` offsets the slot index so
    calls arriving across multiple ToolCallsDelta events (streamed one per call as
    each closes) don't all collapse into slot 0."""
    deltas: list[dict[str, Any]] = []
    for offset, call in enumerate(calls):
        index = start_index + offset
        call_id = _tool_call_id(call.name, index)
        deltas.append(
            {
                "index": index,
                "id": call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": ""},
            }
        )
        deltas.append({"index": index, "function": {"arguments": call.parameters}})
    return deltas


def _tool_call_id(name: str | None, index: int) -> str:
    prefix = (name or "tool").replace("_", "-")[:24]
    return f"call_{prefix}_{index}_{uuid.uuid4().hex[:24]}"


def _chat_chunk(req: ChatCompletionRequest, uid: int, choices: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uid}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": req.model,
        "choices": choices,
    }


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _reported_cached(state: Any, cached_tokens: int) -> int | None:
    """The prefix-cache hit to report; None under --no-enable-cache-report."""
    return cached_tokens if getattr(state.config, "enable_cache_report", False) else None


def _usage(prompt_tokens: int, completion_tokens: int,
           cached_tokens: int | None = None) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    # A reported miss is an explicit 0, so a multi-step client can sum the breakdown.
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


def _response_format_unsupported(response_format: dict[str, Any] | None) -> bool:
    # We have no constrained/guided decoding; only plain text ('text' or unset) is honored.
    return response_format is not None and response_format.get("type") not in (None, "text")


def _unapplied_error(req: ChatCompletionRequest | CompletionRequest) -> JSONResponse | None:
    """A 400 for a control the server would accept but not apply."""
    if req.n != 1:
        return create_error_response("Only n=1 is supported", param="n")
    for name in ("presence_penalty", "frequency_penalty"):
        if getattr(req, name):
            return create_error_response(f"{name} is not supported", param=name)
    if getattr(req, "tool_choice", None) not in (None, "auto", "none"):  # chat only
        return create_error_response(FORCED_TOOL_CALLS, param="tool_choice")
    if getattr(req, "parallel_tool_calls", None) is False:
        return create_error_response(SINGLE_TOOL_CALL, param="parallel_tool_calls")
    return None


def _completion_unsupported_reason(req: CompletionRequest) -> str | None:
    if _is_token_prompt(req.prompt):
        return "OpenAI token-id prompt inputs are not supported; pass text prompt strings instead"
    if req.logprobs is not None:
        return "logprobs is not supported"
    if req.echo:
        return "echo is not supported"
    if req.suffix is not None:
        return "suffix is not supported"
    if req.logit_bias is not None:
        return "logit_bias is not supported"
    if _response_format_unsupported(req.response_format):
        return "response_format json_object/json_schema is not supported (no constrained decoding)"
    return None


def _is_token_prompt(prompt: Any) -> bool:
    return (
        isinstance(prompt, list)
        and bool(prompt)
        and (
            all(isinstance(item, int) for item in prompt)
            or all(isinstance(item, list) and all(isinstance(token, int) for token in item) for item in prompt)
        )
    )


async def _effort_fields(state: Any) -> tuple[list[str] | None, str | None, dict | None]:
    """The checkpoint's effort vocabulary for /v1/models (plus the integer budget a
    protocol declares), or Nones when there is no frontend tokenizer, it fails to
    build, or the model has no effort knob — a metadata route must never 500 over this."""
    build = getattr(state, "frontend_tokenizer", None)
    if build is None:
        return None, None, None
    try:
        manager = await asyncio.to_thread(build)
        profile = await asyncio.to_thread(manager.effort_profile)
    except Exception:  # noqa: BLE001 -- metadata only; the generation path reports real faults
        return None, None, None
    from bigrabbit.tokenizer.effort import effective_efforts

    served = effective_efforts(profile)
    if not served:
        return None, None, None
    ordered = sorted(served, key=lambda name: -EFFORT_SCALE.get(name, 0.0))
    return ordered, profile.default, profile.budget.public() if profile.budget else None


def _served_model_name(state: Any) -> str:
    return getattr(state.config, "served_model_name", None) or state.config.model_path


def _model_context_length(state: Any) -> int | None:
    """The context the engine enforces, so clients size their windows to what it accepts."""
    try:  # never 500 a metadata route: max_seq_len walks into the HF config on some builds
        value = int(enforced_context(state))
    except Exception:  # noqa: BLE001
        return None
    return value if value > 0 else None
