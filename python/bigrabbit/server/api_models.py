from __future__ import annotations

import time
from typing import Any, Literal

from bigrabbit.protocol.tools import Tool
from pydantic import BaseModel, ConfigDict, Field, model_validator


class MessageContent(BaseModel):
    type: str
    text: str | None = None
    image_url: Any | None = None
    audio_url: Any | None = None


class ToolChoiceFunction(BaseModel):
    name: str


class ToolChoiceObject(BaseModel):
    type: Literal["function"] = "function"
    function: ToolChoiceFunction


class StreamOptions(BaseModel):
    include_usage: bool = False


class FunctionCall(BaseModel):
    name: str | None = None
    arguments: str | dict[str, Any] | None = None


class ToolCall(BaseModel):
    id: str | None = None
    index: int | None = None
    type: Literal["function"] = "function"
    function: FunctionCall


class Message(BaseModel):
    role: str
    content: str | list[MessageContent] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    thinking: str | None = None
    tool_calls: list[ToolCall] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[Message]
    cache_group: str = ""
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Any JSON value reaches the bound protocol, which owns what is valid (named
    # levels, or DeepSeek-V4.1's integer budget) and rejects the rest with a 400.
    reasoning_effort: Any | None = None
    # DeepSeek-wire thinking toggle ({"type": "enabled"|"disabled"}). Any so a
    # foreign shape stays ignored (extra="allow" swallowed it before this field
    # existed) instead of becoming a bare 422 at the route boundary; the handler
    # reads the dict form and 400s only on an unknown "type" value.
    thinking: Any | None = None
    ignore_eos: bool = False
    tools: list[Tool] | None = None
    tool_choice: Literal["none", "auto", "required"] | ToolChoiceObject | None = None
    parallel_tool_calls: bool | None = None
    function_call: Any | None = None
    logit_bias: dict[str, float] | None = None
    response_format: dict[str, Any] | None = None
    # Thinking tokens before the answer is forced (overrides --thinking-budget-ratio).
    thinking_budget: int | None = Field(default=None, ge=0)
    # The client's own id for this request (DSH cannot read the response id), recorded
    # on the /v1/requests record so the client can find it.
    bigrabbit_client_id: str | None = None
    bigrabbit_instance_id: str | None = None
    # User-role entries supplied by the harness rather than typed by the user.
    bigrabbit_context_messages: list[int] | None = None

    @model_validator(mode="after")
    def _validate_request(self) -> "ChatCompletionRequest":
        for index in self.bigrabbit_context_messages or ():
            if not 0 <= index < len(self.messages) or self.messages[index].role != "user":
                raise ValueError("bigrabbit_context_messages must index user messages")
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    prompt: str | list[str] | list[int] | list[list[int]]
    cache_group: str = ""
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    ignore_eos: bool = False
    logprobs: int | None = None
    echo: bool = False
    suffix: str | None = None
    logit_bias: dict[str, float] | None = None
    response_format: dict[str, Any] | None = None
    # Thinking tokens before the answer is forced (overrides --thinking-budget-ratio).
    thinking_budget: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _sync_max_completion_tokens(self) -> "CompletionRequest":
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "BigRabbit"
    root: str
    input_modalities: list[str] = Field(default_factory=lambda: ["text"])
    # The model's own limit, not the KV budget in force. Two spellings of the same number:
    # `max_model_len` is vLLM/SGLang's, `context_length` what most other clients look for.
    max_model_len: int | None = None
    context_length: int | None = None
    # The checkpoint's probed effort vocabulary (bigrabbit.tokenizer.effort); None
    # (not []) when the model has no effort knob or the probe could not run.
    supported_reasoning_efforts: list[str] | None = None
    default_reasoning_effort: str | None = None
    # A protocol-declared integer effort: {"min", "max", "aliases", "default"}.
    reasoning_effort_budget: dict[str, Any] | None = None


class ModelList(BaseModel):
    instance_id: str | None = None
    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)
