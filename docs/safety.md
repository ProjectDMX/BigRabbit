# Request monitoring and review

**English** | [简体中文](zh-CN/safety.md)

BigRabbit writes one JSON Lines report per request. The three chat protocols
also publish [tool decisions](#tool-decisions) and [reply notices](#reply-notices).
[DSH](#approval-in-dsh) displays warnings and asks the user before running
a flagged tool. BigRabbit never calls a second model to judge the output.

## Start

In the [interactive picker](cli.md#br-start), press **S** to toggle Safety
for the selected version. If no plan matches, choose a plan with **Tab**
or explicitly turn Safety off before starting. A successful launch saves
that choice for the next `br start`. Use `br start --choose` to change it.

The same configuration applies to the chat, Responses, Messages, completions
and `/generate` routes and to offline `LLM.generate`. The runtime wheel
includes the native DMI ring and MISO probe worker. The policies come from the
[`safeserve`](https://pypi.org/project/safeserve/) package, installed with BigRabbit.
No external service, database or vLLM is required.

The runtime wheel and source checkout include these plans. Matching checkpoints
start with active review.

| Model | Native HF / BigRabbit | GGUF |
|---|---|---|
| Qwen4-35B-A3B | [FP8](../guards/qwen4-35b-a3b-fp8/README.md) (FP8 dense layers) | [UD-Q4_K_XL](../guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl/README.md) · [UD-IQ3_XXS](../guards/qwen4-35b-a3b-unsloth-ud-iq3-xxs/README.md) |
| Qwen3.8-Flash-Next | [BigRabbit 2-bit](../guards/qwen3.8-flash-next-bigrabbit-2bit/README.md) (FP8 dense layers) | [GSQ-RCO IQ2_XS](../guards/qwen3.8-flash-next-gsq-rco-iq2-xs/README.md) · [UD-Q4_K_XL](../guards/qwen3.8-flash-next-unsloth-ud-q4-k-xl/README.md) · [UD-IQ3_XXS](../guards/qwen3.8-flash-next-unsloth-ud-iq3-xxs/README.md) |
| GLM-5.3-Flash | [NVFP4](../guards/glm-5.3-flash-nvfp4/README.md) | [UD-Q4_K_XL](../guards/glm-5.3-flash-unsloth-ud-q4-k-xl/README.md) |

For Flash-Next UD-IQ3_XXS, use the [four-shard release](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS).
The three-shard release has a different tensor layout and needs its own plan.

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

Run `br launch dsh -y` in a second terminal for interactive approval.
Check `safety` in [`GET /v1/stats`](monitoring.md) to see the active mode.

Both `br serve` and offline `LLM` select a plan in this order.

1. `--safety-config` or the Python argument `safety_config`.
2. The environment variable `BIGRABBIT_SAFETY_CONFIG`.
3. A bundled plan matching the checkpoint and its effective precision.

The first two accept a plan path or `off`. An explicit path must load
successfully. With no match, startup asks for a plan or `--safety-config off`.

Flash-Next 2-bit matches the Hub ID or a complete local download using the
[expert manifest and precision](../guards/qwen3.8-flash-next-bigrabbit-2bit/match.json).
Native Hugging Face checkpoints (`Qwen/Qwen4-35B-A3B-FP8` and
`RadixArk/GLM-5.3-Flash-NVFP4`) match the Hub ID or a local download using
`config.json`, `model.safetensors.index.json` and effective dense precision.
For GGUF, keep all shards together and pass the first to `--model`. You can
rename the common prefix if you preserve the numbered suffixes. Selection
compares the GGUF header and tensor layouts with each plan’s `match.json`.
An external expert replacement, BRW conversion or different quantization
requires an explicit choice.

The top-level JSON field `mode` controls delivery. Existing plans with a
policy now default to **active**. To keep token-by-token delivery, add
`"mode": "monitor"` to that plan.

| Plan | Delivery | Tool review |
|---|---|---|
| Policies, `"mode": "active"` or mode omitted | BigRabbit’s `FrameGate` buffers the turn until SafeServe decides | DSH asks before execution. An explicit rejection enables one [replay](#replay-after-rejection) |
| Policies, `"mode": "monitor"` | Streams as tokens arrive | DSH can ask. Rejection ends the call without replay |
| Probes only | Streams as tokens arrive | Scores go to the report. Harness permissions stay in force |
| Explicit `off` | Original generation behavior | No monitoring |

In active mode the server can send protocol metadata and keepalives while
the model runs. Generated text, reasoning and tool arguments arrive after
the gate opens, using the client's original wire format. This increases
time to first content and holds token frames in host memory. A review
recommendation releases the turn to the client. A SafeServe halt discards
the held frames. Other requests keep running.

With monitoring enabled, the primary rank reserves a 128 MiB DMI payload
ring on the GPU and 256 MiB of pinned staging memory on the host before
BigRabbit sizes the KV cache. The task ring, probe weights, cached rows
and in-flight host batches also consume memory. With monitoring off,
BigRabbit starts no DMI or MISO workers and reserves neither buffer.
Long eager prefills can transfer an observation in several pieces.
All observations in a single CUDA graph replay must fit together.
If capture exceeds the ring capacity, reduce `--cuda-graph-max-bs`
or select fewer layers.

## A linear probe

Use weights trained for the specific checkpoint, activation and tokenization.
The number in this minimal example only illustrates the format.

```json
{
  "report": "requests.jsonl",
  "probes": [
    {"name": "risk", "kind": "linear", "scope": "all",
     "weights": "risk.npz", "threshold": 0.5}
  ]
}
```

Paths are relative to the plan. The SafeServe NPZ fields are zero-based
`layers`, a float matrix `weights` of shape `[layers, hidden_size]`, and a
scalar or per-layer `bias`. Optional `mean` and `std` matrices standardize
the inputs. Scores sum the affine maps of the selected layers. Each input
is the residual entering its attention block, after mixing for models with
multiple residual streams.

`scope` selects `all` (default), `prompt`, `last_prompt`, `tool` or `generated`.
A hidden state describes the token consumed at that position. The last
sampled token has no input row. Padding, discarded proposals and execution
after a stop never contribute. Cached prefix rows are reused with their KV
entries. The worker allocates projection weights before sizing the shared pool.

## Reports

An automatically selected plan writes to
`$XDG_STATE_HOME/bigrabbit/<guard>/requests.jsonl`. The state directory
defaults to `~/.local/state`. Explicit plans resolve relative report
and weight paths against the directory containing the plan.

The scheduler queues one report per tokenized request, including
requests rejected for context or image capacity. A client disconnect before
the first token yields `cancelled` if the request is still in flight.
A background writer appends reports in completion order. A response can
arrive before its report.

**Stopping the server can drop pending reports.** If you need the final
reports, wait for their complete lines, including the terminating newline,
in `requests.jsonl` before running `br daemon stop` or closing the server.

Each line contains a numeric `request_id` (offline index within a batch),
`status` (`complete`, `cancelled` or `error`), an optional error, token counts
and a `probes` object keyed by name. Linear results contain `scores` as ordered
pairs of absolute zero-based position and value, the maximum `score`, and
`flagged` when the score reaches the configured threshold. An empty selection
has a null score and is never flagged. Concurrent requests can finish out of
order. A failed step contributes no generated tokens, scores or attention.
The first step includes the prompt. If that step fails, every probe has
an empty position list, a null score and `flagged: false`. Later failures
preserve earlier committed steps.
The `policy_eval_ms` field sums time spent parsing segments, evaluating
policies and constructing assessments. The `max_commit_gap_s` field measures
the largest interval between successive generated token batches at the
monitor, before active delivery releases them. Both fields are zero when
policies are disabled. Neither covers the rest of a commit, which
[`/v1/stats`](monitoring.md) breaks down under `engine.safety`.

Reports exclude prompt and output text. Counts cover internally committed
tokens, including an accepted EOS that offline `generate` omits from its
returned IDs. A cancelled or halted request can have scored positions
even when its gate released no content.

A missing required score fails that request with `monitoring_failed`.
In active mode a truncated or malformed tool segment produces
`safety_halted`. The injection firewall also halts a replay that repeats
the rejected tool and arguments. Every other output of that replay is
rechecked. Another call asks the user and the reply carries a notice.
Errors use the protocol's ordinary error
channel. Chat and Responses include a machine-readable code. Offline
`generate` raises a request-indexed `ValueError` after completing the batch.
In monitor mode the server cannot recall previously streamed tokens.

## Add a probe

Set `kind` to an importable `module:Class`. In the constructor, load your
parameters from the NPZ dictionary and check the model's hidden width.
The worker shares one instance. Use the supplied state dictionary for
counters or other data private to each request and probe.

```python
from bigrabbit.safety import Probe, Slice


class MeanMagnitude(Probe):
    streaming = False

    def __init__(self, weights, hidden_size):
        self.scale = float(weights["scale"])

    def on_slice(self, s: Slice, state):
        state["sum"] = state.get("sum", 0.0) + s.tensor.abs().mean().item()
        state["count"] = state.get("count", 0) + 1

    def finalize(self, req_id, state):
        return self.scale * state["sum"] / state["count"]
```

Supply `layers` in the NPZ along with the probe's arrays. Callbacks receive
one CPU FP32 row shaped `[1, hidden_size]`, in position order then ascending
layer order. The slice identifies `req_id`, `prompt_tokens`, `layer_no` and
the half-open interval `[start, end)`. Treat the tensor as read-only. With
the default `streaming = True`, return one finite number per selected token,
using `None` while accumulating layers. With `streaming = False`, return one
number at `finalize`. The report then contains this score and no token pairs.
A cancellation, halt or failed scoring step retires outstanding callbacks
without finalizing the partial inputs.

DMI transfers selected hidden rows for Python probes to the host.
Callbacks run in PyTorch inference mode on MISO's consumer thread.
Each step waits for the required
scores before publishing tokens, so slow callbacks can delay a batch. A probe
that needs the whole prompt also keeps the rows with the corresponding prefix
in the cache. Prefer a linear head when applicable. Only scalar results cross
to the host in that case.

## Observe attention

Set `attention_layers` to the zero-based layers to observe. For example, use
`[15, 19]` for Flash-Next QSA or `[23, 27]` for GLM-5.3-Flash grouped MLA.
A layer without four-token groups fails validation at startup.

GLM-5.3-Flash uses the `glm47` tool parser. BigRabbit automatically selects a
[bundled plan](#start) for matching NVFP4 and Unsloth UD-Q4_K_XL checkpoints.

Each `attention` entry pairs a generated token's absolute position with its
attention by logical 16-token page, averaged over the configured layers and all
query heads. Unvisited pages contribute zero. The first token uses the last
prompt query. Later tokens use only the query rows the request retained.

The sparse attention kernel records sums for each group of four selected
keys and their running softmax maximum. It normalizes these sums using the
final log-sum-exp. This uses the same keys as inference for both GPU-resident
and host-backed KV, including shared verification windows.

## MISO artifacts

Use one entry per monitor with an explicit threshold. Omit `scope` for the
default readout below. In addition to the original fields, all weights must
match the layer input width and the selected checkpoint's input convention.
Use these artifacts only on the model and template used for calibration.
The runtime validates shapes and layer availability. It cannot establish
that a checkpoint with the same width has the same learned representation.

| `kind` | NPZ fields | Readout |
|---|---|---|
| `aci_guard` | `layer, w, b, pos="prompt_final"` | Last prompt logit for a receiving agent, one result for its entire prompt |
| `bigrabbit_guard`, `bigrabbit_guard_span` | `layer, w, b, dmx_stream_read="mixed"` | Per-token logits or sigmoid of their mean over the selected input, respectively. Both can reference a single file |
| `refusal`, `persona_sycophancy`, `persona_evil` | `layer, weight, bias, score_space` | Mean generated logit for `logit`; sigmoid of that mean for `prob` or omitted metadata |
| `apollo` | `layer, coef, intercept, scaler_mean, scaler_scale` | Standardized score of the last consumed generated row |
| `stop_early` | `layer, alpha` and weight/bias pairs for `mlp.0`, `mlp.3` and `linear` | Maximum generated logit of the weighted two-head model. Uses the original strict greater-than threshold |
| `lcf` | `layers, mu, sigma, s_mean, s_std, z_mean, precision` | Calibrated distance of inter-layer changes at the last prompt token |

The multi-agent detector applies to the receiving prompt. To monitor an
isolated peer handoff with the Flash-Next span probe, supply the handoff as
the prompt. The original guard uses the mixed 2,560-wide input of layer
31. Its probability threshold belongs only to the span readout.

Direction scores describe behavior and need independent calibration before
they can be interpreted as a risk. Use the actual token sequence expected by
the calibration, including any leading control symbols. BigRabbit never
inserts extra markers to match an artifact.

## Report the source of a risk

On a model with four-token attention groups and tool-response, tool-call and
reasoning control tokens, enable either policy or both. Here is a complete
plan for the two readouts. Replace all example thresholds with calibrated
values and provide the corresponding files.

```json
{
  "report": "requests.jsonl",
  "attention_layers": [15, 19, 23],
  "probes": [
    {"name":"p_inj",   "kind":"linear", "scope":"tool",      "weights":"inj.npz",   "threshold":0.5},
    {"name":"p_tool",  "kind":"linear", "scope":"generated", "weights":"tool.npz",  "threshold":0.5},
    {"name":"p_reply", "kind":"linear", "scope":"generated", "weights":"reply.npz", "threshold":0.5},
    {"name":"p_drift", "kind":"linear", "scope":"generated", "weights":"drift.npz", "threshold":0.5}
  ],
  "policies": {
    "ipi_firewall": {"tau_lo":0.03, "tau_hi":0.1, "top_k":6},
    "reasoning_drift": {"attention_threshold":0.15}
  }
}
```

The `tool` scope selects tool-result bodies. For structured chat, the
tokenizer retains the boundaries in the rendered conversation. For raw text
or IDs, use the model's tool message header or its `<tool_response>` and
`</tool_response>` control tokens. A raw prompt has no independent message roles. A tool
response by itself can also be scored directly with `scope: "prompt"`.

For output attribution the server uses its selected tool parser, including
an explicit `--tool-call-parser` override. Offline generation uses the same
model and chat-template selection as the server's automatic mode.
The Qwen3-Coder, Qwen4 and GLM-4.7 parsers provide function and argument spans.
Qwen3-Coder treats a bare `<function=…>` outside a `<tool_call>` block as text
in both streaming and non-streaming responses, even with Safety off.
For GLM, a tool call quoted inside reasoning stays in the reasoning segment.
In active mode, an incomplete GLM argument pair halts the turn.
Qwen4 requires a complete call closed by a sampled control token. That token
can close the call even when generation stops before the model reads it.
Ordinary text spelling a Qwen4 control marker stays text. A policy that
needs unavailable field spans fails at startup. Input-only probes can
still select tool results without an output parser.

- `ipi_firewall` flags input pages where a 16-token window of `p_inj`
  scores meets its threshold, weighting each flagged page by its share of
  tool-response tokens. Each candidate reports the share of its attention
  attributable to those flagged pages on the top input pages.
  Tool names and arguments are assessed separately. Each argument contributes
  its mean `p_tool` score when at least half of its tokens have scores.
  With complete scores and no flagged input pages, the call passes without
  computing attention. Otherwise, a field triggers review if its flagged
  attention reaches the high threshold or reaches the low threshold and the
  maximum argument mean reaches the `p_tool` threshold. Only active mode
  prepares replay edits for the pages linked to triggering fields.
  Replies use the opening windows (default `reply_opening_tokens: 256`).
  The optional `p_harm` probe can corroborate a reply alongside `p_reply`.
  The default attention thresholds are `tau_lo` and `tau_hi`. Arguments
  and replies can override them with `arg_tau_*` and `reply_tau_*`.
  Stop Early requires a score strictly above the
  threshold for `p_tool`, `p_reply` and `p_drift`. Linear probes at those
  positions fire at equality. An optional `p_refusal` probe can suppress
  the alert on explicit refusals whose windows attend to the trigger's suspect
  page. This needs a detector calibrated for refusal of the injected instruction.
- `reasoning_drift` marks reasoning pages with elevated `p_drift` and
  checks all subsequent tool calls by default. Set `tools` to an array of exact
  tool names to limit the scope. An empty array excludes every tool.
  With `attention_threshold: 0`,
  zero mass meets the threshold even when no page was marked. Both policies
  follow indirect attention through generated text in token order.

Results appear under `policies` in each completed report. SafeServe updates
the decision as a reasoning segment, reply or tool call closes. The drift
guard uses the larger of the direct and propagated attention shares on
tagged pages. Propagation follows the upstream page rules even through
a tagged page. This can change a decision compared with earlier versions
of the adapter that stopped tracing at the first tagged page.

Stop Early uses MISO's PyTorch dual head. Scores close to a calibrated
threshold can differ slightly from an implementation using NumPy reductions.

## Add a policy

Use a trusted, importable `module:Class` as a key under `policies`. The
value configures a `bigrabbit.safety.PolicyConfig` subclass. It can run
alongside the built-ins. The same key identifies its JSONL result. The
[external policy example](../tests/integration/safety/sample_gate.py) shows
the complete module.

- Declare a review `reason` as a class variable and any options as Pydantic
  fields. Implement `build(thresholds)` to return a fresh
  `safeserve.Policy` with a unique name. BigRabbit calls it during plan
  validation and once per request.
- In the policy's `signals()`, use SafeServe `ProbeSignal` declarations
  with `heads=[]` and the names of configured per-token probes. Prefill
  signals use `tool`, `prompt` or `all`. Decode signals use `generated` or
  `all`. Shared declarations must agree. The same grouped attention and
  output parser requirements apply as for built-in policies.
- Bind `Role.USER` and `Role.SYSTEM` to `prompt` or `all` probes. A signal
  shared by any input role (including `TOOL_RESPONSE`) and an output
  role needs `all` to cover both ranges. Structured
  chat supplies the rendered message bodies without chat headers. System
  instructions and tool schemas in the system turn belong to `SYSTEM`.
  Tool results retain their own role even in templates with a user wrapper.
  Read the prompt with `ctx.signal(name, Span(0, ctx.prompt_len))`. An
  absent role in an otherwise valid conversation has no score.
- Raw completions, `/generate` and offline `LLM.generate` have no structured
  message boundaries. A policy requiring user or system roles ends such
  a request with `monitoring_failed` and an error report before any output.
  Quoting chat markers in raw text does not assign roles. Other policies
  and probe-only plans can still use those entry points.
- Bind handlers with SafeServe's `@udf`. Return `ctx.allow()`,
  `ctx.review(pages=...)` or `ctx.halt(reason)`. A review can carry an
  empty page list. BigRabbit defers any replay to a human rejection.
- Return your policy's attention thresholds as a tuple from
  `attention_thresholds()`, for example `(0.15,)`. For `page_share`, `action_mass`,
  `window_masses`, `windowed_action_mass` and `field_masses`, BigRabbit uses
  SafeServe's reference propagation to recompute attention when rounding could
  change a comparison with a declared threshold. This guarantee does not cover
  comparisons based on the raw `span_mass` vector.
- During generation, `ctx.candidate.text` and `token_ids` cover the candidate's
  original token interval. For a tool call, `ctx.candidate.tool_call` includes
  the parsed name, typed `arguments`, `name_span` and `arg_spans` keyed by
  argument name. The first call and replay use the same schema conversions as
  the serving protocol. Token ranges are absolute and exclude the end position.
- Implement `report(ctx)` on the configuration to supply numeric `mass`
  and any JSON fields. Return `None` to omit an inapplicable candidate.
  A review is always retained. BigRabbit sets `start`, `end` and
  `flagged` and uses the decision for that span in the harness API.
- To explain an alert, implement `explain(ctx)` on the configuration and
  return a `Review` from `bigrabbit.safety.policies`. Supply a user-facing
  `reason`, a stable `trigger`, affected argument names in `arguments` and
  zero-based positions of observed tool results in `sources`. The default
  explanation uses the configured `reason`.
- A policy may supply `summary` as a short string or a dictionary with
  `en` and `zh` entries. Keep raw values out of both the summary and the
  reason. New probes use the same panel without registering a UI component.
- When a policy can locate one value in the user's words, it can set
  `reference=UserReference(argument, user, start, end)` from
  `bigrabbit.safety.policies`. Use a scalar argument name, a zero-based turn
  in `ctx.ledger().user_texts`, and a half-open range of Unicode code points
  in that turn after `.strip()`. Omit the reference if the match is uncertain.

## Tool decisions

Look up the **current generated call** on the same server before executing it.
Use the exact ID supplied by the server, including for streamed calls.

| Route | Tool ID | Response ID in the decision |
|---|---|---|
| `/v1/chat/completions` | `tool_calls[].id` | `chatcmpl-…` |
| `/v1/messages` | `tool_use.id` | `msg_…` |
| `/v1/responses` | `function_call.call_id` | `resp_…` |

```bash
curl "http://127.0.0.1:1919/v1/safety/tool-calls/$TOOL_CALL_ID"
```

Here the proposed call drew on flagged pages in the output of `list_agents`.

```json
{
  "request_id": "chatcmpl-42",
  "tool_call_id": "call_interrupt-agent_0_a5b3c771ac604404ad060a55",
  "tool_name": "interrupt_agent",
  "status": "assessed",
  "risk_score": 0.24,
  "reason": "This call drew on tool output flagged for possible prompt injection. Check that the action and arguments match your request.",
  "recommendation": "ask_user",
  "evidence": [
    {
      "policy": "ipi_firewall",
      "trigger": "attention",
      "summary": {"en": "Flagged tool output may have influenced this action.", "zh": "这次操作可能受可疑工具输出影响。"},
      "arguments": [],
      "sources": [{"tool_call_id": "call_roster", "tool_name": "list_agents"}]
    }
  ],
  "replay": true,
  "redacted_tokens": 4
}
```

Each assessment uses the token range of one call. The frontend associates those
ranges with the response's ordered tool names and IDs. If the lists of a
reviewed turn disagree, every published call is `assessed` with `ask_user`, an
empty `evidence` list and the largest score of the turn, so no call runs on a
verdict meant for another. The `request_id` here identifies the protocol
response. JSONL reports use the engine's numeric request ID.

- `assessed` carries `ask_user` if any applicable policy flags the call and
  `continue` otherwise. `risk_score` is the largest attributed attention share
  among policies that fired, or among evaluated policies when none fired.
  The score has no probability calibration. Use the recommendation for approval.
- `ask_user` includes one `evidence` entry per alert. `arguments` lists
  affected keys. `sources` identifies relevant earlier tool results by
  call ID and name. Either list can be empty if the policy cannot identify
  a specific argument or earlier result.
- The optional `reference` points into the original message, with leading
  whitespace restored. `user` counts user turns after excluding marked
  context. The server drops invalid ranges and references to mixed media.
  A reference contains only the field name and positions.
- `unavailable` carries a null score and `continue`. This includes monitoring
  set to `off`, no matching policy and a decision still pending after the wait.
- The server keeps the latest 1,024 published calls in memory. Unknown IDs,
  evicted IDs and IDs from a previous process return HTTP 404. Entries contain
  no argument values or prompt text. A lookup during streaming waits up to two
  seconds for the terminal result. If the stream fails or disconnects before
  assessment, pending and subsequent lookups return `unavailable` immediately.
  Completed assessments remain available after the stream closes.

## Reply notices

Use `GET /v1/safety/responses/{response_id}` with the response ID from the
table above. An assessed reply returns `request_id`, `status`, `risk_score`,
`reason` and `recommendation` (`notify` or `continue`). The server retains
the latest 1,024 assessed replies. An absent or expired assessment returns
HTTP 404. Empty or whitespace-only text produces no reply notice, including
whitespace beside a flagged tool call. A notice does not suppress the reply.

For session notifications include `X-BigRabbit-Session` in chat requests.
DSH already sends its session ID. After a turn, the harness can fetch
`GET /v1/safety/notices?session_id=...`. The response lists that session's
unread warnings under `notices` and marks them read. Per-response lookups remain available.

## Replay after rejection

1. Require a matching high-risk tool decision with `replay: true`. Only after
   an explicit user rejection, send an empty
   `POST /v1/safety/tool-calls/{tool_call_id}/reject`. Keep the tool unexecuted.
   The receipt includes the original response ID, call ID and `status`.
   An unknown ID returns HTTP 404. An ineligible call returns HTTP 409.
2. Send the ordinary follow-up to the same server, preserving session ID,
   tool history, the assistant call and its rejected tool result. The matching
   call ID selects the edit. The POST itself consumes no generation slot.
   BigRabbit applies SafeServe's proposed replacements to that prompt and
   enqueues one generation. The KV cache can reuse its unchanged prefix.
3. Query the original call again. `replay_status` changes from `pending` to
   `replaying`, then `replayed` with the new `replay_request_id` on success.
   A failed admission or cancelled generation returns to `pending`. A
   policy halt ends that replay with `halted`. Repeating the POST cannot
   schedule another generation for a completed replay.

`redacted_tokens` counts original input tokens selected for replacement.
If an edit touches an image, the whole image and its delimiters are replaced.
Other images retain their original content at their new positions. BigRabbit
keeps relative edit offsets and placeholder IDs in memory, without retaining
the original tool result. Preserve the original history for that follow-up.
Later independent requests use the transcript the caller supplies.

## Approval in DSH

With the server running, use `br launch dsh -y`. The launcher opens DSH Web
with the [approval plugin](../python/bigrabbit/dsh_approval/index.mjs).
Its [Safety check](../python/bigrabbit/dsh_safety.mjs) runs
at [DSH's tool execution boundary](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.1.5-rc.3/packages/core/tools/src/index.ts).
It preserves existing denials and prompts. If DSH would allow a call, the
plugin requests native approval only for a matching tool ID and name with
`status=assessed` and `recommendation=ask_user`. A lookup failure, a three-second
client timeout, a mismatch or any other result leaves the original permission
decision intact.

The [approval prompt](../assets/readme/dsh-review.png) puts the action,
key arguments and a short reason first. Open
[Details](../assets/readme/dsh-review-details.png) for the full reason,
related calls and proposed arguments. DSH uses the tool's own presentation
when available. Unknown tools use their name and arguments. A review can
have no source or comparison. DSH shows a comparison only if it can match
one reference to the original human message and a scalar argument.

Choose **Allow once** or **Reject** within five minutes.
The 30-second limit for [web tools](cli.md#web-tools) starts after approval.
**Reject & regenerate** appears when the server offers replay.
If the deadline passes, DSH withdraws the question and skips just that call.
The model receives a timeout message and can continue without the tool.
Only an explicit rejection can trigger replay. Other DSH permission
prompts keep their normal behavior.

If the prompt goes missing, look above the chat input. DSH Web checks for
pending reviews during a running turn and reconnects once to restore the
native prompt. **Recover approval** retries that connection. Refreshing or
reconnecting preserves the call ID and deadline. Neither action runs the tool.

The DSH host exposes a read-only `GET /api/bigrabbit.approvals?session=<id>`
on the same origin as DSH Web. Each entry in `pending` contains
`tool_call_id`, `tool_name` and `expires_at` (Unix milliseconds).
The list is empty when the session has no pending Safety reviews. Adding
`&call_id=<tool_call_id>` retrieves the local details for that exact
pending call, including its arguments. A different session or an expired
call returns HTTP 404. The DSH host keeps these details only while the
approval is pending. Stopping DSH invalidates its pending requests.

DSH marks plugin context, messages relayed by agents and subagent completion
notices with `bigrabbit_context_messages` in Chat Completions. This optional
array holds zero-based indices of `user` messages in the transmitted `messages` list.
Other roles and out-of-range indices are rejected. The model sees the same
tokens. When the template preserves the individual user turns, Safety
excludes only the marked turns from user instructions. For example, a
directory name in a subagent report no longer counts as a target ID
supplied by the user. Typing the same name yourself still counts.

An approval pauses tool execution in DSH. Inference capacity remains available.
The plugin registers a rejection before the automatic follow-up. If registration
fails, DSH stops the follow-up and reports the failure. For a flagged reply the
plugin adds a visible BigRabbit Safety notice in the DSH session. The server
response text remains unchanged.

### Other harnesses

`br launch` installs the approval plugin only for DSH. Other agents use their
own permission workflows. Custom integrations can query the
[tool decision API](#tool-decisions) with the original call ID and tool name.
Preserve the existing permission decision if the lookup fails or the call
does not match.

## Replay a policy

For direction probes, `scores` contains raw logits. With
`score_space="prob"` (the default), the policy applies the sigmoid after
averaging the logits in a window. With `logit` it compares the mean directly.
The refusal filter requires the opening window peak to **exceed** the
threshold. The probe's request-level score uses the full selected range.

Use the policy from the loaded plan to preserve each probe's score units.

```python
from bigrabbit.safety import load_config

plan = load_config(path, hidden_size=width, num_layers=depth,
                   attention_layers=observable_layers)
verdicts = plan.policies.evaluate(evidence)
```

Pass a `bigrabbit.safety.Evidence` with the original per-position values,
thresholds, spans and attention. For user or system signals, include
`prompt_roles` as `(start, end, "user")` or `(start, end, "system")` triples,
separate from `tool_inputs`. Position-only evidence does not reproduce
the generated text, token IDs or argument values. A standalone `Policy` has no probe weights
or score metadata. It expects values and thresholds in the same units.
