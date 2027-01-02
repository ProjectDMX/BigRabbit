# Inspect model internals with DMI

**English** | [简体中文](zh-CN/dmi.md) · [DMI extension contract for coding agents](dmi-extensions.md)

[Deep Model Inspection (DMI)](https://github.com/ProjectDMX/DMI) lets you inspect what a model reads at a layer, where it attends and which token it favors next. Start with the signal you need.

| I want to… | Signal | What I get |
| --- | --- | --- |
| Read the input to a transformer layer | `resid_pre` | [One hidden vector per selected token](#read-hidden-states) |
| Trace an answer back to passages | `qsa_pages` | [Attention by 16-token page](#read-attention) |
| Compare next-token candidates over HTTP | `final_logits` | [Log probabilities for my token IDs](logit-readouts.md#score-the-next-token) |
| See all three signals on the GPU | All three | [A callback in my Python process](#inspect-live-gpu-tensors) |
| Compute my own metric | Depends on the input | [Choose an extension point](#add-a-consumer) |

Each model worker owns one DMI session. A GPU readout can finish there and return just a vector. Safety uses the same session to send selected rows or GPU probe scores through one native ring to [MISO](safety.md#add-a-probe), the CPU consumer. With Safety off, logits are still available. No separate DMI service is needed.

```mermaid
flowchart LR
    M["Model inference"] --> D["DMI"]
    D --> L["Local GPU listener"]
    D -->|Last prompt logits| H["HTTP readout"]
    D -->|Hidden states and attention| P["Probes and monitoring"]
    P --> R["Observation report"]
    P --> S["Safety policy"]
```

> **Building your own inspection?** Choose an [extension point](dmi-extensions.md#choose-the-extension-point) and give your coding agent the [task brief](dmi-extensions.md#specify-the-inspection). Copy the [probe, plan and listener](examples/inspection/) to follow along.

## Read hidden states

Suppose you want to track one coordinate of the vector **entering layer 15** as the model reads a sentence. Layer IDs start at zero. The following Qwen4 example also records attention, so one request gives you both signals.

Use a build that includes the [DMI integration](engine.md#request-monitoring). In an empty directory, set `BR_MODEL` to the absolute path of the first Qwen4-35B-A3B UD-Q4_K_XL GGUF shard. Keep both shards together. Use the Python interpreter next to `br` for the examples. If you copied the [example files](examples/inspection/), keep them together and run the NPZ command in step 2.

```bash
export BR_MODEL="/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BR_PY="$(dirname "$(readlink -f "$(command -v br)")")/python"
```

### 1. Write a probe

Save this as `layer_probe.py`. The plan loads the class by its importable `module:Class` name. The worker shares the probe instance across requests. Use `state` for data belonging to a single request.

```python
from bigrabbit.safety import Probe, Slice


class Channel(Probe):
    def __init__(self, weights, hidden_size):
        self.channel = int(weights["channel"].item())
        if not 0 <= self.channel < hidden_size:
            raise ValueError("Channel outside hidden width")

    def on_slice(self, s: Slice, state):
        return s.tensor[0, self.channel].item()
```

Inside `on_slice`, **`s.tensor` is the actual hidden state**, a borrowed CPU float32 tensor shaped `[1, hidden_size]`. Read `s.req_id`, `s.layer_no` and `s.start` to locate it. The last field is the zero-based token position. On models with multiple residual streams this is the mixed input to attention. The returned scalar goes into the report. Clone the row if you need to keep it. Avoid blocking I/O in the callback.

### 2. Select layers and tokens

The probe’s NPZ file stores the layer and channel numbers. This example needs no trained weights.

```bash
"$BR_PY" -c 'import numpy as np; np.savez("channel.npz", layers=[15], channel=0)'
```

Save this as `observe.json`. Paths in it are relative to the JSON file.

```json
{
  "mode": "monitor",
  "report": "observations.jsonl",
  "attention_layers": [15],
  "probes": [
    {"name": "channel0", "kind": "layer_probe:Channel",
     "scope": "all", "weights": "channel.npz", "threshold": 0.0}
  ]
}
```

This **probe-only plan replaces the bundled Safety plan** for this run. It sets no tool policies. To keep existing protections, add the probe to your existing plan and retain its policies, mode, paths and required attention layers.

To inspect another hidden layer, replace `15` in the NPZ. Use `scope` to select `prompt`, `last_prompt`, `generated`, `tool` or `all` for the probe. For hidden states alone, omit `attention_layers` from this example. A Safety plan still requires at least one probe even if you only want attention.

This streaming probe must return **one finite score per selected position**. For multiple layers, `on_slice` receives each position’s rows in ascending layer order. Return `None` until the last layer, or configure a separate named probe per layer to report each value.

### 3. Run and inspect

Launch from the directory with all three files so the worker can import `layer_probe`.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" br serve --model "$BR_MODEL" \
  --max-seq-len-override 16384 --safety-config observe.json
```

After the server is ready, send a **generation** request from a second terminal. A score-only request has no generated tokens to explain.

```bash
curl -sS http://127.0.0.1:1919/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","prompt":"The first train leaves at nine. The last train leaves at six. The first train leaves at","max_tokens":6,"temperature":0}'
```

The server appends probe scores and attention to the JSONL report asynchronously. The HTTP completion response omits them. From the directory containing `observe.json`, inspect the latest complete line. The numeric `request_id` in this file is separate from the HTTP completion ID. Use an otherwise idle server for this walkthrough.

```bash
tail -n 1 observations.jsonl | python3 -m json.tool
```

Read `probes.channel0.scores` for pairs of `[input_position, value]`. For this probe, `score` is the maximum value for the request and `flagged` is true when `score >= threshold`. With no selected rows, `score` is null and `flagged` is false.

On our Qwen4 run, 19 prompt tokens and 6 generated tokens produced **24 hidden rows** (positions 0–23). The final sampled token at position 24 never went back into the model. A [linear probe](safety.md#a-linear-probe) can project the row on the GPU and transfer only the scalar.

## Read attention

The same report’s `attention` field pairs each generated token position with a map of page numbers to attention weights. For example, page 1 covers input positions 16 through 31. JSON object keys are strings. An absent page has zero weight.

Here is how to line up two entries from the same run, rounded for readability.

| Report entry | Value | Meaning |
| --- | --- | --- |
| `probes.channel0.scores[18]` | `[18, 0.1855]` | The last prompt token entered layer 15 with this value in channel 0. |
| `attention[0]` | `[19, {"0": 0.891, "1": 0.109}]` | The query at position 18 predicted the first output token at position 19. About 89% of its attention went to positions 0–15. |

The report has six attention entries for the six generated tokens, at positions 19–24.

- Each page weight is averaged over query heads and the layers in `attention_layers`. Select a single layer to isolate it. The report does not contain a dense per-head attention matrix.
- The model must support [grouped attention observations](safety.md#observe-attention). An unsupported selection stops startup and lists the available layers.

## Airport Express

To reproduce the [timetable comparison](model-inspection.md), follow the [setup and steps 1–2](#read-hidden-states) to prepare the probe. Start Qwen4 as shown in [step 3](#3-run-and-inspect). For the single RTX 4090 run, we added `--max-running-requests 4 --prefix-cache-host-gib 2` to the launch command.

Run this client from the repository root in a second terminal. The [example data](examples/inspection/airport.json) includes two prompts per language, the candidate words and their token IDs. Keep the leading spaces in the English candidates.

```bash
python3 - <<'PY'
import json, math, urllib.request

def post(route, body):
    req = urllib.request.Request("http://127.0.0.1:1919/v1/" + route,
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as response:
        return json.load(response)

with open("docs/examples/inspection/airport.json", encoding="utf-8") as f:
    example = json.load(f)
for language in ("en", "zh-CN"):
    for row in example[language]:
        body, words = row["completion"], row["candidates"]
        word = post("completions", body)["choices"][0]["text"]
        scores = post("score", {"prompt": body["prompt"], "token_ids": [w["token_id"] for w in words]})
        values = scores["results"][0]["logprobs"]
        print(body["prompt"][-25:], word, {w["text"]: f'{math.exp(v["logprob"]):.1%}'
                                            for w, v in zip(words, values)})
PY
```

Find the four new **generation** entries in `observations.jsonl` with `completion_tokens` equal to 1. We read attention at layer 15 to match the probe above. The sample data also records that probe’s reading at the last input token as `channel_0`.

We wrote both the English and Chinese prompts so each timetable entry fills one 16-token page. In `attention[0][1]`, page `0` covers the first train, page `1` the last train, and page `2` the five tokens of the unfinished sentence. If you change the wording or tokenizer, check the page boundaries before interpreting the chart.

Score requests generate no text. The script converts each candidate’s log probability to a percentage. The model scores the entire vocabulary, so the two percentages need not add up to 100%.

## Inspect live GPU tensors

**Starting here?** Complete the [setup and steps 1–2](#read-hidden-states) to set `BR_MODEL` and `BR_PY` and create `layer_probe.py`, `channel.npz` and `observe.json`. Skip the HTTP server.

If you ran step 3, return to the first terminal and stop the demo server with Ctrl+C. Keep the same directory and environment. This script loads the model in its own process and uses that worker’s **existing DMI session**.

This is a low-level debugging example. The plan enables two independent observations at startup. The probe’s NPZ enables `resid_pre` at layer 15 and `attention_layers` enables `qsa_pages` there. A later subscription cannot enable another layer. With `safety_config="off"`, only `final_logits` remains available.

CUDA graph replay skips Python callbacks inside model layers, so this example uses eager execution and turns off drafting. Normal probes, HTTP readouts and `final_logits` callbacks work with graphs enabled.

Save [inspect_model.py](examples/inspection/inspect_model.py) next to the plan and run `"$BR_PY" inspect_model.py` in that directory. Edit its `inspect` callback to compute a different metric. The callback selects rows by request.

```python
def inspect(event, tensor):
    layout = event.layout()
    for uid, offset, (lo, hi) in zip(
        layout.uids, layout.dim0_offsets, layout.token_ranges
    ):
        rows = tensor[offset:offset + hi - lo]
        print(event.name, event.layer, uid, (lo, hi), tuple(rows.shape))
```

On Qwen4, the first three lines look like this.

```text
resid_pre 15 0 (0, 5) (5, 2048)
qsa_pages 15 0 (4, 5) (1, 513, 2)
final_logits -1 0 (4, 5) (1, 248320)
```

The layer reads five tokens, so it yields five hidden vectors. The last prompt row, at position 4, predicts the first generated token at position 5. The other two observations each have one row.

Each printed line identifies the signal, layer (`-1` means model output), request, input interval and tensor shape. `[lo, hi)` uses absolute positions within the request. `offset` is the first row for that request in this packed tensor. Slice by the layout to exclude padding.

| Event | Data in `rows` |
| --- | --- |
| `resid_pre` | Layer input, one vector per observed input position |
| `qsa_pages` | Pairs of group start and attention mass for groups of four keys. The JSON report combines these into 16-token pages. |
| `final_logits` | Raw scores over the vocabulary before sampling. Row at position `i` predicts token `i+1`. |

These are borrowed tensors on the worker’s current CUDA stream. Keep callbacks short, leave the tensor unchanged and clone only data you need to retain. A cache hit can skip positions. Speculative verification can revisit or discard positions. Use the report for committed observations, and [the logits observer](logit-readouts.md#observe-generation) for generation with graphs and drafting enabled.

### Subscription API

Access the session with `get_global_ctx().dmi` after constructing `LLM`. These calls run inside the model worker. An HTTP client cannot attach a Python callback to an existing process.

| Call | When to use it |
| --- | --- |
| `with dmi.listen(name, layer, callback):` | Subscribe for the duration of a block. Leaving the block removes this callback. If it raises, it stops receiving rows. The error reaches your code on exit, after generation has drained. |
| `event.layout()` | Match each row in the current event to a request and input position. Use `event.name` and `event.layer` to distinguish signals in a shared callback. |

For example, for a GPU statistic of just the selected hidden rows, use `rows.float().square().mean(dim=-1).sqrt()` inside the callback when `event.name == "resid_pre"`. That gives one root mean square value per observed token. Use `on_slice` instead when you need committed positions across graph replays.

## Add a consumer

| New calculation | Where to put it |
| --- | --- |
| A statistic of a hidden vector | Change `on_slice` above. For one result per request, set `streaming = False` and return the value from [`finalize`](safety.md#add-a-probe). |
| A decision using existing scores and attention | Register a [policy](safety.md#add-a-policy). |
| An HTTP endpoint using the last prompt row | Register a [`LogitsReadout`](logit-readouts.md#write-a-plugin) in the `bigrabbit.readouts` entry point group, install it in the server environment and restart. |
| A tensor the runtime never publishes, such as expert routing IDs | Describe the missing signal and its row layout before proposing an engine change. |

### When the signal is missing

For existing signals, use the interfaces above. Leave model and scheduler code unchanged. The engine uses `dmi.subscribe` for worker-lifetime consumers such as [Safety](../python/bigrabbit/safety/runtime.py) before layer binding and graph capture. Applications use `listen` on the running `LLM`.

Subscribing to a new name cannot create a **new tensor**. A new signal needs an engine producer at the operation that computes it. A tensor with one row per token and one with one row per expert need different mappings.

See [DMI.bind and DMI.emit](../python/bigrabbit/dmi.py) for the producer side. [The native ring](../python/bigrabbit/engine/dmi_ring.py) handles asynchronous transfer. A new producer needs correct request and position metadata, clear treatment of padding and rejected drafts, and a capture path if it runs inside a graph.
