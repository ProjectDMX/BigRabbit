# How a request runs

Each tensor-parallel rank runs one scheduler and one worker on the same thread. Rank zero
asks the concurrency controller for a decision and broadcasts it. Every rank applies
that decision in the same request order.

```mermaid
flowchart LR
    C[Controller] <-->|Decision, queue and committed Step| S[Scheduler]
    A[API / LLM] --> S
    S -->|Batches, capability queries, start, cancel| T[TextExecution]
    S -->|Wait and drain| W[Worker]
    T -->|Device work in its execution stream| W
    T --> E[Engine] --> MC[Model components and weight providers]
    T --> RS[Results] --> O[Observations] --> M[Safety]
    M -->|Request reports| R[JSONL]
    M -->|Release, hold or halt a request| RS
    T -->|Sampled tokens, request errors and capacity| S
    S -->|Committed replies| F[Frontend]
    H[Harness] -->|Query or reject a tool call| F
    F -->|Follow-up with replay edits| S
    T -->|Ledger on demand| C
```

Both the server and the offline `LLM` use the same scheduler.
The [worker](../python/bigrabbit/worker/worker.py) manages the GPU and orders
preparation, execution and memory reuse. [TextExecution](../python/bigrabbit/engine/text_execution.py)
prepares batches, runs the model and commits the results.

## One scheduling turn

1. Process arrivals and cancellations. A request can leave the runnable queue while
   a previous forward still reads its pages. Cancellation also checks in-flight
   batches and open waves. Their cancelled rows release resources when the
   forward drains and never publish additional tokens.
2. At a batch boundary, apply the controller's decision. The scheduler can resume
   saved requests, admit prompts or pause younger requests. The text execution checks
   the actual capacity of all required pools when reserving resources.
3. Launch the selected batch. In overlap mode, the previous batch's output can be
   processed while this one runs. A wave keeps its members through all layer groups.
   Its first tokens become eligible for delivery when the wave closes.
4. Apply stop conditions to the sampled tokens. The text execution [commits](../python/bigrabbit/engine/results.py)
   the retained lengths to the target and draft histories. A completed pure decode
   window contributes one observation to the controller.

## Tiered QSA history

The KV pool owns page residency. When a page is complete, the cache can release
its device payload after ordering reuse behind the host copy. Writable tails and
unbacked pages stay resident. The same page table addresses both kinds of history.
With `tiered`, the pool retains GPU payloads across single-reader hits and yields
them on concurrent admission or pressure. Released pages stay on the host.
With `overflow`, the pool restores reusable history to the GPU when it fits.
The scheduler defers host readers while GPU-backed requests drain. A request
that outgrows the device can then use the host tier alone.

For either placement, the QSA backend supplies [layer history](../python/bigrabbit/attention/qsa_prefetch.py)
to the wave executor. After the wave claims its new rows, it can borrow space for
up to two layers of distinct host pages. With two buffers, a separate stream loads
the next layer while the current one computes. One buffer serializes these loads.
The wave returns its blocks on completion or cancellation. Ranks agree on the wave
length, buffer count and page backup count before proceeding.

Short queries and waves without room for a full layer gather selected tokens.
Each layer and query chunk shares one read per physical token across requests.
A short reader can use the staged part of its history and fetch only the rest.
Successive MTP steps reuse the first step's selection and gathered KV when all
draft rows fit in the same chunk. The next round always starts a new selection.

## Request monitoring

The [Safety plan](safety.md#start) selects which layers to observe. The
[DMI adapter](../python/bigrabbit/safety/dmi.py) transfers observations from
the GPU to the host. [MISO](../python/bigrabbit/safety/miso.py) scores the
retained tokens and [SafeServe](../python/bigrabbit/safety/safeserve.py)
applies the configured policies. A reused prefix can carry cached observations
alongside its KV pages.

In active mode the server holds output until review completes. If a user
rejects a tool call in DSH, the [next matching request](safety.md#replay-after-rejection)
applies the replay edits before admission. Waiting for the user takes no
inference slot. See [monitoring](monitoring.md#tokens-and-throughput) for the
difference between generated and delivered tokens.

## Request tables and GPU memory

The [page and token tables](../python/bigrabbit/engine/table.py) keep fixed virtual
addresses for CUDA graphs. Admission acquires a whole row of both tables alongside KV
pages and any replay records. Some attention kernels read the whole row, even for a
short prompt. Row zero and the padding row stay mapped. When a request leaves its row,
the [shared pool](../python/bigrabbit/kvcache/runtime_pool.py) can lend its blocks to
experts or other requests after the last GPU reader finishes. A block shared by several
rows becomes available only after all of them release it.

[Startup](../python/bigrabbit/engine/engine.py) counts the rows inside the cache budget,
then measures prefill after graph capture. If the minimum tile cannot fit, an automatically
sized pool can return free blocks and lower the admission ceiling. Wave checks the first
idle admission with the same memory margin used while serving. The configured context
length stays fixed.

## When a request pauses

The scheduler stops selecting the request. Once all readers have drained, the text execution
saves the shared prefix and the private tail. Both must be recoverable before the
scheduler can count the request as saved. A missing copy budget means wait. A capacity
shortage can require another request to give way. If no copy can be kept, the scheduler
requeues the committed tokens for recomputation at the original arrival order.

An interrupted prompt resumes prefill. A generating request resumes decode.
Cancelling either one during a transfer leaves its storage owned until the copy
completes. The queue state is visible in [service statistics](monitoring.md).

## Adding a concurrency strategy

Register the strategy in `bigrabbit.concurrency.TARGETS`. The
[AIMD strategy](../python/bigrabbit/concurrency/aimd.py) shows how a policy
uses observed demand and throughput to choose a target. The scheduler applies
the decision at a batch boundary.

## Adding a model with existing capabilities

Define the model and its configuration under [models](../python/bigrabbit/models/).
Declare its attention groups, expert layers and support for layer-by-layer execution.
For image inputs, supply an encoder and processor. Register the model in
[models/register.py](../python/bigrabbit/models/register.py).

## Dense layer streaming

Use `br serve --stream-layers N` or `LLM(..., stream_layers=N)` to keep the last N
dense Qwen3.5 decoder layers in pinned host RAM. Zero disables streaming. N can
equal the model depth. Embeddings, final norm, output head and vision encoder keep
their original placement. [DenseStream](../python/bigrabbit/runtime/dense.py)
uses the shared weight stream to prefetch the next layer into the alternate GPU
slot. Every forward transfers all streamed layers over PCIe. See the
[CLI options](cli.md) for compatibility requirements.

## Offline video

`br video` takes a separate path. [`scheduler/video.py`](../python/bigrabbit/scheduler/video.py)
picks the implementation that recognizes the model directory, builds one `Worker` for it and
runs the whole request inside the execution stream. [MiniMax-H3](../python/bigrabbit/video/minimax_h3.py)
encodes, denoises and decodes in three stages; each stage drains the worker and drops its
models before the next one loads. Its text encoder and denoiser stream their layers through
`runtime/dense.py`; sampling, the packed layout and decoding are the upstream Diffusers steps.
The video path has no text scheduler, KV cache or Safety monitor.

## Persistent video serving

`br serve --video` starts one worker on a dedicated thread. The first request
loads the diffusion transformer (DiT), its pinned host weights and GPU staging
slots. Later requests reuse that storage. Each request builds fresh schedulers,
prompt embeddings, generators and outputs. Text encoding and decoding still
load their own models and release them at stage boundaries. Allow memory for
those stages alongside the retained transformer and any captured graphs.

The graph cache belongs to that worker and checkpoint. A hit requires matching
width, height, frame count, nested argument structure, scalar arguments, tensor
shapes, strides, devices and dtypes. Input buffers are refreshed on each replay.
A new seed can reuse a graph. A different token count can require a new one
even at the same resolution. The least recently used entry is dropped before
capturing at capacity. A failed request drains the worker and clears cached state.

MiniMax-H3 starts with one shared timestep, then uses separate video and audio
timesteps. In server graph mode, the first forward runs eagerly with cyclic
prefetch. The second captures or reuses the steady layout. A two-point request
has only one forward and skips capture. Wan can replay from its first forward.
Graph hits remove setup time. Weight transfers still run on every forward.
