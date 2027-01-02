from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass, field
from typing import List, Tuple

import torch
from bigrabbit.distributed import DistributedInfo
from bigrabbit.scheduler.llm import SchedulerConfig
from bigrabbit.concurrency import TARGETS
from bigrabbit.engine.config import BATCHING_POLICIES
from bigrabbit.engine.config import DEFAULT_MEMORY_RATIO
from bigrabbit.gpu_select import add_gpu_arguments, check_gpu_count
from bigrabbit.ports import add_serve_address, check_serve_ports
from bigrabbit.protocol.function_call_parser import SUPPORTED_TOOL_CALL_PARSERS
from bigrabbit.utils import init_logger, load_tokenizer

from .auth import API_KEY_ENV, keys_from_env, normalize_keys


@dataclass(frozen=True)
class ServerArgs(SchedulerConfig):
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    # API keys the server accepts on protected routes (see server/auth.py).
    # Empty = auth disabled: every request passes unchanged, and a non-loopback
    # bind logs one startup warning ("warn, never refuse"). Configured with
    # --api-key (repeatable, comma-separated values allowed) or API_KEY_ENV.
    # repr=False: this dataclass is logged in full at INFO right after parsing
    # (parse_args), and a key must never reach the log — the field stays out of
    # every repr()/traceback rendering of ServerArgs.
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    num_tokenizer: int = 0
    silent_output: bool = False
    # The terminal shell is attached to this server (br shell --model / br serve --shell-mode).
    # The workers read it to leave the shell's foreground process group, so the ^C that cancels
    # a turn cannot also kill the engine — see server/launch.py:_detach_process_group.
    shell_mode: bool = False
    served_model_name: str | None = None
    tool_call_parser: str = "qwen25"
    # Reasoning parser that splits <think> reasoning from content for OpenAI
    # responses. None disables it (default for models without a reasoning protocol).
    reasoning_parser: str | None = None
    # The model's encoder decodes whole replies, so neither parser reads them.
    segmented: bool = False
    # "model": fill unspecified request sampling params from generation_config.json
    # (temperature/top_k/top_p), like sglang. "none": use framework defaults only.
    sampling_defaults: str = "model"
    # Default max output (decode) tokens for a request that omits one. None falls back to the
    # adapter's built-in default (32k).
    max_output_tokens: int | None = None
    # Report the prefix-cache hit in each response's usage block (OpenAI
    # prompt_tokens_details.cached_tokens, Anthropic cache_read_input_tokens, Responses
    # input_tokens_details.cached_tokens). Mirrors sglang's --enable-cache-report; on by
    # default so clients (DSH) show the real hit rate instead of 0%.
    enable_cache_report: bool = True
    # Comma-separated CORS allow-list for browser/webview clients (e.g. the desktop
    # app). Empty string disables CORS headers entirely; "*" allows any origin.
    cors_origins: str = "tauri://localhost,http://tauri.localhost,http://localhost:1420"
    # --gpu entries in TP-rank order, empty = not given
    gpu: tuple[str, ...] = ()
    # full UUIDs resolved from --gpu, entry i = TP rank i; None = resolve raw entries in each worker against CUDA's own visible enumeration
    gpu_assigned: "tuple[str, ...] | None" = None

    @property
    def share_tokenizer(self) -> bool:
        return self.num_tokenizer == 0

    @property
    def zmq_frontend_addr(self) -> str:
        return "ipc:///tmp/bigrabbit_3" + self._unique_suffix

    @property
    def zmq_tokenizer_addr(self) -> str:
        if self.share_tokenizer:
            return self.zmq_detokenizer_addr
        result = "ipc:///tmp/bigrabbit_4" + self._unique_suffix
        assert result != self.zmq_detokenizer_addr
        return result

    @property
    def tokenizer_create_addr(self) -> bool:
        return self.share_tokenizer

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def frontend_create_tokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def distributed_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.server_port + 1}"


def _dense_split(text: str) -> tuple[int, int] | None:
    if text == "auto":
        return None
    split = re.fullmatch(r"(\d+)\+(\d+)", text)
    if split is None:
        raise argparse.ArgumentTypeError(f"expected auto or COPY+CPU, for example 5+10, got {text!r}")
    return int(split[1]), int(split[2])


def parse_args(
    args: List[str],
    run_shell: bool = False,
    prog: str | None = None,
    *,
    serving: bool = False,
) -> Tuple[ServerArgs, bool]:
    """
    Parse command line arguments and return an EngineConfig.

    Args:
        args: Command line arguments (e.g., sys.argv[1:])

    Returns:
        EngineConfig instance with parsed arguments
    """
    from bigrabbit.attention import validate_attn_backend
    from bigrabbit.kvcache import CACHE_TYPES
    from bigrabbit.moe import SUPPORTED_MOE_BACKENDS

    def _parse_moe_cache_rate(value: str) -> float:
        try:
            rate = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be a number in [0, 1]") from exc
        if not 0 <= rate <= 1:
            raise argparse.ArgumentTypeError("must be in [0, 1]")
        return rate

    def _positive_int(value: str) -> int:
        try:
            n = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be a positive integer") from exc
        if n < 1:
            raise argparse.ArgumentTypeError("must be >= 1")
        return n

    parser = argparse.ArgumentParser(prog=prog, description="BigRabbit Server Arguments")
    parser.add_argument("--safety-config", metavar="FILE|off",
                        help="Safety plan JSON or off. Defaults to BIGRABBIT_SAFETY_CONFIG, then a "
                             "bundled plan matching the checkpoint and precision. No match stops startup.")

    parser.add_argument(
        "--model-path",
        "--model",
        type=str,
        required=True,
        help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
    )

    parser.add_argument("--model-dir", help="Hugging Face cache directory for companion weights.")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Use only local or cached drafter weights, without Hub downloads.")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Data type for model weights and activations. 'auto' will use FP16 for FP32/FP16 models and BF16 for BF16 models.",
    )

    add_gpu_arguments(parser)

    parser.add_argument("--text-model-only", action="store_true",
                        help="Load only the language model and refuse image inputs.")
    parser.add_argument("--mmproj", help="GGUF vision projector to load alongside the language model.")

    parser.add_argument(
        "--max-running-requests",
        type=_positive_int,
        dest="max_running_req",
        default=ServerArgs.max_running_req,
        help="Maximum concurrent requests. Also bounds execution buffers and graphs. "
             "Startup may lower this limit to fit available GPU memory.",
    )

    parser.add_argument(
        "--speculative-num-steps",
        type=int,
        default=ServerArgs.speculative_num_steps,
        help="Maximum draft tokens per round (1-8, up to 15 with DFlash). Zero disables speculation "
             "and is the default without a drafter. MTP defaults to 2. DFlash defaults to 4 with offloaded "
             "experts, otherwise one less than the drafter's block size (up to 15).",
    )
    parser.add_argument(
        "--speculative-max-requests",
        type=int,
        default=ServerArgs.speculative_max_requests,
        help="Skip drafting above this many concurrent requests. There is no separate default limit for "
             "adaptive DFlash2 on Qwen4 and Flash-Next, Glimmer DFlash2 or MTP with explicit steps. Otherwise the default "
             "is 16 with offloaded experts and 32 with resident experts.",
    )
    parser.add_argument(
        "--speculative-phase", choices=["outwave", "all", "inwave"],
        default=ServerArgs.speculative_phase,
        help="With wave batching, where SD runs: "
             "outside prefill waves (default; AR inside them), in both, or only inside them.",
    )
    parser.add_argument(
        "--speculative-method", choices=["mtp", "none", "dflash"],
        default=ServerArgs.speculative_method,
        help="Qwen4, Flash-Next and Glimmer default to adaptive DFlash2 and fetch their Q4 drafter if needed. "
             "Qwen uses MTP with a positive --speculative-num-steps alone or if the drafter is unavailable "
             "and native MTP is present. Use none to skip drafting and drafter downloads.",
    )
    parser.add_argument(
        "--speculative-draft-vocab", type=int, default=ServerArgs.speculative_draft_vocab,
        help="MTP drafts over the first N token ids only (the frequent tokens: ids follow the "
             "tokenizer's merge order); the verify still scores the whole vocabulary, so this "
             "changes acceptance, not outputs. Default: on one rank the drafter's own choice "
             "(Qwen's MTP: 151936, the Qwen base vocabulary), "
             "else the whole head; pass the vocabulary size to draft over the whole head.",
    )
    parser.add_argument(
        "--mtp-experts", choices=["source", "bf16", "nvfp4"], default=ServerArgs.mtp_experts,
        help="The MTP layer's routed experts: nvfp4 quantized at load, which leaves about "
             "3.4 GiB more for the expert cache, or source as stored (bf16 in a HF checkpoint, "
             "where bf16 means the same; the packed types in a GGUF, which accepts only source). "
             "Default: nvfp4 where the model's MTP layer supports it, else as stored.",
    )
    parser.add_argument(
        "--mtp-model", default=ServerArgs.mtp_model,
        help="The MTP layer's weights, e.g. a GGUF model's mtp-*.gguf; by default a GGUF model's "
             "MTP file is found in MTP/ next to the model file or one directory up.",
    )
    parser.add_argument(
        "--speculative-draft-model-path", default=ServerArgs.speculative_draft_model_path,
        help="DFlash2 GGUF file, checkpoint directory or Hugging Face ID. Required with --speculative-method dflash.",
    )
    parser.add_argument(
        "--dflash-control", choices=["adaptive", "fixed"], default=ServerArgs.dflash_control,
        help="The default adaptive mode chooses the draft length by measured cost and can skip drafting. "
             "Fixed mode requires --speculative-method dflash and --speculative-draft-model-path.",
    )
    parser.add_argument(
        "--dflash-dense-quant", choices=["bf16", "fp8", "nvfp4"], default=ServerArgs.dflash_dense_quant,
        help="Projection weights for a safetensors drafter. GGUF keeps its stored types.",
    )
    parser.add_argument(
        "--dflash-compact-kv", action=argparse.BooleanOptionalAction, default=ServerArgs.dflash_compact_kv,
        help="Keep only the sliding attention window for the drafter's local layers (default on).",
    )
    parser.add_argument(
        "--dflash-attention-window", type=int, default=ServerArgs.dflash_attention_window,
        help="Limit the drafter's full attention to this many history tokens (0 keeps all).",
    )
    experimental = parser.add_argument_group("experimental")
    # Routed experts per self-draft token, up to the target router top-k.
    experimental.add_argument(
        "--speculative-draft-experts", type=_positive_int,
        default=ServerArgs.speculative_draft_experts, help=argparse.SUPPRESS,
    )
    # ReplaySSM for target decode too; SD on GatedDeltaNet models turns it on regardless.
    experimental.add_argument(
        "--enable-gdn-replayssm", action="store_true", help=argparse.SUPPRESS,
    )
    # Update records per active request (power of two, > the SD draft length).
    experimental.add_argument(
        "--gdn-replay-buffer-len", type=_positive_int,
        default=ServerArgs.gdn_replay_buffer_len, help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=ServerArgs.max_seq_len_override,
        help="Maximum sequence length; omitted, use the checkpoint's limit, or the longest that "
        "fits if --dense-split auto cannot fit that. Startup fails "
        "if the configured GPU/host cache cannot hold one request at this length.",
    )

    parser.add_argument(
        "--max-output-tokens",
        type=_positive_int,
        default=ServerArgs.max_output_tokens,
        help="Default max output tokens for requests that omit one (default 32k).",
    )

    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=None,
        help=(
            "Share of free GPU memory before model loading available for resident "
            f"weights and caches (default {DEFAULT_MEMORY_RATIO}). CUDA graphs "
            "and execution buffers can use additional memory."
        ),
    )

    assert ServerArgs.use_dummy_weight == False
    parser.add_argument(
        "--dummy-weight",
        action="store_true",
        dest="use_dummy_weight",
        help="Use dummy weights for testing.",
    )

    assert ServerArgs.use_pynccl == True
    parser.add_argument(
        "--disable-pynccl",
        action="store_false",
        dest="use_pynccl",
        help="Disable PyNCCL for tensor parallelism.",
    )

    add_serve_address(parser, ServerArgs.server_host, ServerArgs.server_port)

    parser.add_argument(
        "--cuda-graph-max-bs",
        "--graph",
        type=int,
        default=ServerArgs.cuda_graph_max_bs,
        help="Largest decode batch captured as a CUDA graph. Speculative graphs are also limited "
             "by --speculative-max-requests and available GPU memory. Set to 0 to disable graphs.",
    )

    parser.add_argument(
        "--num-tokenizer",
        "--tokenizer-count",
        type=int,
        default=ServerArgs.num_tokenizer,
        help="The number of tokenizer processes to launch. 0 means the tokenizer is shared with the detokenizer.",
    )

    parser.add_argument(
        "--max-prefill-length",
        "--max-extend-length",
        type=int,
        dest="max_extend_tokens",
        default=ServerArgs.max_extend_tokens,
        help="Chunk Prefill maximum chunk size in tokens.",
    )

    parser.add_argument(
        "--batching-policy",
        type=str,
        choices=BATCHING_POLICIES,
        default=ServerArgs.batching_policy,
        help=(
            "Batch scheduling policy: auto (default) uses wave when the model and MoE "
            "backend support it, else legacy, and reports why; legacy runs prefill "
            "before decode; wave runs every pending prompt as the largest resident wave "
            "memory allows; the requests generating when it opens ride every resident "
            "group of it in lockstep and "
            "sample once after the last one, decode together between waves, and a few "
            "short prompts go with decode through one eager forward."
        ),
    )

    parser.add_argument(
        "--concurrency-control",
        choices=("off", *TARGETS),  # read now: every strategy registered by then counts
        default=ServerArgs.concurrency_control,
        help="What sets the target number of requests decoding together: off (memory and "
        "--max-running-requests only, default for Glimmer), aimd (default otherwise; with offloaded experts a search by "
        "measured throughput, otherwise a fixed target; requests can still pause when memory runs "
        "short) or learn (a cost model of the measured expert prices and served steps).",
    )
    parser.add_argument(
        "--prefill-ahead",
        choices=("on", "off"),
        default=ServerArgs.prefill_ahead,
        help="on (default): queued prompts are prefilled ahead and parked on the host until "
        "they may decode.",
    )

    parser.add_argument(
        "--prefill-layer-group-size",
        type=_positive_int,
        default=ServerArgs.prefill_layer_group_size,
        help=(
            "Requested decoder layers per wave resident group; capped at the expert "
            "layers the shared cache holds."
        ),
    )

    parser.add_argument(
        "--decode-log-interval",
        type=_positive_int,
        default=ServerArgs.decode_log_interval,
        help="Print one decode scheduler status line every N decode forwards.",
    )

    parser.add_argument(
        "--page-size",
        type=int,
        default=ServerArgs.page_size,
        help="Set the page size for system management.",
    )

    parser.add_argument(
        "--attention-backend",
        "--attn",
        type=validate_attn_backend,
        default=ServerArgs.attention_backend,
        help="The attention backend to use. If two backends are specified,"
        " the first one is used for prefill and the second one for decode.",
    )

    parser.add_argument(
        "--model-source",
        type=str,
        default="huggingface",
        choices=["huggingface", "modelscope"],
        help="The source to download model from. Either 'huggingface' or 'modelscope'.",
    )

    parser.add_argument(
        "--cache-type",
        type=str,
        default=ServerArgs.cache_type,
        choices=CACHE_TYPES,
        help="KV cache strategy (naive | radix). For hybrid GDN models 'radix' is materialized "
        "as a GDN-aware radix (cross-request GDN-state prefix reuse); pass 'naive' to opt out.",
    )

    parser.add_argument(
        "--prefix-cache-host-gib",
        type=float,
        default=ServerArgs.prefix_cache_host_gib,
        help="Host memory in GiB per engine worker for cached prefixes, paused requests and "
        "active KV on supported pools. Set to 0 to disable the host tier. "
        "Omitted: auto sizing where the cache layout can move its data to the host -- "
        "min(40%% of the memory available once the model is loaded, 25%% of the machine's "
        "RAM, 64 GiB), computed for the whole host and divided by the TP workers sharing "
        "it. An explicit value is per worker, used as given, never clamped.",
    )

    parser.add_argument(
        "--runtime-cache-gib",
        type=float,
        default=ServerArgs.runtime_cache_gib,
        help="GPU cache limit in GiB per worker. With automatic offloaded experts, this is "
        "one pool for experts, target KV, GDN states/records and drafter history; omitted, "
        "it fills available cache memory after execution space is reserved. "
        "With an explicit expert cache, it limits request state beside those experts. "
        "--max-running-requests controls the admission ceiling independently.",
    )

    parser.add_argument(
        "--prefix-cache-policy",
        type=str,
        default=ServerArgs.prefix_cache_policy,
        choices=["baseline", "continuation"],
        help="Which prefix positions keep a recurrent state. baseline: one state near each "
        "prompt end, LRU eviction. continuation: each round's prompt end and committed end "
        "plus observed fork boundaries, dropping states a newer round replaces on an "
        "unbranched chain.",
    )

    parser.add_argument(
        "--enable-cache-report",
        action=argparse.BooleanOptionalAction,
        default=ServerArgs.enable_cache_report,
        help=(
            "On by default; --no-enable-cache-report turns it off. "
            "Return the number of prefix-cached prompt tokens in each response's usage block "
            "(OpenAI usage.prompt_tokens_details.cached_tokens, Anthropic "
            "usage.cache_read_input_tokens, Responses usage.input_tokens_details.cached_tokens). "
            "On /v1/messages this also makes input_tokens EXCLUDE the cached prefix, matching "
            "Anthropic billing semantics."
        ),
    )

    parser.add_argument(
        "--sampling-defaults",
        type=str,
        default=ServerArgs.sampling_defaults,
        choices=["model", "none"],
        help=(
            "Source for unspecified request sampling params. 'model' fills "
            "temperature/top_k/top_p from the checkpoint's generation_config.json "
            "(recommended for reasoning models to avoid greedy repetition loops); "
            "'none' uses framework defaults only."
        ),
    )

    parser.add_argument(
        "--served-model-name",
        type=str,
        default=ServerArgs.served_model_name,
        help="Model id returned by /v1/models. Defaults to the basename of --model.",
    )

    parser.add_argument(
        "--tool-call-parser",
        type=str,
        default="auto",
        choices=["auto", *SUPPORTED_TOOL_CALL_PARSERS],
        help=(
            "Tool-call parser format for OpenAI-compatible tool responses; 'auto' uses the "
            "model's registered protocol."
        ),
    )

    parser.add_argument(
        "--reasoning-parser",
        type=str,
        default="auto",
        choices=[
            "auto", "off", "deepseekv32", "qwen3", "qwen4", "glm",
        ],
        help=(
            "Reasoning parser that splits chain-of-thought into reasoning_content "
            "for OpenAI responses. 'auto' uses the model's registered protocol; 'off' "
            "disables it."
        ),
    )
    parser.add_argument(
        "--thinking-budget-ratio",
        type=float,
        default=ServerArgs.thinking_budget_ratio,
        help=(
            "Share of the output cap for reasoning. Segmented replies use this share even "
            "for short caps, leaving room for the answer header and at least one answer "
            "token when possible. Other replies reserve 512 tokens to half the cap for the "
            "answer at caps of 1024 or more. Set to 0 to disable automatic limits. "
            "A request's thinking_budget (tokens) overrides the ratio."
        ),
    )

    parser.add_argument(
        "--moe-backend",
        default=ServerArgs.moe_backend,
        choices=["auto"] + SUPPORTED_MOE_BACKENDS.supported_names(),
        help=(
            "The MoE backend to use. 'auto' resolves a MoE model to the offload family "
            "(offload, or hybrid when a `br bench bw` profile recommends it); resident "
            "'fused' experts must be requested explicitly."
        ),
    )

    from bigrabbit.quant.dense import DENSE_OPTIONS

    parser.add_argument(
        "--dense-quant",
        dest="dense_quantization",
        default=ServerArgs.dense_quantization,
        choices=DENSE_OPTIONS,
        help=(
            "Dense (non-expert) projection precision. auto is fp8 for BF16 projections whose "
            "checkpoint reader applies the dense plan, else it follows the checkpoint (a BRW's "
            "recorded precision, else the source); bf16 keeps BF16; fp8 stores FP8 E4M3 with a "
            "per-output-row scale and runs W8A16. Independent of the expert format."
        ),
    )

    parser.add_argument(
        "--embedding-placement", choices=("gpu", "host"), default=ServerArgs.embedding_placement,
        help="Input embedding storage: gpu, or the exact rows in pinned host memory (default "
             "host when supported, else gpu). Host requires an untied ordinary BF16 or GGUF "
             "embedding; lookup still runs on the GPU.",
    )
    parser.add_argument(
        "--stream-layers", type=int, default=ServerArgs.stream_layers,
        help="Stream the last N decoder layers onto the GPU "
             "just before it runs. 0 (default) keeps every layer on the GPU. Needs a dense BF16 "
             "checkpoint whose model supports it, one GPU, --dense-quant auto, no speculative "
             "decoding and --cuda-graph-max-bs 0.",
    )
    parser.add_argument(
        "--stream-backend", choices=("pinned", "disk"), default=ServerArgs.stream_backend,
        help="Source for --stream-layers. Keep layers in pinned RAM (default) or read their "
             "weight matrices from safetensors on disk each forward.",
    )
    parser.add_argument(
        "--dense-split", type=_dense_split, default=ServerArgs.dense_split, metavar="COPY+CPU",
        help="Run a dense GGUF model on a GPU too small for it: keep the last COPY+CPU groups of "
             "every feed-forward in pinned host memory. A group is 256 channels. Each step copies "
             "COPY groups to the GPU and has the CPU compute CPU groups, for example 5+10; steps "
             "with many tokens copy all of them, as the measured speeds suggest. auto (default): "
             "move only what the start is short of, split by the measured speeds, and keep it on "
             "the GPU as well while requests leave room for it; 0+0: never. "
             "Needs a model that supports it, one GPU and no speculative decoding.",
    )
    parser.add_argument(
        "--host-table-backend", choices=("pinned", "disk"), default=ServerArgs.host_table_backend,
        help="Large lookup tables (Flash-Next PLE): pinned host memory, or left in the "
             "checkpoint files with only each batch's rows read.",
    )

    from bigrabbit.quant.kv import KV_OPTIONS
    from bigrabbit.kvcache.residency import KV_PLACEMENTS

    parser.add_argument(
        "--kv-placement", choices=KV_PLACEMENTS, default=ServerArgs.kv_placement,
        help="auto selects kv-hybrid when the pool supports host KV and has a host budget, otherwise gpu. "
        "kv-hybrid reclaims backed pages under pressure, preferring those above --kv-soft-limit. "
        "kv-gpu-first keeps active KV on the GPU unless a single request outgrows it. "
        "kv-cpu-offload releases backed pages when requests run together. "
        "gpu requires all active KV to fit on the device.",
    )

    parser.add_argument(
        "--kv-soft-limit", type=_positive_int, default=ServerArgs.kv_soft_limit,
        help="Preferred GPU KV tokens per active request with kv-hybrid "
        "(default 16384, rounded up to a page). Neither a reservation nor a context limit.",
    )

    parser.add_argument(
        "--kv-dtype",
        default=ServerArgs.kv_dtype,
        choices=KV_OPTIONS,
        help=(
            "K/V cache encoding. auto is int8 where the attention pool stores it, else its "
            "native format; int8 stores "
            "K and V as int8 with one BF16 scale per token and KV head (pools that implement "
            "the codec only); bf16 forces the plain (unquantized) format in the model's dtype."
        ),
    )

    parser.add_argument(
        "--nvfp4-backend",
        default=ServerArgs.nvfp4_backend,
        choices=["auto", "marlin", "flashinfer", "triton"],
        help=(
            "NVFP4 routed-expert GEMM backend. By default, keep native rows and use grouped "
            "CUDA where supported, otherwise Triton. auto also considers Marlin and FlashInfer "
            "by GPU and model shape. Specify triton, marlin or flashinfer to force one backend."
        ),
    )

    parser.add_argument(
        "--expert-load",
        default=ServerArgs.expert_load,
        choices=["auto", "serial", "parallel"],
        help=(
            "How MoE expert banks are read into host RAM. 'auto' (default) reads scattered "
            "experts in parallel (fast) but falls back to serial when free RAM can't cover "
            "the banks + the parallel reader's extra whole-shard buffer; 'serial' forces the "
            "low-memory reclaimable read (slower); 'parallel' forces the fast read."
        ),
    )

    parser.add_argument(
        "--nowag-expert-path",
        default=ServerArgs.nowag_expert_path,
        help=(
            "Directory produced by an expert-only NoWAG quantizer. The original "
            "--model path continues to provide all non-routed-expert weights."
        ),
    )

    moe_cache_group = parser.add_mutually_exclusive_group()
    moe_cache_group.add_argument(
        "--moe-cache-size",
        type=int,
        default=ServerArgs.moe_cache_size,
        help="A fixed number of MoE expert slots on GPU, for experiments and debugging that "
        "need a fixed cache geometry: the shared runtime never lends it more. Serve with "
        "--moe-cache-auto, which sizes the slots last and borrows idle runtime memory.",
    )
    moe_cache_group.add_argument(
        "--moe-cache-rate",
        type=_parse_moe_cache_rate,
        default=ServerArgs.moe_cache_rate,
        help="The fraction of all MoE experts to keep in GPU cache.",
    )
    moe_cache_group.add_argument(
        "--moe-cache-auto",
        action="store_true",
        default=ServerArgs.moe_cache_auto,
        help="Size expert slots automatically and let them borrow idle GPU cache memory.",
    )

    parser.add_argument(
        "--moe-cache-policy",
        default=ServerArgs.moe_cache_policy,
        choices=["lru", "lrfu"],
        help="Hybrid expert cache policy: decayed use counts (lrfu, default) or legacy recency (lru).",
    )

    parser.add_argument(
        "--moe-cpu-threads",
        type=int,
        default=ServerArgs.moe_cpu_threads,
        help=(
            "Number of CPU worker threads for --moe-backend cpu decode experts. "
            "0 = auto (physical cores)."
        ),
    )

    parser.add_argument(
        "--moe-cpu-layers",
        type=str,
        default=ServerArgs.moe_cpu_layers,
        help=(
            "Hybrid decode with --moe-backend offload: which MoE layers compute on the "
            "CPU executor instead of the GPU offload/PCIe path. Explicit id list "
            "('3,7,11'), a count ('8' = 8 layers evenly strided), or a fraction ('0.5'). "
            "Unset = all layers on GPU."
        ),
    )

    parser.add_argument(
        "--moe-hybrid-max-fetch",
        type=int,
        default=ServerArgs.moe_hybrid_max_fetch,
        help=(
            "For --moe-backend hybrid: max experts fetched over PCIe per (layer, decode "
            "step); the rest of that step's misses are computed on the CPU, overlapped. "
            "-1 (default) = auto: fetch the count the benched fetch and CPU costs say "
            "finishes soonest (needs a `br bench bw` profile, else 1). 0 = never fetch "
            "(all misses on CPU); large = behaves like plain offload. The CPU's recurring "
            "misses are copied into the cache off the critical path for the next step."
        ),
    )

    parser.add_argument(
        "--disable-moe-hybrid-prefill-cpu",
        action="store_false",
        dest="moe_hybrid_prefill_cpu",
        default=ServerArgs.moe_hybrid_prefill_cpu,
        help=(
            "For --moe-backend hybrid: copy every expert a short prefill chunk routes to "
            "over PCIe. By default the missing experts few of its rows pick are computed "
            "on the CPU beside the copy of the rest (needs the benched fetch costs; GGUF "
            "experts only for now)."
        ),
    )

    parser.add_argument(
        "--disable-moe-prefill-overlap",
        action="store_false",
        dest="moe_prefill_overlap",
        default=ServerArgs.moe_prefill_overlap,
        help=(
            "Disable overlap for prefill MoE expert copies. Ordinary streaming "
            "uses two full-layer buffers; wave batching requires overlap and admits "
            "complete layers into the shared expert pool."
        ),
    )

    parser.add_argument(
        "--enable-special-token-ckpt",
        action="store_true",
        dest="special_token_ckpt",
        default=ServerArgs.special_token_ckpt,
        help=(
            "Checkpoint decode state at special tokens (currently the tool-call opener). "
            "When a GDN-hybrid or SWA model samples its tool-call opener token, the "
            "scheduler preserves a reuse point just after it (GDN: a state snapshot "
            "donated to the prefix cache; SWA: the trailing window is kept resumable), so "
            "a client that rewrites the echoed tool call only invalidates the call body, "
            "not the turn."
        ),
    )

    parser.add_argument(
        "--moe-prefill-hit-d2d",
        action="store_true",
        dest="moe_prefill_hit_d2d",
        default=ServerArgs.moe_prefill_hit_d2d,
        help=(
            "Accepted for existing launch configurations. Prefill reuses GPU-resident "
            "experts in place and copies only misses with either setting."
        ),
    )

    parser.add_argument(
        "--shell-mode",
        action="store_true",
        help="Run the server in shell mode.",
    )

    parser.add_argument(
        "--cors-origins",
        type=str,
        default=ServerArgs.cors_origins,
        help=(
            "Comma-separated CORS allow-list for browser/webview clients "
            "(default: local Tauri/Vite dev origins). '' disables, '*' allows any."
        ),
    )

    parser.add_argument(
        "--api-key",
        action="append",
        default=None,
        metavar="KEY",
        help=(
            "Require this API key on protected routes ('Authorization: Bearer <key>' or "
            f"'x-api-key'). Repeat the flag, or comma-separate values, for several keys. "
            f"Defaults to ${API_KEY_ENV} when the flag is absent. Unset: no authentication "
            "(the loopback default); binding a non-loopback address then warns at startup."
        ),
    )

    # Parse arguments
    kwargs = parser.parse_args(args).__dict__.copy()
    if kwargs["stream_backend"] == "disk" and not kwargs["stream_layers"]:
        parser.error("--stream-backend disk requires --stream-layers > 0")
    if kwargs["stream_layers"] < 0:
        parser.error(f"--stream-layers must be >= 0, got {kwargs['stream_layers']}")
    check_gpu_count(parser, kwargs["gpu"], kwargs["tensor_parallel_size"])

    # --api-key wins over the environment; either may list several keys. The
    # flag's append list is None (absent) vs [] (given but empty -> auth off).
    api_key_flags = kwargs.pop("api_key")
    kwargs["api_keys"] = (
        normalize_keys(api_key_flags) if api_key_flags is not None else keys_from_env()
    )

    if serving:
        from bigrabbit.hardware import gpu_problem

        try:
            check_serve_ports(kwargs["server_port"], hosts=(kwargs["server_host"],))
            if problem := gpu_problem(kwargs["gpu"], kwargs["tensor_parallel_size"]):
                raise ValueError(problem)
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(f"{parser.prog}: error: {exc}") from exc

    # resolve some arguments
    run_shell |= kwargs.pop("shell_mode")
    kwargs["shell_mode"] = run_shell
    if run_shell:
        if not (kwargs["stream_layers"] and kwargs["cuda_graph_max_bs"] == 0):  # streaming needs graphs off
            kwargs["cuda_graph_max_bs"] = 1
        kwargs["max_running_req"] = 1
        kwargs["silent_output"] = True

    if kwargs["model_path"].startswith("~"):
        kwargs["model_path"] = os.path.expanduser(kwargs["model_path"])
    draft_path = kwargs.get("speculative_draft_model_path")
    # Explicitly off: a retained draft path is reported as requested, never downloaded.
    if draft_path and kwargs["speculative_num_steps"] != 0 and kwargs["speculative_method"] != "none":
        from bigrabbit.models.gguf.reader import is_gguf_path

        draft_path = os.path.expanduser(draft_path)
        if not (os.path.isdir(draft_path) or is_gguf_path(draft_path)):
            from huggingface_hub import snapshot_download

            try:
                draft_path = snapshot_download(
                    draft_path, cache_dir=kwargs["model_dir"], local_files_only=kwargs["local_files_only"],
                    allow_patterns=["config.json", "*.safetensors"],
                )
            except Exception as error:  # noqa: BLE001 -- name the flag, keep the cause
                parser.error(f"--speculative-draft-model-path {draft_path!r} not found as a local "
                             f"directory, a GGUF file or a downloadable Hugging Face model: {error}")
        kwargs["speculative_draft_model_path"] = draft_path

    if kwargs["served_model_name"] is None:
        kwargs["served_model_name"] = (
            os.path.basename(os.path.normpath(kwargs["model_path"])) or kwargs["model_path"]
        )

    # Offload-family backends (offload/cpu/hybrid) need a slot cache; if the user gave no
    # sizing flag at all, default to --moe-cache-auto so a bare `br serve <BRW MoE>` works
    # out of the box (the scheduler resolves the size from free VRAM). Explicit
    # size/rate/auto is preserved.
    from bigrabbit.moe import is_offload_moe_backend

    _no_cache_flag = (
        kwargs["moe_cache_size"] == 0
        and not kwargs["moe_cache_auto"]
        and (kwargs["moe_cache_rate"] is None or kwargs["moe_cache_rate"] == 0)
    )
    if is_offload_moe_backend(kwargs["moe_backend"]) and _no_cache_flag:
        kwargs["moe_cache_auto"] = True

    if kwargs["model_source"] == "modelscope":
        model_path = kwargs["model_path"]
        if not os.path.isdir(model_path):
            from modelscope import snapshot_download

            ignore_patterns = []
            if kwargs["use_dummy_weight"]:
                ignore_patterns = ["*.bin", "*.safetensors", "*.pt", "*.ckpt"]
            model_path = snapshot_download(model_path, ignore_patterns=ignore_patterns)
            kwargs["model_path"] = model_path
    del kwargs["model_source"]

    from bigrabbit.models.register import text_protocol
    from bigrabbit.server.segments import is_segmented
    from bigrabbit.tokenizer.tokenize import encoder_class

    protocol = text_protocol(kwargs["model_path"])
    kwargs["segmented"] = is_segmented(encoder_class(protocol))
    if kwargs["segmented"]:
        for flag in ("tool_call_parser", "reasoning_parser"):
            if kwargs[flag] not in ("auto", "off"):
                parser.error(f"--{flag.replace('_', '-')} {kwargs[flag]} does not apply: this model's "
                             "protocol reads reasoning and tool calls together")
    if kwargs["tool_call_parser"] == "auto":
        template = (load_tokenizer(kwargs["model_path"]).chat_template
                    if protocol.template_tool_call_parser else None)
        kwargs["tool_call_parser"] = protocol.tool_parser_for(template)
    if kwargs["reasoning_parser"] == "auto":
        kwargs["reasoning_parser"] = protocol.reasoning_parser
    elif kwargs["reasoning_parser"] == "off":
        kwargs["reasoning_parser"] = None

    # "auto" (or an unspecified dtype) resolves to the checkpoint's dtype. Multimodal /
    # hybrid configs (e.g. Qwen3.5-MoE) keep it under ``text_config`` and use the newer
    # ``dtype`` key rather than top-level ``torch_dtype``, so check both; default bf16.
    if (dtype_str := kwargs["dtype"]) in ("auto", None):
        from bigrabbit.utils import cached_load_hf_config

        cfg = cached_load_hf_config(kwargs["model_path"]).to_dict()
        text_cfg = cfg.get("text_config") or {}
        dtype_str = (
            cfg.get("torch_dtype") or cfg.get("dtype")
            or text_cfg.get("torch_dtype") or text_cfg.get("dtype") or "bfloat16"
        )

    DTYPE_MAP = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    kwargs["dtype"] = DTYPE_MAP[dtype_str] if isinstance(dtype_str, str) else dtype_str
    kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])
    del kwargs["tensor_parallel_size"]

    result = ServerArgs(**kwargs)
    logger = init_logger(__name__)
    logger.info(f"Parsed arguments:\n{result}")
    return result, run_shell
