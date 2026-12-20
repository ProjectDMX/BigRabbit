"""Convert an HF safetensors checkpoint into a BigRabbit Weight (BRW) checkpoint.

Model-agnostic: it drives the *existing* per-model loaders once and stores their output, so
no per-model conversion code is needed.

* dense weights = exactly what ``load_weight(include_moe_experts=...)`` yields (post
  fusion/TP-shard) -> ``kind="weight"``; at load they feed ``model.load_state_dict``.
* offload experts = exactly what ``load_expert_banks(parallel=True)`` produces (post
  backend-repack pinned banks + alpha scale vectors) -> ``kind="experts_bank"`` (alphas are
  told apart at load by their reserved names, so they need no separate kind).

The output directory is a self-contained checkpoint (config + tokenizer copied), so you can
point ``--model`` straight at it; the load path auto-detects the BRW and reads it (BRW).
"""

from __future__ import annotations

import dataclasses
import glob
import importlib
import hashlib
import os
import shutil
import threading

import torch

from .brw import DEFAULT_SHARD_LIMIT, BRWWriter, layer_bank_entry_name

# Machine-readable convert progress for a supervising process (e.g. a GUI frontend parses
# these `BRCONVERT <phase> <done> <total>` stdout lines to drive its convert bar). Gated by
# BIGRABBIT_CONVERT_PROGRESS=1 so plain CLI use isn't spammed; the human tqdm bars stay on
# stderr. Phases: `dense` (indeterminate, done=total=0), `experts` (byte totals), `finalize`.
_EMIT_PROGRESS = os.environ.get("BIGRABBIT_CONVERT_PROGRESS") == "1"


def _progress(phase: str, done: int = 0, total: int = 0) -> None:
    if _EMIT_PROGRESS:
        print(f"BRCONVERT {phase} {done} {total}", flush=True)


def _source_fingerprint(model_path: str, model_config, *, device) -> str:
    """Identity of (checkpoint + quant + GPU capability), stored in the BRW index so
    it's clear what a BRW was built from. Cheap (stat only)."""
    h = hashlib.sha256()
    h.update(f"quant={getattr(model_config, 'expert_quant', None)}|".encode())
    h.update(f"arch={getattr(model_config, 'architectures', None)}|".encode())
    try:  # nvfp4 marlin/b12x layout depends on compute capability
        h.update(f"cc={torch.cuda.get_device_capability(device)}|".encode())
    except Exception:
        pass
    files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    for f in files:
        st = os.stat(f)
        h.update(f"{os.path.basename(f)}:{st.st_size}:{int(st.st_mtime)}|".encode())
    return h.hexdigest()[:16]

# Checkpoint metadata to carry over so the BRW dir is a usable checkpoint on its own.
# (Weight shards + the safetensors index are intentionally NOT copied.)
# Everything that is NOT a weight shard is metadata we carry over verbatim. A whitelist
# misses model-specific layouts (e.g. DSV4's inference/config.json + encoding/ live in
# subdirs), so we copy every non-weight file preserving its relative path instead.
_WEIGHT_SUFFIXES = (".safetensors", ".brw")  # .brw: a nested BRW, not source
_SKIP_NAMES = ("model.safetensors.index.json",)  # indexes shards the BRW replaces
# .bigrabbit_expert_cache: the legacy per-bank cache (can be tens of GB of stale .bin)
_SKIP_DIRS = (".git", ".cache", ".bigrabbit_expert_cache")


def _copy_metadata(model_path: str, out_dir: str) -> list[str]:
    """Copy all non-weight files (config, tokenizer, remote-code, nested model configs)
    preserving directory structure, so the BRW dir is a self-contained checkpoint."""
    out_abs = os.path.abspath(out_dir)
    copied = []
    for root, dirs, files in os.walk(model_path):
        dirs[:] = [d for d in dirs
                   if d not in _SKIP_DIRS and os.path.abspath(os.path.join(root, d)) != out_abs]
        for name in files:
            if name.endswith(_WEIGHT_SUFFIXES) or name in _SKIP_NAMES:
                continue
            src = os.path.join(root, name)
            rel = os.path.relpath(src, model_path)
            dst = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)
    return copied


class _ConvertSink:
    """Layer-completion sink for ``load_expert_banks(layer_sink=...)``: writes each
    completed layer's banks as their own BRW entries immediately (name
    ``f"{bank_name}#L{layer_id:05d}"``, kind ``"experts_bank"``) and releases them, so
    conversion RAM peaks at ~in-flight layers instead of the whole bank set.

    Only engaged for streamable formats -- ``ExpertBanks.streamed`` reports whether this
    actually fired; if not, the caller falls back to the materialize-and-write path
    instead. The progress bar is created lazily on the first call, so a format that never
    streams never shows one.

    ``BRWWriter`` buffers file/shard state and is not thread-safe; completion callbacks
    can fire from the loader's own reader threads, so the write+release is serialized
    under one lock (disk-bound anyway).
    """

    def __init__(self, writer: BRWWriter, desc: str = "Converting expert banks") -> None:
        self._writer = writer
        self._desc = desc
        self._bar = None
        self._lock = threading.Lock()
        self._seen: set[int] = set()
        self.bank_names: set[str] = set()
        self.n_written = 0
        self.n_bytes = 0

    def __call__(self, layer_id: int, banks: dict) -> None:
        with self._lock:
            assert layer_id not in self._seen, f"layer {layer_id} streamed to the sink twice"
            self._seen.add(layer_id)
            if self._bar is None:
                from bigrabbit.utils.progress import byte_bar

                self._bar = byte_bar(0, self._desc)  # total unknown up front (streamed)
            nbytes = 0
            for bank_name, bank in banks.items():
                self.bank_names.add(bank_name)
                self._writer.add_tensor(
                    layer_bank_entry_name(bank_name, layer_id), bank.tensor, kind="experts_bank"
                )
                nbytes += bank.nbytes
                bank.release()
                self.n_written += 1
            self.n_bytes += nbytes
            self._bar.update(nbytes)
            # Cumulative BYTES (not the bank count): the supervisor maps this against the
            # known expert-pool size for a smooth phase-budgeted bar. Total stays 0 (unknown
            # up front while streaming); the materialize path below emits a real total.
            _progress("experts", self.n_bytes, 0)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()

    @property
    def num_layers(self) -> int:
        return len(self._seen)


def convert_checkpoint(
    model_path: str,
    out_dir: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    moe_backend: str = "offload",
    shard_limit: int = DEFAULT_SHARD_LIMIT,
    device: str | None = None,
    dense_quantization: str = "auto",
    nowag_expert_path: str | None = None,
) -> dict:
    """Write ``model_path`` as a BRW checkpoint at ``out_dir``. Returns the index dict.

    Conversion runs single-process and stores the TP1 weights, so the checkpoint serves
    with tensor parallel size 1."""
    from bigrabbit.distributed import DistributedInfo, set_tp_info, try_get_tp_info
    from bigrabbit.engine.config import EngineConfig
    from bigrabbit.models.register import get_model_spec
    from bigrabbit.models.weight import load_weight
    from bigrabbit.moe.expert_banks import load_expert_banks
    from bigrabbit.quant.dense import BRW_META_KEY, resolve_dense_precision
    from .brw import is_brw_checkpoint

    if is_brw_checkpoint(model_path):
        raise SystemExit(f"{model_path} is already a BRW checkpoint")
    if model_path.endswith(".gguf"):
        raise SystemExit(f"{model_path}: a GGUF is not converted to BRW; serve it directly with "
                         f"br serve --model {model_path}")
    tp = try_get_tp_info()
    if tp is None:
        set_tp_info(rank=0, size=1)
        tp = try_get_tp_info()
    elif tp.size != 1:
        raise SystemExit(
            f"BRW conversion runs single-process and the format records no TP layout, "
            f"but TP is already set to size={tp.size}"
        )
    dev = torch.device(device or "cuda:0")
    torch.cuda.set_device(dev)
    torch.zeros(1, device=dev)  # init CUDA context (needed by nvfp4 backend pick / pinning)

    cfg = EngineConfig(model_path=model_path, tp_info=DistributedInfo(tp.rank, tp.size),
                       dtype=dtype, moe_backend=moe_backend, nowag_expert_path=nowag_expert_path)
    mc = cfg.model_config
    spec = get_model_spec(cfg.hf_config.architectures[0])
    module = importlib.import_module(spec.module)
    write_side_files = getattr(module, "brw_side_files", None)
    # A model serving host-memory tables (Engram, PLE) starts from a BRW directory only if
    # it writes them there itself: refuse before the dense and expert passes otherwise.
    if hasattr(getattr(module, spec.model_cls), "load_host_tables") and write_side_files is None:
        raise SystemExit(f"{spec.model_cls} serves host-memory tables that BRW conversion "
                         "cannot write yet; serve the original checkpoint")
    dense_precision = resolve_dense_precision(dense_quantization, model_path)
    from bigrabbit.moe.expert_banks import has_expert_weight_override

    offload = ((moe_backend == "offload" or has_expert_weight_override(mc.expert_quant))
               and getattr(mc, "is_moe", False))
    include_moe_experts = not offload

    from bigrabbit.utils.progress import byte_bar, count_bar

    writer = BRWWriter(out_dir, shard_limit=shard_limit)
    n_weight = n_bank = n_alpha = 0

    # 1) dense weights (host tensors; load straight to CPU to avoid GPU pressure)
    _progress("dense", 0, 0)  # phase start; per-tensor cumulative bytes follow (total unknown)
    dense_bytes = 0
    for name, tensor in count_bar(load_weight(model_path, torch.device("cpu"),
                                              include_moe_experts=include_moe_experts,
                                              dense_precision=dense_precision, model_config=mc),
                                  "Converting dense weights"):
        writer.add_tensor(name, tensor, kind="weight")
        n_weight += 1
        dense_bytes += tensor.numel() * tensor.element_size()
        _progress("dense", dense_bytes, 0)

    # 2) offload expert banks (post-repack) + alpha scales (slow path auto-picks parallel/serial)
    quant_format = None
    num_layers = None
    if offload:
        # Streamable formats (bf16, ds_fp4, nvfp4 on the triton backend,
        # qwen3_5 fp8/bf16-dequant) write each layer to its own BRW entry as it completes (via
        # the sink) instead of materializing the whole bank set first; the non-streamable ones
        # (nvfp4 marlin/b12x -- repack mutates the whole bank set in place after load) ignore
        # the sink. Which happened is per-provider (e.g. nvfp4's backend pick), so it's read
        # back from ExpertBanks.streamed, not guessed here.
        sink = _ConvertSink(writer)
        banks = load_expert_banks(model_path, mc, device=dev, dtype=dtype, layer_sink=sink)
        quant_format = banks.quant_format
        if banks.streamed:
            sink.close()
            num_layers = sink.num_layers  # however many distinct layers the sink actually saw
            n_bank = sink.n_written
            assert num_layers > 0, (
                "provider reported streamed=True but the sink never fired -- the BRW "
                "would silently have no expert banks"
            )
            # Formats that fold their global scales (nvfp4 marlin/b12x) stream the weight
            # banks per layer but keep the alphas as flat [L*E] GPU vectors; write those as
            # flat reserved-name entries (same kind + names the materialize branch uses, so
            # the reader's reserved-name path reconstructs them identically).
            for an in ("gate_up_alpha", "down_alpha"):
                alpha = getattr(banks, an, None)
                if alpha is not None:
                    writer.add_tensor(an, alpha, kind="experts_bank")
                    n_alpha += 1
            # Banks the model supplies whole (expert biases) never pass through the sink.
            for name in sorted(set(banks.sources) - sink.bank_names):
                writer.add_tensor(name, torch.cat(banks.sources[name], dim=0), kind="experts_bank")
                n_bank += 1
        else:
            # The on-disk format keeps one contiguous region per bank and the writer only
            # has whole-tensor add_tensor, so the per-layer sources reassemble into one
            # flat tensor (a per-bank host RAM spike during conversion).
            items = []
            for name, per_layer in banks.sources.items():
                if num_layers is None:
                    num_layers = len(per_layer)
                else:
                    assert len(per_layer) == num_layers, (name, len(per_layer), num_layers)
                items.append((name, torch.cat(per_layer, dim=0) if len(per_layer) > 1 else per_layer[0]))
            for an in ("gate_up_alpha", "down_alpha"):
                if getattr(banks, an, None) is not None:
                    items.append((an, getattr(banks, an)))
            total_bytes = sum(t.numel() * t.element_size() for _, t in items)
            bar = byte_bar(total_bytes, "Converting expert banks")
            done_bytes = 0
            _progress("experts", 0, total_bytes)
            for name, tensor in items:
                writer.add_tensor(name, tensor, kind="experts_bank")
                nbytes = tensor.numel() * tensor.element_size()
                bar.update(nbytes)
                done_bytes += nbytes
                _progress("experts", done_bytes, total_bytes)
                n_bank += name not in ("gate_up_alpha", "down_alpha")
                n_alpha += name in ("gate_up_alpha", "down_alpha")
            bar.close()

    shared = banks.shared if offload else {}
    for name, tensor in shared.items():
        writer.add_tensor(name, tensor, kind="experts_shared")
    format_state = banks.format_state if offload else None

    # 3) host-resident tables a model serves from safetensors next to the BRW (qwen4_exp's
    # PLE n-gram table): the model module's own hook, so the directory stands alone.
    side_files: list[str] = []
    if write_side_files is not None:
        _progress("side_files", 0, 0)
        side_files = write_side_files(model_path, out_dir)

    _progress("finalize")  # writing shard index + copying config/tokenizer
    copied = _copy_metadata(model_path, out_dir)

    try:
        fingerprint = _source_fingerprint(model_path, mc, device=dev)
    except Exception:
        fingerprint = None

    index = writer.finalize({
        "source_model_path": os.path.abspath(model_path),
        "fingerprint": fingerprint,
        # quant_format records the actual on-disk bank layout (e.g. nvfp4_marlin vs
        # nvfp4_b12x): the suffix is a runtime backend pick (GPU capability / env), NOT in
        # config, and the stored bytes are physically repacked into it -- so it's kept and
        # read back at load (brw.load_brw_banks). dtype/moe_backend were dropped: each
        # tensor already carries its own dtype, and nothing reads a model-level backend.
        "quant_format": quant_format,
        # The dense precision actually written (bigrabbit.quant.dense); auto reads it back.
        BRW_META_KEY: dense_precision,
        # The reader takes num_layers from the model config (copied into this
        # checkpoint); recording it here too gives load_brw_banks a cross-check that
        # the banks match the config they ship with. None for non-offload checkpoints.
        "expert_bank_num_layers": num_layers,
        "counts": {"weight": n_weight, "experts_bank": n_bank + n_alpha,
                   "experts_shared": len(shared)},
        # Format-private encoding parameters the format's BRW restore decodes (NoWAG D/B).
        "expert_format_state": dataclasses.asdict(format_state) if format_state else None,
        # Provenance only; loading never reads it.
        "source_nowag_path": os.path.abspath(nowag_expert_path) if nowag_expert_path else None,
        "copied_metadata": copied,
        "side_files": side_files,
    })
    return index


__all__ = ["convert_checkpoint"]
