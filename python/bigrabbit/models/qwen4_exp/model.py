"""Qwen3.8-Flash-Next and Qwen4 MoE text decoder stack.

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over
the ``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and
injects its output back, and the top-level mixer collapses them once before ``lm_head``.
There is no input/post layernorm and no final ``model.norm``::

    R  = R + ple(R, batch)                 # the PLE layer only
    x, s = attn_hc.mix(R); y = (GDN | QSA)(x); R = attn_hc.combine(R, y, s)
    x, s = mlp_hc.mix(R);  y = MoE(x);        R = mlp_hc.combine(R, y, s)

Layer-group execution (layered pipeline, decode layer-range graphs) carries ``R`` and the
next layer as its opaque state; the plain forward is the same path over all layers.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from bigrabbit.core import get_global_ctx
from bigrabbit.layers import BaseOP, OPList, VocabParallelEmbedding
from bigrabbit.layers.gated_delta import GatedDeltaNet
from bigrabbit.models.qwen_vl.vision import QwenVision, QwenVisionMixin
from bigrabbit.models.blocks import embed_input_tokens, StreamLayerGroupCausalLM, StreamState
from bigrabbit.models.quant_linear import make_lm_head
from bigrabbit.models.qwen3_5_moe.moe import Fp32ExpertRouter, Qwen3_5MoE
from bigrabbit.utils import init_logger, nvtx_annotate

from .attention import Qwen4ExpAttention
from .hc import GatedResidual
from .ple import PLELayer
from .weight import has_mtp_weights

if TYPE_CHECKING:
    from bigrabbit.core import Batch
    from bigrabbit.models.config import ModelConfig

logger = init_logger(__name__)


class Qwen4ExpDecoderLayer(BaseOP):
    observe_input = None

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        self._layer_id = layer_id
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            g = config.linear_attention_group()
            self.linear_attn = GatedDeltaNet(
                hidden_size=config.hidden_size,
                num_k_heads=g.num_key_heads,
                num_v_heads=g.num_value_heads,
                head_k_dim=g.key_head_dim,
                head_v_dim=g.value_head_dim,
                conv_kernel_size=g.conv_kernel_dim,
                rms_norm_eps=config.rms_norm_eps,
                layer_id=layer_id,
                output_gate=g.output_gate,
                dense_precision=config.dense_precision,
                out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
            )
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id)
        self.mlp = Qwen3_5MoE(config, layer_id, router_type=Fp32ExpertRouter,
                              tp_sum_dtype=config.qwen4_args.moe_tp_sum_dtype)
        self.attn_hyper_connection = GatedResidual(config)
        self.mlp_hyper_connection = GatedResidual(config)
        self.ple = PLELayer(config, layer_id) if layer_id in config.qwen4_args.ple_layer_ids else None

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, R: torch.Tensor) -> torch.Tensor:
        batch = get_global_ctx().batch
        if self.ple is not None:
            R = R + self.ple.forward(R, batch)
        if self._is_linear:
            return self.residual(R, self.linear_attn.forward)
        return self.residual(R, lambda x: self.self_attn.forward(x, batch))

    def residual(self, R: torch.Tensor, attention) -> torch.Tensor:
        """The attention and MLP blocks around their hyper-connections (the MTP layer's too)."""
        x, s = self.attn_hyper_connection.mix(R)
        if self.observe_input is not None:
            self.observe_input(x)
        # The attention combine and the MLP hyper-connection's norm are one kernel.
        R, rn = self.attn_hyper_connection.combine_and_norm(
            R, attention(x), s, self.mlp_hyper_connection)
        x, s = self.mlp_hyper_connection.mix_normed(rn)
        return self.mlp_hyper_connection.combine(R, self.mlp.forward(x), s)


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig) -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size, embedding_dim=config.hidden_size
        )
        self.layers = OPList(
            [Qwen4ExpDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False)

    def embed(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        """The streams before layer 0."""
        if batch.fla_metadata is None:  # direct-op callers; the engine builds it before forward
            from bigrabbit.attention.linear import build_fla_metadata

            batch.fla_metadata = build_fla_metadata(batch, input_ids.device)
        return embed_input_tokens(self.embed_tokens, input_ids, batch).repeat(1, self.hc_count)


class Qwen4ExpForCausalLM(QwenVisionMixin, StreamLayerGroupCausalLM):
    supports_draft_features = True
    # With a native MTP drafter every forward leaves its rows' final streams on its batch.
    keeps_streams = False
    # The MTP experts quantize to NVFP4 at load whatever the target's expert format.
    mtp_expert_formats = ("nvfp4", "bf16")
    has_mtp_weights = staticmethod(has_mtp_weights)

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        if config.is_multimodal:
            self.visual = QwenVision(config.vision_config)
        self.model = Qwen4ExpModel(config)
        self.lm_head = make_lm_head(config, self.model.embed_tokens)
        super().__init__()

    def load_mtp(self, model_path: str, device: torch.device, experts_format: str):
        """The checkpoint's MTP draft layer; from now on forwards keep their final streams."""
        from .mtp import load_mtp

        self.keeps_streams = True
        return load_mtp(model_path, self._config, device, experts_format)

    def load_host_tables(self, engine_config, token_capacity: int) -> None:
        """Attach the PLE n-gram table: the pinned checkpoint bank, the checkpoint files read
        per lookup (``--host-table-backend disk``), or zeros for dummy weights.
        ``token_capacity`` bounds the tokens of one forward."""
        ple_layers = [layer.ple for layer in self.model.layers.op_list if layer.ple is not None]
        self._host_tables = dict(effective_backend=None, fallback_reason="model has no host tables")
        if not ple_layers:
            return
        from bigrabbit.layers.host_table import ZeroTable

        from .ple import derive_ngram_hash_constants

        args = self._config.qwen4_args
        if engine_config.use_dummy_weight:
            # dummy fill leaves the int64 hash buffers zero (a zero vocab size divides by zero)
            for ple in ple_layers:
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size, ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base, ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(torch.tensor(sizes, dtype=torch.int64))
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(ZeroTable(args.ngram_head_dim))
            self._host_tables["fallback_reason"] = "dummy weights carry no table"
            return
        # not the input table's device: --embedding-placement host leaves that on the CPU
        device = torch.device("cuda", torch.cuda.current_device())
        if engine_config.host_table_backend == "disk":
            self._attach_disk_tables(engine_config, ple_layers, device, token_capacity)
            return
        self._ple_table, make_table = self._pinned_ple(engine_config, device)
        for ple in ple_layers:
            ple.ple_embedding.attach_table(make_table())
        # one bank shared by every PLE layer, counted once
        self._host_tables = dict(effective_backend="pinned", fallback_reason=None,
                                 resident_value_bytes=self._ple_table.bank.tensor.nbytes)

    def _pinned_ple(self, engine_config, device):
        """The filled pinned table (owning its bank) and a factory of lookups over it."""
        from bigrabbit.layers.host_table import PinnedUVATable

        from .weight import load_ple_table

        table = load_ple_table(engine_config.model_path, self._config.qwen4_args)
        return table, lambda: PinnedUVATable(table.bank.tensor, float(table.weight_scale), device)

    def _disk_ple(self, engine_config):
        """Where the table's rows sit in the checkpoint files, and the row format to decode."""
        from .weight import ple_table_source

        source = ple_table_source(engine_config.model_path, self._config.qwen4_args)
        return source, {"row_dtype": source.row_dtype}

    def _attach_disk_tables(self, engine_config, ple_layers, device, token_capacity: int) -> None:
        from bigrabbit.kernel.row_store import (
            RowStore,
            io_uring_requested,
            reader_fallback,
            resolve_sync,
        )
        from bigrabbit.layers.disk_table import DiskRowTable

        args = self._config.qwen4_args
        source, row_format = self._disk_ple(engine_config)
        io_uring = io_uring_requested()
        sync, sync_fallback = resolve_sync(device)
        tables = []
        for ple in ple_layers:
            store = RowStore(source.paths, source.files, source.offsets, source.rows_per_shard,
                             source.row_bytes, source.row_bytes, use_io_uring=io_uring)
            # Every captured shape (decode batch, verify tokens) is one forward's tokens or fewer.
            table = DiskRowTable(store, scale=float(source.weight_scale), heads=args.num_ngram_heads,
                                 device=device, eager_token_capacity=token_capacity,
                                 graph_token_capacity=token_capacity, sync=sync, **row_format)
            ple.ple_embedding.attach_table(table)
            tables.append((ple.layer_id, table))
        self._disk_tables = tables
        reasons = reader_fallback(tables[0][1].store, io_uring)
        if sync_fallback:
            reasons.append(sync_fallback)
        self._host_tables = dict(effective_backend="disk", fallback_reason="; ".join(reasons) or None,
                                 resident_value_bytes=0)
        status = tables[0][1].status()
        logger.info_rank0(
            f"PLE table on disk: {status['value_file_bytes'] / 2**30:.1f} GiB in "
            f"{len(source.paths)} files, reader {status['reader']}, graph sync {sync}, "
            f"{status['pinned_staging_bytes'] / 2**20:.0f} MiB pinned and "
            f"{(status['device_staging_bytes'] + status['output_bytes']) / 2**20:.0f} MiB device "
            f"staging per PLE layer for {token_capacity} tokens")

    def host_table_replay(self, batch):
        """Stage the disk PLE rows one launch over captured ``batch`` looks up: every physical
        row, padding included, hashed exactly as the captured layer will (only it commits PLE
        history, so the context it reads is unchanged until it runs)."""
        tables = getattr(self, "_disk_tables", ())
        if not tables:  # pinned, dummy or no PLE layer: nothing to stage
            return nullcontext()
        from bigrabbit.layers.disk_table import replay_fill

        from .config import PLE_NGRAM_STATE
        from .ple import build_ple_metadata

        context = get_global_ctx().linear_state_pool.slot_state(PLE_NGRAM_STATE)
        fills = []
        for layer_id, table in tables:
            ple = self.model.layers.op_list[layer_id].ple
            meta = build_ple_metadata(batch, context, ple.args.ngram_boundary_token_id)
            fills.append((table, ple.ple_embedding.row_ids(meta)))
        return replay_fill(fills)

    def close_host_tables(self) -> None:
        for _, table in getattr(self, "_disk_tables", ()):
            table.close()

    def host_table_status(self) -> dict:
        tables = [dict(consumer_layer=layer, **table.status())
                  for layer, table in getattr(self, "_disk_tables", ())]
        return {**self._host_tables, "tables": tables}

    # ----- layer groups -----------------------------------------------------------------
    @property
    def layer_group_state_width(self) -> int:
        return self._config.qwen4_args.stream_width

    def draft_feature(self, streams: torch.Tensor) -> torch.Tensor:
        # The external drafter was trained on the raw completed-layer HC mean, not the final mixer.
        return streams.unflatten(-1, (self.model.hc_count, self._config.hidden_size)).mean(dim=-2)

    def begin_layer_group_prefill(self, input_ids: torch.Tensor) -> StreamState:
        return StreamState(self.model.embed(input_ids, get_global_ctx().batch))

    @staticmethod
    def layer_group_features(state: StreamState) -> torch.Tensor:
        """The final streams of a state that ran every layer: a native MTP drafter's input."""
        return state.streams

    def finish_layer_group_prefill(
        self, state: StreamState, output_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        if state.next_layer != self.layer_group_num_layers:
            raise ValueError("cannot finish layer-group prefill before every decoder layer ran")
        if self.keeps_streams:
            get_global_ctx().batch.draft_features = state.streams
        if output_indices is None:
            hidden = self.model.hyper_connection_mixer.mix(state.streams)[0]
            return self.lm_head.forward(hidden)
        hidden = self.model.hyper_connection_mixer.mix(state.streams[output_indices].contiguous())[0]
        return self.lm_head.forward_selected(hidden)


__all__ = ["Qwen4ExpDecoderLayer", "Qwen4ExpForCausalLM", "Qwen4ExpModel", "StreamState"]
