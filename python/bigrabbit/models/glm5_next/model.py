"""GLM-5.3-Flash text model; its MTP layer is ``mtp.py``.

The residual is ``hc_mult`` streams per token, ``S [T, hc_mult, hidden]``, each starting as the
token embedding. Each block reads ``S`` through its mHC pre-mix and an RMSNorm, and its output,
summed across tensor-parallel ranks, goes back through the post-mix::

    x, post, comb = hc_pre(S, hc_attn_*); S = hc_post(attn(input_layernorm(x)), S, post, comb)
    x, post, comb = hc_pre(S, hc_ffn_*);  S = hc_post(mlp(post_attention_layernorm(x)), S, post, comb)

``attn`` is KDA on ``kda_layer_ids`` and MLA with its indexer elsewhere; ``mlp`` is an NVFP4 MLP
on the first ``first_k_dense_replace`` layers and the MoE block after them. The head reads
``norm(mean of the streams)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from bigrabbit.core import get_global_ctx
from bigrabbit.kernel.triton.nvfp4_linear import Nvfp4DenseColMerged, Nvfp4DenseRowParallel
from bigrabbit.layers import BaseOP, OPList, ParallelLMHead, RMSNorm, VocabParallelEmbedding
from bigrabbit.layers.kimi_delta import KimiDeltaAttention
from bigrabbit.layers.mhc import hc_post, hc_pre
from bigrabbit.models.blocks import StreamLayerGroupCausalLM, StreamState, embed_input_tokens
from bigrabbit.utils import nvtx_annotate

from .attention import GlmMlaAttention
from .weight import has_mtp_weights
from .mlp import Glm5NextMLP
from .moe import Glm5NextMoE

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig


class Glm5NextDecoderLayer(BaseOP):
    observe_input = None

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        args = config.glm5_args
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self._layer_id = layer_id
        self._hc = (eps, args.hc_eps, args.hc_sinkhorn_iters)
        if layer_id in args.kda_layer_ids:
            self.self_attn = KimiDeltaAttention(
                hidden, args.kda_num_heads, args.kda_head_dim, args.kda_conv_kernel_dim,
                args.kda_gate_lower_bound, eps, layer_id,
            )
        else:
            self.self_attn = GlmMlaAttention(
                hidden, args.num_heads, args.q_lora_rank, args.kv_lora_rank, args.qk_head_dim,
                args.v_head_dim, args.index_n_heads, args.index_head_dim, args.index_kpool, eps,
                layer_id,
            )
        if layer_id < config.first_k_dense_replace:
            width = config.intermediate_size
            self.mlp = Glm5NextMLP(
                Nvfp4DenseColMerged(hidden, [width, width]),
                Nvfp4DenseRowParallel(width, hidden),
                config.swiglu_limit,
            )
        else:
            self.mlp = Glm5NextMoE(config, layer_id)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        # The mHC mixes are BF16 in the checkpoint; fp32 here, exactly, for hc_pre's fp32 GEMM.
        mix, width = (2 + args.hc_mult) * args.hc_mult, args.hc_mult * hidden
        self.hc_attn_fn = torch.empty(mix, width, dtype=torch.float32)
        self.hc_attn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_attn_scale = torch.empty(3, dtype=torch.float32)
        self.hc_ffn_fn = torch.empty(mix, width, dtype=torch.float32)
        self.hc_ffn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_ffn_scale = torch.empty(3, dtype=torch.float32)

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        x, post, comb = hc_pre(streams, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                               *self._hc)
        if self.observe_input is not None:
            self.observe_input(x)
        x = self.self_attn.forward(self.input_layernorm.forward(x))
        streams = hc_post(x, streams, post, comb)
        x, post, comb = hc_pre(streams, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
                               *self._hc)
        x = self.mlp.forward(self.post_attention_layernorm.forward(x))
        return hc_post(x, streams, post, comb)


class Glm5NextModel(BaseOP):
    def __init__(self, config: ModelConfig) -> None:
        self.hc_mult = config.glm5_args.hc_mult
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size, embedding_dim=config.hidden_size
        )
        self.layers = OPList(
            [Glm5NextDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class Glm5NextForCausalLM(StreamLayerGroupCausalLM):
    mtp_expert_formats = ("bf16",)  # the MTP layer serves its BF16 experts as stored
    has_mtp_weights = staticmethod(has_mtp_weights)

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self._mtp = None  # the native MTP drafter once loaded: forwards then keep their head inputs
        if config.is_multimodal:
            from .vision import Glm5NextVision

            self.visual = Glm5NextVision(config.vision_config)
        self.model = Glm5NextModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size, embedding_dim=config.hidden_size
        )
        super().__init__()

    def encode(self, item):
        return self.visual.forward(item)

    def load_mtp(self, model_path: str, device: torch.device, experts_format: str):
        """The checkpoint's MTP draft layer; from now on forwards keep their head inputs."""
        from .mtp import load_mtp

        self._mtp = load_mtp(model_path, self._config, device, experts_format)
        return self._mtp

    def prepare_for_runtime(self) -> None:
        """Split each MLA layer's kv_b for absorption before the KV budget is measured."""
        for layer_id in self._config.glm5_args.mla_layer_ids:
            self.model.layers.op_list[layer_id].self_attn.prepare_for_runtime()
        if self._mtp is not None:
            self._mtp.layer.self_attn.prepare_for_runtime()
        torch.cuda.empty_cache()

    @property
    def layer_group_state_width(self) -> int:
        return self.model.hc_mult * self._config.hidden_size

    def begin_layer_group_prefill(self, input_ids: torch.Tensor) -> StreamState:
        x = embed_input_tokens(self.model.embed_tokens, input_ids, get_global_ctx().batch)
        return StreamState(x.unsqueeze(1).repeat(1, self.model.hc_mult, 1))

    def layer_group_features(self, state: StreamState) -> torch.Tensor:
        """The head inputs of a state that ran every layer: a native MTP drafter's input."""
        return self.model.norm.forward(state.streams.mean(dim=1))

    def finish_layer_group_prefill(
        self, state: StreamState, output_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        if state.next_layer != self.layer_group_num_layers:
            raise ValueError("cannot finish layer-group prefill before every decoder layer ran")
        if output_indices is None:
            hidden = self.layer_group_features(state)
            if self._mtp is not None:
                get_global_ctx().batch.draft_features = hidden
            return self.lm_head.forward(hidden)
        hidden = self.model.norm.forward(state.streams[output_indices].mean(dim=1))
        return self.lm_head.forward_selected(hidden)


__all__ = ["Glm5NextDecoderLayer", "Glm5NextForCausalLM", "Glm5NextModel"]
