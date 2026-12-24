from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from bigrabbit.core import get_global_ctx
from bigrabbit.layers import (
    BaseOP,
    GemmaRMSNorm,
    OPList,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from bigrabbit.layers.gated_delta import GatedDeltaNet
from bigrabbit.models.qwen_vl.vision import QwenVision, QwenVisionMixin
from bigrabbit.models.blocks import embed_input_tokens, LayerGroupState, ResidualLayerGroupCausalLM, record_draft_feature
from bigrabbit.runtime.dense import DenseStream
from bigrabbit.utils import nvtx_annotate

from .attention import Qwen3_5Attention
from .moe import Qwen3_5DenseMLP, Qwen3_5MoE

if TYPE_CHECKING:
    from bigrabbit.models.config import ModelConfig


class Qwen3_5DecoderLayer(BaseOP):
    """Pre-norm hybrid block: ``x = x + mixer(input_norm(x)); x = x + moe(post_norm(x))``,
    where the mixer is a GatedDeltaNet (linear layers) or gated attention (full layers).
    All norms are Gemma-style (1+weight)."""

    observe_input = None

    def __init__(self, config: ModelConfig, layer_id: int):
        self._layer_id = layer_id
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            g = config.linear_attention_group()
            assert g is not None
            self.linear_attn = GatedDeltaNet(
                hidden_size=config.hidden_size,
                num_k_heads=g.num_key_heads,
                num_v_heads=g.num_value_heads,
                head_k_dim=g.key_head_dim,
                head_v_dim=g.value_head_dim,
                conv_kernel_size=g.conv_kernel_dim,
                rms_norm_eps=config.rms_norm_eps,
                layer_id=layer_id,
                attn_quant=config.attn_quant,
                output_gate=g.output_gate,
            )
        else:
            self.self_attn = Qwen3_5Attention(config, layer_id)
        # Dense variants (num_experts==0, e.g. Qwen3.6-27B) use a plain SwiGLU MLP instead of
        # the routed MoE block; both expose ``forward(hidden)->hidden`` and the same key prefix.
        self.mlp = Qwen3_5MoE(config, layer_id) if config.moe_enabled else Qwen3_5DenseMLP(config)
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, hidden: torch.Tensor, residual: torch.Tensor | None):
        # Residual-stream form: fuse each residual-add into the next RMSNorm
        # (GemmaRMSNorm.forward_add_residual) so add + norm are one kernel per sublayer.
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm.forward(hidden)
        else:
            hidden, residual = self.input_layernorm.forward_add_residual(hidden, residual)
        if self.observe_input is not None:
            self.observe_input(residual)
        hidden = self.linear_attn.forward(hidden) if self._is_linear else self.self_attn.forward(hidden)
        hidden, residual = self.post_attention_layernorm.forward_add_residual(hidden, residual)
        hidden = self.mlp.forward(hidden)
        return hidden, residual


class Qwen3_5Model(BaseOP):
    _dense_stream: DenseStream | None = None  # runs layers from _dense_first on
    _dense_first = 0

    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [Qwen3_5DecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = embed_input_tokens(self.embed_tokens, input_ids, get_global_ctx().batch)
        residual: torch.Tensor | None = None
        stream, first = self._dense_stream, self._dense_first
        for i, layer in enumerate(self.layers.op_list):
            if stream is not None and i >= first:
                x, residual = stream.run(i - first, layer.forward, x, residual)
            else:
                x, residual = layer.forward(x, residual)
            record_draft_feature(layer._layer_id, x, residual)
        x, _ = self.norm.forward_add_residual(x, residual)
        return x


class Qwen3_5MoEForCausalLM(QwenVisionMixin, ResidualLayerGroupCausalLM):
    supports_draft_features = True

    def __init__(self, config: ModelConfig):
        if config.is_multimodal:
            self.visual = QwenVision(config.vision_config)
        self.model = Qwen3_5Model(config)
        if getattr(config, "lm_head_quant", "none") == "nvfp4":
            # checkpoint stores the (untied) lm_head as NVFP4: keep it native (W4A16) -- the
            # bf16 dequant of this ~1 GB matrix was the single largest decode kernel.
            from bigrabbit.kernel.triton.nvfp4_linear import Nvfp4LMHead

            assert not config.tie_word_embeddings, "NVFP4 lm_head assumes untied embeddings"
            self.lm_head = Nvfp4LMHead(
                num_embeddings=config.vocab_size, embedding_dim=config.hidden_size
            )
        else:
            self.lm_head = ParallelLMHead(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                tie_word_embeddings=config.tie_word_embeddings,
                tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            )
        super().__init__()

    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        return self.lm_head.forward(output)

    def setup_dense_stream(self, n: int, device: torch.device) -> DenseStream:
        """Stream the last ``n`` decoder layers from pinned host memory."""
        layers = self.model.layers.op_list
        first = len(layers) - n
        stream = DenseStream([layers[i].state_dict(prefix=f"model.layers.{i}")
                              for i in range(first, len(layers))], device)
        self.model._dense_stream, self.model._dense_first = stream, first
        return stream

    def finish_layer_group_prefill(
        self,
        state: LayerGroupState,
        output_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if state.next_layer != self.layer_group_num_layers:
            raise ValueError(
                "cannot finish layer-group prefill before every decoder layer ran"
            )
        hidden = state.hidden
        residual = state.residual
        if output_indices is not None:
            hidden = hidden[output_indices].contiguous()
            residual = (
                residual[output_indices].contiguous()
                if residual is not None
                else None
            )
        if residual is None:
            hidden = self.model.norm.forward(hidden)
        else:
            hidden, _ = self.model.norm.forward_add_residual(hidden, residual)
        if output_indices is None:
            return self.lm_head.forward(hidden)
        return self.lm_head.forward_selected(hidden)


__all__ = ["Qwen3_5MoEForCausalLM"]
