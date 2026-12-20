from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
from bigrabbit.layers import BaseOP


class BaseLLMModel(ABC, BaseOP):
    supports_draft_features = False
    observation_layers = ()

    def set_embedding_placement(self, placement: str | None) -> tuple[str, tuple[str, ...]]:
        """Configure the input component; return the placement (``None``: host when the
        embedding supports it, else gpu) and the weights that must load on the host."""
        if placement == "gpu":
            return "gpu", ()
        from bigrabbit.layers import VocabParallelEmbedding
        from bigrabbit.layers.ggml_linear import GgmlEmbedding

        embedding = getattr(getattr(self, "model", None), "embed_tokens", None)
        ordinary = type(embedding) is GgmlEmbedding or (
            type(embedding) is VocabParallelEmbedding and embedding.weight.dtype == torch.bfloat16)
        tied = getattr(getattr(self, "lm_head", None), "tied_embedding", None) is not None
        if placement is None and not (ordinary and not tied):
            return "gpu", ()
        if not ordinary:
            raise ValueError("host embedding placement requires an ordinary BF16 or a GGUF token embedding")
        if tied:
            raise ValueError("host embedding placement does not support a tied output head")
        embedding.set_placement("host")
        return "host", ("model.embed_tokens.weight",)

    def host_table_replay(self, batch):
        """Context around one graph launch over captured ``batch`` that stages the disk
        table rows it looks up."""
        return nullcontext()

    def prefill_history_bytes(self, max_len: int) -> int:
        """Prefill workspace that grows with the chunk's history (up to ``max_len`` tokens)
        beyond what a probe without history measures."""
        return 0

    @abstractmethod
    def forward(self) -> torch.Tensor: ...


def embed_input_tokens(embedding, input_ids, batch):
    """Embed the token ids and replace the active image rows of this forward."""
    hidden = embedding.forward(input_ids)
    if batch.mm_embeds is not None:
        hidden.index_copy_(0, batch.mm_rows, batch.mm_embeds.to(hidden.dtype))
    return hidden


def record_draft_feature(layer_id, hidden, residual):
    from bigrabbit.core import get_global_ctx

    context = get_global_ctx().draft_context
    if context is not None:
        context.record(layer_id, hidden, residual)


@dataclass
class LayerGroupState:
    hidden: torch.Tensor
    residual: torch.Tensor | None
    next_layer: int = 0
    # DFlash context inputs recorded at target layers, until the last layer projects them.
    draft_features: dict[int, torch.Tensor] = field(default_factory=dict)


class DecoderModel(BaseLLMModel):
    @property
    def observation_layers(self):
        return self.model.layers.op_list


class ResidualLayerGroupCausalLM(DecoderModel):
    """Explicit opt-in for the common hidden/residual decoder-layer interface."""

    @property
    def layer_group_state_width(self) -> int:
        return 2 * self.model.embed_tokens.weight.shape[-1]

    @property
    def layer_group_num_layers(self) -> int:
        return len(self.model.layers.op_list)

    def begin_layer_group_prefill(self, input_ids: torch.Tensor) -> LayerGroupState:
        from bigrabbit.core import get_global_ctx

        return LayerGroupState(
            hidden=embed_input_tokens(self.model.embed_tokens, input_ids, get_global_ctx().batch),
            residual=None,
        )

    @staticmethod
    def layer_group_state_layer(state: LayerGroupState) -> int:
        return state.next_layer

    @staticmethod
    def layer_group_merge_states(
        decode: LayerGroupState,
        prefill: LayerGroupState,
    ) -> LayerGroupState:
        if decode.next_layer != prefill.next_layer:
            raise RuntimeError("decode and prefill states are at different layers")
        if (decode.residual is None) != (prefill.residual is None):
            raise RuntimeError("decode and prefill residual states do not match")
        residual = (
            None
            if decode.residual is None
            else torch.cat((decode.residual, prefill.residual), dim=0)
        )
        return LayerGroupState(
            hidden=torch.cat((decode.hidden, prefill.hidden), dim=0),
            residual=residual,
            next_layer=decode.next_layer,
            draft_features={layer: torch.cat((value, prefill.draft_features[layer]), dim=0)
                            for layer, value in decode.draft_features.items()},
        )

    @staticmethod
    def layer_group_split_state(
        state: LayerGroupState,
        decode_rows: int,
    ) -> tuple[LayerGroupState, LayerGroupState]:
        decode_residual = prefill_residual = None
        if state.residual is not None:
            decode_residual = state.residual[:decode_rows]
            prefill_residual = state.residual[decode_rows:]
        return (
            LayerGroupState(
                state.hidden[:decode_rows],
                decode_residual,
                state.next_layer,
                {layer: value[:decode_rows] for layer, value in state.draft_features.items()},
            ),
            LayerGroupState(
                state.hidden[decode_rows:],
                prefill_residual,
                state.next_layer,
                {layer: value[decode_rows:] for layer, value in state.draft_features.items()},
            ),
        )

    def advance_layer_group_prefill(
        self,
        state: LayerGroupState,
        end_layer: int,
    ) -> LayerGroupState:
        if not state.next_layer < end_layer <= self.layer_group_num_layers:
            raise ValueError(
                f"invalid layer-group range [{state.next_layer}, {end_layer}) for "
                f"{self.layer_group_num_layers} layers"
            )
        from bigrabbit.core import get_global_ctx

        context = get_global_ctx().draft_context
        for layer_id in range(state.next_layer, end_layer):
            state.hidden, state.residual = self.model.layers.op_list[layer_id].forward(
                state.hidden, state.residual
            )
            if context is not None:
                context.record(layer_id, state.hidden, state.residual, state.draft_features)
        state.next_layer = end_layer
        if context is not None and end_layer == self.layer_group_num_layers:
            context.flush(get_global_ctx().batch, state.draft_features)
            state.draft_features = {}
        return state

    def finish_layer_group_prefill(
        self,
        state: LayerGroupState,
        output_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if state.next_layer != self.layer_group_num_layers:
            raise ValueError(
                "cannot finish layer-group prefill before every decoder layer ran"
            )
        if output_indices is None:
            hidden = self.model.norm.forward(state.hidden, state.residual)[0]
            return self.lm_head.forward(hidden)
        hidden = state.hidden[output_indices].contiguous()
        residual = (
            state.residual[output_indices].contiguous()
            if state.residual is not None
            else None
        )
        hidden = self.model.norm.forward(hidden, residual)[0]
        return self.lm_head.forward_selected(hidden)


@dataclass
class StreamState:
    """Layer-group state of a model whose residual is several streams per row: every row's
    streams and the next layer to run."""

    streams: torch.Tensor
    next_layer: int = 0
    draft_features: dict[int, torch.Tensor] = field(default_factory=dict)


class StreamLayerGroupCausalLM(DecoderModel):
    """The layer-group interface over ``StreamState`` rows (Qwen3.8-Flash-Next, GLM-5.3): each
    decoder layer maps the streams to the streams. A subclass embeds them
    (``begin_layer_group_prefill``) and reads logits off the final ones
    (``finish_layer_group_prefill``); ``forward`` runs every layer in between."""

    @property
    def layer_group_num_layers(self) -> int:
        return len(self.model.layers.op_list)

    @staticmethod
    def layer_group_state_layer(state: StreamState) -> int:
        return state.next_layer

    @staticmethod
    def store_layer_group_state(state: StreamState, storage: torch.Tensor) -> None:
        state.streams = storage.view_as(state.streams).copy_(state.streams)

    @staticmethod
    def layer_group_merge_states(decode: StreamState, prefill: StreamState) -> StreamState:
        if decode.next_layer != prefill.next_layer:
            raise RuntimeError("decode and prefill states are at different layers")
        return StreamState(torch.cat((decode.streams, prefill.streams), dim=0), decode.next_layer,
                           {layer: torch.cat((value, prefill.draft_features[layer]), dim=0)
                            for layer, value in decode.draft_features.items()})

    @staticmethod
    def layer_group_split_state(state: StreamState, decode_rows: int) -> tuple[StreamState, StreamState]:
        return (
            StreamState(state.streams[:decode_rows], state.next_layer,
                        {layer: value[:decode_rows] for layer, value in state.draft_features.items()}),
            StreamState(state.streams[decode_rows:], state.next_layer,
                        {layer: value[decode_rows:] for layer, value in state.draft_features.items()}),
        )

    def advance_layer_group_prefill(self, state: StreamState, end_layer: int) -> StreamState:
        if not state.next_layer < end_layer <= self.layer_group_num_layers:
            raise ValueError(
                f"invalid layer-group range [{state.next_layer}, {end_layer}) for "
                f"{self.layer_group_num_layers} layers"
            )
        from bigrabbit.core import get_global_ctx

        context = get_global_ctx().draft_context
        for layer_id in range(state.next_layer, end_layer):
            state.streams = self.model.layers.op_list[layer_id].forward(state.streams)
            if context is not None and layer_id in context.model.target_layer_ids:
                context.record(layer_id, self.draft_feature(state.streams), None, state.draft_features)
        state.next_layer = end_layer
        if context is not None and end_layer == self.layer_group_num_layers:
            context.flush(get_global_ctx().batch, state.draft_features)
            state.draft_features = {}
        return state

    def forward(self) -> torch.Tensor:
        from bigrabbit.core import get_global_ctx

        state = self.begin_layer_group_prefill(get_global_ctx().batch.input_ids)
        return self.finish_layer_group_prefill(
            self.advance_layer_group_prefill(state, self.layer_group_num_layers)
        )



__all__ = [
    "BaseLLMModel",
    "LayerGroupState",
    "ResidualLayerGroupCausalLM",
    "StreamLayerGroupCausalLM",
    "StreamState",
]
