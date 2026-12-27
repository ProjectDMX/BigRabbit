from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from bigrabbit.core import Batch

from bigrabbit.engine.forward import ForwardInput

if TYPE_CHECKING:
    from bigrabbit.engine.engine import Engine


def _sampling_view(args, start: int, stop: int):
    return args.select(slice(start, stop))


@dataclass(frozen=True)
class LayeredGroupResult:
    """Opaque model states after one mixed resident group."""

    prefill_state: object
    decode_state: object | None
    group_complete: bool
    wave_complete: bool


@dataclass(frozen=True)
class LayeredGroupRun:
    """Opaque state ready to enter the active resident stage."""

    combined_state: object


@dataclass(frozen=True)
class _LayeredPrefillTile:
    """Allocation-free execution view of contiguous rows in one logical wave."""

    forward_input: ForwardInput
    terminal_rows: tuple[tuple[int, int], ...]
    storage: torch.Tensor | None = None


@dataclass(frozen=True)
class _LayeredGroupBuffers:
    """Reusable decode-prefix/static-prefill execution tensors for one tile."""

    decode_rows: int
    positions: torch.Tensor
    input_ids: torch.Tensor
    out_loc: torch.Tensor


@dataclass
class _TiledPrefillState:
    """Adapter-owned stage x tile cursor and opaque per-tile model states."""

    source_input: ForwardInput
    tiles: tuple[_LayeredPrefillTile, ...]
    tile_states: list[object | None]
    rider_storage: torch.Tensor | None = None
    tile_index: int = 0
    stage_start: int = 0
    restored: bool = False


def require_state_at(model, decode_state: object | None, stage: int) -> None:
    """A group continues decode rows only from their state at its first layer."""
    at = None if decode_state is None else model.layer_group_state_layer(decode_state)
    if at != stage:
        raise RuntimeError(f"decode rows' state is at layer {at}, the group starts at layer {stage}")


class LayeredExecutionAdapter:
    """Model/backend-owned execution boundary for layered scheduling."""

    _REQUIRED_MODEL_METHODS = (
        "layer_group_num_layers",
        "layer_group_state_layer",
        "layer_group_merge_states",
        "layer_group_split_state",
        "begin_layer_group_prefill",
        "advance_layer_group_prefill",
        "finish_layer_group_prefill",
    )

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @classmethod
    def create(cls, engine: Engine) -> LayeredExecutionAdapter | None:
        model = engine.model
        factory = getattr(model, "create_layered_execution_adapter", None)
        if factory is not None:
            return factory(engine)
        if not all(hasattr(model, name) for name in cls._REQUIRED_MODEL_METHODS):
            return None
        return cls(engine)

    @property
    def num_stages(self) -> int:
        return self._engine.model.layer_group_num_layers

    @property
    def uses_separate_group_inputs(self) -> bool:
        """Whether decode and prefill execute separately inside a resident group."""
        return False

    def state_stage(self, state: object) -> int:
        if isinstance(state, _TiledPrefillState):
            return state.stage_start
        return self._engine.model.layer_group_state_layer(state)

    def _begin_prefill_state(
        self,
        prefill_input: ForwardInput,
        prefill_state: object | None,
        start_stage: int,
        begin_input: ForwardInput | None = None,
    ) -> object:
        tiled = (
            prefill_state
            if isinstance(prefill_state, _TiledPrefillState)
            else None
        )
        model_state = (
            tiled.tile_states[tiled.tile_index]
            if tiled is not None
            else prefill_state
        )
        if start_stage == 0:
            if model_state is not None:
                raise RuntimeError("layered prefill tile was embedded more than once")
            if tiled is None:
                self._engine.restore_linear_states(prefill_input.batch)
            elif not tiled.restored:
                self._engine.restore_linear_states(tiled.source_input.batch)
                tiled.restored = True
            return self._engine.begin_layer_group_prefill(
                (begin_input or prefill_input).batch
            )
        if model_state is None or self._engine.model.layer_group_state_layer(
            model_state
        ) != start_stage:
            raise RuntimeError("layered prefill state is not at the active stage")
        return model_state

    def _complete_prefill_tile(
        self,
        prefill_state: object | None,
        model_state: object,
        end_stage: int,
    ) -> tuple[object, bool, bool]:
        if not isinstance(prefill_state, _TiledPrefillState):
            return model_state, True, end_stage == self.num_stages

        storage = prefill_state.tiles[prefill_state.tile_index].storage
        if storage is not None:
            self._engine.model.store_layer_group_state(model_state, storage)
        prefill_state.tile_states[prefill_state.tile_index] = model_state
        prefill_state.tile_index += 1
        group_complete = prefill_state.tile_index == len(prefill_state.tiles)
        if group_complete:
            prefill_state.tile_index = 0
            prefill_state.stage_start = end_stage
        return (
            prefill_state,
            group_complete,
            group_complete and end_stage == self.num_stages,
        )

    def prefill_state_storage(self, rows: int, raw: torch.Tensor | None = None) -> torch.Tensor:
        engine = self._engine
        if raw is not None:
            return raw.view(engine.dtype).view(rows, -1)
        # Reserve all retained rows before the first temporary segment. A tail
        # tile must not keep part of a larger tile's workspace alive.
        return torch.empty((rows, engine.model.layer_group_state_width),
                           device=engine.device, dtype=engine.dtype)

    def initialize_prefill_state(
        self,
        prefill_input: ForwardInput,
        token_budget: int,
        storage: torch.Tensor | None = None,
    ) -> object | None:
        """Freeze FIFO row tiles before the first resident group executes."""
        tiles = self.tile_prefill_input(prefill_input, token_budget, storage)
        if not tiles:
            return None
        rows = prefill_input.batch.input_ids.numel()
        return _TiledPrefillState(
            source_input=prefill_input,
            tiles=tiles,
            tile_states=[None] * len(tiles),
            rider_storage=storage[rows:] if storage is not None and len(storage) > rows else None,
        )

    def store_rider_state(self, prefill_state: object, state: object, batch: Batch) -> None:
        # A decode slice can otherwise pin the entire merged tile. Verification
        # may use fewer rows than the wave reserved.
        if isinstance(prefill_state, _TiledPrefillState) and prefill_state.rider_storage is not None:
            storage = prefill_state.rider_storage[:batch.input_ids.numel()]
            self._engine.model.store_layer_group_state(state, storage)

    @staticmethod
    def _prefill_rows(batch: Batch) -> int:
        return sum(req.extend_len for req in batch.prefill_reqs)

    def uses_prefill_tiles(
        self,
        batch: Batch,
        token_budget: int,
    ) -> bool:
        return self._prefill_rows(batch) > token_budget

    def compose_group_input(
        self,
        decode_input: ForwardInput,
        prefill_input: ForwardInput,
    ) -> ForwardInput:
        """Join two prepared views for the active resident group only.

        Allocation, output ownership and sampling stay with the two source
        views.  Only Batch fields enter group execution, so token-pool mappings
        remain borrowed from the static prefill view instead of being joined.
        Backend metadata is joined from the already-prepared path metadata.
        """
        decode_batch = decode_input.batch
        prefill_batch = prefill_input.batch
        if not decode_batch.is_decode_only or not prefill_batch.has_prefill:
            raise ValueError("layered group composition requires decode and prefill views")
        if sum(req.extend_len for req in decode_batch.reqs) != decode_batch.size:
            raise RuntimeError("layered decode requires one query row per request")
        batch = Batch(
            reqs=[*decode_batch.reqs, *prefill_batch.reqs],
            decode_size=decode_batch.size,
        )
        batch.padded_reqs = list(batch.reqs)
        batch.log_new_tokens = prefill_batch.log_new_tokens
        batch.log_cached_tokens = prefill_batch.log_cached_tokens
        batch.prompt_admissions = list(prefill_batch.prompt_admissions)
        if decode_batch.out_loc is None or prefill_batch.out_loc is None:
            raise RuntimeError("layered group source is missing output locations")
        buffers = getattr(prefill_batch, "_layered_group_buffers", None)
        if (
            not isinstance(buffers, _LayeredGroupBuffers)
            or buffers.decode_rows != decode_batch.size
        ):
            decode_rows = decode_batch.size

            def allocate_join(
                decode_tensor: torch.Tensor,
                prefill_tensor: torch.Tensor,
            ) -> torch.Tensor:
                if decode_tensor.shape[1:] != prefill_tensor.shape[1:]:
                    raise RuntimeError(
                        "layered decode and prefill tensors have different shapes"
                    )
                if (
                    decode_tensor.dtype != prefill_tensor.dtype
                    or decode_tensor.device != prefill_tensor.device
                ):
                    raise RuntimeError(
                        "layered decode and prefill tensors have different storage"
                    )
                result = torch.empty(
                    (
                        decode_tensor.shape[0] + prefill_tensor.shape[0],
                        *decode_tensor.shape[1:],
                    ),
                    dtype=decode_tensor.dtype,
                    device=decode_tensor.device,
                )
                result[decode_rows:].copy_(prefill_tensor)
                return result

            buffers = _LayeredGroupBuffers(
                decode_rows=decode_rows,
                positions=allocate_join(
                    decode_batch.positions,
                    prefill_batch.positions,
                ),
                input_ids=allocate_join(
                    decode_batch.input_ids,
                    prefill_batch.input_ids,
                ),
                out_loc=allocate_join(
                    decode_batch.out_loc,
                    prefill_batch.out_loc,
                ),
            )
            prefill_batch._layered_group_buffers = buffers

        decode_rows = buffers.decode_rows
        buffers.positions[:decode_rows].copy_(decode_batch.positions)
        buffers.input_ids[:decode_rows].copy_(decode_batch.input_ids)
        buffers.out_loc[:decode_rows].copy_(decode_batch.out_loc)
        batch.positions = buffers.positions
        batch.out_loc = buffers.out_loc
        batch.input_ids = buffers.input_ids
        batch.active_table_idx = decode_batch.active_table_idx
        if decode_batch.mrope_positions is not None or prefill_batch.mrope_positions is not None:
            batch.mrope_positions = torch.cat((
                decode_batch.get_attn_positions().expand(3, -1),
                prefill_batch.get_attn_positions().expand(3, -1)), dim=1)
        if prefill_batch.mm_rows is not None:
            batch.mm_rows = prefill_batch.mm_rows + decode_rows
            batch.mm_slices = prefill_batch.mm_slices
            batch.mm_block_ends = torch.cat((buffers.positions.new_zeros(decode_rows), prefill_batch.mm_block_ends))

        decode_fla = decode_batch.fla_metadata
        prefill_fla = prefill_batch.fla_metadata
        if decode_fla is not None or prefill_fla is not None:
            from bigrabbit.attention.linear import FLAMetadata

            if not isinstance(decode_fla, FLAMetadata) or decode_fla.decode is None:
                raise RuntimeError("layered decode linear metadata is missing")
            if not isinstance(prefill_fla, FLAMetadata) or prefill_fla.prefill is None:
                raise RuntimeError("layered prefill linear metadata is missing")
            batch.fla_metadata = FLAMetadata(
                decode=decode_fla.decode,
                prefill=prefill_fla.prefill,
            )

        self._engine.attn_backend.compose_layered_metadata(
            decode_batch,
            prefill_batch,
            batch,
        )
        return ForwardInput(
            batch,
            # Sampling and token-pool IO remain source-owned and are never
            # performed through this execution-only combined view.
            decode_input.sample_args,
            prefill_input.input_tuple,
            prefill_input.write_tuple,
        )

    def capture_stable_decode_state(self, batch: Batch) -> object | None:
        if (
            self._engine.linear_state_pool is not None
            or not self._engine.graph_runner.can_use_cuda_graph(batch)
        ):
            return None
        return self._engine.attn_backend.capture_stable_decode_state(batch)

    def restore_stable_decode_state(self, batch: Batch, state: object) -> bool:
        if self._engine.linear_state_pool is not None:
            return False
        return self._engine.attn_backend.restore_stable_decode_state(batch, state)

    def current_prefill_input(
        self,
        prefill_input: ForwardInput,
        prefill_state: object | None,
    ) -> ForwardInput:
        """Return the rows executed by the wave's current physical step."""
        if not isinstance(prefill_state, _TiledPrefillState):
            return prefill_input
        return prefill_state.tiles[prefill_state.tile_index].forward_input

    def tile_prefill_input(
        self,
        prefill_input: ForwardInput,
        max_rows: int,
        storage: torch.Tensor | None = None,
    ) -> tuple[_LayeredPrefillTile, ...]:
        """Pack FIFO causal row views without allocating KV or advancing requests.

        A wave that fits ``max_rows`` returns no tiles so its existing execution
        path remains untouched.
        """
        if max_rows < 1:
            raise ValueError("layered prefill tile size must be positive")
        source = prefill_input.batch
        if source.decode_size != 0:
            raise ValueError("layered prefill tiling requires a prefill-only view")
        total_rows = int(source.input_ids.numel())
        if total_rows <= max_rows:
            return ()
        tiles: list[_LayeredPrefillTile] = []
        # Each tile view shares its request's capture list and re-records where the captures
        # inside its own rows land; the whole-wave metadata never executes.
        from bigrabbit.engine.forward import prefill_tiles

        row_start = 0
        for ranges in prefill_tiles(source.reqs, max_rows):
            tile_reqs, terminal = [], []
            rows = 0
            for index, start, end in ranges:
                req = copy(source.reqs[index])
                req.cached_len, req.device_len = start, end
                req.input_ids = req.input_ids[:end]
                tile_reqs.append(req)
                rows += end - start
                if end == source.reqs[index].device_len:
                    terminal.append((index, rows - 1))
            row_stop = row_start + rows
            batch = Batch(reqs=tile_reqs, decode_size=0)
            batch.padded_reqs = list(tile_reqs)
            batch.positions = source.positions[row_start:row_stop]
            if source.mrope_positions is not None:
                batch.mrope_positions = source.mrope_positions[:, row_start:row_stop]
            if source.mm_rows is not None:
                from .image_batch import prepare_image_rows

                prepare_image_rows(batch, batch.positions.device)
            if source.out_loc is None:
                raise RuntimeError("layered prefill source is missing output locations")
            batch.out_loc = source.out_loc[row_start:row_stop]
            batch.input_ids = source.input_ids[row_start:row_stop]
            tile_input_mapping = (
                prefill_input.input_tuple[0][row_start:row_stop],
                prefill_input.input_tuple[1][row_start:row_stop],
            )
            self._engine.prepare_execution_metadata(
                batch,
                tile_input_mapping,
                linear_cache_is_hybrid=self._engine.config.cache_type == "hybrid_radix",
                layered_prefill=True,
            )
            request_start = ranges[0][0]
            request_stop = ranges[-1][0] + 1
            request_slice = slice(request_start, request_stop)
            tiles.append(
                _LayeredPrefillTile(
                    forward_input=ForwardInput(
                        batch,
                        _sampling_view(
                            prefill_input.sample_args,
                            request_start,
                            request_stop,
                        ),
                        (
                            prefill_input.input_tuple[0][row_start:row_stop],
                            prefill_input.input_tuple[1][row_start:row_stop],
                        ),
                        (
                            prefill_input.write_tuple[0][request_slice],
                            prefill_input.write_tuple[1][request_slice],
                        ),
                    ),
                    terminal_rows=tuple(terminal),
                    storage=(storage[row_start:row_stop]
                             if storage is not None and row_stop <= len(storage) else None),
                )
            )
            row_start = row_stop
        if row_start != total_rows:
            raise RuntimeError(
                f"layered prefill tiles cover {row_start} of {total_rows} rows"
            )
        return tuple(tiles)

    def begin_group(
        self,
        group_input: ForwardInput,
        prefill_input: ForwardInput,
        prefill_state: object | None,
        decode_input: ForwardInput | None,
        start_stage: int,
        decode_state: object | None = None,
    ) -> LayeredGroupRun:
        """Start the group for the tile and the decode rows. ``decode_state`` is the decode
        rows' state at ``start_stage``, their caller's to produce; the first group creates it
        with the tile's. The group runs no layer outside itself."""
        model = self._engine.model
        model_state = self._begin_prefill_state(
            prefill_input,
            prefill_state,
            start_stage,
            group_input if decode_input is not None else None,
        )
        if start_stage == 0 or decode_input is None:
            return LayeredGroupRun(model_state)
        require_state_at(model, decode_state, start_stage)
        return LayeredGroupRun(model.layer_group_merge_states(decode_state, model_state))

    def advance_group(
        self,
        group_input: ForwardInput,
        prefill_input: ForwardInput,
        prefill_state: object | None,
        run: LayeredGroupRun,
        decode_input: ForwardInput | None,
        end_stage: int,
    ) -> LayeredGroupResult:
        combined_state = self._engine.advance_layer_group_prefill(
            group_input.batch,
            run.combined_state,
            end_stage,
        )
        decode_state = None
        tile_state = combined_state
        if decode_input is not None:
            decode_rows = sum(req.extend_len for req in group_input.batch.decode_reqs)
            decode_state, tile_state = self._engine.model.layer_group_split_state(
                combined_state,
                decode_rows,
            )
        next_state, group_complete, wave_complete = self._complete_prefill_tile(
            prefill_state,
            tile_state,
            end_stage,
        )
        return LayeredGroupResult(
            next_state,
            decode_state,
            group_complete,
            wave_complete,
        )

    def finish_decode(
        self,
        decode_input: ForwardInput,
        decode_state: object,
        resident_stage_end: int,
    ):
        if resident_stage_end < self.num_stages:
            decode_state = self._engine.advance_layer_group_decode(
                decode_input.batch,
                decode_state,
                self.num_stages,
            )
        if self._engine.mtp is not None:
            self._engine.mtp.advance(decode_input.batch,
                                     self._engine.model.layer_group_features(decode_state))
        return self._engine.finish_layer_group_prefill(
            decode_input.batch,
            decode_state,
            decode_input.sample_args,
        )

    def advance_verify(self, batch: Batch, state: object | None, end_stage: int) -> object:
        return self._engine.advance_layer_group_decode(batch, state, end_stage)

    def finish_verify(self, batch: Batch, state: object, resident_stage_end: int):
        """Complete target logits for every verification row."""
        if resident_stage_end < self.num_stages:
            state = self._engine.advance_layer_group_decode(batch, state, self.num_stages)
        return self._engine.finish_layer_group_logits(batch, state)

    @property
    def can_store_state(self) -> bool:
        return (hasattr(self._engine.model, "store_layer_group_state")
                and not self.later_state_bytes_per_token)

    @property
    def retained_bytes_per_token(self) -> int:
        """Model state and draft features that survive between layer groups."""
        return (self._engine.model.layer_group_state_width * self._engine.dtype.itemsize
                + self.later_state_bytes_per_token)

    @property
    def later_state_bytes_per_token(self) -> int:
        """Retained bytes per prefill token that appear only after the first group: the
        drafters' features, as each reports them, kept until the last layer."""
        return sum(drafter.feature_bytes_per_token for drafter in self._engine.drafters)

    def finish_prefill(
        self,
        prefill_input: ForwardInput,
        state: object,
        *,
        output_indices,
        request_indices,
    ):
        return self._engine.finish_layer_group_prefill(
            prefill_input.batch,
            state,
            prefill_input.sample_args,
            output_indices=output_indices,
            request_indices=request_indices,
        )

    def advance_draft_tiles(self, prefill_input: ForwardInput, state: object):
        """Yield each tile after its last KV writer, before request lengths move on."""
        mtp = self._engine.mtp
        if mtp is None:
            return
        tiles = (zip((tile.forward_input.batch for tile in state.tiles), state.tile_states)
                 if isinstance(state, _TiledPrefillState) else [(prefill_input.batch, state)])
        for batch, tile_state in tiles:
            with self._engine.ctx.forward_batch(batch):
                self._engine.embed_images(batch)
                mtp.advance(batch, self._engine.model.layer_group_features(tile_state))
                batch.mm_embeds = None
            yield batch

    def finish_prefill_wave(
        self,
        prefill_input: ForwardInput,
        state: object,
        request_indices: list[int],
    ):
        """Finish each selected logical request exactly once at its terminal tile."""
        if not isinstance(state, _TiledPrefillState):
            rows: list[int] = []
            row = 0
            selected = set(request_indices)
            for index, req in enumerate(prefill_input.batch.prefill_reqs):
                row += req.extend_len
                if index in selected:
                    rows.append(row - 1)
            output_indices = torch.tensor(
                rows,
                dtype=torch.int32,
                device=self._engine.device,
            )
            return [
                (
                    request_indices,
                    self.finish_prefill(
                        prefill_input,
                        state,
                        output_indices=output_indices,
                        request_indices=request_indices,
                    ),
                )
            ]

        selected = set(request_indices)
        outputs = []
        for tile, tile_state in zip(
            state.tiles,
            state.tile_states,
            strict=True,
        ):
            terminal = [
                (request_index, local_row)
                for request_index, local_row in tile.terminal_rows
                if request_index in selected
            ]
            if not terminal:
                continue
            if tile_state is None:
                raise RuntimeError("layered prefill terminal tile has no model state")
            tile_requests = [request_index for request_index, _ in terminal]
            output_indices = torch.tensor(
                [local_row for _, local_row in terminal],
                dtype=torch.int32,
                device=self._engine.device,
            )
            outputs.append(
                (
                    tile_requests,
                    self._engine.finish_layer_group_prefill(
                        prefill_input.batch,
                        tile_state,
                        prefill_input.sample_args,
                        output_indices=output_indices,
                        request_indices=tile_requests,
                    ),
                )
            )
        if {index for indices, _ in outputs for index in indices} != selected:
            raise RuntimeError("layered prefill did not preserve every terminal request")
        return outputs


__all__ = [
    "LayeredExecutionAdapter",
    "LayeredGroupResult",
    "LayeredGroupRun",
]
