"""Layered execution adapter for DeepSeek-V4.1: DeepSeek-V4's separate decode/ragged group
inputs, budgeting the state V4.1 carries between groups."""

from __future__ import annotations

from bigrabbit.models.deepseek_v4.layered_execution import DSV4LayeredExecutionAdapter


class DSV41LayeredExecutionAdapter(DSV4LayeredExecutionAdapter):
    @property
    def retained_bytes_per_token(self) -> int:
        return self._engine.model.layer_group_retained_bytes[0] + self.later_state_bytes_per_token

    @property
    def later_state_bytes_per_token(self) -> int:
        return self._engine.model.layer_group_retained_bytes[1] + super().later_state_bytes_per_token


__all__ = ["DSV41LayeredExecutionAdapter"]
