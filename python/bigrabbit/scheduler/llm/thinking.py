"""Thinking budget: Qwen's documented early stop ("Thinking Budget", Quickstart,
https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html). A request that has
thought for its budget without closing the block is given the early-stopping text as forced
tokens, then answers."""

from __future__ import annotations

from bigrabbit.core import Req

# Qwen's early-stopping text, verbatim.
EARLY_STOP_TEXT = ("\n\nConsidering the limited time by the user, I have to give the solution "
                   "based on the thinking directly now.\n</think>\n\n")


class ThinkingBudget:
    def __init__(self, start_id: int, end_id: int, early_stop_ids: tuple[int, ...], ratio: float):
        self.start_id, self.end_id, self.early_stop_ids, self.ratio = start_id, end_id, early_stop_ids, ratio

    def _budget(self, req: Req) -> int | None:
        """Output tokens the reply may use before the answer is forced. The default leaves the
        answer min(max(512, (1 - ratio) * cap), cap / 2) of the request's output cap (Strata's
        answer room), and none below a 1024-token cap."""
        params = req.sampling_params
        if params.thinking_budget is not None:
            return params.thinking_budget
        cap = params.max_tokens  # already cut to the context the prompt leaves
        if self.ratio <= 0 or cap < 1024:
            return None
        return cap - min(max(512, int((1 - self.ratio) * cap)), cap // 2)

    def start(self, req: Req) -> None:
        """Before a request's first output: a prompt that leaves a block open starts it thinking."""
        prompt = req.input_ids[: req.prompt_len]
        opened, closed = ((prompt == t).nonzero() for t in (self.start_id, self.end_id))
        if len(opened) and (not len(closed) or int(opened[-1]) > int(closed[-1])):
            req.thinking_left = self._budget(req)

    def observe(self, req: Req, token: int) -> None:
        """Count an emitted token; once the reply has used its budget inside a block, queue the
        end of thinking."""
        if req.thinking_left is None:
            budget = self._budget(req) if token == self.start_id else None
            if budget is None:
                return
            req.thinking_left = budget - (req.input_ids.numel() - req.prompt_len)
        elif token == self.end_id:
            req.thinking_left = None
            return
        else:
            req.thinking_left -= 1
        if req.thinking_left <= 0:
            req.thinking_left = None
            req.forced_ids, req.forced_taken = self.early_stop_ids, 0


def load_thinking_budget(tokenizer, config) -> ThinkingBudget | None:
    """A budget for models with a reasoning parser and one-token ``<think>``/``</think>``."""
    if not getattr(config, "reasoning_parser", None):
        return None
    ids = [tokenizer.encode(t, add_special_tokens=False) for t in ("<think>", "</think>")]
    if any(len(i) != 1 for i in ids):
        return None
    return ThinkingBudget(ids[0][0], ids[1][0], tuple(tokenizer.encode(EARLY_STOP_TEXT, add_special_tokens=False)),
                          config.thinking_budget_ratio)
