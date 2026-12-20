"""Identify SafeServe segments with the serving protocol's field parser."""
from bigrabbit.tokenizer.roles import Roles


def bind_roles(plan, tokenizer, tool_call_parser, reasoning_parser="auto"):
    if plan.policies.active:
        return Roles(tokenizer, tool_call_parser, reasoning_parser=reasoning_parser)
    if any(p.spec.scope == "tool" for p in plan.probes):
        return Roles(tokenizer, None)
    return None
