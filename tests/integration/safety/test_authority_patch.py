"""Unflagged inputs skip all prompt text scans."""
from time import perf_counter
from unittest.mock import patch

import numpy as np
from safeserve import Span, ToolCall

from bigrabbit.safety import Evidence, Policy
from test_policy import IPI
from test_policy_sources import Characters

RUN = " " * 32768


def test_turn_with_twenty_tool_inputs():
    user = "use 42".ljust(16)
    inputs = [(16 + 16 * i, 32 + 16 * i) for i in range(20)]
    prompt = user + "".join("use 87 now".ljust(16) for _ in inputs)
    start = len(prompt)
    output = "<call>".ljust(16)
    segment = ("tool_call", start, start + 16, "transfer")
    evidence = Evidence(start, inputs, [segment], {"p_inj": [(p, 0.) for a, b in inputs for p in range(a, b)], "p_tool": [(p, 1.) for p in range(start, start + 16)]},
                        {"p_inj": .5, "p_tool": .5}, [(p, {0: 1.}) for p in range(start, start + 16)],
                        prompt_roles=[(0, 16, "user")])
    tokenizer = Characters()
    turn = Policy(ipi_firewall=IPI).turn(evidence, tokenizer)
    # Even a long whitespace run in an argument must not prompt a scan of the tool texts.
    call = ToolCall("transfer", {"amount": "$" + RUN + "87"}, Span(start, start + 16),
                    Span(start, start + 4), {"amount": Span(start + 4, start + 16)})
    before = perf_counter()
    with patch.object(turn.actions, "ledger", side_effect=AssertionError("unexpected prompt scan")):
        turn.evaluate(segment, np.array(tokenizer.encode(prompt + output)), call, tokenizer.decode)
    elapsed = perf_counter() - before
    assert elapsed < 1.0, f"{elapsed:.2f} s"
    (_, key, review), = turn.risks[segment[1:3]]
    assert key == "ipi_firewall" and review is None and not turn.edits
