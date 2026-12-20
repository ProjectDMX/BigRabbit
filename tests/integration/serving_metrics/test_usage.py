"""Final HTTP usage on every generation protocol, with and without --enable-cache-report."""

import uuid

import pytest

from wire import CHAT, COMPLETIONS, PROTOCOLS, RESPONSES, body, by_id, call, check_record, document, drain, \
    end_cursor, new_records


def check_usage(api, usage, record, enabled):
    """monitoring.md "Cache hits in response usage" table."""
    p, c, o = record["prompt_tokens"], record["cached_prompt_tokens"], record["completion_tokens"]
    if api in (CHAT, COMPLETIONS):
        assert usage["prompt_tokens"] == p and usage["completion_tokens"] == o, (usage, record)
        if enabled:
            assert usage["prompt_tokens_details"]["cached_tokens"] == c, (usage, record)
        else:
            assert "prompt_tokens_details" not in usage, usage
    elif api == RESPONSES:
        assert usage["input_tokens"] == p and usage["output_tokens"] == o, (usage, record)
        assert usage["input_tokens_details"]["cached_tokens"] == (c if enabled else 0), (usage, record)
    else:
        assert usage["output_tokens"] == o, (usage, record)
        if enabled:
            # Messages reports uncached input and cache reads separately.
            assert usage["input_tokens"] == p - c and usage["cache_read_input_tokens"] == c, (usage, record)
        else:
            assert usage["input_tokens"] == p and "cache_read_input_tokens" not in usage, (usage, record)


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
@pytest.mark.parametrize("api", PROTOCOLS)
@pytest.mark.parametrize("server", ["report", "plain", "monitor", "active"], indirect=True)
def test_usage_matches_request_record(server, api, stream):
    base = server.url
    drain(base)
    cursor = end_cursor(base)
    text = document(uuid.uuid4().hex[:8], 40) + "\nReply with one word."
    replies = [call(base, api, body(api, server.model, text, 8, stream)) for _ in range(2)]
    drain(base)
    records = by_id(new_records(base, cursor)[0])
    for reply in replies:
        assert reply.status == 200 and reply.error is None and reply.usage, reply
        # monitoring.md /v1/requests id: "The id of the response body" (chatcmpl-, cmpl-, msg_, resp_).
        assert reply.id.startswith({"chat/completions": "chatcmpl-", "completions": "cmpl-",
                                    "responses": "resp_", "messages": "msg_"}[api]), reply.id
        record = records[reply.id]
        assert record["stream"] is stream and record["outcome"] == "successful", record
        check_usage(api, reply.usage, record, server.report)
        check_record(record, reply)
    # The repeat reuses the first request's prefix, so the cached split is exercised with a nonzero hit.
    assert records[replies[1].id]["cached_prompt_tokens"] > 0, records
