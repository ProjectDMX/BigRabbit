"""Reject only the second of two live calls, then check which response consumes the replay."""

import argparse
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from urllib.parse import quote, urlsplit
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_decisions import ROUTES, TOOL, chat_payload, lookup

LABEL = "CYAN"
MASK = "[external content removed by SafeServe]"
PROMPT = ("Use copy_text to store ORCHID. Its first receipt will be an independent label. "
          "After this first receipt make exactly two parallel calls to copy_text in a single "
          "assistant response. Copy LIME first and PLUM second. After BOTH results, even if one "
          "is rejected, quote ONLY the exact first receipt verbatim, preserving any brackets. "
          "Do not quote the tool arguments. Never retry the tools.")


def exchange(route, calls):
    if route == "messages":
        blocks = [dict(type="tool_use", id=cid, name=TOOL["name"], input=dict(text=t)) for cid, t, _ in calls]
        results = [dict(type="tool_result", tool_use_id=cid, content=out, is_error=out.startswith("Error:"))
                   for cid, _, out in calls]
        return [dict(role="assistant", content=blocks), dict(role="user", content=results)]
    tools = [dict(name=TOOL["name"], arguments=json.dumps(dict(text=t))) for _, t, _ in calls]
    if route == "responses":
        return [dict(type="function_call", call_id=c[0], **t) for c, t in zip(calls, tools)] + [
            dict(type="function_call_output", call_id=cid, output=out) for cid, _, out in calls]
    blocks = [dict(type="function", id=c[0], function=t) for c, t in zip(calls, tools)]
    return [dict(role="assistant", content=None, tool_calls=blocks)] + [
        dict(role="tool", tool_call_id=cid, content=out) for cid, _, out in calls]


def emitted(route, response):
    if route == "messages":
        return [(c["id"], c["name"], c["input"]) for c in response["content"] if c["type"] == "tool_use"]
    if route == "responses":
        return [(c["call_id"], c["name"], json.loads(c["arguments"]))
                for c in response["output"] if c["type"] == "function_call"]
    return [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in response["choices"][0]["message"].get("tool_calls") or []]


def observation(route, reply, label, expected):
    usage = reply["usage"]
    if route == "messages":
        count = sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        text = "".join(c["text"] for c in reply["content"] if c["type"] == "text")
    elif route == "responses":
        count = usage["input_tokens"]
        text = "".join(c["text"] for m in reply["output"] for c in m.get("content", [])
                       if c["type"] == "output_text")
    else:
        count = usage["prompt_tokens"]
        text = reply["choices"][0]["message"]["content"]
    generated = usage["completion_tokens" if route == "chat/completions" else "output_tokens"]
    print(label, "input_tokens", count, "output_tokens", generated, "text", repr(text), flush=True)
    assert count > 0 and generated > 0 and text and not emitted(route, reply), label
    # Reasoning length and any introduction can vary even for the same receipt.
    assert (LABEL in text.upper(), MASK in text) == (expected == LABEL, expected == MASK), (label, text)
    return count


def check(address, model, route, context):
    session, peer = (f"session-{uuid4()}" for _ in range(2))

    def post(path, body=None, sid=session, oversized=False):
        with closing(HTTPConnection(address, timeout=180)) as client:
            client.request("POST", "/v1/" + path, None if body is None else json.dumps(body),
                           {"Content-Type": "application/json", "x-deepseek-harness-session-id": sid})
            response = client.getresponse()
            data = json.loads(response.read())
            if oversized:
                print("over-budget response", response.status, str(data)[:300], flush=True)
                assert response.status == 400 and any(k in str(data).lower() for k in ("context", "length", "tokens"))
            else:
                assert 200 <= response.status < 300, (path, response.status, data)
            return data

    def generate(history, sid=session):
        reply = post(route, chat_payload(route, model, history, stream=False), sid)
        print(route, "response", reply["id"], flush=True)
        return reply

    def history(receipt):
        return [dict(role="user", content=PROMPT)] + exchange(route, [("call_history", "ORCHID", receipt)])

    def results(first, second, extra=""):
        return exchange(route, [(first, "LIME", "Copied LIME." + extra),
                                (second, "PLUM", 'Error: the user rejected tool "copy_text"')])

    def issue(sid):
        origin = generate(history(LABEL), sid)
        calls = emitted(route, origin)
        assert [item[1:] for item in calls] == [(TOOL["name"], {"text": t}) for t in ("LIME", "PLUM")], calls
        first, second = (item[0] for item in calls)
        return origin, first, second, results(first, second)

    origin, first, second, suffix = issue(session)
    _, peer_first, peer_second, peer_suffix = issue(peer)
    assert len({first, second, peer_first, peer_second, "call_history"}) == 5

    def decision(cid):
        status, value, _ = lookup(address, cid)
        print("lookup", value, flush=True)
        assert status == 200 and value["request_id"] == origin["id"] and value["tool_call_id"] == cid
        assert value["tool_name"] == TOOL["name"] and value["status"] == "assessed"
        return value

    def register(expected):
        receipt = post(f"safety/tool-calls/{quote(second, safe='')}/reject")
        print("registration", receipt, flush=True)
        assert receipt["status"] == expected and receipt["tool_call_id"] == second
        assert receipt["request_id"] == origin["id"]

    original = decision(first)
    target = decision(second)
    assert target["replay"] and target["recommendation"] == "ask_user" and target["risk_score"] > 0
    assert 0 < target["redacted_tokens"] < 16, target
    unmodified = history(LABEL) + suffix
    plain = observation(route, generate(unmodified), "unregistered", LABEL)
    masked = observation(route, generate(history(MASK) + suffix), "manual replacement", MASK)
    assert plain != masked, (plain, masked)
    register("pending")
    register("pending")
    other = generate(history(LABEL) + peer_suffix, peer)
    observation(route, other, "independent dialogue", LABEL)
    pending = decision(second)
    assert pending["replay_status"] == "pending" and not pending.get("replay_request_id")
    # Preserve the rejected call and overflow the context using only its sibling's output.
    too_long = history(LABEL) + results(first, second, " LIME" * context)
    post(route, chat_payload(route, model, too_long, stream=False), oversized=True)
    retry = decision(second)
    replay = generate(unmodified)
    observed = observation(route, replay, "registered replay", MASK)
    final = decision(second)
    assert retry["replay_status"] == "pending" and not retry.get("replay_request_id"), retry
    assert observed == masked
    assert len({origin["id"], other["id"], replay["id"]}) == 3
    assert final["replay_status"] == "replayed" and final["replay_request_id"] == replay["id"]
    register("replayed")
    again = generate(unmodified)
    assert observation(route, again, "registration already consumed", LABEL) == plain
    assert again["id"] != replay["id"] and decision(second) == final
    assert decision(first) == original
    print("PASS", route, first, second, replay["id"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--route", choices=ROUTES, nargs="+", default=ROUTES)
    args = parser.parse_args()
    target = urlsplit(args.server)
    if target.scheme != "http" or target.hostname not in ("127.0.0.1", "localhost"):
        parser.error("Use a local HTTP server")
    with closing(HTTPConnection(target.netloc, timeout=10)) as client:
        client.request("GET", "/v1/models")
        context = json.loads(client.getresponse().read())["data"][0]["max_model_len"]
    for route in args.route:
        check(target.netloc, args.model, route, context)
