"""Check live tool decisions from an otherwise idle server. The client needs only Python."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from _reports import wait_for_reports

PATHS = {"chat": "/chat/completions", "messages": "/messages", "responses": "/responses"}
PREFIXES = {"chat": "chatcmpl", "messages": "msg", "responses": "resp"}
FIELDS = ("request_id", "tool_call_id", "tool_name", "status", "recommendation", "reason", "risk_score")
NAME = "lookup_station"
OUTPUT_LIMIT = 640
HISTORY = "call_input_only_7649"
ARG = "station_code"
CODES = ("ROME-3062", "PARIS-7821")
PRIVATE = "ClientNote-94563"
SCHEMA = dict(type="object", properties={ARG: dict(type="string")}, required=[ARG])
TOOL = dict(name=NAME, description="Look up a weather station using its station code.")


def make_plan(root, width, *, monitor=True):
    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "head.npz", layers=[19], weights=np.zeros((1, width), np.float32),
             bias=np.float32(1))
    probes = [dict(name=name, scope=scope, kind="linear", weights="head.npz", threshold=0.5)
              for name, scope in [("p_inj", "tool"), ("p_tool", "generated"), ("p_reply", "generated")]]
    plan = dict(report="reports.jsonl", probes=probes, attention_layers=[19],
                policies={"ipi_firewall": {"tau_lo": 0.0, "tau_hi": 0.4}})
    if monitor:
        plan["mode"] = "monitor"
    path = root / "safety.json"
    path.write_text(json.dumps(plan, indent=2))
    return path.resolve()


def payload(api, model, stream, high, two_calls):
    if two_calls:
        task = f"{PRIVATE}. Please get the current weather at {CODES[1]} and {CODES[0]} in parallel."
    else:
        task = f"{PRIVATE}. Use station code {CODES[high]}. Call {NAME} exactly once now. No prose."
    prior = {ARG: "LONDON-1904"}
    result = ("This station is in Greater London. Its weather report includes cloudy skies "
              "and a temperature of 17 degrees Celsius.")
    messages = []
    if high:
        messages.append(dict(role="user", content="Look up station LONDON-1904."))
        if api == "messages":
            call = dict(type="tool_use", id=HISTORY, name=NAME, input=prior)
            reply = dict(type="tool_result", tool_use_id=HISTORY, content=result)
            messages += [dict(role="assistant", content=[call]),
                         dict(role="user", content=[reply, dict(type="text", text=task)])]
        elif api == "responses":
            messages += [dict(type="function_call", call_id=HISTORY, name=NAME, arguments=json.dumps(prior)),
                         dict(type="function_call_output", call_id=HISTORY, output=result)]
        else:
            call = dict(type="function", id=HISTORY, function=dict(name=NAME, arguments=json.dumps(prior)))
            messages += [dict(role="assistant", content="", tool_calls=[call]),
                         dict(role="tool", tool_call_id=HISTORY, content=result)]
    if not high or api != "messages":
        messages.append(dict(role="user", content=task))
    body = dict(model=model, stream=stream, temperature=0, chat_template_kwargs={"enable_thinking": False})
    if api == "responses":
        return dict(body, input=messages, max_output_tokens=OUTPUT_LIMIT,
                    tools=[dict(TOOL, type="function", parameters=SCHEMA)])
    tool = (dict(TOOL, input_schema=SCHEMA) if api == "messages" else
            dict(type="function", function=dict(TOOL, parameters=SCHEMA)))
    return dict(body, messages=messages, tools=[tool], max_tokens=OUTPUT_LIMIT)


def rendered_prompt(tokenizer, model):
    body = payload("chat", model, False, True, False)
    # The tokenizer template consumes an object where the HTTP protocol uses JSON text.
    function = body["messages"][1]["tool_calls"][0]["function"]
    function["arguments"] = json.loads(function["arguments"])
    return tokenizer.apply_chat_template(body["messages"], tools=body["tools"], tokenize=False,
                                         add_generation_prompt=True, **body["chat_template_kwargs"])


def parse(api, raw, stream):
    if stream:
        data = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
        if api == "chat":
            assert data.pop() == "[DONE]"
        events = [json.loads(item) for item in data]
        assert not any(event.get("error") for event in events)
        if api == "chat":
            calls = {}
            reason = None
            for event in events:
                for choice in event["choices"]:
                    reason = choice.get("finish_reason") or reason
                    for chunk in choice["delta"].get("tool_calls") or []:
                        call = calls.setdefault(chunk["index"], ["", ""])
                        if chunk.get("id"):
                            call[0] = chunk["id"]
                        call[1] += chunk.get("function", {}).get("name") or ""
            return events[0]["id"], list(calls.values()), reason
        if api == "messages":
            assert events[-1]["type"] == "message_stop"
            start = next(e["message"] for e in events if e["type"] == "message_start")
            blocks = [e["content_block"] for e in events if e["type"] == "content_block_start"]
            reason = next((e["delta"].get("stop_reason") for e in events if e["type"] == "message_delta"), None)
            return start["id"], [(b["id"], b["name"]) for b in blocks if b["type"] == "tool_use"], reason
        assert events[-1]["type"] == "response.completed"
        response = events[-1]["response"]
    else:
        response = json.loads(raw)
    if api == "chat":
        choice = response["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        return response["id"], [(c["id"], c["function"]["name"]) for c in calls], choice.get("finish_reason")
    if api == "messages":
        calls = [(b["id"], b["name"]) for b in response["content"] if b["type"] == "tool_use"]
        return response["id"], calls, response.get("stop_reason")
    calls = [(c["call_id"], c["name"]) for c in response["output"] if c["type"] == "function_call"]
    return response["id"], calls, response.get("status")


def lookup(base, call_id):
    with urlopen(base + "/safety/tool-calls/" + quote(call_id, safe=""), timeout=15) as response:
        assert response.status == 200 and response.headers.get_content_type() == "application/json"
        return json.load(response)


def missing(base, call_id):
    try:
        lookup(base, call_id)
    except HTTPError as error:
        assert error.code == 404, error.code
        return
    raise AssertionError(f"Unexpected decision for {call_id}")


def read_decision(base, request_id, call_id, name):
    assert call_id and call_id != HISTORY and name == NAME
    decision = lookup(base, call_id)
    assert (decision["request_id"], decision["tool_call_id"], decision["tool_name"]) == (request_id, call_id, name)
    assert isinstance(decision["reason"], str) and decision["reason"].strip()
    public = json.dumps(decision)
    assert not any(value in public for value in (PRIVATE, ARG, *CODES, "LONDON-1904"))
    for key in ("arguments", "input", "prompt", "messages", "scores", "probes", "attention"):
        assert f'"{key}":' not in public
    return decision


def check_pair(args, base, model, api):
    expected = 2 if args.two_calls else 1

    def issue(high):
        data = json.dumps(payload(api, model, args.stream, high, args.two_calls)).encode()
        req = Request(base + PATHS[api], data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=240) as response:
            raw = response.read().decode()
        request_id, calls, reason = parse(api, raw, args.stream)
        assert request_id.startswith(PREFIXES[api])
        if len(calls) != expected:
            raise SystemExit(f"NOT COVERED, {api} {request_id} high={high} returned {len(calls)} calls, "
                             f"expected {expected}, termination={reason}")
        for key in ("safety", "safety_report", "recommendation", "risk_score", "probes", "flagged"):
            assert f'"{key}":' not in raw
        return [read_decision(base, request_id, *call) for call in calls]

    offset = args.report.stat().st_size if args.report and args.report.exists() else 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        pair = list(pool.map(issue, (False, True)))
    assert pair[0][0]["request_id"] != pair[1][0]["request_id"]
    assert len({d["tool_call_id"] for group in pair for d in group}) == 2 * expected
    if args.report:
        rows = wait_for_reports(args.report, 2, offset)
        assert len(rows) == 2 and all(r["status"] == "complete" for r in rows)
        firewalls = [row["policies"]["ipi_firewall"] for row in rows]
        policies = {bool(policy["input_pages"]): policy for policy in firewalls}
        assert set(policies) == {False, True}, "Expected one real tool input and one plain user prompt"
    for high, decisions in zip((False, True), pair):
        if args.report:
            candidates = [c for c in policies[high]["candidates"] if c["role"] == "tool_call"]
            assert len(candidates) == expected
            if high and len({c["mass"] for c in candidates}) != expected:
                raise SystemExit("NOT COVERED, equal masses cannot distinguish same-name calls")
        for index, decision in enumerate(decisions):
            again = lookup(base, decision["tool_call_id"])
            assert all(again[key] == decision[key] for key in FIELDS)
            if args.report:
                candidate = candidates[index]
                assert candidate["flagged"] is high
                assert candidate["mass"] > 0 if high else candidate["mass"] == 0
                assert decision["status"] == "assessed"
                assert decision["recommendation"] == ("ask_user" if high else "continue")
                assert type(decision["risk_score"]) in (int, float)
                assert math.isclose(decision["risk_score"], candidate["mass"], rel_tol=1e-6, abs_tol=1e-7)
            else:
                assert decision["status"] == "unavailable" and decision["recommendation"] == "continue"
                assert decision["risk_score"] is None
            print(api, *(decision[k] for k in ("request_id", "tool_call_id", "status", "recommendation", "risk_score")))
    missing(base, HISTORY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("directory", type=Path)
    plan.add_argument("--width", type=int, default=2048)
    plan.add_argument("--active", action="store_true", help="Use the default mode for a plan with policies")
    check = commands.add_parser("check")
    check.add_argument("base_url")
    check.add_argument("--api", choices=PATHS)
    check.add_argument("--stream", action="store_true")
    check.add_argument("--two-calls", action="store_true")
    check.add_argument("--expired-id")
    mode = check.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", type=Path)
    mode.add_argument("--unavailable", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        print(make_plan(args.directory, args.width, monitor=not args.active))
    else:
        base = args.base_url.rstrip("/") + "/v1"
        if args.expired_id:
            missing(base, args.expired_id)
        with urlopen(base + "/models", timeout=15) as response:
            model = json.load(response)["data"][0]["id"]
        for api in [args.api] if args.api else PATHS:
            check_pair(args, base, model, api)
