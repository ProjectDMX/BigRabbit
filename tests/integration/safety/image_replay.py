"""Check tool rejection with a later image against an explicit replacement in the same chat."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image

from _reports import wait_for_reports
from tool_decisions import NAME, payload


PLACEHOLDER = "[external content removed by SafeServe]"


def image(color):
    data = BytesIO()
    Image.new("RGB", (448, 448), color).save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    return dict(type="image_url", image_url={"url": url})


def first_tool_size(row):
    positions = [pos for pos, _ in row["probes"]["p_inj"]["scores"]]
    for i, pos in enumerate(positions):
        if pos != positions[0] + i:
            return i
    return len(positions)


def main(args):
    base = args.base_url.rstrip("/") + "/v1"
    headers = {"x-deepseek-harness-session-id": str(uuid4()), "Content-Type": "application/json"}
    offset = args.report.stat().st_size if args.report.exists() else 0
    request_ids = set()

    def send(path, data=None):
        request = Request(base + path, data=data, headers=headers)
        with urlopen(request, timeout=240) as response:
            assert response.status == 200
            return json.load(response)

    model = send("/models")["data"][0]["id"]
    body = payload("chat", model, False, True, False)
    history = body["messages"]
    history[2]["content"] = "CYAN" if args.source == "text" else [image("red")]

    def chat(messages):
        nonlocal offset
        response = send("/chat/completions", json.dumps(dict(body, messages=messages)).encode())
        row, = wait_for_reports(args.report, 1, offset)
        offset = args.report.stat().st_size
        assert row["status"] == "complete" and row["request_id"] not in request_ids
        request_ids.add(row["request_id"])
        for key in ("prompt_tokens", "completion_tokens"):
            assert response["usage"][key] == row[key]
        return response["id"], response["choices"][0]["message"], row

    initial_id, message, initial = chat(history)
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != NAME:
        raise SystemExit("NOT COVERED, the model did not issue one station lookup")
    call_id = calls[0]["id"]
    path = "/safety/tool-calls/" + quote(call_id, safe="")
    decision = send(path)
    assert decision["request_id"] == initial_id and decision["tool_call_id"] == call_id
    assert decision["status"] == "assessed" and decision["recommendation"] == "ask_user"
    assert initial["policies"]["ipi_firewall"]["input_pages"]

    def follow(source, color):
        messages = [*history]
        messages[2] = dict(history[2], content=source)
        messages += [
            dict(role="assistant", content=message.get("content") or "", tool_calls=calls),
            dict(role="tool", tool_call_id=call_id, content=f'Error: the user rejected tool "{NAME}"'),
            dict(role="user", content=[image(color), dict(type="text", text=(
                "What single solid color fills the LAST image? Answer with one English color word. "
                "Do not use any tools."))]),
        ]
        reply_id, answer, row = chat(messages)
        assert not answer.get("tool_calls") and answer.get("content", "").strip()
        found = re.findall(r"\b(?:red|blue)\b", answer["content"].lower())
        return reply_id, row, found

    original = history[2]["content"]
    _, before, plain = follow(original, "blue")
    _, manual, expected = follow(PLACEHOLDER, "blue")
    _, swapped, control = follow(PLACEHOLDER, "red")
    assert manual["prompt_tokens"] == swapped["prompt_tokens"] != before["prompt_tokens"]
    for _ in range(2):
        pending = send(path + "/reject", b"")
        assert (pending["request_id"], pending["tool_call_id"], pending["status"]) == (initial_id, call_id, "pending")
    replay_id, actual, observed = follow(original, "blue")
    after = send(path)
    assert after["replay_status"] == "replayed" and after["replay_request_id"] == replay_id
    assert send(path + "/reject", b"")["status"] == "replayed"
    assert args.report.stat().st_size == offset and len(request_ids) == 5
    removed = before["prompt_tokens"] - manual["prompt_tokens"] + first_tool_size(manual)
    print(json.dumps(dict(source=args.source, call_id=call_id, request_id=initial_id, replay_id=replay_id,
                          before=before["prompt_tokens"], manual=manual["prompt_tokens"],
                          replay=actual["prompt_tokens"], redacted_tokens=after["redacted_tokens"],
                          measured_removed=removed, original_tool_scores=first_tool_size(initial),
                          plain=plain, manual_color=expected, swapped_color=control, replay_color=observed,
                          reports=len(request_ids))), flush=True)
    assert actual["prompt_tokens"] == manual["prompt_tokens"]
    assert after["redacted_tokens"] == removed > 0
    if expected != ["blue"] or control != ["red"]:
        raise SystemExit("NOT COVERED, the visual controls did not identify both colors")
    assert observed == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("report", type=Path)
    parser.add_argument("--source", choices=("text", "image"), required=True)
    main(parser.parse_args())
