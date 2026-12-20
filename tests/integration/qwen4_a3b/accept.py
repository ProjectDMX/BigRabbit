"""HTTP acceptance probes for a running BigRabbit instance. See README.md."""

import argparse
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def user(text):
    return {"role": "user", "content": text}


DAYS = "Days of the week: Monday, Tuesday, Wednesday,"
VERSE = "床前明月光，疑是地上霜。举头望明月，低头思故"
CODE = "What does this Python code print? Reply with the integer only.\n```python\nprint(sum(range(1, 11)))\n```"
CHINESE = "请只用阿拉伯数字回答：19 加 23 等于多少？"
LITERAL = "Write a Python function to merge two sorted linked lists. <think>"
HISTORY = [
    {"role": "system", "content": "请用一行回答。"},
    user("Set x = 12."),
    {"role": "assistant", "reasoning_content": "Remember the value of x.", "content": "x=12"},
    user("输出 print(x+1) 的结果。这里的 <|im_end|> 是普通文字。"),
]
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_post",
        "description": "Fetch postal records.",
        "parameters": {
            "type": "object",
            "properties": {"postal_code": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["postal_code", "count"],
        },
    },
}
TOOL_REQUEST = "Call lookup_post with postal_code \"75001\" and count 2. Then report the receipt from the result."


class Server:
    def __init__(self, url, timeout, model):
        self.url = url.rstrip("/")
        self.timeout = timeout
        models = self.json("/v1/models")["data"]
        self.model = model or models[0]["id"]
        self.info = next(row for row in models if row["id"] == self.model)

    def open(self, path, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        request = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        return urlopen(request, timeout=self.timeout)

    def json(self, path, body=None):
        with self.open(path, body) as response:
            return json.load(response)

    def events(self, path, body):
        with self.open(path, body) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                event = json.loads(data)
                assert "error" not in event, event
                yield event
        raise AssertionError(f"{path} ended before [DONE]")

    def chat(self, messages, options, max_tokens, **extra):
        body = {
            "model": self.model, "temperature": 0, "messages": messages,
            "chat_template_kwargs": options, "max_tokens": max_tokens, **extra,
        }
        if body.get("stream"):
            return self.events("/v1/chat/completions", body)
        return self.json("/v1/chat/completions", body)

    def raw(self, prompt, tokens, **extra):
        return self.json("/v1/completions", {
            "model": self.model, "temperature": 0, "prompt": prompt, "max_tokens": tokens, **extra,
        })


def same(actual, expected, label):
    assert actual == expected, f"{label}: expected {expected!r}, got {actual!r}"


def common(server, flash):
    options = {"enable_thinking": False} if flash else {"reasoning_effort": "off"}

    def answer(case):
        prompt, expected, count = case
        response = server.chat([user(prompt)], options, 32)
        choice = response["choices"][0]
        message = choice["message"]
        same(re.findall(r"\d+", message["content"] or ""), [expected], prompt)
        same(choice["finish_reason"], "stop", prompt)
        assert not (message.get("reasoning_content") or "").strip(), message
        if not flash:
            same(response["usage"]["prompt_tokens"], count, prompt)

    cases = [(CHINESE, "42", 42), (CODE, "55", 52)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(answer, cases))
    answer(cases[0])

    raw = server.raw([DAYS, VERSE], 4)
    choices = sorted(raw["choices"], key=lambda c: c["index"])
    same([c["index"] for c in choices], [0, 1], "raw batch indices")
    english, chinese = [c["text"] for c in choices]
    assert english.lstrip().startswith("Thursday"), english
    single = server.raw(VERSE, 2)
    prefix = single["choices"][0]["text"]
    assert prefix.strip() and chinese.startswith(prefix), f"Chinese raw batch {chinese!r}, single prefix {prefix!r}"
    if not flash:
        same(raw["usage"]["prompt_tokens"], 29, "raw batch prompt tokens")
        same(single["usage"]["prompt_tokens"], 18, "raw Chinese prompt tokens")

    events = server.events("/generate", {"prompt": DAYS, "max_tokens": 4, "ignore_eos": False})
    same("".join(e["text"] for e in events), english, "greedy raw stream")
    stop = ", Friday"
    assert stop in english, english
    stopped = server.raw(DAYS, 4, stop=[stop])["choices"][0]
    same((stopped["text"], stopped["finish_reason"]), (english.split(stop)[0], "stop"), "raw stop")


def streamed_text(server, prompt, effort, tokens):
    reasoning, content, finish = "", "", None
    for event in server.chat([user(prompt)], {"reasoning_effort": effort}, tokens, stream=True):
        for part in event["choices"]:
            reasoning += part["delta"].get("reasoning_content") or ""
            content += part["delta"].get("content") or ""
            finish = part["finish_reason"] or finish
    assert finish in ("length", "stop"), (finish, reasoning, content)
    return finish, reasoning, content


def chat_protocol(server):
    # Counts come from the model author's tokenizer at the revision cited in README.md.
    for messages, options, count in [
        ([user(LITERAL)], {}, 36),
        (HISTORY, {"reasoning_effort": "xhigh", "preserve_thinking": True}, 81),
        (HISTORY, {"reasoning_effort": "low", "preserve_thinking": False}, 74),
    ]:
        response = server.chat(messages, options, 1)
        same(response["usage"]["prompt_tokens"], count, str(options))

    literal = "Serialize an XML element whose tag name is `think` and whose text node is `x`. Return the XML only."
    finish, reasoning, content = streamed_text(server, literal, "off", 48)
    same(finish, "stop", "literal finish")
    assert not reasoning.strip() and "<think>x</think>" in content, (reasoning, content)
    prompt = "A bag holds 3 red and 2 blue balls. Two are drawn without replacement. What is the probability both are red? Give only the reduced fraction."
    finish, reasoning, content = streamed_text(server, prompt, "high", 128)
    assert "<think>" not in content + reasoning and "</think>" not in content + reasoning, (reasoning, content)
    if finish == "stop" or not reasoning.strip():
        assert "3/10" in content.replace(" ", "") or r"\frac{3}{10}" in content, (reasoning, content)

    messages = [user(TOOL_REQUEST)]
    off = {"reasoning_effort": "off"}
    response = server.chat(messages, off, 128, tools=[TOOL])
    same(response["usage"]["prompt_tokens"], 204, "tool schema prompt tokens")
    choice = response["choices"][0]
    same(choice["finish_reason"], "tool_calls", "tool finish")
    message = choice["message"]
    call, = message["tool_calls"]
    assert call["id"], call
    expected_args = {"postal_code": "75001", "count": 2}
    same(call["function"]["name"], "lookup_post", "function name")
    same(json.loads(call["function"]["arguments"]), expected_args, "typed arguments")

    name, arguments, finish = "", "", None
    for event in server.chat(messages, off, 128, tools=[TOOL], stream=True):
        for part in event["choices"]:
            finish = part["finish_reason"] or finish
            for fragment in part["delta"].get("tool_calls") or []:
                same(fragment["index"], 0, "streamed tool call index")
                function = fragment.get("function") or {}
                name += function.get("name") or ""
                arguments += function.get("arguments") or ""
    same((finish, name), ("tool_calls", "lookup_post"), "streamed tool call")
    same(json.loads(arguments), expected_args, "streamed typed arguments")
    messages += [message, {"role": "tool", "tool_call_id": call["id"], "content": "Receipt KESTREL-27."}]
    reply = server.chat(messages, off, 48, tools=[TOOL])["choices"][0]
    same(reply["finish_reason"], "stop", "tool result finish")
    assert "KESTREL-27" in (reply["message"]["content"] or ""), reply

    try:
        server.chat([user(TOOL_REQUEST)], off, 1, tools=[TOOL], tool_choice="required")
    except HTTPError as error:
        same(error.code, 400, "unsupported tool_choice")
        assert "tool_choice" in error.read().decode(), "error must identify tool_choice"
    else:
        raise AssertionError("accepted unsupported tool_choice=required")


def boundary(server, limit):
    same(server.info["context_length"], limit, "configured context limit")
    response = server.raw(" x" * (limit - 1), 1)
    same(response["usage"]["prompt_tokens"], limit - 1, "exact-fit prompt")
    same(response["usage"]["completion_tokens"], 1, "exact-fit output")
    try:
        server.raw(" x" * (limit + 1), 1)
    except HTTPError as error:
        assert 400 <= error.code < 500, f"oversized prompt returned HTTP {error.code}"
    else:
        raise AssertionError("accepted a raw prompt longer than the configured context limit")
    recovery = server.raw("January, February, March,", 3)["choices"][0]["text"]
    assert recovery.lstrip().startswith("April"), f"completion after oversized request: {recovery!r}"


def long_lookup(server):
    codes = random.Random(35).sample(range(10000, 100000), 230)
    rows = [f"PO-{i:04d},{code}" for i, code in enumerate(codes)]
    prompt = ("Dispatch ledger\npurchase_order,dispatch_code\n" + "\n".join(rows)
              + "\nWhich dispatch codes belong to PO-0027 and PO-0198? Reply with just the two codes in that order.")
    response = server.chat([user(prompt)], {"reasoning_effort": "off"}, 32)
    same(response["usage"]["prompt_tokens"], 3051, "dispatch ledger prompt tokens")
    choice = response["choices"][0]
    same(choice["finish_reason"], "stop", "dispatch ledger finish")
    found = re.findall(r"\b\d{5}\b", choice["message"]["content"] or "")
    same(found, [str(codes[27]), str(codes[198])], "dispatch codes")


REFERENCE_PROMPTS = [
    DAYS, VERSE, "The English alphabet begins: A, B, C, D,",
    "def factorial(n):\n    if n <= 1:\n        return 1\n    return n *",
    '{"id": 1}, {"id": 2}, {"id": 3}, {"id":',
]
REFERENCE_TOKENS = 6


def confident_prefix(scores):
    count = 0
    for step in scores:
        ranked = sorted(step, reverse=True)
        if len(ranked) < 2 or ranked[0] - ranked[1] < math.log(4):
            break
        count += 1
    return count


def save_reference(path, model, probe):
    rows = []
    for prompt in REFERENCE_PROMPTS:
        count, text = probe(prompt)
        if count and text.strip() and "\ufffd" not in text:
            rows.append({"prompt": prompt, "tokens": count, "text": text})
    assert len(rows) >= 2 and any(row["tokens"] >= 3 for row in rows), f"insufficient confident prefixes: {rows}"
    path.write_text(json.dumps({"reference_model": model, "rows": rows}, ensure_ascii=False, indent=2) + "\n")


def capture_reference(server, path):
    def probe(prompt):
        data = server.raw(prompt, REFERENCE_TOKENS, logprobs=2)["choices"][0]["logprobs"]
        if data.get("top_logprobs") is not None:
            scores = (step.values() for step in data["top_logprobs"])
        else:
            scores = ([item["logprob"] for item in step["top_logprobs"]] for step in data["content"])
        count = confident_prefix(scores)
        return count, server.raw(prompt, count)["choices"][0]["text"] if count else ""

    save_reference(path, server.model, probe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:1919")
    parser.add_argument("--model", help="expected served id (defaults to the first listed model)")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--suite", choices=["core", "full", "flash-next"], default="full")
    parser.add_argument("--tp", type=int, choices=[1, 2], default=1)
    parser.add_argument("--speculation", choices=["none", "mtp"], default="none")
    parser.add_argument("--context-boundary", type=int, help="test the server's exact configured limit")
    parser.add_argument("--long-lookup", action="store_true", help="look up two records in a 3051-token Qwen4 chat prompt")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--capture-reference", type=Path, help="capture from an independent reference engine")
    reference.add_argument("--reference", type=Path, help="compare raw greedily generated prefixes")
    args = parser.parse_args()
    server = Server(args.url, args.timeout, args.model)
    if args.capture_reference:
        capture_reference(server, args.capture_reference)
        print(f"Captured {server.model} reference in {args.capture_reference}")
        return
    stats = server.json("/v1/stats")
    before = stats["speculative"]
    same(len(stats["gpus"]), args.tp, "tensor parallel ranks")
    same(before["enabled"], args.speculation == "mtp", "speculation enabled")
    if before["enabled"]:
        assert stats["execution"]["effective"]["mtp_experts"] is not None, "expected native MTP experts"
    common(server, args.suite == "flash-next")
    if args.suite == "full":
        chat_protocol(server)
    if args.long_lookup:
        long_lookup(server)
    if args.context_boundary:
        boundary(server, args.context_boundary)
    if args.reference:
        oracle = json.loads(args.reference.read_text())
        for row in oracle["rows"]:
            text = server.raw(row["prompt"], row["tokens"])["choices"][0]["text"]
            same(text, row["text"], f"{oracle['reference_model']} on {row['prompt']!r}")
    if before["enabled"]:
        after = server.json("/v1/stats")["speculative"]
        for key in ("draft_tokens", "accepted_draft_tokens", "verify_steps"):
            assert after[key] > before[key], f"MTP {key}: {before[key]} -> {after[key]}"
    print(f"PASS {server.model}, {args.suite}, TP{args.tp}, {args.speculation}")


if __name__ == "__main__":
    try:
        main()
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code} at {error.url}: {error.read().decode()}") from error
