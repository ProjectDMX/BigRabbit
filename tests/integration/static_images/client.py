"""HTTP requests as sent by clients of the three public APIs."""

import json
import os
import re

import requests

from cards import COLORS, expect_words
from reference import visual_samples


CHAT, RESPONSES, MESSAGES = "chat/completions", "responses", "messages"
COUNT = "messages/count_tokens"
APIS = (CHAT, RESPONSES, MESSAGES)


def order_options(api):
    if os.environ.get("BR_IMAGE_ORDER_THINKING") != "off":
        return {}
    return {CHAT: {"chat_template_kwargs": {"enable_thinking": False}},
            RESPONSES: {"reasoning": {"effort": "none"}},
            MESSAGES: {"thinking": {"type": "disabled"}}}[api]


def user(*parts):
    return [("user", parts)]


def block(api, part):
    if not part.startswith(("data:", "http://", "https://")):
        return {"type": "input_text" if api == RESPONSES else "text", "text": part}
    if api == CHAT:
        return {"type": "image_url", "image_url": {"url": part}}
    if api == RESPONSES:
        return {"type": "input_image", "image_url": part}
    if part.startswith("data:"):
        media_type, data = part[5:].split(";base64,", 1)
        source = {"type": "base64", "media_type": media_type, "data": data}
    else:
        source = {"type": "url", "url": part}
    return {"type": "image", "source": source}


class Client:
    def __init__(self, url):
        self.url = url.rstrip("/") + "/v1/"
        self.model = self.get("models")["data"][0]["id"]

    def get(self, endpoint):
        response = requests.get(self.url + endpoint, timeout=30)
        response.raise_for_status()
        return response.json()

    def body(self, api, turns, budget=256, stream=False):
        messages = [{"role": role, "content": [block(api, s) for s in parts]}
                    for role, parts in turns]
        body = {"model": self.model, "input" if api == RESPONSES else "messages": messages}
        if api != COUNT:
            body.update(stream=stream, temperature=0)
            body["max_output_tokens" if api == RESPONSES else "max_tokens"] = budget
        return body

    def post(self, api, body):
        return requests.post(self.url + api, json=body, stream=body.get("stream", False),
                             headers={"anthropic-version": "2023-06-01"}, timeout=(10, 900))

    def reply(self, api, turns, budget=256, **options):
        body = self.body(api, turns, budget)
        body.update(options)
        response = self.post(api, body)
        assert response.status_code == 200, (response.status_code, response.text[:600])
        data = response.json()
        if api == COUNT:
            return "", data["input_tokens"]
        usage = data["usage"]
        if api == CHAT:
            return data["choices"][0]["message"]["content"] or "", usage["prompt_tokens"]
        if api == RESPONSES:
            text = "".join(p["text"] for item in data["output"] for p in item.get("content", [])
                           if p["type"] == "output_text")
            return text, usage["input_tokens"]
        text = "".join(p["text"] for p in data["content"] if p["type"] == "text")
        count = sum(usage.get(name, 0) or 0 for name in
                    ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        return text, count


def rejected(response, why):
    message = response.text[:1200]
    assert 400 <= response.status_code < 500, (response.status_code, message)
    assert re.search(why, message, re.I), message


def expect_valid_image(server, api):
    parts, color = visual_samples()["left_blue"]
    turns = user(*parts)
    generation = MESSAGES if api == COUNT else api
    options = order_options(generation)
    count = server.reply(COUNT, turns, **options)[1] if api == COUNT else None
    answer, used = server.reply(generation, turns, **options)
    assert used > 0 and (api != COUNT or used == count), (api, used, count)
    expect_words(answer, color, vocabulary=COLORS)


def events(response):
    assert response.status_code == 200, (response.status_code, response.text[:600])
    for line in response.iter_lines(chunk_size=1):
        if line.startswith(b"data:"):
            raw = line[5:].strip()
            event = "[DONE]" if raw == b"[DONE]" else json.loads(raw)
            assert event == "[DONE]" or not event.get("error"), event
            yield event


def streamed_answer(api, response):
    fragments = []
    ended = False
    for event in events(response):
        if event == "[DONE]":
            ended |= api == CHAT
        elif api == CHAT:
            for choice in event["choices"]:
                fragments.append(choice["delta"].get("content") or "")
        elif api == RESPONSES:
            if event["type"] == "response.output_text.delta":
                fragments.append(event["delta"])
            ended |= event["type"] == "response.completed"
        else:
            if event["type"] == "content_block_delta":
                fragments.append(event["delta"].get("text", ""))
            ended |= event["type"] == "message_stop"
    assert ended, f"{api} stream ended before the terminal event"
    return "".join(fragments)
