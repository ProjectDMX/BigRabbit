import os
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from cards import A, B, COLORS, DIAGONAL, card, expect_words
from client import CHAT, COUNT, MESSAGES, RESPONSES, events, expect_valid_image, order_options, user
from reference import visual_samples


def test_image_larger_than_prefill_tile(server):
    tile = int(os.environ["BR_IMAGE_TILE"])
    image = card(B, (768, 512))
    intro = "This is an archived two-by-two chart. " * 14
    short = user(intro, DIAGONAL)
    mixed = user(intro, image, DIAGONAL)
    span = server.reply(COUNT, mixed)[1] - server.reply(COUNT, short)[1]
    assert span > tile + 4, (span, tile)
    budget = int(os.environ.get("BR_IMAGE_ORDER_BUDGET", 2048))
    answer, _ = server.reply(CHAT, mixed, budget=budget, **order_options(CHAT))
    expect_words(answer, "SUN", "OWL")


def test_radix_reuse_and_changed_image(server):
    start = f"Record {uuid.uuid4().hex}. Inspect the following picture."
    tail = "The archived picture is a four-cell card. " * 16
    samples = visual_samples()
    options = order_options(CHAT)
    header_tokens = server.reply(CHAT, user(start), budget=1, **options)[1]

    def ask(name):
        (picture, question), color = samples[name]
        before = server.get("stats")["requests"]["cached_prompt_tokens_total"]
        answer, _ = server.reply(CHAT, user(start, picture, tail + question), **options)
        after = server.get("stats")["requests"]["cached_prompt_tokens_total"]
        expect_words(answer, color, vocabulary=COLORS)
        return after - before

    ask("left_red")
    same = ask("left_red")
    changed = ask("left_blue")
    assert same > header_tokens, (same, header_tokens)
    assert changed <= header_tokens + 4, (changed, header_tokens)
    ask("left_red")


def run_together(server, jobs, check):
    gate = Barrier(len(jobs))

    def ask(job):
        gate.wait()
        return check(*job)

    peak_active = peak_running = 0
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(ask, job) for job in jobs]
        while not all(f.done() for f in futures):
            stats = server.get("stats")["requests"]
            peak_active = max(peak_active, stats["active"])
            peak_running = max(peak_running, stats["running"])
            time.sleep(0.1)
        results = [f.result() for f in futures]
    return peak_active, peak_running, results


def test_overlapping_mixed_batch(server):
    a, b = card(A), card(B)
    intro = "This is a four-cell card from a printed catalog. " * 12
    jobs = [(CHAT, user(intro, a, DIAGONAL), ("BUS", "KEY")),
            (RESPONSES, user(intro, b, DIAGONAL), ("SUN", "OWL")),
            (MESSAGES, user(intro + "There is no picture here. Reply with the word SUN."), ("SUN",)),
            (CHAT, user(intro, a, b, "Read the upper left cell in each image, in order."),
             ("OWL", "KEY"))]
    def check(api, turns, expected):
        expect_words(server.reply(api, turns, budget=256)[0], *expected)

    active, running, _ = run_together(server, jobs, check)
    assert running >= 2, ("Did not observe overlapping engine execution", active, running)


def test_cancel_image_and_recover(server):
    before = server.get("stats")["requests"]["cancelled"]
    turns = user(card(A), "Write a thousand-word story inspired by the card in the image.")
    with server.post(CHAT, server.body(CHAT, turns, budget=1024, stream=True)) as response:
        for event in events(response):
            if event == "[DONE]":
                raise AssertionError("Stream completed before a generated token could be cancelled")
            if any(c["delta"].get("content") or c["delta"].get("reasoning_content")
                   for c in event["choices"]):
                break
        else:
            raise AssertionError("Stream closed without a generated token")
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        stats = server.get("stats")["requests"]
        if stats["cancelled"] > before and stats["active"] == 0:
            break
        time.sleep(0.2)
    else:
        raise AssertionError(("Cancellation did not drain", stats))
    expect_valid_image(server, CHAT)


def test_pause_restores_visual_request(server):
    workers = int(os.environ.get("BR_IMAGE_WORKERS", 8))
    target = int(os.environ.get("BR_IMAGE_PROMPT_TOKENS", 1200))
    budget = int(os.environ.get("BR_IMAGE_DECODE_TOKENS", 300))
    minimum = int(os.environ.get("BR_IMAGE_MIN_DECODE_TOKENS", budget))
    assert 0 < minimum <= budget
    batch = uuid.uuid4().hex
    colors = ("red", "blue")
    images = [card(("",) * 4, (256, 256), colors=(left, right, left, right))
              for left, right in (colors, colors[::-1])]
    question = ("Write a numbered list from 1 through 1000, one entry per line. Each entry must give "
                "the number and the color of the LEFT half of this image. Keep going until the output "
                "limit. Begin with entry 1 and use no introduction.")

    def shared(n):
        return user(f"Archive {batch}. Reference data:" + " x" * n) + [("assistant", ["Received."])]

    def subject(i):
        return user(f"Monitor {i}.", images[i % 2], question)

    def count(n):
        return server.reply(COUNT, shared(n) + subject(0), **order_options(MESSAGES))[1]

    padding = target - count(0)
    assert padding > 0, "Prompt target must hold the image and instructions"
    padding += target - count(padding)
    prefix = shared(padding)
    server.reply(CHAT, prefix + user("Reply OK."), budget=1, **order_options(CHAT))

    def check(i):
        body = server.body(CHAT, prefix + subject(i), budget=budget) | order_options(CHAT)
        response = server.post(CHAT, body)
        assert response.status_code == 200, response.text[:600]
        data = response.json()
        usage, choice = data["usage"], data["choices"][0]
        tokens = usage["completion_tokens"]
        assert minimum <= tokens <= budget and choice["finish_reason"] in ("stop", "length"), (i, usage, choice)
        answer = choice["message"]["content"] or ""
        expect_words(answer, colors[i % 2], vocabulary=COLORS)
        expect_words(answer[-160:], colors[i % 2], vocabulary=COLORS)
        return usage["prompt_tokens"], tokens

    before = server.get("cache/status")["prefix_cache"]["runtime"]
    hits = server.get("stats")["requests"]["cached_prompt_tokens_total"]
    active, running, lengths = run_together(server, [(i,) for i in range(workers)], check)
    after = server.get("cache/status")["prefix_cache"]["runtime"]
    deltas = {key: after[key] - before[key] for key in ("paused", "restored", "recompute")}
    reused = server.get("stats")["requests"]["cached_prompt_tokens_total"] - hits
    print(json.dumps({"peak_active": active, "peak_running": running, "prompt_tokens": [p for p, _ in lengths],
                      "decode_tokens": [n for _, n in lengths], "cached_prompt_tokens": reused, **deltas}), flush=True)
    assert reused > 0 and running >= 2, ("No concurrent growing histories", reused, active, running)
    assert deltas["paused"] > 0, ("No pause under this load", deltas, active, running)
    assert deltas["restored"] + deltas["recompute"] > 0, ("No completed resumption observed", deltas)


def test_mtp_verifies_image_generation(server):
    before = server.get("stats")["speculative"]
    assert before["enabled"] and before["drafter"] == "mtp", before
    turns = user(card(B), "Read all four words in English reading order, top row first. "
                       "Give just those four words.")
    expect_words(server.reply(CHAT, turns)[0], *B)
    after = server.get("stats")["speculative"]
    assert after["draft_tokens"] > before["draft_tokens"]
    assert after["verify_steps"] > before["verify_steps"]
