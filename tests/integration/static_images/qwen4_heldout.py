"""Export frozen Qwen4 requests or replay them against a Chat Completions endpoint."""

import argparse
import json
import random
import re
from pathlib import Path

from cards import A, card, expect_words
from client import CHAT, Client, block
from qwen4_cold_ocr_cases import cold_request


WIDE_WORDS = ("PEN", "CAT", "MAP", "BOX")
TALL_WORDS = ("HAT", "CUP", "BEE", "LOG")
QUESTION = ("Read the upper right word on the first card, then the lower left word on the "
            "second card. Reply with only the two words in that order.")
MATCHED = "matched-400-map"
MATCHED_ANSWER = ("MAP", "OWL")
MATCHED_VOCABULARY = A + ("MAP",)


def illustrated(picture, prompt):
    return {"role": "user", "content": [block(CHAT, picture), block(CHAT, prompt)]}


def chat_request(messages, budget, native=False):
    body = {"messages": messages, "temperature": 0, "stream": False, "max_tokens": budget}
    if not native:
        body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
    return body


def cases(suite):
    if suite == "matched":
        body = cold_request()
        del body["model"]
        body["messages"][0]["content"][0] = block(CHAT, card(("KEY", "SUN", "OWL", "MAP")))
        yield MATCHED, body, MATCHED_ANSWER
        return
    palette = ("lavender", "wheat", "lightcyan", "mistyrose")
    wide_a = card(WIDE_WORDS, (512, 288), colors=palette)
    tall = card(TALL_WORDS, (320, 512), colors=("lightyellow", "thistle", "palegreen", "lightblue"))
    if suite == "native":
        wide_c = card(("PEN", "BOX", "CAT", "MAP"), (512, 288), colors=palette)
        for name, first, word in [("native-wide-a-tall", wide_a, "BOX"), ("native-wide-c-tall", wide_c, "MAP")]:
            body = cold_request()
            earlier, prior_reply, latest = body["messages"]
            earlier["content"][0] = block(CHAT, first)
            prior_reply["content"][0]["text"] = "PEN"
            latest["content"][0] = block(CHAT, tall)
            yield name, chat_request(body["messages"], body["max_tokens"], native=True), [word, "HAT"]
        return

    wide_b = card(("BOX", "MAP", "CAT", "PEN"), (512, 288), colors=palette)
    for name, first, second, expected in [
        ("wide-a-tall", wide_a, tall, ["CAT", "BEE"]),
        ("wide-b-tall", wide_b, tall, ["MAP", "BEE"]),
        ("tall-wide-a", tall, wide_a, ["CUP", "MAP"]),
    ]:
        messages = [illustrated(first, "Save this card for my next question."),
                    {"role": "assistant", "content": "Understood."}, illustrated(second, QUESTION)]
        yield name, chat_request(messages, 32), expected

    codes = random.Random(124).sample(range(10000, 100000), 48)
    rows = [f"PO-{i:03d},{code}" for i, code in enumerate(codes)]
    wanted = (3, 39, 8, 18, 30, 33)
    orders = ", ".join(f"PO-{i:03d}" for i in wanted)
    prompt = ("Dispatch ledger\npurchase_order,dispatch_code\n" + "\n".join(rows)
              + f"\nGive the dispatch codes for {orders}, in that order. Reply with only the six codes.")
    yield "ledger", chat_request([{"role": "user", "content": prompt}], 80), [str(codes[i]) for i in wanted]


def export(directory, suite):
    directory.mkdir(parents=True, exist_ok=True)
    expected = {}
    for name, body, answer in cases(suite):
        (directory / f"{name}.json").write_text(json.dumps(body) + "\n")
        expected[name] = answer
    (directory / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--url", help="replay previously exported requests at this server URL")
    mode.add_argument("--native-thinking", dest="suite", action="store_const", const="native", default="short",
                      help="export the original thinking-mode controls")
    mode.add_argument("--matched-400", dest="suite", action="store_const", const="matched",
                      help="export the changed word with the original prompt length")
    parser.add_argument("--case", help="run just this case, e.g. ledger for separate timings")
    args = parser.parse_args()
    if not args.url:
        export(args.directory, args.suite)
        return
    expected = json.loads((args.directory / "expected.json").read_text())
    server = Client(args.url)
    failed = False
    for name in ([args.case] if args.case else expected):
        body = json.loads((args.directory / f"{name}.json").read_text())
        response = server.post(CHAT, {**body, "model": server.model})
        row = {"case": name, "model": server.model, "expected": expected[name], "ok": False}
        if response.ok:
            data = response.json()
            choice = data["choices"][0]
            answer = choice["message"]["content"] or ""
            row.update(answer=answer, finish=choice["finish_reason"], usage=data["usage"])
            if name == "ledger":
                row["ok"] = re.findall(r"\b\d{5}\b", answer) == expected[name]
            else:
                try:
                    vocabulary = MATCHED_VOCABULARY if name == MATCHED else WIDE_WORDS + TALL_WORDS
                    expect_words(answer, *expected[name], vocabulary=vocabulary)
                    row["ok"] = True
                except AssertionError:
                    pass
        else:
            row.update(status=response.status_code, error=response.text[:600])
        print(json.dumps(row, ensure_ascii=False), flush=True)
        failed |= not row["ok"]
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
