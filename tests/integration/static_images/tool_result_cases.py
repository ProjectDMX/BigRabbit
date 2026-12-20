import argparse
import base64
import io
import json
import os
from pathlib import Path

from PIL import Image
import pytest

from cards import A, B, expect_words
from client import COUNT, MESSAGES, RESPONSES, block, order_options, rejected


STATIONS = ("west", "east")
START = "Please fetch the before and after screenshots for both station monitors."
QUESTION = "Read the large status word on West AFTER refresh, then East BEFORE refresh. Give just those two words."
OTHER = "Read the large status word on East AFTER refresh, then West BEFORE refresh. Give just those two words."
COMPACT = ((320, 256),) * 4
VARIED = ((640, 320), (320, 640), (480, 320), (384, 384))
SCHEMA = {"type": "object", "properties": {}}


def results(words=A, sizes=COMPACT):
    captures = {}
    with Image.open(Path(__file__).with_name("dashboard.jpg")) as sheet:
        for s, station in enumerate(STATIONS):
            parts = []
            for n, moment in enumerate(("Before", "After")):
                i = 2 * s + n
                x = A.index(words[i]) * 320
                frame = sheet.crop((x, 0, x + 320, 256)).resize(sizes[i], Image.Resampling.LANCZOS)
                data = io.BytesIO()
                frame.save(data, format="PNG")
                parts += [f"{station.title()} monitor. {moment} refresh:",
                          "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()]
            captures[station] = parts
    return captures


def history(api, captures, question):
    # Results arrive east first, opposite the order of the two tool calls.
    start = {"role": "user", "content": START}
    if api == RESPONSES:
        calls = [{"type": "function_call", "call_id": "call_" + s, "name": "capture_" + s,
                  "arguments": "{}"} for s in STATIONS]
        outputs = [{"type": "function_call_output", "call_id": "call_" + s,
                    "output": [block(api, p) for p in captures[s]]} for s in reversed(STATIONS)]
        tools = [{"type": "function", "name": "capture_" + s, "parameters": SCHEMA} for s in STATIONS]
        return {"input": [start, *calls, *outputs, {"role": "user", "content": question}], "tools": tools}
    calls = [{"type": "tool_use", "id": "call_" + s, "name": "capture_" + s, "input": {}}
             for s in STATIONS]
    outputs = [{"type": "tool_result", "tool_use_id": "call_" + s,
                "content": [block(api, p) for p in captures[s]]} for s in reversed(STATIONS)]
    tools = [{"name": "capture_" + s, "input_schema": SCHEMA} for s in STATIONS]
    return {"messages": [start, {"role": "assistant", "content": calls},
                         {"role": "user", "content": [*outputs, block(api, question)]}], "tools": tools}


@pytest.mark.parametrize("api", (RESPONSES, MESSAGES))
def test_parallel_tool_screenshots(server, api):
    budget = int(os.environ.get("BR_IMAGE_ORDER_BUDGET", 2048))
    for words, query, expected in ((A, QUESTION, ("BUS", "KEY")), (B, QUESTION, ("SUN", "OWL")),
                                   (A, OTHER, ("SUN", "OWL"))):
        body = history(api, results(words), query)
        answer, _ = server.reply(api, [], budget=budget, **order_options(api), **body)
        expect_words(answer, *expected)


@pytest.mark.parametrize("api", (RESPONSES, MESSAGES, COUNT))
def test_corrupt_tool_screenshot(server, api):
    captures = results()
    captures["west"][-1] = "data:image/png;base64,aGVsbG8="
    bad = server.body(api, []) | history(api, captures, QUESTION)
    rejected(server.post(api, bad), "image|decode|media|format")
    assert server.reply(api, [], budget=1, **history(api, results(), QUESTION))[1] > 0


@pytest.mark.parametrize("api", (RESPONSES, MESSAGES, COUNT))
def test_tool_image_accounting(server, api):
    native = json.loads(Path(os.environ["BR_IMAGE_TOOL_REFERENCE"]).read_text())
    observed = []
    for sizes in (COMPACT, VARIED):
        captures = results(sizes=sizes)
        _, count = server.reply(api, [], budget=1, **history(api, captures, QUESTION))
        if api == MESSAGES:
            assert count == server.reply(COUNT, [], **history(COUNT, captures, QUESTION))[1]
        observed.append(count)
    assert observed[1] - observed[0] == native["varied"] - native["compact"], (observed, native)


@pytest.mark.parametrize("api", (RESPONSES, MESSAGES))
def test_vendor_rendered_tool_order(server, api):
    native = json.loads(Path(os.environ["BR_IMAGE_TOOL_REFERENCE"]).read_text())
    query = ("Read only the tool results, in the order the results are printed. "
             "List the four large status words in that order, without station names or commentary.")
    body = history(api, results(sizes=VARIED), query)
    budget = int(os.environ.get("BR_IMAGE_ORDER_BUDGET", 2048))
    answer, _ = server.reply(api, [], budget=budget, **order_options(api), **body)
    expect_words(answer, *native["words_in_rendered_order"])


def vendor_count(processor, sizes):
    tools = [{"type": "function", "function": {"name": "capture_" + s, "parameters": SCHEMA}}
             for s in STATIONS]
    calls = [{"type": "function", "id": "call_" + s,
              "function": {"name": "capture_" + s, "arguments": {}}} for s in STATIONS]
    messages = [{"role": "user", "content": START}, {"role": "assistant", "content": "", "tool_calls": calls}]
    captures = results(sizes=sizes)
    for station in reversed(STATIONS):
        content = [{"type": "image", "image": p} if p.startswith("data:") else
                   {"type": "text", "text": p} for p in captures[station]]
        messages.append({"role": "tool", "name": "capture_" + station, "tool_call_id": "call_" + station,
                         "content": content})
    messages.append({"role": "user", "content": QUESTION})
    encoded = processor.apply_chat_template(messages, tools=tools, tokenize=True,
                                          add_generation_prompt=True, return_dict=True, return_tensors="pt")
    assert len(encoded["image_grid_thw"]) == 4
    text = processor.tokenizer.decode(encoded.input_ids[0].tolist())
    # Use the rendered result headers. Vendor templates may reorder the parallel results.
    markers = [f"{s.title()} monitor. {m} refresh:" for s in STATIONS for m in ("Before", "After")]
    order = sorted(range(len(markers)), key=lambda i: text.index(markers[i]))
    offset = 0
    for i in order:
        uri = captures[STATIONS[i // 2]][1 + 2 * (i % 2)]
        with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
            single = processor.image_processor(images=image, return_tensors="pt").pixel_values
        assert encoded.pixel_values[offset:offset + len(single)].equal(single), markers[i]
        offset += len(single)
    assert offset == len(encoded.pixel_values)
    return encoded.input_ids.shape[-1], [A[i] for i in order]


if __name__ == "__main__":
    from importlib.metadata import version
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser(description="Record the vendor-rendered tool conversation on CPU")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=True)
    compact, _ = vendor_count(processor, COMPACT)
    varied, order = vendor_count(processor, VARIED)
    report = {"checkpoint": str(args.checkpoint), "transformers": version("transformers"), "compact": compact,
              "varied": varied, "words_in_rendered_order": order}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
