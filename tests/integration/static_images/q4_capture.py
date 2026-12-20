"""Replay actual multimodal Chat request bodies through Qwen's official CPU BF16 model."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from client import CHAT, block
from reference import high_margin_prefix, history_color_samples, visual_samples


def encode_body(processor, body):
    messages = []
    for msg in body["messages"]:
        content = msg["content"]
        if isinstance(content, list):
            content = [{"type": "image", "image": p["image_url"]["url"]}
                       if p["type"] == "image_url" else p for p in content]
        messages.append({**msg, "content": content})
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt", **body.get("chat_template_kwargs", {}))


def capture(processor, model, body, truth=None):
    assert body["temperature"] == 0 and not body["stream"]
    inputs = encode_body(processor, body)
    tok = processor.tokenizer
    prompt = inputs.input_ids[0].tolist()
    result = model.generate(**inputs, max_new_tokens=body["max_tokens"], do_sample=False, num_beams=1,
                            output_logits=True, return_dict_in_generate=True)
    ids = result.sequences[0, len(prompt):].tolist()
    close = tok.convert_tokens_to_ids("</think>")
    start = ids.index(close) + 1 if close in ids else 0
    if close not in ids and tok.decode(prompt[-6:]).rstrip().endswith("<think>"):
        start = len(ids)
    steps = []
    for i in sorted(set(range(min(8, len(ids)))) | set(range(start, min(start + 8, len(ids))))):
        scores, winners = result.logits[i][0].float().topk(2)
        steps.append({"index": i, "selected": ids[i], "top_ids": winners.tolist(),
                      "top_logits": scores.tolist(), "margin": float(scores[0] - scores[1])})
    for chosen, logits in zip(ids, result.logits, strict=True):
        assert logits[0, chosen] == logits[0].max(), "Selected token was not a raw greedy winner"
    grids = inputs.get("image_grid_thw")
    row = {"template": body.get("chat_template_kwargs", {}), "max_tokens": body["max_tokens"],
           "input_ids": prompt, "grids": grids.tolist() if grids is not None else [], "output_ids": ids,
           "initial_and_visible_steps": steps, "visible_start": start,
           "raw": tok.decode(ids, skip_special_tokens=False), "visible": tok.decode(ids[start:], skip_special_tokens=True)}
    if truth:
        row["greedy"] = high_margin_prefix(tok, ids, result.logits, truth)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bodies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--history-only", action="store_true")
    subset.add_argument("--heldout", action="store_true", help="replay only the cases in bodies/expected.json")
    args = parser.parse_args()
    template = {"enable_thinking": False, "reasoning_effort": "off"}
    report = {"checkpoint": str(args.checkpoint), "revision": args.revision, "device": "cpu", "dtype": "bfloat16",
              "versions": {p: version(p) for p in ("torch", "transformers", "Pillow", "tokenizers")},
              "template": template, "greedy": {}, "requests": {}}
    cases = []
    colors = {} if args.heldout else history_color_samples()
    if args.heldout:
        cases = [(name, json.loads((args.bodies / f"{name}.json").read_text()), None)
                 for name in json.loads((args.bodies / "expected.json").read_text())]
        report["template"] = cases[0][1].get("chat_template_kwargs", {})
    elif not args.history_only:
        cases = [(f"body-{n}", json.loads((args.bodies / f"body-{n}.json").read_text()), None) for n in (2, 4, 1, 3)]
        sample = visual_samples()
        for name in ("first_red", "first_blue"):
            parts, truth = sample[name]
            colors[name] = ([("user", parts)], truth)
    for name, (turns, truth) in colors.items():
        body = {"messages": [{"role": role, "content": [block(CHAT, p) for p in parts]} for role, parts in turns],
                "temperature": 0,
                "stream": False, "max_tokens": 8, "chat_template_kwargs": template}
        cases.append((name, body, truth))
    local = {"local_files_only": True, "trust_remote_code": True}
    processor = AutoProcessor.from_pretrained(args.checkpoint, **local)
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, device_map="cpu", dtype=torch.bfloat16, **local).eval()
    with torch.inference_mode():
        for name, body, truth in cases:
            row = capture(processor, model, body, truth)
            if truth:
                report["greedy"][name] = row.pop("greedy")
            report["requests"][name] = row
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, ensure_ascii=False) + "\n")
            temporary.replace(args.output)
            print(name, "input", len(row["input_ids"]), "output", len(row["output_ids"]),
                  "visible", repr(row["visible"]), flush=True)


if __name__ == "__main__":
    main()
