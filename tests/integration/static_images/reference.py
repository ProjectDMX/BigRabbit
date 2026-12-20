"""Record model-owner token counts and optional greedy prefixes before starting the server."""

import argparse
import base64
from importlib.metadata import version
import json
from pathlib import Path

from cards import A, B, TOP_LEFT, card


def count_samples():
    small = card(A, (256, 256))
    wide = card(B, (640, 320), "jpeg")
    return {"text": (TOP_LEFT,), "square": (small, TOP_LEFT), "wide": (wide, TOP_LEFT),
            "tall": (card(B, (320, 640)), TOP_LEFT), "odd": (card(A, (527, 389)), TOP_LEFT),
            "two": (small, wide, TOP_LEFT)}


def visual_samples():
    prompt = "What color is the left half of the image? Reply with just its color in lower case."
    first = "What color is the left half of the first picture? Reply with just its color in lower case."
    red_left = card(("",) * 4, colors=("red", "blue", "red", "blue"))
    blue_left = card(("",) * 4, colors=("blue", "red", "blue", "red"))
    photo = base64.b64encode(Path(__file__).with_name("portrait.jpg").read_bytes()).decode()
    return {"left_red": ((red_left, prompt), "red"), "left_blue": ((blue_left, prompt), "blue"),
            "first_red": ((red_left, blue_left, first), "red"),
            "first_blue": ((blue_left, red_left, first), "blue"),
            "suit": (("data:image/jpeg;base64," + photo,
                      "What color is the person's suit? Give just its main color in lower case."), "orange")}


def history_color_samples():
    samples = visual_samples()
    histories = {}
    for name in ("first_red", "first_blue"):
        (first, second, _), color = samples[name]
        turns = [("user", [first, "Keep this picture for a later question."]),
                 ("assistant", ["Noted."]),
                 ("user", [second, "What color is the left half of the picture I sent in the earlier turn? "
                                   "Reply with just its color in lower case."])]
        histories["earlier_" + color] = (turns, color)
    return histories


def encode(processor, parts, template):
    content = [{"type": "image", "image": p} if p.startswith("data:") else
               {"type": "text", "text": p} for p in parts]
    return processor.apply_chat_template([{"role": "user", "content": content}],
                                        tokenize=True, add_generation_prompt=True,
                                        return_dict=True, return_tensors="pt", **template)


def record_prefix(processor, model, parts, truth, template):
    inputs = encode(processor, parts, template).to(model.device)
    result = model.generate(**inputs, max_new_tokens=8, do_sample=False, output_logits=True,
                            return_dict_in_generate=True)
    ids = result.sequences[0, inputs.input_ids.shape[-1]:].tolist()
    return high_margin_prefix(processor.tokenizer, ids, result.logits, truth)


def high_margin_prefix(tokenizer, ids, logits_by_step, truth):
    prefix, steps = "", []
    for i, logits in enumerate(logits_by_step):
        scores, tokens = logits[0].float().topk(2)
        margin = float(scores[0] - scores[1])
        steps.append({"top_ids": tokens.tolist(), "margin": margin})
        if ids[i] != int(tokens[0]) or margin < 1.0:
            break
        text = tokenizer.decode(ids[:i + 1], skip_special_tokens=True)
        if text.strip(" \n\t*.`").casefold().endswith(truth):
            prefix = text
            break
    return {"prefix": prefix, "steps": steps,
            "decoded": tokenizer.decode(ids, skip_special_tokens=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local official HF snapshot")
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", help="Published revision for a copied snapshot")
    parser.add_argument("--device", help="Also run model weights, e.g. cuda:0 or auto")
    parser.add_argument("--dequantize-fp8", action="store_true", help="Run published block-FP8 weights in BF16")
    parser.add_argument("--template-kwargs", default='{"enable_thinking":false}')
    args = parser.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = args.checkpoint.resolve(strict=True)
    load = {"local_files_only": True, "trust_remote_code": True}
    processor = AutoProcessor.from_pretrained(path, **load)
    packages = ("transformers", "torch", "torchvision", "Pillow", "tokenizers")
    revision = args.revision or (path.name if path.parent.name == "snapshots" else None)
    report = {"checkpoint": str(path), "revision": revision,
              "versions": {p: version(p) for p in packages}}
    report["counts"] = {name: encode(processor, parts, {}).input_ids.shape[-1]
                        for name, parts in count_samples().items()}
    if args.device:
        import torch

        template = json.loads(args.template_kwargs)
        dtype = "auto"
        if args.dequantize_fp8:
            from transformers import FineGrainedFP8Config

            load["quantization_config"] = FineGrainedFP8Config(dequantize=True)
            dtype = torch.bfloat16
        report["device"] = args.device
        report["dequantize_fp8"] = args.dequantize_fp8
        model = AutoModelForImageTextToText.from_pretrained(
            path, device_map=args.device, dtype=dtype, **load).eval()
        report["template"] = template
        report["greedy"] = {name: record_prefix(processor, model, parts, truth, template)
                            for name, (parts, truth) in visual_samples().items()}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
