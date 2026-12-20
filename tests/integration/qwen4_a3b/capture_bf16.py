"""Capture greedy prefixes from the official Qwen4 BF16 snapshot on CPU."""

import argparse
from pathlib import Path

from accept import REFERENCE_TOKENS, confident_prefix, save_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local official BF16 checkpoint directory")
    parser.add_argument("output", type=Path, help="reference JSON consumed by accept.py")
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration, __version__

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="eager",
        experts_implementation="eager", local_files_only=True,
    ).eval()

    @torch.inference_mode()
    def probe(prompt):
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device="cpu")
        result = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=REFERENCE_TOKENS,
            return_dict_in_generate=True, output_logits=True,
        )
        scores = (step[0].float().topk(2).values.tolist() for step in result.logits)
        count = confident_prefix(scores)
        generated = result.sequences[0, ids.shape[1]:ids.shape[1] + count].tolist()
        return count, tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    source = f"{args.checkpoint.resolve()} (Transformers {__version__}, CPU BF16)"
    save_reference(args.output, source, probe)
    print(f"Captured {source} reference in {args.output}")


if __name__ == "__main__":
    main()
