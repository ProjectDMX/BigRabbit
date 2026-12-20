"""A HF fast tokenizer from a GGUF file's embedded tokenizer metadata.

transformers' ``AutoTokenizer.from_pretrained(gguf_file=...)`` first builds a HF model config,
which needs an architecture transformers knows (``qwen4exp`` is not one), so the
``tokenizer.ggml.*`` metadata goes to its GGUF-to-fast converter directly.
"""

from __future__ import annotations

from .reader import load_gguf_metadata

# End-of-generation names for GGUFs without an explicit eog_token_ids array
# (llama.cpp llama_vocab::impl::load in src/llama-vocab.cpp).
_EOG_NAMES = frozenset((
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<end_of_turn>",
    "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>",
    "<eos>", "<turn|>", "<|tool_response>", "<\uff5cend\u2581of\u2581sentence\uff5c>", "[e~[", "<|ifm|im_end|>",
))


# GGUF architecture -> transformers GGUF tokenizer converter (integrations.ggml.GGUF_TO_FAST_CONVERTERS)
_CONVERTER = {"qwen4exp": "qwen2", "glm5-next": "gpt2", "glm5next": "gpt2"}
# llama.cpp pre-tokenizers whose split regex the converter does not set:
# GLM groups digits by three. Qwen3.5 and Qwen4 keep combining marks with their letters.
_QWEN_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_SPLIT = {"glm4": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
          "qwen35": _QWEN_SPLIT, "qwen4": _QWEN_SPLIT}
# ...and whose BPE takes a piece that is a whole vocabulary entry as one token before merging
# (GLM-5.3-Flash's tokenizer.json sets ignore_merges): " 参考" is one id, not three
_IGNORE_MERGES = {"glm4", "qwen4"}
# tokenizer.ggml.token_type values (llama.cpp llama_token_type)
_NORMAL, _CONTROL, _USER_DEFINED = 1, 3, 4
# transformers' tokenizer fields of the tokenizer.ggml.* keys (integrations.ggml.GGUF_TOKENIZER_MAPPING)
_FIELDS = {"tokens": "tokens", "scores": "scores", "token_type": "token_type", "merges": "merges",
           "bos_token_id": "bos_token_id", "eos_token_id": "eos_token_id",
           "unknown_token_id": "unk_token_id", "padding_token_id": "pad_token_id"}


def load_gguf_tokenizer(model_path: str):
    from tokenizers import AddedToken, Regex, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers.integrations.ggml import convert_gguf_tokenizer

    from .reader import gguf_architecture

    meta = load_gguf_metadata(model_path)
    tok = {field: meta[f"tokenizer.ggml.{key}"] for key, field in _FIELDS.items()
           if f"tokenizer.ggml.{key}" in meta}
    pre = meta.get("tokenizer.ggml.pre") if meta.get("tokenizer.ggml.model") == "gpt2" else None
    tokens, kinds = tok["tokens"], tok.get("token_type", ())
    if pre == "qwen4":
        # The GGUF pads its token list to the embedding height. tokenizer-compat exposes
        # only the ordinary BPE vocabulary followed by the declared added tokens.
        tok["tokens"] = [t for t, k in zip(tokens, kinds) if k == _NORMAL]
    fast, _ = convert_gguf_tokenizer(_CONVERTER[gguf_architecture(model_path)], tok)
    if pre in ("qwen2", "qwen35"):
        from tokenizers import normalizers

        fast.normalizer = normalizers.NFC()
    elif pre == "qwen4":
        fast.normalizer = None
    if pre in _SPLIT:
        fast.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(_SPLIT[pre]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        if pre in _IGNORE_MERGES:
            fast.model.ignore_merges = True
    # control and user-defined tokens match whole, as in llama.cpp; control ones are special
    fast.add_tokens([AddedToken(t, special=k == _CONTROL, normalized=False)
                     for t, k in zip(tokens, kinds) if k in (_CONTROL, _USER_DEFINED)])
    special = {name: tokens[tok[f"{name}_id"]] for name in ("bos_token", "eos_token", "unk_token", "pad_token")
               if f"{name}_id" in tok and tok[f"{name}_id"] < len(tokens)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=fast,
        **special,
        add_bos_token=bool(meta.get("tokenizer.ggml.add_bos_token")),
        add_eos_token=bool(meta.get("tokenizer.ggml.add_eos_token")),
    )
    if meta.get("tokenizer.chat_template"):
        tokenizer.chat_template = meta["tokenizer.chat_template"]
    return tokenizer


def gguf_eos_token_ids(model_path: str) -> set[int]:
    """Stop ids, picked the way llama.cpp picks its end-of-generation tokens."""
    meta = load_gguf_metadata(model_path)
    tokens = meta["tokenizer.ggml.tokens"]
    ids = {i for i, t in enumerate(tokens) if t in _EOG_NAMES}
    ids |= {int(meta[f"tokenizer.ggml.{k}_token_id"]) for k in ("eos", "eot", "eom")
            if f"tokenizer.ggml.{k}_token_id" in meta}
    ids |= {int(i) for i in meta.get("tokenizer.ggml.eog_token_ids", ())}
    return ids
