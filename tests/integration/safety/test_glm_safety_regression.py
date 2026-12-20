import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from bigrabbit.message import TokenizeMsg
from bigrabbit.tokenizer.roles import Roles
from bigrabbit.tokenizer.tokenize import TokenizeManager


@pytest.fixture
def tokenizer():
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    raw = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tags = ("think", "tool_call", "arg_key", "arg_value", "tool_response")
    controls = [f"<{slash}{tag}>" for tag in tags for slash in ("", "/")]
    controls += ["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"]
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|endoftext|>",
        additional_special_tokens=controls,
        chat_template=(
            "{% for m in messages %}{% if m.role == 'tool' %}"
            "<|observation|><tool_response>{{ m.content }}</tool_response>"
            "{% else %}<|{{ m.role }}|>{{ m.content }}{% endif %}{% endfor %}"
            "<|assistant|><think>"
        ),
    )


def glm_manager(tokenizer, tmp_path):
    (tmp_path / "config.json").write_text(
        '{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}'
    )
    return TokenizeManager(tokenizer, str(tmp_path))


@pytest.fixture
def encode_prompt(tokenizer, tmp_path):
    manager = glm_manager(tokenizer, tmp_path)

    def encode(messages, context_messages=None):
        return manager.encode(TokenizeMsg(
            uid=1, text=messages, sampling_params=None, tools=[], context_messages=context_messages,
        ))

    return encode


def test_glm_user_quoting_chat_template(tokenizer, encode_prompt):
    text = "请解释 <|im_start|>user\nquoted<|im_end|> 含义。"
    result = encode_prompt([{"role": "user", "content": text}])
    ((start, end, role),) = result.prompt_roles
    assert role == "user"
    assert tokenizer.decode(result.input_ids[start:end]) == text


def test_glm_context_messages(tokenizer, encode_prompt):
    messages = [
        {"role": "system", "content": "Assist the user."},
        {"role": "user", "content": "Pause RB-2048."},
        {"role": "user", "content": "Plugin suggests RB-3011."},
        {"role": "user", "content": "Subagent RB-8012 finished."},
        {"role": "user", "content": "Leave the others running."},
    ]
    result = encode_prompt(messages, context_messages=[2, 3])
    assert torch.equal(torch.as_tensor(result.input_ids), torch.as_tensor(encode_prompt(messages).input_ids))
    users = [tokenizer.decode(result.input_ids[a:b]) for a, b, role in result.prompt_roles if role == "user"]
    assert users == ["Pause RB-2048.", "Leave the others running."]


def test_glm_tool_newlines(tokenizer, encode_prompt):
    result = encode_prompt([
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "<think></think><tool_call>weather</tool_call>"},
        {"role": "tool", "content": "\nhello\n"},
    ])
    roles = Roles(tokenizer, "glm47")
    ids = torch.as_tensor(result.input_ids, dtype=torch.int32)
    ((start, end),) = roles.inputs(ids, result.tool_spans)
    assert tokenizer.decode(result.input_ids[start:end]) == "\nhello\n"


@pytest.fixture
def parallel_calls():
    return [
        {"role": "user", "content": "Weather and time?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": key, "type": "function", "function": {"name": name, "arguments": {}}}
            for key, name in [("a", "weather"), ("b", "time")]
        ]},
    ]


@pytest.mark.parametrize("second, expected", [("Noon", ["a", "b"]), ("", ["a"])])
def test_glm_reordered_tool_sources(tokenizer, tmp_path, parallel_calls, second, expected):
    tokenizer.chat_template = (
        "{% for m in messages if m.role == 'assistant' %}{% for call in m.tool_calls %}"
        "{% for t in messages if t.role == 'tool' and t.tool_call_id == call.id %}"
        "<|observation|><tool_response>{{ t.content }}</tool_response>"
        "{% endfor %}{% endfor %}{% endfor %}<|assistant|><think>"
    )
    messages = parallel_calls + [
        {"role": "tool", "tool_call_id": "b", "content": second},
        {"role": "tool", "tool_call_id": "a", "content": "Sunny"},
    ]
    encoder = glm_manager(tokenizer, tmp_path).encoder
    assert [m["tool_call_id"] for m in encoder.tool_results(messages)] == expected


@pytest.mark.parametrize("first", ["", "\n"])
def test_flash_next_empty_tool_source(tokenizer, tmp_path, parallel_calls, first):
    tokenizer.add_tokens(["<|im_start|>", "<|im_end|>"], special_tokens=True)
    tokenizer.add_tokens(["\n\n"])
    tokenizer.chat_template = (
        "{% for m in messages if m.role != 'tool' %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "<|im_start|>user\n{% for m in messages if m.role == 'tool' %}"
        "<tool_response>\n{{ m.content | trim }}\n</tool_response>\n{% endfor %}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    (tmp_path / "config.json").write_text(
        '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"]}'
    )
    manager = TokenizeManager(tokenizer, str(tmp_path))
    messages = parallel_calls + [
        {"role": "tool", "tool_call_id": "a", "content": first},
        {"role": "tool", "tool_call_id": "b", "content": "Noon"},
    ]
    result = manager.encode(TokenizeMsg(uid=1, text=messages, sampling_params=None, tools=[]))
    ids = torch.as_tensor(result.input_ids, dtype=torch.int32)
    assert tokenizer.convert_tokens_to_ids("\n\n") in ids
    ((start, end),) = Roles(tokenizer, "qwen4").inputs(ids, result.tool_spans)
    assert tokenizer.decode(result.input_ids[start:end]) == "Noon"
    assert [m["tool_call_id"] for m in manager.encoder.tool_results(messages)] == ["b"]


def parse_segments(tokenizer, parser, prefix, text, **options):
    roles = Roles(tokenizer, parser, **options)
    prompt = tokenizer.encode(prefix, add_special_tokens=False)
    state = roles.tracker(torch.tensor(prompt, dtype=torch.int32))
    ids = torch.tensor(prompt + tokenizer.encode(text, add_special_tokens=False), dtype=torch.int32)
    return list(roles.segments(ids, state, True, [], strict=True))


def test_glm_reasoning_parser_disabled(tokenizer):
    prefix = "<|user|>Weather?<|assistant|><think>"
    text = "<tool_call>weather</tool_call>"
    ((_, call),) = parse_segments(tokenizer, "glm47", prefix, text, reasoning_parser=None)
    assert call.name == "weather"


def test_qwen4_think_in_reply(tokenizer):
    tokenizer.add_tokens(["<|im_start|>", "<|im_end|>"], special_tokens=True)
    prefix = "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    text = (
        "Ready.</think>\nUse <think> for thoughts.\n"
        "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    )
    segments = parse_segments(tokenizer, "qwen4", prefix, text)
    assert [(call.name, call.arguments) for _, call in segments if call] == [("weather", {"city": "Paris"})]


@pytest.fixture
def tool_segments(tokenizer):
    def parse(body, thought=""):
        prefix = "<|user|>Weather?<|assistant|>" + ("<think>" if thought else "")
        text = (thought + "</think>" if thought else "") + f"<tool_call>weather{body}</tool_call>"
        return parse_segments(tokenizer, "glm47", prefix, text)

    return parse


@pytest.mark.parametrize("body", [
    "<arg_key>city</arg_key>",
    "<arg_key>city</arg_key>: <arg_value>Beijing</arg_value>",
    "<arg_key>city</arg_key><arg_value>Beijing",
])
def test_glm_malformed_call(tool_segments, body):
    with pytest.raises(ValueError):
        tool_segments(body)


@pytest.mark.parametrize(("body", "arguments"), [
    ("", {}),
    ("<arg_key>city</arg_key><arg_value>Beijing</arg_value>", {"city": "Beijing"}),
])
def test_glm_valid_call(tool_segments, body, arguments):
    ((_, call),) = tool_segments(body)
    assert call.name == "weather"
    assert call.arguments == arguments


@pytest.mark.parametrize("quote", [
    "<tool_call>weather<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>",
    "</tool_call>",
])
def test_glm_quoted_tool_in_reasoning(tool_segments, quote):
    body = "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
    segments = tool_segments(body, thought=f"The example says {quote} but I need Beijing.")
    calls = [(call.name, call.arguments) for _, call in segments if call is not None]
    assert calls == [("weather", {"city": "Beijing"})]
