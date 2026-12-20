import json

import pytest

from bigrabbit.server.api_models import Tool
from bigrabbit.protocol.function_call_parser import FunctionCallParser


@pytest.mark.parametrize("text", ["null", "LILAC"])
def test_qwen3_coder_preserves_declared_strings(text):
    fields = {"text": {"type": "string", "enum": [text]}, "count": {"type": "integer"}}
    schema = dict(type="object", properties=fields, required=list(fields))
    tools = [Tool(type="function", function=dict(name="lookup_label", parameters=schema))]
    message = f"""<tool_call>
<function=lookup_label>
<parameter=text>
{text}
</parameter>
<parameter=count>
7
</parameter>
</function>
</tool_call>"""
    call, = FunctionCallParser(tools, "qwen3_coder").parse_non_stream(message).calls
    parser = FunctionCallParser(tools, "qwen3_coder")
    parts = [item for chunk in message.splitlines(keepends=True) for item in parser.parse_stream_chunk(chunk)[1]]
    assert [p.name for p in parts if p.name] == [call.name] == ["lookup_label"]
    streamed = json.loads("".join(p.parameters for p in parts))
    assert json.loads(call.parameters) == streamed == {"text": text, "count": 7}
