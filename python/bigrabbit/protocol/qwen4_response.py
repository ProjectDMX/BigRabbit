"""Schema-aware function arguments from Qwen/Qwen4-35B-A3B's qwen4_detector.py."""

import json
import re


_FUNCTION = re.compile(r"\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n", re.DOTALL)
_PARAMETER = re.compile(r"(?<=\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>", re.DOTALL)
_JSON_TYPES = {
    str: "string", bool: "boolean", int: "integer", float: "number",
    list: "array", dict: "object", type(None): "null",
}


def _schema_type(schema):
    if not isinstance(schema, dict):
        return None
    kind = schema.get("type")
    if isinstance(kind, str):
        return kind
    if isinstance(kind, list):
        return next((item for item in kind if item != "null"), "null")
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list):
            choices = map(_schema_type, schema[key])
            return next((t for t in choices if t and t != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        kinds = {_JSON_TYPES[type(value)] for value in schema["enum"] if value is not None}
        if not kinds:
            return "null"
        if kinds <= {"integer", "number"}:
            return "number" if "number" in kinds else "integer"
        if kinds in ({"string"}, {"boolean"}):
            return kinds.pop()
    return None


def _argument(raw, schema):
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except ValueError:
        return raw
    actual = _JSON_TYPES[type(value)]
    if kind is None or kind == actual or (kind == "number" and actual == "integer"):
        return value
    if kind == "integer" and actual == "number" and value.is_integer():
        return int(value)
    return raw


def tool_fields(body: str, tools):
    """Keep offsets in the original text even when the wire format uses CRLF."""
    match = _FUNCTION.fullmatch(body)
    if not match or not (name := match[1].strip().replace("\r\n", "\n")):
        return None
    start, end = match.span(2)
    parameters = next(
        (tool.function.parameters for tool in tools if tool.function.name == name), None
    ) or {}
    properties = parameters.get("properties", {})
    values, arguments = {}, {}
    for m in _PARAMETER.finditer(body, start, end):
        key, span = m[1].replace("\r\n", "\n"), m.span(2)
        # A repeated name keeps its last value; attribute every occurrence to it.
        values[key] = (values[key][0], span[1]) if key in values else span
        arguments[key] = _argument(m[2].replace("\r\n", "\n"), properties.get(key))
    return name, match.span(1), values, arguments


def parse_tool_call(body: str, tools) -> tuple[str, str] | None:
    """The published detector preserves a schema's strings and failed conversions verbatim."""
    if fields := tool_fields(body, tools):
        name, _, _, arguments = fields
        return name, json.dumps(arguments, ensure_ascii=False)
