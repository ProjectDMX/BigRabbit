"""Identify evidence using the same control IDs as the model, before text decoding."""
from __future__ import annotations

from bisect import bisect_left, bisect_right

from bigrabbit.protocol.function_call_parser import FunctionCallParser, coerce_tools
from bigrabbit.third_party.safeserve import Span, ToolCall
from bigrabbit.third_party.safeserve.channel import DecodeRoleTracker, Role
from tokenizers.decoders import DecodeStream


class InvalidSegment(ValueError):
    pass


class Roles:
    def __init__(self, tokenizer, tool_call_parser="qwen3_coder", *, reasoning_parser="auto"):
        self.tokenizer = tokenizer

        def control(tag):
            ids = tokenizer.encode(tag, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"monitoring requires a single control token for {tag}")
            return ids[0]

        def optional_control(tag):
            ids = tokenizer.encode(tag, add_special_tokens=False)
            return ids[0] if len(ids) == 1 else None

        self.open = control("<tool_response>")
        self.close = control("</tool_response>")
        self.end = optional_control("<|im_end|>")
        self.tool_header = (
            tokenizer.encode("<|im_start|>tool\n", add_special_tokens=False)
            if self.end is not None else []
        )
        eos = optional_control("<|endoftext|>")
        if self.end is None and eos is None:
            raise ValueError("monitoring requires a single control token for <|im_end|> or <|endoftext|>")
        self.newline = control("\n")
        if tool_call_parser is None:
            return
        self.parser = tool_call_parser
        self.detector = FunctionCallParser([], tool_call_parser).detector
        if not hasattr(self.detector, "field_spans"):
            raise ValueError(f"tool parser {tool_call_parser} cannot provide field spans for safety policies")
        # With reasoning parsing off the frontend passes the entire reply to the tool parser.
        self.prompt_think = control("<think>") if reasoning_parser else None
        # Qwen4 only opens reasoning at the prompt boundary. Offline uses the paired parser.
        protocol = tool_call_parser if reasoning_parser == "auto" else reasoning_parser
        # Text formats find tool blocks and reasoning ends in the detokenized text, not in
        # sampled IDs, so a strict review also checks the text the serving parsers read.
        self.text_markup = not hasattr(self.detector, "parse_token")
        self.text_reasoning = bool(reasoning_parser) and protocol != "qwen4"
        self.controls = {
            "<think>": None if protocol == "qwen4" else self.prompt_think,
            "</think>": control("</think>") if reasoning_parser else None,
            "<tool_call>": control(self.detector.toolcall_opener), "</tool_call>": control(self.detector.eot_token),
        }
        if self.end is not None:
            self.controls["<|im_end|>"] = self.end
        if eos is not None:
            self.controls["<|endoftext|>"] = eos

    def token_id(self, token):
        return self.controls.get(token)

    def tracker(self, prompt):
        last = len(prompt) - 1
        if last and int(prompt[last]) == self.newline:
            last -= 1
        return DecodeRoleTracker(self, len(prompt), int(prompt[last]) == self.prompt_think)

    def inputs(self, tokens, ranges):
        ids = tokens.numpy()
        if ranges is None:
            ranges = []
            start = close = None
            header = self.tool_header
            controls = (ids == self.open) | (ids == self.close)
            if self.end is not None:
                controls |= ids == self.end
            if header:
                controls |= ids == header[0]
            for i in controls.nonzero()[0].tolist():
                if start is None and ids[i] == self.open:
                    start, close = i + 1, self.close
                elif start is None and header and ids[i:i + len(header)].tolist() == header:
                    # Direct role encoders put the body between the header's
                    # newline and the one preceding the end of the message.
                    start, close = i + len(header) - 1, self.end
                elif start is not None and ids[i] in (close, self.end):
                    # An unfinished result must not consume the next message.
                    ranges.append((start, i))
                    start = None
            if start is not None:
                ranges.append((start, len(ids)))
        spans = []
        for start, end in ranges:
            # ChatML wraps results in newlines. GLM puts the body directly between tags.
            if self.tool_header:
                if end - start >= 2 and ids[start] == ids[end - 1] == self.newline:
                    start, end = start + 1, end - 1
                elif end - start == 1 and self.tokenizer.decode([int(ids[start])]) == "\n\n":
                    # The two wrapper newlines can merge into one token for an empty result.
                    continue
            if start < end:
                spans.append((start, end))
        return spans

    def image_spans(self, tokens, offsets):
        """Include the protocol's delimiters when replacing an image block."""
        unk = getattr(self.tokenizer, "unk_token_id", None)
        pairs = []
        for opener, closer in (("<|vision_start|>", "<|vision_end|>"), ("<|begin_of_image|>", "<|end_of_image|>")):
            left = self.tokenizer.convert_tokens_to_ids(opener)
            right = self.tokenizer.convert_tokens_to_ids(closer)
            if left is not None and right is not None and left != unk and right != unk:
                pairs.append((left, right))
        result = []
        for a, b in offsets:
            for left, right in pairs:
                if a and b < len(tokens) and int(tokens[a - 1]) == left and int(tokens[b]) == right:
                    a, b = a - 1, b + 1
                    break
            result.append((a, b))
        return result

    def calls(self, ids, base, closed, tools, *, strict=False):
        # Re-encoding a generated string can merge tokens. Keep each original
        # position, including those forming a single multibyte character.
        decoder = DecodeStream()
        parts, starts, ends = [], [], []
        total = 0
        for i, token in enumerate(ids, 1):
            piece = decoder.step(self.tokenizer.backend_tokenizer, token)
            if piece is not None:
                parts.append(piece)
                starts.extend([total] * (i - len(starts)))
                total += len(piece)
                ends.extend([total] * (i - len(ends)))

        def tokens(span, label=""):
            a, b = span
            return Span(base + bisect_right(ends, a), base + bisect_left(starts, b), Role.TOOL_CALL, label)

        # Only a completed tool block needs a schema or a fresh streaming parser.
        parser = FunctionCallParser(tools, self.parser) if strict and tools and self.text_markup else None
        schema = parser.tools if parser else coerce_tools(tools)
        calls = list(self.detector.field_spans("".join(parts), schema, closed=closed))
        if strict and not calls:
            raise InvalidSegment("malformed tool call")
        if strict and schema:
            calls = [c for c in calls if self.detector.accepts_tool(c[0], schema)]
            if parser and parser.parse_closed_block(parts) != [(name, args) for name, *_, args in calls]:
                raise InvalidSegment("tool call is served differently than reviewed")
        for name, span, head, fields, arguments in calls:
            values = {key: tokens(bounds, key) for key, bounds in fields.items() if bounds[0] < bounds[1]}
            yield ToolCall(name, arguments, tokens(span), tokens(head, "name"), values)

    def _check_text(self, role, start, ids, tracker):
        """Fail closed on text the serving parsers would read as a tool block or reasoning end."""
        if not self.text_markup:
            return
        text = self.tokenizer.decode(ids)
        opener = self.detector.toolcall_opener
        if role == Role.REPLY:
            if opener in text:
                raise InvalidSegment("tool call markup outside a tool call")
            if "</think>" in text and tracker.content_from is None:
                tracker.content_from = start
        elif role == Role.REASONING and self.text_reasoning:
            # Text reasoning parsers end reasoning at the first </think>, sampled or spelled out,
            # and do not all reopen it. Reasoning after that point can reach the tool parser.
            reopened = tracker.content_from is not None and start > tracker.content_from
            end = 0 if reopened else text.find("</think>")
            if end >= 0 and opener in text[end:]:
                raise InvalidSegment("tool call markup in reasoning the server may serve as content")

    def outputs(self, ids, prompt):
        outputs, fields = [], {}
        for segment, call in self.segments(ids, self.tracker(ids[:prompt]), True):
            outputs.append(segment)
            if call is not None:
                fields[call.span.start] = [(s.start, s.end) for s in call.attribution_spans()]
        return outputs, fields

    def segments(self, tokens, tracker, finished, tools=None, *, strict=False):
        events = []
        if not hasattr(tracker, "content_from"):
            tracker.content_from = None  # first output position past a reasoning end
        for token in tokens[tracker.pos:].tolist():
            # The serving parser treats quoted tool delimiters inside <think> as text.
            if tracker.state is Role.REASONING and token in (tracker.ids["call_open"], tracker.ids["call_close"]):
                token = -1
            if token == tracker.ids["think_close"] and tracker.content_from is None:
                tracker.content_from = tracker.pos
            _, closed = tracker.step(token)
            events.extend(closed)
        if finished:
            events.extend(tracker.finish())
        for ev in events:
            start, end = ev.span.start, ev.span.end
            if ev.role != Role.TOOL_CALL:
                if strict and tools and ev.role in (Role.REPLY, Role.REASONING) and start < end:
                    self._check_text(ev.role, start, tokens[start:end].tolist(), tracker)
                # A sampled final token has no residual until the next forward.
                end = min(end, len(tokens) - 1)
                if start < end:
                    yield (ev.role.value, start, end, ""), None
                continue
            if not ev.closed and strict:
                raise InvalidSegment("truncated tool call")
            start += 1
            end = end - 1 if ev.closed else min(end, len(tokens) - 1)
            for call in self.calls(tokens[start:end].tolist(), start, ev.closed, tools, strict=strict):
                yield (ev.role.value, call.span.start, call.span.end, call.name), call
