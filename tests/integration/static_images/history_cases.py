import pytest

from client import APIS, user
from reference import history_color_samples
from reference_cases import check_color, nonthinking


@pytest.mark.parametrize("api", APIS)
def test_reference_cached_earlier_image(server, reference, api):
    options = nonthinking(api, reference)
    for name, (turns, color) in history_color_samples().items():
        _, first_text = turns[0][1]
        _, framing = server.reply(api, user(first_text), budget=1, **options)
        server.reply(api, turns[:1], budget=1, **options)
        before = server.get("stats")["requests"]["cached_prompt_tokens_total"]
        check_color(server, reference, api, name, turns, color)
        reused = server.get("stats")["requests"]["cached_prompt_tokens_total"] - before
        assert reused > framing, ("Reuse did not reach the earlier image", name, reused, framing)
