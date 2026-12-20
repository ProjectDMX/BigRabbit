import pytest

from cards import TOP_LEFT, card
from client import APIS, COUNT, rejected, user


@pytest.mark.parametrize("api", (*APIS, COUNT))
def test_image_refused_while_text_works(server, api):
    mixed = server.body(api, user(card(), TOP_LEFT))
    rejected(server.post(api, mixed), "image|vision|multimodal|mmproj|text.only")
    answer, used = server.reply(api, user("Reply with just the number 73."))
    assert used > 0
    if api != COUNT:
        assert "73" in answer, answer
