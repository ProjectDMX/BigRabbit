import os
from pathlib import Path

import pytest

from cards import A, B, COLORS, DIAGONAL, TOP_LEFT, card, expect_words
from client import (APIS, CHAT, COUNT, MESSAGES, RESPONSES, expect_valid_image, order_options,
                    rejected, streamed_answer, user)


def image_order_samples():
    a, b = card(A), card(B, (320, 512), "jpeg")
    for first, second, expected in [(a, b, ("OWL", "KEY")), (b, a, ("KEY", "OWL"))]:
        turns = user("Compare these two cards.", first, "Here is the second card.", second,
                     "Read the upper left cell of each card. Reply with just those two words in image order.")
        yield turns, expected


@pytest.mark.parametrize("api", APIS)
def test_image_order(server, api):
    budget = int(os.environ.get("BR_IMAGE_ORDER_BUDGET", 2048))
    for turns, expected in image_order_samples():
        answer, _ = server.reply(api, turns, budget=budget, **order_options(api))
        expect_words(answer, *expected)


@pytest.mark.parametrize("api", APIS)
def test_streamed_coordinates(server, api):
    turns = user(card(B, (640, 256)), DIAGONAL)
    with server.post(api, server.body(api, turns, stream=True)) as response:
        expect_words(streamed_answer(api, response), "SUN", "OWL")


@pytest.mark.parametrize("api", APIS)
def test_url_photo(server, api, tmp_path, image_host):
    image = Path(__file__).with_name("portrait.jpg")
    (tmp_path / "sample.jpg").write_bytes(image.read_bytes())
    url, requested = image_host
    turns = user(url + "/sample.jpg", "What color is the person's suit? Answer with only its main color.")
    answer, used = server.reply(api, turns)
    expect_words(answer, "orange", vocabulary=("orange", "purple", "blue", "black"))
    if api == MESSAGES:
        assert server.reply(COUNT, turns)[1] == used
    assert "/sample.jpg" in requested


def test_swapped_pixels_only(server):
    question = "What color is the bottom left square? Give only its color."
    for palette in (COLORS, COLORS[::-1]):
        turns = user(card(("",) * 4, colors=palette), question)
        answer, _ = server.reply(CHAT, turns)
        expect_words(answer, palette[2], vocabulary=COLORS)


def test_old_turn_keeps_its_image(server):
    first = user(card(B), TOP_LEFT)
    reply, _ = server.reply(CHAT, first)
    expect_words(reply, "KEY")
    history = first + [("assistant", [reply])]
    followup = user(card(A), "Give the lower right word on the first card, then the "
                           "upper left word on the newly attached card. Give just those words.")
    expect_words(server.reply(CHAT, history + followup)[0], "BUS", "OWL")
    text, _ = server.reply(CHAT, user("Spell the word 'garden' backwards. Reply in one word."))
    assert "nedrag" in text.lower(), text


@pytest.mark.parametrize("api", (*APIS, COUNT))
def test_bad_image_and_video(server, api):
    for bad in ("data:image/png;base64,%%%%", "data:image/jpeg;base64,aGVsbG8="):
        rejected(server.post(api, server.body(api, user(bad, TOP_LEFT))), "image|base64|media|decode")
        expect_valid_image(server, api)
    video = "data:video/mp4;base64,AAAAHGZ0eXBpc29t"
    if api == CHAT:
        block = {"type": "video_url", "video_url": {"url": video}}
    elif api == RESPONSES:
        block = {"type": "input_video", "video_url": video}
    else:
        block = {"type": "video", "source": {"type": "base64", "media_type": "video/mp4",
                                             "data": video.split(",")[1]}}
    body = server.body(api, user("Describe the clip."))
    body["input" if api == RESPONSES else "messages"][0]["content"].insert(0, block)
    rejected(server.post(api, body), "video|media|content|modality")
    expect_valid_image(server, api)


@pytest.mark.parametrize("api", (*APIS, COUNT))
def test_bad_image_url_port(server, api):
    bad = user("https://example.org:abc/screenshot.png", TOP_LEFT)
    response = server.post(api, server.body(api, bad))
    rejected(response, "url|port|image|media")
    expect_valid_image(server, api)
