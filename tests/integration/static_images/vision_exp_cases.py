import base64
import io
import os

from PIL import Image
import pytest

from cards import COLORS, expect_words
from client import COUNT, MESSAGES, user


QUESTION = "What color fills the middle vertical band? Reply with only its color."
# DeepSeek's published nonthinking encoder: 20 tokens for text, 150 and 154 with these images.
SHAPES = [((1260, 168), 130), ((630, 336), 134)]


def picture(size, palette):
    width, height = size
    image = Image.new("RGB", size)
    for i, color in enumerate(palette):
        image.paste(color, (i * width // 3, 0, (i + 1) * width // 3, height))
    data = io.BytesIO()
    image.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


@pytest.mark.parametrize("size,added", SHAPES, ids=("1260x168", "630x336"))
def test_native_image_at_cap128(server, size, added):
    assert int(os.environ["BR_IMAGE_TILE"]) == 128, "Launch with --max-prefill-length 128"
    off = {"thinking": {"type": "disabled"}}
    _, baseline = server.reply(COUNT, user("a ", QUESTION), **off)
    for palette in (("red", "blue", "green"), ("green", "red", "blue")):
        turns = user("a ", picture(size, palette), QUESTION)
        _, measured = server.reply(COUNT, turns, **off)
        assert measured - baseline == added, (size, baseline, measured)
        answer, used = server.reply(MESSAGES, turns, budget=128, **off)
        assert used == measured
        expect_words(answer, palette[1], vocabulary=COLORS)
