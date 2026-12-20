"""Run explicitly against an isolated service with PIL.Image.MAX_IMAGE_PIXELS = 65536."""

import base64
import io
from pathlib import Path

from PIL import Image, ImageOps
import pytest

from client import APIS, CHAT, COUNT, rejected, user


def photo(size):
    data = io.BytesIO()
    with Image.open(Path(__file__).with_name("portrait.jpg")) as original:
        ImageOps.fit(original, size).save(data, "JPEG")
    return user("data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode(), "Describe this photo.")


@pytest.mark.parametrize("api", (*APIS, COUNT))
def test_photo_over_pixel_limit(server, api):
    large = server.post(api, server.body(api, photo((512, 320)), budget=1))
    small = server.post(api, server.body(api, photo((128, 80)), budget=1))
    assert small.status_code == 200, small.text[:600]
    result = small.json()
    if api == COUNT:
        assert result["input_tokens"] > 0
    else:
        assert result["usage"]["completion_tokens" if api == CHAT else "output_tokens"] > 0
    rejected(large, "image|pixels?|media|resolution")
