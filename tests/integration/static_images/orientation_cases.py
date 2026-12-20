import base64
import io
import os

from PIL import Image
import pytest

from cards import expect_words
from client import APIS, order_options, user


def phone_jpegs(first, second):
    stored = Image.new("RGB", (320, 160), first)
    stored.paste(second, (160, 0, 320, 160))
    exif = Image.Exif()
    exif[274] = 6
    tagged, upright = io.BytesIO(), io.BytesIO()
    stored.save(tagged, "JPEG", quality=95, subsampling=0, exif=exif)
    stored.transpose(Image.Transpose.ROTATE_270).save(upright, "JPEG", quality=95, subsampling=0)
    return tagged.getvalue(), upright.getvalue()


@pytest.mark.parametrize("api", APIS)
def test_phone_orientation(server, api, tmp_path, image_host):
    host, requested = image_host
    budget = int(os.environ.get("BR_IMAGE_ORDER_BUDGET", 512))
    prompt = ("Name the direction of the dividing line (horizontal or vertical), then the two colors "
              "in reading order: top to bottom for a horizontal line, left to right for a vertical line. "
              "Give just the direction and two color names.")
    for top, bottom in (("red", "blue"), ("blue", "red")):
        tagged, upright = phone_jpegs(top, bottom)
        sources = ["data:image/jpeg;base64," + base64.b64encode(data).decode() for data in (upright, tagged)]
        if top == "blue":
            (tmp_path / "phone.jpg").write_bytes(tagged)
            sources[1] = host + "/phone.jpg"
        for src in sources:
            answer, _ = server.reply(api, user(src, prompt), budget=budget, **order_options(api))
            expect_words(answer, "horizontal", vocabulary=("horizontal", "vertical"))
            expect_words(answer, top, bottom, vocabulary=("red", "blue"))
    assert "/phone.jpg" in requested
