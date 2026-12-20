import os

import pytest

from cards import expect_words
from client import APIS, user


@pytest.mark.parametrize("api", APIS)
def test_https_image(server, api):
    url = os.environ["BR_IMAGE_HTTPS_PORTRAIT"]
    assert url.startswith("https://")
    turns = user(url, "What color is the person's suit? Give just its main color.")
    expect_words(server.reply(api, turns)[0], "orange", vocabulary=("orange", "blue", "purple"))
