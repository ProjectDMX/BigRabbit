"""Fixtures with the same four words shuffled between four locations."""

import base64
import io
import re

from PIL import Image, ImageDraw, ImageFont


A = ("OWL", "BUS", "KEY", "SUN")
B = ("KEY", "SUN", "OWL", "BUS")
COLORS = ("red", "blue", "green", "yellow")
TOP_LEFT = "Read the word in the upper left cell. Reply with just that word."
DIAGONAL = ("Read the upper right cell, then the lower left cell. "
            "Reply with the two words in that order.")


def card(words=A, size=(512, 320), fmt="png", colors=("white",) * 4):
    width, height = size
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=min(width // 9, height // 5))
    for i, (word, color) in enumerate(zip(words, colors, strict=True)):
        x = i % 2 * width // 2
        y = i // 2 * height // 2
        draw.rectangle((x, y, x + width // 2 - 1, y + height // 2 - 1),
                       fill=color, outline="black", width=4)
        draw.text((x + width // 4, y + height // 4), word,
                  font=font, fill="black", anchor="mm")
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return f"data:image/{fmt};base64," + base64.b64encode(buffer.getvalue()).decode()


def expect_words(answer, *expected, vocabulary=A):
    words = re.findall(r"\b(?:" + "|".join(vocabulary) + r")\b", answer, re.I)
    observed = [s.casefold() for s in words]
    wanted = [s.casefold() for s in expected]
    assert observed and observed == wanted * (len(observed) // len(wanted)), answer
