"""Resolve static image content parts once, in conversation order."""
import base64
import binascii

import httpx


def check_media_type(kind):
    if kind in ("audio", "video", "input_audio", "input_video", "audio_url", "video_url"):
        raise ValueError(f"unsupported media type {kind!r}; image input requires a static image")


def image_url(url):
    if not isinstance(url, str) or not url:
        raise ValueError("image_url must contain a URL or base64 data URL")
    return {"type": "image", "url": url}


def anthropic_image(source):
    source = source if isinstance(source, dict) else {}
    if source.get("type") == "url":
        return image_url(source.get("url"))
    if source.get("type") == "base64" and isinstance(source.get("data"), str):
        return {"type": "image", "base64": source["data"]}
    raise ValueError("image source must contain a base64 payload or a URL")


def image_parts(messages):
    return [part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if part["type"] == "image"]


async def resolve_images(messages, config) -> bool:
    parts = image_parts(messages)
    if not parts:
        return False
    if getattr(config, "text_model_only", False):
        raise ValueError("image input is disabled by --text-model-only")
    if not getattr(config, "supports_images", False):
        raise ValueError("the served checkpoint has no vision encoder for image input")
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        for part in parts:
            url = part.get("url", "")
            try:
                if "base64" in part:
                    raw = base64.b64decode(part.pop("base64"), validate=True)
                elif url.startswith("data:"):
                    media, comma, payload = url.partition(",")
                    if not comma or not media.lower().endswith(";base64"):
                        raise ValueError("expected a base64 image data URL")
                    raw = base64.b64decode(payload, validate=True)
                elif url.startswith(("https://", "http://")):
                    response = await client.get(url)
                    response.raise_for_status()
                    raw = response.content
                else:
                    raise ValueError("expected an HTTP(S) URL or base64 image")
            except (binascii.Error, ValueError, httpx.HTTPError, httpx.InvalidURL) as exc:
                raise ValueError(f"could not load image: {exc}") from exc
            if not raw:
                raise ValueError("image source was empty")
            part.pop("url", None)
            part["data"] = raw
    return True
