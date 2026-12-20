"""Checkpoint-specific image preprocessing and prompt expansion."""
from __future__ import annotations

import hashlib
import io
import threading
from dataclasses import dataclass

import torch

from . import ImagePrompt, MMItem
from .config import MultimodalConfig


@dataclass
class PromptReplacement:
    full: list[int]
    attention_span: tuple[int, int] | None = None  # relative rows requiring bidirectional attention


def content_hash(feature: torch.Tensor, extra: bytes = b"") -> int:
    """Identify preprocessed pixels and their layout before reusing their computed KV."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(memoryview(feature.contiguous().view(torch.uint8).numpy()))
    digest.update(extra)
    return int.from_bytes(digest.digest(), "little") >> 1


def image_positions(length: int, blocks: list[tuple[int, int, int, int]]) -> tuple[torch.Tensor, int]:
    """Text advances all axes together. Each image spans its patch-grid height and width."""
    axes = torch.empty((3, length), dtype=torch.int32)
    cursor = step = 0
    for offset, rows, height, width in blocks:
        run = offset - cursor
        axes[:, cursor:offset] = torch.arange(step, step + run)
        step += run
        patch = torch.arange(rows)
        axes[0, offset:offset + rows] = step
        axes[1, offset:offset + rows] = step + patch // width
        axes[2, offset:offset + rows] = step + patch % width
        cursor = offset + rows
        step += max(height, width)
    axes[:, cursor:] = torch.arange(step, step + length - cursor)
    return axes, step - cursor


class MMProcessor:
    placeholder: list[int]

    def __init__(self, model_path: str, mm: MultimodalConfig):
        self.model_path = model_path
        self.mm = mm
        self._processor = None
        self._lock = threading.Lock()

    def _image_processor(self):
        from bigrabbit.models.register import image_model_config
        from transformers import AutoImageProcessor

        with self._lock:
            if self._processor is None:
                config = image_model_config(self.model_path, mmproj=self.mm.mmproj)
                settings = getattr(config, "preprocessor_config", None)
                if settings:
                    from transformers.models.auto.image_processing_auto import get_image_processor_class_from_name

                    cls = get_image_processor_class_from_name(settings["image_processor_type"])
                    self._processor = cls.from_dict(settings)
                else:
                    self._processor = AutoImageProcessor.from_pretrained(self.model_path)
        return self._processor

    def process(self, images: list) -> list[MMItem]:
        raise NotImplementedError

    def prompt_replacement(self, item: MMItem, start: int) -> PromptReplacement:
        raise NotImplementedError

    def positions(self, length: int, items: list[MMItem]) -> tuple[torch.Tensor, int] | None:
        return None

    def apply(self, input_ids: torch.Tensor, images: list[bytes]) -> tuple[torch.Tensor, ImagePrompt]:
        from PIL import Image, ImageOps

        ids, target = input_ids.tolist(), self.placeholder
        slots = []
        i = 0
        while i <= len(ids) - len(target):
            if ids[i:i + len(target)] == target:
                slots.append(i)
                i += len(target)
            else:
                i += 1
        if len(slots) != len(images):
            raise ValueError(f"prompt renders {len(slots)} image placeholders for {len(images)} images")

        decoded = []
        try:
            for raw in images:
                with Image.open(io.BytesIO(raw)) as source:
                    if getattr(source, "is_animated", False):
                        raise ValueError("image input requires a static image")
                    ImageOps.exif_transpose(source, in_place=True)
                    decoded.append(source.convert("RGB"))
        except Image.DecompressionBombError as exc:
            raise ValueError(str(exc)) from exc
        items = self.process(decoded)
        expanded, cursor = [], 0
        attention_spans = []
        for slot, item in zip(slots, items, strict=True):
            expanded.extend(ids[cursor:slot])
            start = len(expanded)
            replacement = self.prompt_replacement(item, start)
            item.offsets = [[start, start + len(replacement.full)]]
            if replacement.attention_span is not None:
                first, end = replacement.attention_span
                attention_spans.append((start + first, start + end))
            expanded.extend(replacement.full)
            cursor = slot + len(target)
        expanded.extend(ids[cursor:])
        axes, delta = self.positions(len(expanded), items) or (None, 0)
        return input_ids.new_tensor(expanded), ImagePrompt(items, axes, delta, attention_spans)


def get_mm_processor(model_path: str, text_model_only: bool = False, mmproj: str | None = None):
    from bigrabbit.models.register import image_model_config, image_processor_cls

    cls = None if text_model_only else image_processor_cls(model_path, mmproj)
    if cls is None:
        return None
    return cls(image_model_config(model_path, mmproj=mmproj), model_path, MultimodalConfig(text_model_only, mmproj))
