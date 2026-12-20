from dataclasses import dataclass


@dataclass(frozen=True)
class MultimodalConfig:
    text_model_only: bool = False
    mmproj: str | None = None
