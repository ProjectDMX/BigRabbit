"""MiniMax-H3 text to video with stereo sound on one GPU.

Encode, denoise and decode run one after another with optional transformer reuse.
The 50-layer text encoder and the 50-block denoiser stream their layers from pinned
host memory; everything else is loaded to the GPU once.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch import nn
from transformers import Qwen2TokenizerFast, Qwen3VLConfig, Qwen3VLTextModel

from bigrabbit.runtime.shards import ShardReader

from .inputs import load_reference
from .pipeline import VideoPipeline
from .weights import load

COMPONENTS = ("tokenizer", "text_encoder", "transformer", "scheduler", "audio_scheduler", "vae", "audio_vae")
# The denoiser is trained on the text encoder's hidden state after layer 50, before the final norm.
ENCODER_LAYERS = 50
ENCODER_PREFIX = "model.language_model."
HEIGHT, WIDTH, FRAMES, FPS = 480, 864, 124, 24


class MiniMaxH3(VideoPipeline):
    modalities = ("video", "audio")
    sigma_offset = 0
    vae_dtype = torch.bfloat16
    defaults = (WIDTH, HEIGHT, FRAMES, FPS)

    @staticmethod
    def matches(root: Path) -> bool:
        manifest = root / "modular_model_index.json"
        return manifest.is_file() and (
            json.loads(manifest.read_text(encoding="utf-8")).get("_class_name") == "MiniMaxH3ModularPipeline"
        )

    @staticmethod
    def validate_shape(width, height, frames):
        if width % 32 or height % 32 or frames % 17 != 5 or not 120 <= frames <= 360:
            raise ValueError("H3 needs width and height divisible by 32 and 17n+5 frames between 120 and 360")

    def generate(self) -> Path:
        self.validate_shape(self.width, self.height, self.frames)
        root = self.request.model
        missing = [name for name in COMPONENTS if not (root / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"{root} lacks MiniMax-H3 components: {', '.join(missing)}")
        # A tokenizer directory without its vocabulary still loads and encodes the prompt to nothing.
        tokenizer = root / "tokenizer"
        if not (tokenizer / "tokenizer.json").is_file() and not all(
            (tokenizer / name).is_file() for name in ("vocab.json", "merges.txt")
        ):
            raise FileNotFoundError(f"{tokenizer} is incomplete: needs tokenizer.json, or vocab.json and merges.txt")
        prompt = self.stage("encode", self.encode)
        latents = self.stage("denoise", self.denoise, *prompt)
        del prompt
        self.stage("decode", self.decode, *latents)
        return self.request.output

    def encode(self) -> tuple[torch.Tensor, torch.Tensor]:
        root, device = self.request.model, self.worker.device
        tokenizer = Qwen2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
        ids = torch.tensor(tokenizer(self.request.prompt, add_special_tokens=False)["input_ids"])
        config = Qwen3VLConfig.from_pretrained(root / "text_encoder", local_files_only=True).text_config
        config.num_hidden_layers = ENCODER_LAYERS
        with init_empty_weights(include_buffers=False):
            encoder = Qwen3VLTextModel(config)
        self.active = encoder
        encoder.rotary_emb.to(device)
        encoder.embed_tokens = nn.Identity()
        encoder.norm = nn.Identity()
        load(encoder, "layers", root / "text_encoder", device, ENCODER_PREFIX)
        embedding = ShardReader(str(root / "text_encoder"), torch.device("cpu"))
        try:
            embeds = embedding.get_tensor(f"{ENCODER_PREFIX}embed_tokens.weight")[ids]
        finally:
            embedding.close()
        hidden = encoder(
            inputs_embeds=embeds[None].to(device, torch.bfloat16),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=device),
            use_cache=False,
        ).last_hidden_state
        return hidden, torch.ones(len(ids), dtype=torch.long)

    def denoise(self, prompt_embeds: torch.Tensor, text_token_tags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Diffusers models import FlashInfer when it is installed, and that import initializes
        # CUDA; import them only after the worker has bound the GPU.
        from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
        from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3CoreDenoiseStep

        root = self.request.model
        dit = self.transformer(MiniMaxH3Transformer3DModel, "transformer_blocks", recapture_after_first=True)
        pipe = MiniMaxH3CoreDenoiseStep().init_pipeline(str(root))
        noise = {}
        if self.request.noise_file:
            from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
                audio_latent_num_frames, video_latent_num_frames,
            )

            frames = video_latent_num_frames(self.frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)
            ratio = pipe.vae_spatial_compression_ratio
            arrays = load_reference(self.request.noise_file, {
                "video": (1, pipe.vae_latent_channels, frames, self.height // ratio, self.width // ratio),
                "audio": (pipe.audio_channels * audio_latent_num_frames(self.frames), pipe.audio_latent_channels),
            }, metrics=self.metrics, digest_key="noise_sha256")
            # The sampler draws packed rows, but the pipeline takes channel-first audio.
            audio = arrays["audio"].reshape(pipe.audio_channels, -1, pipe.audio_latent_channels)
            noise = {"latents": arrays["video"], "audio_latents": audio.transpose(1, 2)}
        pipe.update_components(transformer=dit, **{
            name: self.scheduler(MiniMaxH3Scheduler.from_pretrained(str(root / name), local_files_only=True), modality)
            for name, modality in (("scheduler", "video"), ("audio_scheduler", "audio"))
        })
        self.active = pipe
        z = pipe(
            prompt_embeds=prompt_embeds, text_token_tags=text_token_tags,
            height=self.height, width=self.width, num_frames=self.frames, num_inference_steps=self.request.steps,
            generator=torch.Generator(device="cpu").manual_seed(self.request.seed),
            output=["latents", "audio_latents"], **noise,
        )
        return z["latents"], z["audio_latents"]

    def decode(self, latents: torch.Tensor, audio_latents: torch.Tensor) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
        from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3DecodeStep

        root, device = self.request.model, self.worker.device
        decode = MiniMaxH3DecodeStep().init_pipeline(str(root))
        self.active = decode
        decode.update_components(
            vae=AutoencoderKLMiniMaxH3.from_pretrained(
                str(root / "vae"), dtype=self.vae_dtype, local_files_only=True).to(device),
            audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(
                str(root / "audio_vae"), dtype=self.vae_dtype, local_files_only=True).to(device),
        )
        out = decode(latents=latents, audio_latents=audio_latents, output_type="np",
                     output=["videos", "audio", "sampling_rate"])
        self.write(out["videos"][0], audio=out["audio"][0].cpu(), audio_sample_rate=out["sampling_rate"])
