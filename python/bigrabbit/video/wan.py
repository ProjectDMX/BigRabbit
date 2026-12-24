"""Wan2.1 text-to-video using the Diffusers scheduler, CFG loop and video processor."""

import json
from pathlib import Path

import torch

from .inputs import load_reference
from .pipeline import VideoPipeline


class Wan(VideoPipeline):
    sigma_offset = 1
    defaults = (832, 480, 81, 16)

    @staticmethod
    def matches(root: Path) -> bool:
        index = root / "model_index.json"
        if not index.is_file():
            return False
        metadata = json.loads(index.read_text(encoding="utf-8"))
        return (metadata.get("_class_name") == "WanPipeline"
                and metadata.get("transformer") == ["diffusers", "WanTransformer3DModel"]
                and not metadata.get("transformer_2")
                and metadata.get("scheduler") == ["diffusers", "UniPCMultistepScheduler"])

    @staticmethod
    def validate_shape(width, height, frames):
        if width % 16 or height % 16 or (frames - 1) % 4:
            raise ValueError("Wan requires width and height divisible by 16 and 4n+1 frames")

    def generate(self) -> Path:
        self.validate_shape(self.width, self.height, self.frames)
        prompt = self.stage("encode", self.encode)
        latents = self.stage("denoise", self.denoise, *prompt)
        del prompt
        self.stage("decode", self.decode, latents)
        return self.request.output

    def encode(self):
        from diffusers import WanPipeline
        from transformers import AutoTokenizer, UMT5EncoderModel

        root, device = self.request.model, self.worker.device
        tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        encoder = UMT5EncoderModel.from_pretrained(
            root / "text_encoder", dtype=torch.bfloat16, local_files_only=True
        ).to(device)
        self.active = WanPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, scheduler=None)
        return self.active.encode_prompt(prompt=self.request.prompt, negative_prompt="", device=device,
                                         max_sequence_length=512, do_classifier_free_guidance=True)

    def denoise(self, positive, negative):
        from diffusers import UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

        root = self.request.model
        dit = self.transformer(WanTransformer3DModel, "blocks")
        scheduler = UniPCMultistepScheduler.from_pretrained(root / "scheduler", local_files_only=True)
        self.active = WanPipeline(tokenizer=None, text_encoder=None, vae=None, scheduler=self.scheduler(scheduler), transformer=dit)
        latents = None
        if self.request.noise_file:
            scale = self.active.vae_scale_factor_spatial
            frames = (self.frames - 1) // self.active.vae_scale_factor_temporal + 1
            shape = (1, dit.config.in_channels, frames, self.height // scale, self.width // scale)
            latents = load_reference(
                self.request.noise_file, {"video": shape}, metrics=self.metrics, digest_key="noise_sha256",
            )["video"]
        return self.active(
            prompt_embeds=positive, negative_prompt_embeds=negative, guidance_scale=5.0,
            width=self.width, height=self.height, num_frames=self.frames,
            num_inference_steps=self.request.steps,
            generator=torch.Generator(device="cpu").manual_seed(self.request.seed),
            output_type="latent", latents=latents,
        ).frames

    def decode(self, latents):
        from diffusers import AutoencoderKLWan
        from diffusers.video_processor import VideoProcessor

        vae = AutoencoderKLWan.from_pretrained(
            self.request.model / "vae", torch_dtype=self.vae_dtype, local_files_only=True
        ).to(self.worker.device)
        self.active = vae
        vae.enable_tiling()
        shape = (1, vae.config.z_dim, 1, 1, 1)
        mean = latents.new_tensor(vae.config.latents_mean).view(shape)
        inv_std = 1.0 / latents.new_tensor(vae.config.latents_std).view(shape)
        video = vae.decode((latents / inv_std + mean).to(self.vae_dtype), return_dict=False)[0]
        frames = VideoProcessor(vae_scale_factor=8).postprocess_video(video, output_type="np")[0]
        self.write(frames)
