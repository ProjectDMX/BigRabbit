"""Wan2.1 text-to-video using the Diffusers scheduler, CFG loop and video processor."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights

from .pipeline import VideoPipeline


class Wan(VideoPipeline):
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

    def generate(self) -> Path:
        if self.width % 16 or self.height % 16 or (self.frames - 1) % 4:
            raise ValueError("Wan requires width and height divisible by 16 and 4n+1 frames")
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
        config = WanTransformer3DModel.load_config(root / "transformer", local_files_only=True)
        with init_empty_weights(include_buffers=False):
            dit = WanTransformer3DModel.from_config(config)
        self.active = dit
        dit.rope.to(self.worker.device)
        self.bind(dit, "blocks")
        scheduler = UniPCMultistepScheduler.from_pretrained(root / "scheduler", local_files_only=True)
        self.active = WanPipeline(tokenizer=None, text_encoder=None, vae=None, scheduler=self.scheduler(scheduler), transformer=dit)
        return self.active(
            prompt_embeds=positive, negative_prompt_embeds=negative, guidance_scale=5.0,
            width=self.width, height=self.height, num_frames=self.frames,
            num_inference_steps=self.request.steps,
            generator=torch.Generator(device="cpu").manual_seed(self.request.seed),
            output_type="latent",
        ).frames

    def decode(self, latents):
        from diffusers import AutoencoderKLWan
        from diffusers.video_processor import VideoProcessor

        vae = AutoencoderKLWan.from_pretrained(
            self.request.model / "vae", torch_dtype=torch.float32, local_files_only=True
        ).to(self.worker.device)
        self.active = vae
        vae.enable_tiling()
        shape = (1, vae.config.z_dim, 1, 1, 1)
        mean = latents.new_tensor(vae.config.latents_mean).view(shape)
        inv_std = 1.0 / latents.new_tensor(vae.config.latents_std).view(shape)
        video = vae.decode(latents / inv_std + mean, return_dict=False)[0]
        frames = VideoProcessor(vae_scale_factor=8).postprocess_video(video, output_type="np")[0]
        self.write(frames)
