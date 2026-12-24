"""CPU checks for reproducible video inputs and WebM media."""


import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("diffusers")

from bigrabbit.video import MiniMaxH3, VideoRequest, Wan
from bigrabbit.video.inputs import load_reference
from bigrabbit.video.webm import encode_webm


def request(tmp_path, **kwargs):
    return VideoRequest(tmp_path, "rain", tmp_path / "test.mp4", 42, 3, 128, 128, 124, **kwargs)


def test_offline_execution_default(tmp_path, monkeypatch):
    from bigrabbit.cli import video

    assert request(tmp_path).execution == "streamed-cyclic"
    requests = []
    monkeypatch.setattr(video, "assign_gpu", lambda gpu: None)
    monkeypatch.setattr(video, "video_available", lambda prog: True)
    monkeypatch.setattr("bigrabbit.scheduler.video.generate", requests.append)
    args = ["--model", str(tmp_path), "--prompt", "rain", "--output", str(tmp_path / "rain.mp4")]
    assert video.main(args) == 0
    assert video.main([*args, "--execution", "streamed-eager"]) == 0
    assert [r.execution for r in requests] == ["streamed-cyclic", "streamed-eager"]


def test_decoder_defaults_and_overrides(tmp_path):
    assert MiniMaxH3(request(tmp_path), None).vae_dtype == torch.bfloat16
    assert Wan(request(tmp_path), None).vae_dtype == torch.float32
    assert MiniMaxH3(request(tmp_path, vae_dtype="fp32"), None).vae_dtype == torch.float32
    assert Wan(request(tmp_path, vae_dtype="bf16"), None).vae_dtype == torch.bfloat16


@pytest.mark.parametrize("value", [
    np.ones(4, np.float32), np.ones(3, np.float64), np.array([0, 1, np.nan], np.float32),
    np.array([None] * 3, object),
])
def test_invalid_reference(tmp_path, value):
    path = tmp_path / "reference.npz"
    np.savez(path, video=value)
    with pytest.raises(ValueError):
        load_reference(path, {"video": (3,)})


def test_schedule_uses_actual_sigmas(tmp_path):
    from diffusers import MiniMaxH3Scheduler

    path = tmp_path / "sigmas.npz"
    sigmas = np.array([1, 0.75, 0], np.float32)
    np.savez(path, video=sigmas)
    with pytest.raises(ValueError, match="audio"):
        MiniMaxH3(request(tmp_path, validate_schedule=path), None)
    np.savez(path, video=sigmas, audio=sigmas)
    flow = MiniMaxH3(request(tmp_path, validate_schedule=path), None)
    flow.scheduler(MiniMaxH3Scheduler(shift=3), "audio").set_timesteps(3, device="cpu")
    assert flow.metrics["validated_schedules"] == ["audio"]
    with pytest.raises(ValueError, match="video sigma"):
        flow.scheduler(MiniMaxH3Scheduler(shift=12)).set_timesteps(3, device="cpu")


@pytest.mark.parametrize("stereo", [False, True])
def test_webm_round_trip(tmp_path, stereo):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.webm"
    frames = np.zeros((12, 32, 64, 3), np.float32)
    kwargs = {"audio": torch.zeros(2, 16000), "audio_sample_rate": 32000} if stereo else {}
    encode_webm(frames, 24, path, **kwargs)
    repeat = tmp_path / "repeat.webm"
    encode_webm(frames, 24, repeat, **kwargs)
    assert path.read_bytes() == repeat.read_bytes()
    with av.open(str(path)) as container:
        assert len(container.streams.audio) == int(stereo)
        assert container.streams.video[0].average_rate == 24
        assert len(list(container.decode(video=0))) == 12
    if stereo:
        with av.open(str(path)) as container:
            audio = list(container.decode(audio=0))
            assert audio[0].sample_rate == 48000 and audio[0].layout.name == "stereo"
            assert sum(frame.samples for frame in audio) == 24000


def test_h3_supplied_noise_reaches_first_forward(tmp_path, monkeypatch):
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )

    class Probe(MiniMaxH3Transformer3DModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.register_to_config(patch_size=(1, 2, 2))
            self.param = torch.nn.Parameter(torch.ones(1))
            self.inputs = []

        def forward(self, hidden_states, audio_hidden_states, **kwargs):
            self.inputs.append((hidden_states[0].clone(), audio_hidden_states[0].clone()))
            return torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states)

    (tmp_path / "modular_model_index.json").write_text('{"_class_name":"MiniMaxH3ModularPipeline"}')
    for name, shift in (("scheduler", 12), ("audio_scheduler", 3)):
        MiniMaxH3Scheduler(shift=shift).save_pretrained(tmp_path / name)
    rng = np.random.default_rng(42)
    video = rng.standard_normal((1, 24, 37, 8, 8), dtype=np.float32)
    audio = rng.standard_normal((414, 32), dtype=np.float32)
    noise = tmp_path / "noise.npz"
    np.savez(noise, video=video, audio=audio)
    flow = MiniMaxH3(request(tmp_path, noise_file=noise), None)
    probe = Probe()
    monkeypatch.setattr(flow, "transformer", lambda *args, **kwargs: probe)
    flow.denoise(torch.zeros(1, 11, 5120), torch.ones(11, dtype=torch.long))
    assert len(probe.inputs) == 2
    packed = patchify_video_latents(torch.from_numpy(video), (1, 2, 2))
    assert torch.equal(probe.inputs[0][0], packed)
    assert torch.equal(probe.inputs[0][1], torch.from_numpy(audio))
