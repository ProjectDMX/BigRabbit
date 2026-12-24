"""VP9 video with optional stereo Opus audio for video comparisons."""

from fractions import Fraction

import numpy as np


def encode_webm(frames, fps, output, *, audio=None, audio_sample_rate=None):
    import av

    with av.open(str(output), "w") as container:
        # WebM otherwise embeds random identifiers, breaking repeat comparisons.
        container.flags |= av.container.Flags.bitexact.value
        video = container.add_stream("libvpx-vp9", rate=fps)
        video.height, video.width = frames.shape[1:3]
        video.pix_fmt = "yuv420p"
        if audio is not None:
            if not audio_sample_rate or audio.ndim != 2 or audio.shape[0] != 2:
                raise ValueError("expected stereo audio and a sample rate")
            sound = container.add_stream("libopus", rate=48000)
            sound.layout = "stereo"
        for index, pixels in enumerate(frames):
            rgb = (pixels.clip(0, 1) * 255 + 0.5).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            container.mux(video.encode(frame))
        container.mux(video.encode())
        if audio is not None:
            pcm = audio.float().contiguous().cpu().numpy()
            samples = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="stereo")
            samples.sample_rate = audio_sample_rate
            samples.time_base = Fraction(1, audio_sample_rate)
            samples.pts = 0
            container.mux(sound.encode(samples))
            container.mux(sound.encode())
