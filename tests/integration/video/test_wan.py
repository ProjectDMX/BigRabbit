"""Compare the actual Wan2.1 forward (including precision exceptions) with Diffusers."""

import gc
import os
from pathlib import Path

import pytest
import torch

ROOT = os.environ.get("BR_WAN_MODEL")
pytestmark = [pytest.mark.needs_weights, pytest.mark.skipif(not ROOT, reason="set BR_WAN_MODEL to Wan 1.3B")]


@torch.inference_mode()
def test_reference_forward():
    from accelerate import init_empty_weights
    from diffusers import WanTransformer3DModel

    from bigrabbit.video.execution import ForwardRunner
    from bigrabbit.video.weights import load

    root = Path(ROOT) / "transformer"
    device = torch.device("cuda")
    reference = WanTransformer3DModel.from_pretrained(
        root, local_files_only=True, torch_dtype=torch.bfloat16
    ).eval().to(device)
    config = reference.config
    torch.manual_seed(42)
    x = torch.randn(1, 16, 2, 8, 8, device=device, dtype=torch.bfloat16)
    args = [dict(hidden_states=x, timestep=torch.tensor([t], device=device),
                 encoder_hidden_states=torch.randn(1, 32, config.text_dim, device=device, dtype=x.dtype),
                 return_dict=False) for t in range(999, 90, -9)]
    expected = [reference(**a)[0] for a in args]
    del reference
    gc.collect()
    for mode in ("resident-eager", "resident-graph", "streamed-sync", "streamed-eager",
                 "streamed-cyclic", "streamed-graph"):
        with init_empty_weights(include_buffers=False):
            model = WanTransformer3DModel.from_config(config)
        model.rope.to(device)
        stream = load(model, "blocks", root, device, mode=mode)
        metrics = {"execution": mode, "forwards": 0}
        runner = ForwardRunner(model, stream, metrics)
        cases = args if mode.endswith("-graph") else args[:3]
        actual = [model(**a)[0] for a in cases]
        torch.cuda.synchronize()
        runner.close()
        assert "fallback" not in metrics, metrics
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, atol=0, rtol=0, msg=lambda msg: f"{mode}: {msg}")
        del model, stream, runner
        gc.collect()
