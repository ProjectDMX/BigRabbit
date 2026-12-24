"""Exercise both H3 output heads with random weights, without a model snapshot."""

import inspect

import pytest
import torch


@pytest.mark.slow
@torch.inference_mode()
def test_h3_replay(tmp_path):
    from accelerate import init_empty_weights
    from diffusers import MiniMaxH3Transformer3DModel

    from bigrabbit.video.execution import ForwardRunner, GraphCache
    from bigrabbit.video.weights import load

    torch.manual_seed(56)
    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=128, hidden_size=256, num_layers=2,
        num_refiner_layers=1, ffn_dim=512, text_dim=32, time_embed_hidden_dim=256, time_embed_dim=128,
    )
    model.save_pretrained(tmp_path)
    reference = MiniMaxH3Transformer3DModel.from_pretrained(
        tmp_path, torch_dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    with init_empty_weights(include_buffers=False):
        dit = MiniMaxH3Transformer3DModel.from_config(model.config)
    dit.rope.cuda()
    stream = load(dit, "transformer_blocks", tmp_path, torch.device("cuda"), mode="streamed-graph")
    metrics = {"execution": "streamed-graph", "forwards": 0}
    runner = ForwardRunner(dit, stream, metrics, recapture_after_first=True)
    assert inspect.signature(dit.forward) == inspect.signature(reference.forward)
    rows = torch.arange(12, device="cuda")
    for i in range(101):
        # A shared first timestep becomes two distinct schedule values.
        timestep = torch.tensor([0.0] if i == 0 else [i / 101, 0.0], device="cuda")
        inputs = dict(
            hidden_states=torch.randn(1, 4, 96, device="cuda"),
            audio_hidden_states=torch.randn(1, 4, 32, device="cuda"),
            encoder_hidden_states=torch.randn(1, 4, 32, device="cuda"),
            timestep=timestep,
            timestep_indices=rows % timestep.numel(), token_tags=rows // 4,
            position_ids=torch.randn(12, 3, device="cuda"),
            video_indices=rows[:4], text_indices=rows[4:8], audio_indices=rows[8:],
            return_dict=False,
        )
        torch.testing.assert_close(dit(**inputs), reference(**inputs), rtol=0, atol=0)
    torch.cuda.synchronize()
    runner.close()
    assert "fallback" not in metrics
    assert metrics["graph_captures"] == 2
    assert metrics["graph_replays"] == 101

    # Serve two more requests with different prompt embeddings, sharing the
    # transformer and the graph for the native two-timestep layout.
    cache = GraphCache(1)
    for hit in (False, True):
        metrics = dict(execution="streamed-graph", forwards=0, width=96, height=96, frames=124)
        runner = ForwardRunner(dit, stream, metrics, recapture_after_first=True, cache=cache)
        inputs["encoder_hidden_states"] = torch.randn_like(inputs["encoder_hidden_states"])
        for values in ([0.0], [0.5, 0.0], [0.7, 0.0]):
            inputs["timestep"] = torch.tensor(values, device="cuda")
            inputs["timestep_indices"] = rows % len(values)
            torch.testing.assert_close(dit(**inputs), reference(**inputs), rtol=0, atol=0)
        runner.close()
        assert metrics.get("graph_cache_hit", False) == hit
        assert metrics.get("graph_captures", 0) == int(not hit)
        assert metrics["graph_replays"] == 2
