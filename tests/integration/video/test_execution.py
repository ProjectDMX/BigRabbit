"""Exercise the real copy engine and full-forward capture with small deterministic weights."""

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.slow
MODES = ["resident-eager", "resident-graph", "streamed-sync", "streamed-eager", "streamed-cyclic", "streamed-graph"]


class Tiny(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(count)])

    def forward(self, hidden_states, timestep, encoder_hidden_states):
        x = hidden_states + timestep + encoder_hidden_states
        for block in self.blocks:
            x = block(x)
        return x, x * 2


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_changing_inputs(tmp_path, mode, count):
    from safetensors.torch import save_file

    from bigrabbit.video.execution import ForwardRunner
    from bigrabbit.video.weights import load

    torch.manual_seed(77)
    ref = Tiny(count).bfloat16().cuda()
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = Tiny(count)
    model._keep_in_fp32_modules = []
    device = torch.device("cuda")
    stream = load(model, "blocks", tmp_path, device, mode=mode)
    metrics = dict(execution=mode, forwards=0)
    runner = ForwardRunner(model, stream, metrics)
    snapshots = []
    for i in range(101):
        x = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
        t = x.new_tensor([i / 100])
        context = torch.randn_like(x)
        pred = model(x, t, encoder_hidden_states=context)
        if i == 0:
            first, expected = pred, ref(x, t, context)
        torch.testing.assert_close(pred, ref(x, t, context), rtol=0, atol=0)
        if i in (5, 100):
            snapshots.append(torch.cuda.memory_allocated())
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    assert "fallback" not in metrics, metrics
    assert snapshots[1] <= snapshots[0], snapshots
    if mode.endswith("-graph"):
        model(x[:1], t, encoder_hidden_states=context[:1])
        assert "fallback" in metrics
    torch.cuda.synchronize()
    runner.close()
    assert len(metrics["forward_ms"]) == metrics["forwards"]


@torch.inference_mode()
def test_failed_capture_recovers_eager(tmp_path):
    from safetensors.torch import save_file

    from bigrabbit.video.execution import ForwardRunner
    from bigrabbit.video.weights import load

    class RaisesDuringCapture(Tiny):
        def forward(self, x):
            x = self.blocks[0](x)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("intentional partial forward")
            return (self.blocks[1](x),)

    ref = RaisesDuringCapture(2).cuda().bfloat16()
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = RaisesDuringCapture(2)
    model._keep_in_fp32_modules = []
    stream = load(model, "blocks", tmp_path, torch.device("cuda"), mode="streamed-graph")
    metrics = {"execution": "streamed-graph", "forwards": 0}
    runner = ForwardRunner(model, stream, metrics)
    for _ in range(2):
        x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(model(x), ref(x), atol=0, rtol=0)
    torch.cuda.synchronize()
    runner.close()
    assert metrics["execution"] == "streamed-cyclic"
    assert metrics["fallback"]


@torch.inference_mode()
def test_persistent_replay_and_eviction(tmp_path):
    from safetensors.torch import save_file

    from bigrabbit.video.execution import ForwardRunner, GraphCache
    from bigrabbit.video.weights import load

    ref = Tiny(4).bfloat16().cuda()
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = Tiny(4)
    model._keep_in_fp32_modules = []
    stream = load(model, "blocks", tmp_path, torch.device("cuda"), mode="streamed-graph")
    cache = GraphCache(2)
    # Revisit A before C. B must be evicted even with the same spatial dimensions.
    for n, hit, evict in [(2, False, False), (2, True, False), (3, False, False),
                          (2, True, False), (4, False, True), (3, False, True)]:
        metrics = dict(execution="streamed-graph", forwards=0, width=96, height=96, frames=9)
        runner = ForwardRunner(model, stream, metrics, cache=cache, recapture_after_first=True)
        for i in range(4):
            x = torch.randn(n, 16, device="cuda", dtype=torch.bfloat16)
            t = torch.randn(1 if i == 0 else n, 1, device="cuda", dtype=x.dtype)
            context = torch.randn_like(x)
            torch.testing.assert_close(model(x, t, context), ref(x, t, context), atol=0, rtol=0)
        runner.close()
        assert metrics.get("graph_cache_hit", False) == hit
        assert metrics.get("graph_captures", 0) == int(not hit)
        assert metrics.get("graph_evictions", 0) == int(evict)
        assert metrics["graph_replays"] == 3
        assert len(cache.entries) <= 2
