import struct

import pytest


@pytest.mark.parametrize("limit", [None, 7.0], ids=["ordinary", "clipped"])
def test_q8_0_routed_swiglu_rounds_after_activation(limit):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from bigrabbit.moe.expert_format import ExpertLayout, ExpertMath, GgufExpertState, bind_expert_method

    device = torch.device("cuda")
    hidden, intermediate = 2048, 512

    def bank(rows, columns, blocks):
        blocks_per_row = columns // 32
        data = bytearray(rows * blocks_per_row * 34)
        for row, block, scale, coefficient in blocks:
            # Weight lane 1 establishes the Q8_0 scale and multiplies an inactive input.
            struct.pack_into("<ebb", data, (row * blocks_per_row + block) * 34, scale, coefficient, 127)
        return torch.frombuffer(data, dtype=torch.uint8).reshape(1, -1).to(device)

    weights = {
        "gate_up": bank(2 * intermediate, hidden, [
            (0, 0, 1, 1), (0, 1, 1 / 1024, 61), (32, 0, 1, 8), (64, 0, 1, -8),
            (intermediate, 0, 1 / 4, 5), (intermediate, 1, 1 / 1024, 12),
            (intermediate + 32, 0, 1, 9), (intermediate + 64, 0, 1, -9),
        ]),
        "down": bank(hidden, intermediate, [(row, row, 1, 1) for row in range(3)]),
    }
    method = bind_expert_method(
        ExpertMath(activation_limit=limit), ExpertLayout("gguf", hidden, intermediate, 1),
        GgufExpertState(layer_types=((8, 8),), hidden=hidden, intermediate=intermediate),
        device=device, backend="offload",
    ).for_layer(0)

    x = torch.zeros((128, hidden), dtype=torch.bfloat16, device=device)
    x[:, [31, 63]] = 127  # Both active Q8_1 input blocks have exactly unit scale.
    x[:, [0, 32]] = 1
    x[1::2, 32] = -1
    gate = torch.tensor([[1 + 61 / 1024, 8, -8], [1 - 61 / 1024, 8, -8]], dtype=torch.float64, device="cpu")
    up = torch.tensor([[1.25 + 12 / 1024, 9, -9], [1.25 - 12 / 1024, 9, -9]], dtype=torch.float64, device="cpu")
    if limit is not None:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)

    def activated(g, u):
        return (g * torch.sigmoid(g) * u).bfloat16()

    reference = activated(gate, up)
    g, u = gate[0, 0], up[0, 0]
    assert reference[0, 0] == 127 / 128  # Down projects this value with Q8_1 scale exactly 1/128.
    assert activated(g.bfloat16().double(), u) == activated(g, u.bfloat16().double()) == 255 / 256
    expected = torch.zeros(x.shape, dtype=x.dtype, device="cpu")
    expected[::2, :3] = reference[0]
    expected[1::2, :3] = reference[1]
    for count in (1, 128):
        expert_rows = torch.zeros((count, 1), dtype=torch.int32, device=device)
        route_weights = torch.ones((count, 1), dtype=torch.float32, device=device)
        result = method.run(x[:count], expert_rows, route_weights, weights, {})
        assert result.dtype == x.dtype
        torch.testing.assert_close(result.cpu(), expected[:count], rtol=0, atol=0)
