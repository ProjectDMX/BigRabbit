import pytest


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_qwen4_router_preserves_close_scores(device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from bigrabbit.layers.linear import LinearReplicated
    from bigrabbit.models.qwen3_5_moe.moe import Fp32ExpertRouter

    experts = torch.tensor([[1, 0], [1, 1 / 256], [0, 1]], dtype=torch.float64)
    shared = torch.tensor([[1, 1 / 512]], dtype=torch.float64)
    rows = torch.tensor([[1, 0.5], [1, -0.5], [-1, 1]], dtype=torch.bfloat16)
    expert_ref = rows.double() @ experts.T
    shared_ref = rows.double() @ shared.T
    # The first row's winning score exceeds the runner-up by 1/512. BF16 ties them at 1.
    winner, runner_up = expert_ref[0, 1], expert_ref[0, 0]
    assert winner > runner_up and winner.bfloat16() == runner_up.bfloat16()

    expert_gate = LinearReplicated(2, 3, has_bias=False)
    shared_gate = LinearReplicated(2, 1, has_bias=False)
    expert_gate.weight = experts.to(device=device, dtype=torch.bfloat16)
    shared_gate.weight = shared.to(device=device, dtype=torch.bfloat16)
    router = Fp32ExpertRouter(expert_gate, shared_gate)
    router.merge()

    for count in (1, 128, 400):
        order = torch.arange(count) % len(rows)
        logits, shared_logits = router.forward(rows[order].to(device))
        assert logits.dtype == shared_logits.dtype == torch.float32
        assert shared_logits.shape in ((count,), (count, 1))
        torch.testing.assert_close(logits.cpu().double(), expert_ref[order], atol=0, rtol=0)
        actual_shared = shared_logits.cpu().double().reshape(count, 1)
        torch.testing.assert_close(actual_shared, shared_ref[order], atol=0, rtol=0)
