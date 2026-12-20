import pytest


@pytest.mark.parametrize("mode", ["gdn", "kda-vk", "kda-kv"])
def test_packed_recurrent_checkpoints_match_prefix_endpoints(mode):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from bigrabbit.kernel.fla import RecurrentCheckpoints, chunk_gated_delta_rule, chunk_kda

    device = torch.device("cuda")
    ends = (0, 82, 213, 230)
    q = torch.zeros((1, ends[-1], 1, 128), dtype=torch.bfloat16, device=device)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0] = 1
    k[..., 127] = 1
    unit_key = q.new_tensor([0.75, 0.5, 0.25, 0.25, 0.25])
    # Consecutive impulses on either side of a boundary write different value channels.
    for channel, token in enumerate((63, 64, 145, 146, 209, 210, 223), start=11):
        k[0, token, 0].zero_()
        k[0, token, 0, :5] = unit_key
        v[0, token, 0, channel] = 129 / 128
    g = torch.zeros(q.shape[:3] if mode == "gdn" else q.shape, dtype=torch.float32, device=device)
    beta = torch.ones(q.shape[:3], dtype=q.dtype, device=device)
    initial = torch.zeros((3, 1, 128, 128), dtype=torch.float32, device=device)
    initial[:, 0, 31, 37] = initial.new_tensor([0.5, -0.5, 0.75])

    def run(start, stop, offsets, initial_states, checkpoints=None):
        inputs = [x[:, start:stop].contiguous() for x in (q, k, v, g, beta)]
        states = initial_states.clone()
        cu = torch.tensor(offsets, dtype=torch.int64, device=device)
        options = dict(initial_state=states, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        if checkpoints is not None:
            options["checkpoints"] = checkpoints
        if mode == "gdn":
            indices = torch.arange(len(offsets) - 1, dtype=torch.int32, device=device)
            output, _, _ = chunk_gated_delta_rule(*inputs, initial_state_indices=indices, **options)
            return output, states
        return chunk_kda(*inputs, output_final_state=True, state_v_first=(mode == "kda-vk"), **options)

    sentinel = -3.25
    storage = initial.new_full((5, 2, 1, 128, 128), sentinel)
    pool = storage[:, 1]
    checkpoints = RecurrentCheckpoints(
        states=pool, request_offsets=torch.tensor([0, 1, 4, 4], dtype=torch.int32, device=device),
        token_offsets=torch.tensor([64, 146, 146, 210], dtype=torch.int32, device=device),
        slots=torch.tensor([3, 2, 4, 0], dtype=torch.int32, device=device),
    )
    plain = tuple(t.clone() for t in run(0, ends[-1], ends, initial))
    tracked = run(0, ends[-1], ends, initial, checkpoints)
    for actual, expected in zip(tracked, plain, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    for seq, boundary, channel, slots in [(0, 64, 11, (3,)), (1, 146, 13, (2, 4)), (1, 210, 15, (0,))]:
        start = ends[seq]
        _, endpoint = run(start, boundary, (0, boundary - start), initial[seq:seq + 1])
        matrix = endpoint[0, 0].T if mode == "kda-kv" else endpoint[0, 0]
        witness = matrix[channel, 0]
        # The unit key's 3/4 lane times 129/128 lies between adjacent BF16 values.
        assert witness != witness.bfloat16().float(), (mode, boundary, witness)
        for slot in slots:
            torch.testing.assert_close(pool[slot], endpoint[0], atol=0, rtol=0)
    assert torch.all(storage[:, 0] == sentinel) and torch.all(pool[1] == sentinel)
