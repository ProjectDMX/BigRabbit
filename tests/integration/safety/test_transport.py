"""How forwards reach the native ring: their row layouts, and who owns the delivered rows."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("bigrabbit.safety._dmi", reason="needs the native DMI extension")

from bigrabbit.safety import dmi


def request(uid, prompt):
    return SimpleNamespace(uid=uid, prompt_len=prompt)


def test_verify_layout_uses_the_rows_the_round_already_read():
    starts, lengths = [9, 20, 4], [3, 0, 2]
    batch = SimpleNamespace(reqs=[request(5, 8), request(6, 9), request(7, 4)], query_rows=None,
                            query_starts_device=torch.tensor(starts), query_lengths_device=torch.tensor(lengths))
    want = dmi.layout_for(batch)
    assert want.uids == (5, 7) and want.token_ranges == ((9, 12), (4, 6)) and want.dim0_offsets == (0, 3)
    # A device tensor would synchronize, so the host copy has to be enough.
    batch.query_rows, batch.query_starts_device, batch.query_lengths_device = (starts, lengths), None, object()
    assert dmi.layout_for(batch) == want


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_delivered_rows_outlive_the_rounds_that_reuse_their_buffers():
    """Staged rows and held drafts are views. The transport may only recycle a buffer without any."""
    device = torch.device("cuda", torch.cuda.current_device())
    queue = dmi._dmi.BatchQueue()
    transport = dmi.Transport(queue, device, {})
    kept, addresses = [], set()
    try:
        for i in range(48):
            batch = SimpleNamespace(
                reqs=[SimpleNamespace(uid=u, prompt_len=1, cached_len=1 + 3 * i, device_len=4 + 3 * i) for u in range(8)],
                query_lengths_device=None, has_prefill=False, is_speculative_verify=False, observation_layout=None)
            transport.capture(batch, 15, torch.full((24, 513, 2), float(i), device=device), False, attention=True)
            transport.drain(retiring=True)
            (item,) = queue.drain_batches(64, 1000)
            addresses.add(item[7].data_ptr())
            if i % 3 == 0:
                kept.append((i, item[7][5:7].numpy()))
            del item
        assert len(addresses) < 48  # the pool did reuse the buffers nobody kept
        assert all((view == i).all() for i, view in kept)
    finally:
        transport.close()
