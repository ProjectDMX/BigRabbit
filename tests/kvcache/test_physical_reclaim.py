from contextlib import contextmanager

import pytest
import torch

from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, Units, granularity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = torch.device("cuda", 0)


@contextmanager
def three_blocks(stream=None):
    g = granularity(DEVICE)
    pool = PhysicalBlocks(3 * g, DEVICE, stream or torch.cuda.current_stream(DEVICE))
    try:
        yield pool, g
    finally:
        pool.close()


def region(pool, name, g):
    r = pool.region(name, 3 * g)
    data = r.tensor((3 * g,), (1,), torch.uint8)
    return Units([(r, 0, g, g)]), data.view(3, g)


def usage(pool, g, held):
    s = pool.status()
    assert s["budget_bytes"] == 3 * g
    assert s["held_bytes"] == held * g
    assert s["free_bytes"] + s["idle_bytes"] == (3 - held) * g
    return s["map_count"], s["unmap_count"]


def test_full_working_sets_stop_remapping_after_warmup():
    with three_blocks() as (pool, g):
        a, x = region(pool, "a", g)
        b, y = region(pool, "b", g)
        ids = [0, 1, 2]
        for turn in range(6):
            assert a.acquire(ids)
            if turn:
                assert torch.count_nonzero(x).item() == 0
            x.fill_(17)
            a.release(ids)
            assert b.acquire(ids)
            assert torch.count_nonzero(y).item() == 0
            y.fill_(29)
            b.release(ids)
            counts = usage(pool, g, 0)
            if turn == 1:
                warm = counts
            elif turn > 1:
                assert counts == warm
        del x, y


def test_batch_reuses_an_old_address_alongside_a_new_one():
    with three_blocks() as (pool, g):
        a, x = region(pool, "a", g)
        b, y = region(pool, "b", g)
        assert a.acquire([0, 1, 2])
        x.fill_(13)
        a.release([0, 2])
        for i in (0, 2):
            assert pool.acquire([(b, [i]), (a, [i])])
            usage(pool, g, 3)
            assert torch.count_nonzero(y[i]).item() == 0
            y[i].fill_(27)
            x[i].fill_(41)
            assert torch.all(y[i] == 27).item()
            assert torch.all(x[1] == 13).item()
            b.release([i])
            a.release([i])
        del x, y


def test_shared_block_survives_failed_batch_and_partial_reclaim():
    with three_blocks() as (pool, g):
        r = pool.region("history", 3 * g)
        x = r.tensor((3 * g,), (1,), torch.uint8)
        # Units 0 and 2 straddle opposite ends of the middle block.
        a = Units([(r, 3 * g // 4, g // 2, g // 2)])
        b, y = region(pool, "cache", g)
        assert a.acquire([0, 2])
        x[3 * g // 4 : 5 * g // 4].fill_(11)
        x[7 * g // 4 : 9 * g // 4].fill_(23)
        a.release([0])
        usage(pool, g, 2)
        assert not pool.acquire([(b, [1]), (a, [0])])
        usage(pool, g, 2)
        assert b.acquire([1])
        assert torch.count_nonzero(y[1]).item() == 0
        y[1].fill_(37)
        assert torch.all(x[7 * g // 4 : 9 * g // 4] == 23).item()
        a.release([2])
        usage(pool, g, 1)
        assert b.acquire([0, 2])
        assert torch.all(y[1] == 37).item()
        del x, y


def test_queued_writer_hands_off_to_another_stream_and_pool_can_reopen():
    writer = torch.cuda.Stream(device=DEVICE)
    reader = torch.cuda.Stream(device=DEVICE)
    ids = [0, 1, 2]
    for _ in range(2):
        with three_blocks(writer) as (pool, g):
            a, x = region(pool, "a", g)
            b, y = region(pool, "b", g)
            with torch.cuda.stream(writer):
                assert b.acquire(ids)
                y.fill_(47)
                b.release(ids)
                assert a.acquire(ids)
                for value in range(1, 33):
                    x.fill_(value)
                a.release(ids)
            with torch.cuda.stream(reader):
                assert b.acquire(ids)
                assert torch.count_nonzero(y).item() == 0
            del x, y
