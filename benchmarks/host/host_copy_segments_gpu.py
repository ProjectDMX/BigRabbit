# Run from the project root with CUDA available: PYTHONPATH=python python benchmarks/host/host_copy_segments_gpu.py
"""Exercise the public prefix transfer API on alternating one-page holes."""

import torch

from bigrabbit.kvcache.prefix_store import (
    Component, CopyTask, HostCopy, HostSpan, HostStore, PrefixTransfer,
)


def occupied_ranges(segments):
    assert segments is not None
    ranges = []
    for offset, size in sorted(segments):
        assert size > 0 and (not ranges or offset >= ranges[-1][1]), (offset, size)
        start = offset
        if ranges and offset == ranges[-1][1]:
            start, _ = ranges.pop()
        ranges.append((start, offset + size))
    return ranges


def main():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1234)
    inputs = [
        torch.randint(-128, 128, (9, 32768), dtype=torch.int8, device=device)
        for _ in range(12)
    ] + [
        torch.rand((9, 128), dtype=torch.bfloat16, device=device)
        for _ in range(12)
    ]
    views = [x.clone() for x in inputs]
    rows = [x[0].nbytes for x in views]
    comp = Component("kv", "paged", lambda: views)
    store = HostStore(9 * sum(rows))
    pages = [HostCopy(store, comp, 1) for _ in range(9)]
    assert all(p.segments and p.refs == 1 for p in pages)
    holes = occupied_ranges(seg for p in pages[::2] for seg in p.segments)
    for page in pages[::2]:
        page.release()
    guards = pages[1::2]
    copy = HostCopy(store, comp, 5)
    assert occupied_ranges(copy.segments) == holes
    transfer = PrefixTransfer(device, staging_bytes=65536)

    def move(direction, requests):
        tasks = [CopyTask(comp, torch.tensor(ids, device=device, dtype=torch.int64), span)
                 for span, ids in requests]
        calls = []
        torch.cuda.synchronize(device)
        transfer.submit(direction, tasks, lambda: calls.append(True))
        transfer.drain()
        assert calls == [True], (direction, calls)

    def restore(label, requests):
        for view in views:
            view.zero_()
        move("h2d", [(span, dst) for span, _, dst in requests])
        for i, (original, view) in enumerate(zip(inputs, views)):
            expected = torch.zeros_like(original)
            for _, src, dst in requests:
                expected[dst] = original[src]
            assert torch.equal(view.view(torch.uint8), expected.view(torch.uint8)), (label, i)

    # Live neighbors expose writes that would otherwise round-trip through the same wrong offset.
    neighbors = [(HostSpan(p, 0, 1), [s], [d])
                 for p, s, d in zip(guards, [1, 3, 5, 6], [1, 2, 5, 8])]
    full = HostSpan(copy, 0, 5)
    src = [7, 2, 4, 0, 8]
    batch = neighbors + [(full, src, [3, 6, 0, 7, 4])]
    move("d2h", [(span, ids) for span, ids, _ in batch])
    restore("full and neighbors", batch)
    assert copy.refs == 1
    _, tail = full.split(1)
    middle, _ = tail.split(3)
    assert copy.refs == 3
    restore("middle", [(middle, src[1:4], [8, 1, 5])])

    for remaining in (2, 1, 0):
        copy.release()
        assert copy.refs == remaining
        if remaining:
            assert store.alloc(rows, 1) is None
    reclaimed = store.alloc(rows, 5)
    assert occupied_ranges(reclaimed) == holes
    store.free(reclaimed)
    for page in guards:
        page.release()
        assert page.refs == 0
    print("PASS fragmented INT8 KV: 5 holes, 4 live neighbors, 24 views, full and interior reads, callbacks, release")


if __name__ == "__main__":
    main()
