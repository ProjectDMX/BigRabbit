"""Check whether two free extents separated by one live page can be reused."""

from itertools import accumulate, product
from unittest.mock import patch

import torch

from bigrabbit.kvcache import prefix_store


LAYOUTS = {
    "DeepSeek V4.1": [18432, 4352] * 3 + [36864, 8704],
    "Flash-Next TP2": [32768] * 13 + [256] * 13,
    "Single GPU with index": [65536] * 12 + [512] * 12 + [4096] * 12,
}


def aligned(size):
    return (size + 511) // 512 * 512


def check(rows, a, b):
    page = sum(rows)
    budget = sum(aligned(n * page) for n in (a, 1, b))
    store = prefix_store.HostStore(budget)

    def reserve(n):
        fits = store.fits(rows, n)
        segments = store.alloc(rows, n)
        assert fits and segments, f"{n} pages, fits={fits}, alloc={segments}"
        ends = set(accumulate(width for width in rows for _ in range(n)))
        pos = 0
        for _, length in segments:
            pos += length
            assert length > 0 and pos in ends, f"invalid row boundary at {pos}"
        assert pos == n * page, f"got {pos} bytes, expected {n * page}"
        return segments

    def check_space(*groups):
        end = charged = 0
        for segments in groups:
            for start, length in sorted(segments):
                assert start >= end and start % 512 == 0, f"invalid start {start} after {end}"
                end = start + aligned(length)
                charged += aligned(length)
        assert end <= budget, f"last segment ends at {end} beyond {budget}"
        assert store.used == charged, f"used={store.used}, charged={charged}"

    left, middle, right = (reserve(n) for n in (a, 1, b))
    check_space(left, middle, right)
    store.free(left)
    store.free(right)
    check_space(middle)
    joined = reserve(a + b)
    check_space(joined + middle)
    store.free(joined)
    store.free(middle)
    assert store.used == 0, f"{store.used} bytes still charged"


def check_reservation(left, right, size, copies, allowed):
    requests = [(rows, units) for rows, units, count in copies for _ in range(count)]
    page = aligned(sum(requests[0][0]))
    store = prefix_store.HostStore(left + page + right)

    def block(size):
        grant = store.reserve(size, 0, ())
        assert grant and grant[1] == size, f"cannot reserve {size} bytes"
        return [tuple(grant)]

    front = block(left)
    middle = block(page)
    assert middle == [(left, page)]
    store.free(front)

    pause_bytes = sum(aligned(sum(rows) * units) for rows, units in requests)
    grant = store.reserve(size, pause_bytes, copies)
    if allowed:
        assert grant and grant[1] == size
        paused = [store.alloc(rows, units) for rows, units in requests]
        assert all(paused) and store.used == store.budget
        for segments in paused:
            store.free(segments)
        store.free([tuple(grant)])
    else:
        assert grant is None and store.used == page
        back = block(right)
        restored = block(left)
        assert back == [(left + page, right)] and restored == front
        store.free(back)
        store.free(restored)
    store.free(middle)
    assert store.used == 0


def main():
    failures = 0
    with patch.object(prefix_store, "alloc_pinned_tensor", torch.empty):
        for name, rows in LAYOUTS.items():
            passed = 0
            for a, b in product(range(1, 17), repeat=2):
                try:
                    check(rows, a, b)
                except AssertionError as error:
                    print(f"FAIL {name} {a}+{b} pages  {error}")
                    failures += 1
                else:
                    passed += 1
                    if (a, b) == (4, 7):
                        print(f"PASS {name} 4+7 pages")
            print(f"{name} passed {passed}/256")
        deepseek = LAYOUTS["DeepSeek V4.1"]
        check_reservation(114176, 342016, 228352, [(deepseek, 2, 1)], False)
        check_reservation(114176, 342528, 228352, [(deepseek, 2, 1)], True)
        check_reservation(113664, 343040, 228352, [(deepseek, 1, 2)], False)

        qwen_kv = [2048] * 6
        state = [36 * 1024] * 18 + [1024 * 1024] * 18
        page = sum(qwen_kv)
        for units, count, allowed in [(2, 1, False), (1, 2, True)]:
            copies = [(qwen_kv, units, count), (state, 1, 1)]
            check_reservation(2 * page, sum(state) + page, page, copies, allowed)
        print("Host reservations passed 5/5")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
