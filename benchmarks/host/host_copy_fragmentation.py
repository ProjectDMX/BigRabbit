"""Exercise mixed-width host copies on CPU."""
import torch
from bigrabbit.kvcache import prefix_store as ps


def component(kind, rows, units):
    views = [torch.empty((units, width), dtype=torch.uint8) for width in rows]
    return ps.Component(kind, kind, lambda: views)


def check_fragmented(store, kind, rows, units):
    assert store.fits(rows, units)
    copy = ps.HostCopy(store, component(kind, rows, units), units)
    assert copy.segments and len(copy.segments) > 1

    offsets = [copy.row_offsets(unit) for unit in range(units)]
    base = copy.view(0, 0, 1)[0].data_ptr() - offsets[0][0]
    for family, width in enumerate(rows):
        for unit in range(units):
            row, = copy.view(family, unit, 1)
            assert row.dtype == torch.uint8 and row.numel() == width
            assert row.data_ptr() == base + offsets[unit][family]
            row.flatten().view(torch.int16).fill_(family * units + unit)

    for family, width in enumerate(rows):
        parts = copy.view(family, 0, units)
        data = torch.cat([part.flatten() for part in parts]).view(units, width)
        for unit in range(units):
            assert (data[unit].view(torch.int16) == family * units + unit).all()
    copy.release()


# Flash-Next TP2 INT8 with MTP. Each hole fits just 13 full data rows.
kv = [32768] * 13 + [256] * 13
deepseek_v41_flash_tp1 = [18432, 4352] * 3 + [36864, 8704]
qwen38_int8_tp1_with_index = [65536] * 12 + [512] * 12 + [4096] * 12


def aligned(size):
    return (size + 511) // 512 * 512


def paged(rows, tail_pages):
    page = aligned(sum(rows))
    budget = 2 * page + aligned(sum(rows) * tail_pages)
    store = ps.HostStore(budget)
    first, middle, last = [store.alloc(rows, n) for n in (1, 1, tail_pages)]
    assert first and middle and last and store.used == budget
    store.free(first)
    store.free(last)
    assert store.used == page
    check_fragmented(store, "paged", rows, 1 + tail_pages)
    assert store.used == page
    store.free(middle)
    assert store.used == 0


def many_holes():
    rows = deepseek_v41_flash_tp1
    pair = 2 * sum(rows)
    store = ps.HostStore(95 * pair)
    copies = [store.alloc(rows, 2) for _ in range(95)]
    assert all(copies) and store.used == 95 * pair
    for spans in copies[::2]:
        store.free(spans)
    assert store.used == 47 * pair
    check_fragmented(store, "paged", rows, 95)
    assert store.used == 47 * pair
    for spans in copies[1::2]:
        store.free(spans)
    assert store.used == 0


def mixed_state():
    # Scale 48 KiB and 2 MiB by 1/32. Only the first hole fits a large row.
    small = [1536] * 30
    large = [65536] * 30
    store = ps.HostStore(sum(large) + 512 + sum(small) + 512)
    first = store.alloc(large, 1)
    middle = store.alloc([512], 1)
    store.free(first)
    check_fragmented(store, "boundary_state", small + large + [8], 1)
    assert store.used == 512
    store.free(middle)
    assert store.used == 0


def reserved():
    page = aligned(sum(kv))
    store = ps.HostStore(2 * page)
    segment, = store.alloc([2 * page], 1)
    lease = list(segment)
    copy = ps.HostCopy(store, component("paged", kv, 1), 1, lease=lease)
    assert copy.segments and copy.segments[0][0] == segment[0]
    assert lease == [segment[0] + page, page] and store.used == 2 * page
    copy.release()
    assert store.used == page
    store.free([tuple(lease)])
    assert store.used == 0


if __name__ == "__main__":
    ps.alloc_pinned_tensor = torch.empty
    torch.set_num_threads(1)
    paged(kv, 1)
    for tail in (4, 2, 1):
        paged(deepseek_v41_flash_tp1, tail)
    paged(qwen38_int8_tp1_with_index, 1)
    many_holes()
    mixed_state()
    reserved()
