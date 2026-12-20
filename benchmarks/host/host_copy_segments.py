"""Public contract of HostStore / HostCopy: segmented host copies.

CPU only: alloc_pinned_tensor is replaced by a plain CPU allocator.
Exits non-zero when any check fails. Usage: python benchmarks/host/host_copy_segments.py [--seeds N] [--ops N]
"""

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from bigrabbit.kvcache import prefix_store as ps  # noqa: E402

ps.alloc_pinned_tensor = lambda *shape, dtype: torch.empty(*shape, dtype=dtype)

A = 512
RESULTS = {}
SEEN = {"alloc": 0, "failed": 0, "split": 0, "failed_with_free_bytes": 0, "split_view": 0}


def up(n):
    return -(-n // A) * A


def check(item, ok, detail):
    RESULTS.setdefault(item, [])
    if not ok:
        RESULTS[item].append(detail)
    return ok


class Model:
    """Black-box mirror of a store: live segments only, free space derived from them."""

    def __init__(self, budget):
        self.budget = budget
        self.live = {}

    def gaps(self):
        taken = sorted((o, o + up(n)) for segs in self.live.values() for o, n in segs if n)
        out, at = [], 0
        for lo, hi in taken:
            if lo > at:
                out.append((at, lo))
            at = max(at, hi)
        if at < self.budget:
            out.append((at, self.budget))
        return out

    def used(self):
        return sum(up(n) for segs in self.live.values() for _, n in segs)


def row_bounds(rows, units):
    bounds, base = {0}, 0
    for r in rows:
        bounds.update(base + u * r for u in range(units + 1))
        base += units * r
    return bounds


def segment_bound_ok(rows, units, holes, segments):
    sizes = [size for _, size in segments]
    if sum(sizes) != sum(rows) * units:
        return True  # The separate byte-count assertion reports this.
    limit = len(holes)
    if not units or len(set(rows)) < 2:
        return len(segments) <= limit

    # Preserve the old bound whenever one pass over the largest holes fits.
    pending = [(width, units) for width in reversed(rows)]
    for space in sorted((end - start for start, end in holes), reverse=True):
        space -= space % 512
        while pending:
            width, count = pending.pop()
            if width * count > space:
                pending.append((width, count - space // width))
                break
            space -= width * count
    if not pending:
        return len(segments) <= limit

    tails = dict(holes)
    for offset, size in sorted(segments):
        end = tails.pop(offset, None)
        after = offset + (size + 511) // 512 * 512
        if end is None or after > end:
            return False
        if after < end:
            tails[after] = end

    pieces = iter(sizes)
    left = 0
    for i, width in enumerate(rows):
        if i == 0 or rows[i - 1] != width:
            # A segment crossing the boundary counts in both groups.
            used = int(left > 0)
        left -= width * units
        while left < 0:
            used += 1
            if used > limit:
                return False
            left += next(pieces)
    return True


def segment_errors(model, rows, units, segs):
    """Contract properties of one fresh result, checked against the other live copies."""
    errs = []
    total = units * sum(rows)
    if sum(n for _, n in segs) != total:
        errs.append(("total", f"sum {sum(n for _, n in segs)} != {total}"))
    bounds, at = row_bounds(rows, units), 0
    for o, n in segs:
        if o % A:
            errs.append(("align", f"offset {o} not multiple of 512"))
        if at not in bounds:
            errs.append(("row", f"segment starts at layout byte {at}, inside a row"))
        at += n
        if o < 0 or o + n > model.budget:
            errs.append(("bounds", f"segment {(o, n)} outside [0, {model.budget})"))
    mine = sorted((o, o + n) for o, n in segs if n)
    other = sorted((o, o + n) for s in model.live.values() for o, n in s if n)
    for i in range(1, len(mine)):
        if mine[i][0] < mine[i - 1][1]:
            errs.append(("overlap", f"own segments overlap {mine[i - 1]} {mine[i]}"))
    for lo, hi in mine:
        for olo, ohi in other:
            if lo < ohi and olo < hi:
                errs.append(("overlap", f"segment [{lo},{hi}) overlaps live [{olo},{ohi})"))
    return errs


# ---------------------------------------------------------------- directed tests

def fresh(budget):
    return ps.HostStore(budget), Model(budget)


def do_alloc(store, model, rows, units, key, item):
    fit = store.fits(rows, units)
    segs = store.alloc(rows, units)
    check("fits_matches_alloc", fit == (segs is not None),
          f"{item}: fits({rows},{units})={fit} alloc={segs}")
    if segs is not None:
        for kind, msg in segment_errors(model, rows, units, segs):
            check(kind, False, f"{item}: alloc({rows},{units}) -> {segs}: {msg}")
        model.live[key] = segs
    check("used", store.used == model.used(), f"{item}: used {store.used} != {model.used()}")
    return segs


def do_free(store, model, key, item):
    store.free(model.live.pop(key))
    check("used", store.used == model.used(), f"{item}: after free used {store.used} != {model.used()}")


def test_lowest_address():
    item = "lowest_address"
    store, m = fresh(16384)
    exp = {"a": (0, 2048), "b": (2048, 2048), "c": (4096, 2048), "d": (6144, 1024)}
    for k, (o, n) in exp.items():
        segs = do_alloc(store, m, [1024], n // 1024, k, item)
        check(item, segs == [(o, n)], f"alloc {k} [1024]x{n // 1024} -> {segs}, want {[(o, n)]}")
    do_free(store, m, "a", item)
    do_free(store, m, "c", item)
    # free extents now [0,2048) [4096,6144) [7168,16384)
    for k, rows, units, want in (("e", [512], 2, (0, 1024)),
                                 ("f", [1024], 3, (7168, 3072)),
                                 ("g", [1024], 2, (4096, 2048)),
                                 ("h", [100], 3, (1024, 300)),
                                 ("i", [64, 32], 2, (1536, 192))):
        segs = do_alloc(store, m, rows, units, k, item)
        check(item, segs == [want], f"history a..d, free a,c, then {k}: alloc({rows},{units}) -> {segs}, want {[want]}")


def fragmented(budget, n, size):
    """Fill with n single-row copies of `size` bytes, free every other one starting at 0."""
    store, m = fresh(budget)
    for k in range(n):
        do_alloc(store, m, [size], 1, k, "fragment_setup")
    for k in range(0, n, 2):
        do_free(store, m, k, "fragment_setup")
    return store, m


def test_split():
    item = "split"
    store, m = fragmented(8192, 8, 1024)  # free extents 4 x 1024 at 0, 2048, 4096, 6144
    gaps = len(m.gaps())
    segs = do_alloc(store, m, [512], 8, "x", item)
    check(item, segs is not None and len(segs) <= gaps and sum(n for _, n in segs) == 4096,
          f"8 x [1024]x1, free 0,2,4,6; alloc([512],8) -> {segs} (free extents {gaps})")
    check(item, store.used == 8192, f"after split fill used {store.used} != 8192")
    check(item, store.alloc([512], 1) is None, "store full, alloc([512],1) did not fail")

    # general rows: unusable bytes only at each extent's tail
    store, m = fragmented(8192, 8, 1024)
    before = store.used
    check(item, store.alloc([700], 5) is None,
          "8 x [1024]x1, free 0,2,4,6: alloc([700],5) should fail (each 1024 extent holds one 700 row)")
    check("failure_no_side_effect", store.used == before, f"failed alloc changed used {before} -> {store.used}")
    segs = do_alloc(store, m, [700], 4, "y", item)
    check(item, segs is not None and len(segs) == 4 and all(n == 700 for _, n in segs),
          f"8 x [1024]x1, free 0,2,4,6, failed alloc([700],5): alloc([700],4) -> {segs}")


def test_exact_criterion():
    item = "exact_criterion"
    budget = 10 * 1024 + 300  # not a multiple of 512: usable 10240
    store, m = fresh(budget)
    check(item, store.alloc([1024], 11) is None, f"budget {budget}: alloc([1024],11) did not fail")
    segs = do_alloc(store, m, [1024], 10, "all", item)
    check(item, segs is not None, f"budget {budget}: alloc([1024],10) failed")
    check(item, store.alloc([512], 1) is None, f"budget {budget} full: alloc([512],1) did not fail")
    if segs is not None:
        do_free(store, m, "all", item)
    # fragmented: 5 holes of 1024 apart from each other
    store, m = fragmented(budget, 10, 1024)
    segs = do_alloc(store, m, [1024], 5, "holes", item)
    check(item, segs is not None and len(segs) == 5,
          f"budget {budget}, 10 x [1024]x1, free 0,2,4,6,8: alloc([1024],5) -> {segs}")
    check(item, store.alloc([1024], 1) is None, "after filling holes alloc([1024],1) did not fail")
    # row bigger than 512: free space 1024 at the tail cannot take a 2048 row, criterion still holds
    store, m = fresh(5 * 2048 + 1024)
    for k in range(5):
        do_alloc(store, m, [2048], 1, k, item)
    check(item, store.alloc([2048], 1) is None, "budget 11264, 5 x [2048]x1: alloc([2048],1) did not fail")
    do_free(store, m, 0, item)
    segs = do_alloc(store, m, [2048], 1, "again", item)
    check(item, segs == [(0, 2048)], f"budget 11264, 5 x [2048]x1, free first: alloc([2048],1) -> {segs}")


def test_zero_bytes():
    item = "zero_bytes"
    store, m = fresh(4096)
    for rows in ([512], [100, 300], [1024, 1024]):
        check(item, store.alloc(rows, 0) == [], f"alloc({rows},0) != []")
        check(item, store.fits(rows, 0) is True, f"fits({rows},0) is not True")
    do_alloc(store, m, [512], 8, "full", item)
    check(item, store.alloc([512], 0) == [] and store.used == 4096, "full store: alloc([512],0) != [] or used changed")


def test_failure_no_side_effect():
    item = "failure_no_side_effect"
    a, b = ps.HostStore(8192), ps.HostStore(8192)
    script = [("alloc", [1024], 1)] * 8 + [("free", 0), ("free", 2), ("free", 5)]
    held = [[], []]
    for i, store in enumerate((a, b)):
        for op in script:
            if op[0] == "alloc":
                held[i].append(store.alloc(op[1], op[2]))
            else:
                store.free(held[i][op[1]])
    probes = (([700], 4), ([1024], 4), ([4096], 1), ([512], 7), ([64, 2000], 2))
    for rows, units in probes:
        a.fits(rows, units)
        r = a.alloc(rows, units)
        check(item, r is None, f"probe alloc({rows},{units}) expected to fail, got {r}")
    check(item, a.used == b.used, f"probes changed used {b.used} -> {a.used}")
    for rows, units in (([1024], 1), ([512], 2), ([1024], 1), ([512], 1)):
        ra, rb = a.alloc(rows, units), b.alloc(rows, units)
        check(item, ra == rb, f"after failed probes alloc({rows},{units}) -> {ra}, twin without probes -> {rb}")


def test_free_merges():
    item = "free_merges"
    budget = 9000  # usable 8704
    store, m = fresh(budget)
    rng = random.Random(7)
    for k in range(40):
        do_alloc(store, m, [rng.choice([64, 100, 512, 700])], rng.randint(1, 3), k, item)
        if m.live and rng.random() < 0.4:
            do_free(store, m, rng.choice(list(m.live)), item)
    for k in list(m.live):
        do_free(store, m, k, item)
    check(item, store.used == 0, f"used {store.used} after freeing all")
    whole = (budget // A) * A
    segs = store.alloc([whole], 1)
    check(item, segs == [(0, whole)], f"after freeing all, alloc([{whole}],1) -> {segs}")


def make_copy(store, rows, units):
    views = [torch.empty((1, r), dtype=torch.uint8) for r in rows]
    comp = ps.Component("c", "kv", lambda: views)
    assert comp.row_bytes() == rows, "fixture: row_bytes of a [1, r] uint8 view must be r"
    return comp, ps.HostCopy(store, comp, units)


def layout_map(segs):
    """Layout byte -> store offset, via the segments in order."""
    starts, at = [], 0
    for o, n in segs:
        starts.append((at, o, n))
        at += n

    def where(p):
        for s, o, n in starts:
            if s <= p < s + n:
                return o + (p - s)
        raise IndexError(p)

    def gather(lo, hi):
        parts = [torch.arange(o + max(lo, s) - s, o + min(hi, s + n) - s)
                 for s, o, n in starts if n and s < hi and lo < s + n]
        return torch.cat(parts), len(parts)

    return where, gather


def copy_errors(store, copy, rows, units, rng, probes, sample=None):
    errs = []
    where, gather = layout_map(copy.segments)
    flat = store.buf.reshape(-1)
    base = store.buf.data_ptr()
    bases = [units * sum(rows[:f]) for f in range(len(rows))]
    pairs = [(f, u) for f in range(len(rows)) for u in range(units)]
    if sample is not None and len(pairs) > sample:
        pairs = rng.sample(pairs, sample)
    for f, u in pairs:
        r = rows[f]
        want = where(bases[f] + u * r)
        got = copy.row_offsets(u)[f]
        if got != want:
            errs.append(("row_offsets", f"row_offsets({u})[{f}]={got}, segment map says {want}"))
        v = copy.view(f, u, 1)
        if v[0].data_ptr() - base != got:
            errs.append(("row_offsets", f"view({f},{u},1)[0] starts at {v[0].data_ptr() - base}, row_offsets {got}"))
    for _ in range(probes):
        f = rng.randrange(len(rows))
        start = rng.randrange(units)
        count = rng.randint(1, units - start)
        lo = bases[f] + start * rows[f]
        hi = lo + count * rows[f]
        parts = copy.view(f, start, count)
        idx, crossed = gather(lo, hi)
        SEEN["split_view"] += crossed > 1
        if len(parts) != crossed:
            errs.append(("view", f"view({f},{start},{count}) has {len(parts)} tensors, crosses {crossed} segments"))
        if any(t.dtype != torch.uint8 or t.device.type != "cpu" for t in parts):
            errs.append(("view", f"view({f},{start},{count}) not host uint8"))
            continue
        got = torch.cat([t.reshape(-1) for t in parts])
        if got.numel() != hi - lo or not torch.equal(got, flat[idx]):
            errs.append(("view", f"view({f},{start},{count}) bytes differ from the segment layout"))
    return errs


def test_host_copy():
    item = "host_copy"
    store = ps.HostStore(8192)
    store.buf.copy_(torch.randint(0, 256, (8192,), dtype=torch.uint8))
    fillers = [store.alloc([1024], 1) for _ in range(8)]
    for k in (0, 2, 4, 6):
        store.free(fillers[k])
    rows, units = [512, 512], 4  # 4096 bytes over four 1024-byte extents
    comp, copy = make_copy(store, rows, units)
    check(item, copy.segments is not None and len(copy.segments) > 1,
          f"8 x [1024]x1, free 0,2,4,6; HostCopy rows {rows} units {units}: segments {copy.segments}")
    if copy.segments is not None:
        for kind, msg in copy_errors(store, copy, rows, units, random.Random(1), 40):
            check(item, False, f"split copy: {kind}: {msg}")
    used = store.used
    check(item, used == 8192, f"used {used} after the split copy")
    _, none = make_copy(store, [512], 1)
    check(item, none.segments is None and store.used == used, f"full store: HostCopy segments {none.segments}, used {store.used}")
    copy.refs += 1  # a second holder of the copy
    copy.release()
    check(item, store.used == used, f"non-last release changed used {used} -> {store.used}")
    copy.release()
    check(item, store.used == 4096, f"last release: used {store.used}, want 4096")
    _, again = make_copy(store, [512], 8)
    check(item, again.segments is not None, "space returned by release is not reusable")


# ---------------------------------------------------------------- randomized sequences

MODES = ("uniform512", "uniformR", "mixed", "hostcopy")


def gen_rows(rng, mode, R):
    if mode == "uniform512":
        return [R] * rng.randint(1, 3)
    if mode == "uniformR":
        return [R] * rng.randint(1, 3)
    return [rng.choice([32, 64, 100, 192, 512, 576, 700, 1024, 1100, 2048]) for _ in range(rng.randint(1, 4))]


def run_sequence(seed, mode, n_ops):
    rng = random.Random(seed)
    if mode == "uniform512":
        R = rng.choice([512, 1024, 1536, 2048, 4096])
        budget = R * rng.randint(6, 40) + rng.choice([0, 0, rng.randrange(1, 4096)])
    else:
        R = rng.choice([48, 100, 384, 700, 1000, 1500, 3000])
        budget = A * rng.randint(16, 160)
    store, twin, m = ps.HostStore(budget), ps.HostStore(budget), Model(budget)
    store.buf.copy_(torch.randint(0, 256, (budget,), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)))
    whole = (budget // A) * A
    log, copies, twins = [], {}, {}
    fail = [False]

    def bad(kind, msg):
        if not fail[0]:
            fail[0] = True
            tail = log[-25:]
            check(kind, False, f"seed {seed} mode {mode} budget {budget} op {len(log)}: {msg}; "
                               f"last {len(tail)} ops {tail}")
        else:
            RESULTS.setdefault(kind, [])

    for kind in ("align", "row", "bounds", "overlap", "total", "used", "fits_matches_alloc",
                 "lowest_address", "exact_criterion", "general_criterion", "segment_count",
                 "failure_no_side_effect", "free_merges"):
        RESULTS.setdefault(kind, [])
    if mode == "hostcopy":
        RESULTS.setdefault("host_copy", [])

    for step in range(n_ops):
        if fail[0]:
            break
        key = step
        if m.live and rng.random() < 0.4:
            k = rng.choice(list(m.live))
            log.append(("free", k))
            if mode == "hostcopy":
                copies.pop(k).release()
            else:
                store.free(m.live[k])
            twin.free(twins.pop(k))
            del m.live[k]
            if store.used != m.used():
                bad("used", f"after free used {store.used} != {m.used()}")
            continue

        rows = gen_rows(rng, mode, R)
        cap = max(1, budget // sum(rows) // rng.choice([1, 2, 4, 8]))
        units = rng.randint(1 if mode == "hostcopy" else 0, cap)
        total = units * sum(rows)
        gaps = m.gaps()
        used = store.used

        # failing probe the twin never sees: more bytes than the free space
        over = budget - used + 1
        prow = [over] if rng.random() < 0.5 else [A, over]
        pr = store.alloc(prow, 1)
        log.append(("probe", prow, 1))
        if pr is not None:
            bad("failure_no_side_effect", f"alloc({prow},1) beyond free bytes returned {pr}")
            break

        fit = store.fits(rows, units)
        if mode == "hostcopy":
            _, copy = make_copy(store, rows, units)
            segs = copy.segments
        else:
            segs = store.alloc(rows, units)
        tsegs = twin.alloc(rows, units)
        log.append(("alloc", rows, units, segs))
        SEEN["alloc"] += 1
        SEEN["failed"] += segs is None
        SEEN["split"] += segs is not None and len(segs) > 1
        SEEN["failed_with_free_bytes"] += segs is None and total <= budget - used

        if fit != (segs is not None):
            bad("host_copy" if mode == "hostcopy" else "fits_matches_alloc",
                f"fits({rows},{units})={fit} but result {segs}")
        if mode != "hostcopy" and segs != tsegs:
            bad("failure_no_side_effect", f"alloc({rows},{units}) -> {segs}, twin without fits/probes -> {tsegs}")
        if total == 0 and segs != []:
            bad("zero_bytes", f"alloc({rows},0) -> {segs}")
        whole_fit = [g for g in gaps if g[1] - g[0] >= total]
        if mode != "hostcopy" and total and whole_fit and segs != [(whole_fit[0][0], total)]:
            bad("lowest_address", f"alloc({rows},{units}) -> {segs}, free extents {gaps}, want [{(whole_fit[0][0], total)}]")
        if mode == "uniform512" and (segs is not None) != (total <= whole - used):
            bad("exact_criterion", f"alloc({rows},{units}) total {total}, usable {whole} - used {used}: got {segs}")
        if mode == "uniformR":
            room = sum((hi - lo) // rows[0] for lo, hi in gaps) * rows[0]
            if (segs is not None) != (total <= room):
                bad("general_criterion", f"rows all {rows[0]}: alloc({rows},{units}) total {total}, "
                                         f"whole-row room {room} in extents {gaps}: got {segs}")
        if mode == "mixed" and segs is None:
            sure = sum(max(0, hi - lo - (max(rows) - 1)) for lo, hi in gaps)
            if total <= sure:
                bad("general_criterion", f"alloc({rows},{units}) total {total} failed though extents {gaps} "
                                         f"hold {sure} bytes after losing < max row at each tail")
        if segs is not None:
            if not segment_bound_ok(rows, units, gaps, segs):
                bad("segment_count", f"alloc({rows},{units}) -> {len(segs)} segments, {len(gaps)} free extents {gaps}")
            for kind, msg in segment_errors(m, rows, units, segs):
                bad(kind, f"alloc({rows},{units}) -> {segs}: {msg}")
            if mode == "uniform512" and any(n % A for _, n in segs):
                bad("align", f"rows {rows} multiple of 512 but segment sizes {segs}")
            m.live[key] = segs
            twins[key] = tsegs if tsegs is not None else []
            if mode == "hostcopy":
                copies[key] = copy
                if units:
                    for kind, msg in copy_errors(store, copy, rows, units, rng, 3, sample=12):
                        bad("host_copy", f"{kind}: {msg}")
        elif tsegs is not None:
            twin.free(tsegs)
        if store.used != m.used():
            bad("used", f"used {store.used} != sum of rounded live segments {m.used()}")

    if not fail[0]:
        for k in list(m.live):
            if mode == "hostcopy":
                copies.pop(k).release()
            else:
                store.free(m.live[k])
            del m.live[k]
        segs = store.alloc([whole], 1) if whole else []
        if store.used != (whole if whole else 0) or segs != ([(0, whole)] if whole else []):
            bad("free_merges", f"after freeing all: alloc([{whole}],1) -> {segs}, used {store.used}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--ops", type=int, default=400)
    args = ap.parse_args()
    torch.manual_seed(0)
    for t in (test_lowest_address, test_split, test_exact_criterion, test_zero_bytes,
              test_failure_no_side_effect, test_free_merges, test_host_copy):
        t()
    for mode in MODES:
        for seed in range(args.seeds):
            run_sequence(seed, mode, args.ops)
    print("exercised:", SEEN)
    failed = False
    for item in sorted(RESULTS):
        errs = RESULTS[item]
        print(f"{'PASS' if not errs else 'FAIL'} {item}" + (f" ({len(errs)})" if errs else ""))
        for e in errs[:3]:
            print("   ", e)
        failed |= bool(errs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
