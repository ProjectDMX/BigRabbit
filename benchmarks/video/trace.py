"""Summarize each CUDA graph launch in a single-process Nsight Systems SQLite trace."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def covered_ns(intervals):
    total = cursor = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(cursor, start))
        cursor = max(cursor, end)
    return total


def launches(db):
    kernels = defaultdict(list)
    copies = defaultdict(list)
    sizes = defaultdict(int)
    for device, launch, start, end in db.execute(
        "SELECT deviceId, correlationId, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId IS NOT NULL"
    ):
        kernels[device, launch].append((start, end))
    for device, launch, start, end, size in db.execute(
        "SELECT deviceId, correlationId, start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY "
        "WHERE graphNodeId IS NOT NULL AND copyKind = 1"
    ):
        copies[device, launch].append((start, end))
        sizes[device, launch] += size
    for key, transfers in copies.items():
        if not kernels[key]:
            continue
        intervals = transfers + kernels[key]
        elapsed = max(t[1] for t in intervals) - min(t[0] for t in intervals)
        busy = covered_ns(intervals)
        copy = covered_ns(transfers)
        uncovered = busy - covered_ns(kernels[key])
        yield {
            "device": key[0], "correlation_id": key[1], "span_ms": elapsed / 1e6,
            "copies": len(transfers), "bytes": sizes[key],
            "h2d_GB_s": sizes[key] / copy if copy else None,
            "copy_without_kernel_ms": uncovered / 1e6,
            "overlap_fraction": 1 - uncovered / copy if copy else None,
            "gap_ms": (elapsed - busy) / 1e6,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    with sqlite3.connect(parser.parse_args().trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = list(launches(db))
    if not rows:
        parser.error("no H2D graph nodes with matching kernels, enable --cuda-graph-trace=node")
    print(json.dumps(rows, indent=2))
