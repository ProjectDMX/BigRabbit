"""Read only the published route-array format and retain complete forwards."""

import json
from pathlib import Path

import numpy as np


def load_trace(path, layers, experts, first=None, last=None, cohort=None,
               warmup_rounds=128, exclude_tail=2):
    path = Path(path)
    meta = None
    if cohort is not None:
        first = int(cohort["before"]["trace_meta"]["saved"])
        last = int(cohort["after"]["trace_meta"]["saved"])
        for boundary in ("before", "after"):
            if int(cohort[boundary]["trace_meta"]["lost"]):
                raise ValueError("recorder reports lost records")
    if path.suffix == ".npz":
        with np.load(path) as archive:
            records = archive["records"]
            base = int(archive["first_index"])
            measure_first = int(archive["measure_first"])
            measure_last = int(archive["measure_last"])
        lo = base if first is None else first
        hi = min(base + len(records), measure_last) if last is None else last
        if lo < base or hi > base + len(records) or lo >= hi:
            raise ValueError("requested trace indices are unavailable")
        records = records[lo - base : hi - base]
        base = lo
        pieces = [records]
    else:
        with open(path / "meta-cuda0.json") as stream:
            meta = json.load(stream)
        if int(meta["lost"]):
            raise ValueError("recorder reports lost records")
        if int(meta["num_layers"]) != layers or int(meta["num_experts"]) != experts:
            raise ValueError("trace model dimensions differ from replay")
        if int(meta["record"]) != 5128 or int(meta["header"]) != 8 or int(meta["max_routes"]) != 1024:
            raise ValueError("unsupported route record format")
        files = sorted(path.glob("routes-cuda0-*.npy"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        base = int(files[0].stem.rsplit("-", 1)[1]) if first is None else first
        hi = int(meta["saved"]) if last is None else last
        if hi > int(meta["saved"]) or hi <= base:
            raise ValueError("requested trace indices are unavailable")
        cursor, pieces = base, []
        for file in files:
            start = int(file.stem.rsplit("-", 1)[1])
            array = np.load(file, mmap_mode="r")
            end = start + len(array)
            if end <= base or start >= hi:
                continue
            lo, stop = max(base, start), min(hi, end)
            if lo != cursor:
                raise ValueError("route file indices have a gap or overlap")
            pieces.append(array[lo - start : stop - start])
            cursor = stop
        if cursor != hi:
            raise ValueError("route files do not reach the requested saved index")
        measure_first, measure_last = base, hi
    headers, ids = [], []
    for records in pieces:
        if records.dtype != np.int32 or records.ndim != 2 or records.shape[1] != 5128:
            raise ValueError("expected int32[N,5128] route records")
        headers.append(records[:, :8].copy())
        for record in records:
            _, layer, count, misses, fetched, admitted, truncated, topk = map(int, record[:8])
            if truncated or not 0 < count <= 1024:
                raise ValueError("truncated route record")
            if not 0 <= layer < layers or not 0 < topk <= experts or count % topk:
                raise ValueError("invalid recorded layer or route shape")
            raw = record[8 : 8 + count].copy()
            if np.any(raw < -1) or np.any(raw >= experts):
                raise ValueError("recorded expert ID is outside the model")
            for row in raw.reshape(-1, topk):
                active = row[row >= 0]
                if len(np.unique(active)) != len(active):
                    raise ValueError("recorded top-k contains duplicate active experts")
            distinct = len(np.unique(raw[raw >= 0]))
            if not 0 <= fetched + admitted <= misses <= distinct:
                raise ValueError("invalid recorded miss or movement counts")
            ids.append(raw)
    headers = np.concatenate(headers)
    if np.any(np.diff(headers[:, 0].astype(np.int64)) != 1):
        raise ValueError("recorded call steps have gaps or duplicates")
    expected = (np.arange(len(headers)) + int(headers[0, 1])) % layers
    if np.any(headers[:, 1] != expected):
        raise ValueError("recorded forward has missing or reordered layers")
    leading = (-int(headers[0, 1])) % layers
    stop = len(headers) - ((int(headers[0, 1]) + len(headers)) % layers)
    trailing = len(headers) - stop
    stop -= min(exclude_tail, max(0, (stop - leading) // layers)) * layers
    threshold = max(measure_first, base + leading + warmup_rounds * layers)
    measure_round = max(0, (threshold - base - leading + layers - 1) // layers)
    headers, ids = headers[leading:stop], ids[leading:stop]
    rounds = len(headers) // layers
    if not rounds or measure_round >= rounds:
        raise ValueError("no measured complete forwards remain after warmup/boundary exclusion")
    return {"headers": headers, "ids": ids, "measure_round": measure_round,
            "rounds": rounds, "first_index": base + leading,
            "boundary": {"discarded_leading_calls": leading, "discarded_trailing_partial_calls": trailing,
                         "excluded_trailing_forwards": exclude_tail, "warmup_forwards": measure_round,
                         "loss_evidence": "metadata_and_contiguous_calls" if meta or cohort else "contiguous_calls_only",
                         "persistence_limit": "saved stability does not formally prove zero pending persistence tail"}}
