"""Read a complete batch from a dedicated live server's asynchronous JSONL report."""

import json
from time import monotonic, sleep


def wait_for_reports(path, count, offset=0, *, private=None):
    deadline = monotonic() + 30
    while True:
        with path.open("rb") as source:
            source.seek(offset)
            data = source.read()
        if data.endswith(b"\n") and data.count(b"\n") >= count:
            if private is not None:
                assert private.encode() not in data
            rows = list(map(json.loads, data.splitlines()))
            assert len(rows) == count, (path, len(rows), count)
            return rows
        if monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for {count} reports at {path} from byte {offset}")
        sleep(0.05)
