import json
import mmap

import torch

from bigrabbit.checkpoint import BRWReader, BRWWriter, is_brw_checkpoint


def test_brw_sharded_roundtrip(tmp_path):
    tensors = {"first": torch.arange(1024, dtype=torch.float32), "second": torch.arange(17)}
    writer = BRWWriter(str(tmp_path), shard_limit=4096)
    for name, tensor in tensors.items():
        writer.add_tensor(name, tensor)
    writer.finalize({"example": "value"})

    assert is_brw_checkpoint(str(tmp_path))
    manifest = json.loads((tmp_path / "bigrabbit_weight.json").read_text())
    assert manifest["format"] == "bigrabbit_weight"
    assert manifest["version"] == 1

    reader = BRWReader(str(tmp_path))
    try:
        assert reader.meta("example") == "value"
        entries = reader.entries("weight")
        assert sorted(entry["name"] for entry in entries) == sorted(tensors)
        for entry in entries:
            expected = tensors[entry["name"]].numpy().tobytes()
            assert entry["nbytes"] == len(expected)
            with mmap.mmap(-1, 4096) as buf, memoryview(buf) as dest:
                reader.read_into(dest, entry)
                assert dest[:len(expected)] == expected
    finally:
        reader.close()
