"""Check a complete NoWAG bundle against its two local, public source snapshots."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import unittest


def read_json(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def read_header(path):
    with path.open("rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    end = max(spec["data_offsets"][1] for spec in header.values())
    assert length + 8 + end <= path.stat().st_size, f"Truncated safetensors: {path}"
    return header, length + 8


class CompleteModelBundle(unittest.TestCase):
    bundle = None
    base_source = None
    nowag_source = None

    @classmethod
    def setUpClass(cls):
        if cls.bundle is None:
            raise unittest.SkipTest("Pass --bundle, --base-source and --nowag-source")

    def compare_tensor(self, candidate, source, name):
        current, current_start = read_header(candidate)
        original, original_start = read_header(source)
        self.assertEqual(current[name]["dtype"], original[name]["dtype"], name)
        self.assertEqual(current[name]["shape"], original[name]["shape"], name)
        begin, end = current[name]["data_offsets"]
        old_begin, old_end = original[name]["data_offsets"]
        self.assertEqual(end - begin, old_end - old_begin, name)
        if candidate.samefile(source) and current_start + begin == original_start + old_begin:
            return
        with candidate.open("rb") as left, source.open("rb") as right:
            left.seek(current_start + begin)
            right.seek(original_start + old_begin)
            remaining = end - begin
            while remaining:
                size = min(remaining, 4 * 1024 * 1024)
                self.assertTrue(left.read(size) == right.read(size), f"Changed tensor: {name}")
                remaining -= size

    def test_01_configuration_and_tokenizer(self):
        for name in (
            "config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json",
            "merges.txt", "chat_template.jinja", "generation_config.json",
        ):
            with self.subTest(file=name):
                candidate, source = self.bundle / name, self.base_source / name
                self.assertTrue(candidate.is_file(), f"Missing {candidate}")
                self.assertTrue(candidate.read_bytes() == source.read_bytes(), name)

    def test_02_base_tensor_inventory_and_values(self):
        source_map = read_json(self.base_source / "model.safetensors.index.json")["weight_map"]
        expected = {
            name for name in source_map
            if not (name.startswith("model.language_model.layers.") and ".mlp.experts." in name)
        }
        weight_map = read_json(self.bundle / "model.safetensors.index.json")["weight_map"]
        self.assertSetEqual(set(weight_map), expected)
        actual = {}
        for shard in sorted(self.bundle.glob("model*.safetensors")):
            for name in read_header(shard)[0]:
                self.assertNotIn(name, actual, f"Duplicate tensor: {name}")
                actual[name] = shard.name
        self.assertDictEqual(weight_map, actual)
        for name, filename in weight_map.items():
            with self.subTest(tensor=name):
                self.assertEqual(Path(filename).name, filename, "Index must use root shards")
                self.compare_tensor(
                    self.bundle / filename, self.base_source / source_map[name], name
                )

    def test_03_nowag_references_and_values(self):
        nowag = self.bundle / "nowag"
        manifest = read_json(nowag / "manifest.json")
        original_manifest = read_json(self.nowag_source / "manifest.json")
        for key in (
            "format", "d", "assignment_bits", "assignments_packed", "hidden_size",
            "moe_intermediate_size", "num_experts", "normalizer_order", "normalizer_zero",
        ):
            self.assertEqual(manifest[key], original_manifest[key], key)
        self.assertEqual(manifest["num_moe_layers"], 48)
        self.assertEqual(sorted(entry["layer"] for entry in manifest["layers"]), list(range(48)))
        codebook = manifest["codebook"]
        self.assertEqual(codebook["file"], "global_codebook.safetensors")
        codebook_header = read_header(nowag / codebook["file"])[0]
        self.assertEqual(codebook_header[codebook["tensor"]]["shape"], codebook["shape"])
        files = [codebook["file"]]
        for entry in manifest["layers"]:
            layer = entry["layer"]
            filename = f"layer-{layer:03d}.safetensors"
            self.assertEqual(entry["file"], filename)
            self.assertEqual(entry["index"], f"layer-{layer:03d}.json")
            index = read_json(nowag / entry["index"])
            self.assertEqual(index, read_json(self.nowag_source / entry["index"]))
            self.assertEqual(index["file"], filename)
            self.assertEqual(index["layer"], layer)
            self.assertEqual(len(index["matrices"]), 1536)
            header = read_header(nowag / filename)[0]
            references = set()
            for matrix in index["matrices"].values():
                self.assertEqual(matrix["file"], filename)
                for spec in matrix["tensors"].values():
                    name = spec["name"]
                    references.add(name)
                    self.assertEqual(header[name]["shape"], spec["shape"], name)
                    self.assertEqual(
                        header[name]["dtype"], {"bfloat16": "BF16", "int32": "I32"}[spec["dtype"]], name
                    )
            self.assertSetEqual(set(header), references)
            files.append(filename)
        for filename in files:
            candidate, source = nowag / filename, self.nowag_source / filename
            self.assertSetEqual(set(read_header(candidate)[0]), set(read_header(source)[0]))
            for name in read_header(candidate)[0]:
                with self.subTest(file=filename, tensor=name):
                    self.compare_tensor(candidate, source, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--base-source", type=Path, required=True)
    parser.add_argument("--nowag-source", type=Path, required=True)
    args = parser.parse_args()
    CompleteModelBundle.bundle = args.bundle
    CompleteModelBundle.base_source = args.base_source
    CompleteModelBundle.nowag_source = args.nowag_source
    unittest.main(argv=[__file__], verbosity=2)
