"""Source-blind acceptance tests for the public FP8 choice persistence API."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
WORKER = """
import json
import sys
from bigrabbit.kernel.triton.fp8_gemv_cache import load_gemv_cache, save_gemv_cache

request = json.loads(sys.argv[1])
if request['operation'] == 'load':
    result = load_gemv_cache(request['identity'])
else:
    result = save_gemv_cache(request['identity'], request['selected'])
print(json.dumps(result))
"""


def entry(n=256, k=512, act=None, rows=(1, 2)):
    width = k if act is None else 2 * k
    return {
        "n": n,
        "k": k,
        "act": act,
        "paths": {str(m): "cuda" if m == 1 else "triton" for m in rows},
        "calls": [
            {
                "lda": width,
                "m": m,
                "cuda_us": 2.5,
                "triton_us": 3.5,
                "gemm_us": 7.5,
            }
            for m in rows
        ],
    }


def normalized(records):
    return sorted(
        [dict(record, calls=sorted(record["calls"], key=lambda c: (c["m"], c["lda"])))
         for record in records],
        key=lambda record: (record["n"], record["k"], str(record["act"])),
    )


class Fp8GemvCachePublicTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="fp8-cache-blackbox-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.cache = self.directory / "cache"
        self.identity = {
            "build": {"revision": "build-a", "torch": "2.11.0", "cuda": "13.0"},
            "gpu": {"name": "NVIDIA H100", "capability": [9, 0]},
            "tp": {"size": 1, "rank": 0},
        }

    def call(self, operation, identity=None, selected=None):
        request = {
            "operation": operation,
            "identity": self.identity if identity is None else identity,
        }
        if selected is not None:
            request["selected"] = selected
        environment = dict(os.environ)
        environment.update(
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_VISIBLE_DEVICES="",
            XDG_CACHE_HOME=str(self.cache),
            PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / "python"),
                                                   environment.get("PYTHONPATH")])),
        )
        completed = subprocess.run(
            [sys.executable, "-c", WORKER, json.dumps(request)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def assert_records(self, actual, expected):
        self.assertEqual(normalized(actual), normalized(expected))

    def cache_files(self):
        files = [path for path in self.cache.rglob("*") if path.is_file()]
        self.assertTrue(files, "A successful save must persist a cache file")
        expected = self.cache / "bigrabbit" / "fp8-gemv"
        self.assertTrue(all(path.is_relative_to(expected) for path in files))
        return files

    def test_absent_cache_returns_no_choices(self):
        self.assertEqual(self.call("load"), [])

    def test_fresh_process_restores_selected_choices(self):
        records = [entry(), entry(n=1024, k=256, act="silu_mul", rows=(4, 16))]
        records[1]["calls"][0]["cuda_us"] = None
        records[1]["paths"]["16"] = "gemm"
        self.assertIs(self.call("save", selected=records), True)
        self.cache_files()
        self.assert_records(self.call("load"), records)

    def test_identity_object_key_order_does_not_change_compatibility(self):
        records = [entry()]
        self.assertIs(self.call("save", selected=records), True)
        reordered = {key: dict(reversed(list(value.items())))
                     for key, value in reversed(list(self.identity.items()))}
        self.assert_records(self.call("load", identity=reordered), records)

    def test_different_build_gpu_and_tp_identities_do_not_restore_choices(self):
        records = [entry()]
        self.assertIs(self.call("save", selected=records), True)
        changes = [
            ("build", "revision", "build-b"),
            ("build", "torch", "2.11.1"),
            ("build", "cuda", "13.1"),
            ("gpu", "name", "NVIDIA A100"),
            ("gpu", "capability", [8, 0]),
            ("tp", "size", 2),
            ("tp", "rank", 1),
        ]
        for section, field, value in changes:
            with self.subTest(section=section, field=field):
                changed = copy.deepcopy(self.identity)
                changed[section][field] = value
                self.assertEqual(self.call("load", identity=changed), [])
        self.assert_records(self.call("load"), records)

    def test_new_shapes_and_rows_preserve_compatible_choices(self):
        original = entry(rows=(1, 2))
        additional = entry(rows=(4, 16))
        new_shape = entry(n=1024, k=256, rows=(1,))
        self.assertIs(self.call("save", selected=[original]), True)
        self.assertIs(self.call("save", selected=[additional, new_shape]), True)
        merged = copy.deepcopy(original)
        merged["paths"].update(additional["paths"])
        merged["calls"].extend(additional["calls"])
        self.assert_records(self.call("load"), [merged, new_shape])

    def test_remeasured_row_replaces_all_its_previous_strides_and_path(self):
        original = entry()
        previous_stride = dict(original["calls"][0], lda=544)
        original["calls"].append(previous_stride)
        replacement = entry(rows=(1,))
        replacement["paths"]["1"] = "gemm"
        replacement["calls"] = [dict(previous_stride, cuda_us=None, gemm_us=1.25)]
        self.assertIs(self.call("save", selected=[original]), True)
        self.assertIs(self.call("save", selected=[replacement]), True)
        expected = copy.deepcopy(original)
        expected["paths"]["1"] = "gemm"
        expected["calls"] = [call for call in original["calls"] if call["m"] != 1]
        expected["calls"].extend(replacement["calls"])
        self.assert_records(self.call("load"), [expected])

    def test_activation_is_part_of_the_shape(self):
        plain = entry(rows=(1,))
        fused = entry(act="silu_mul", rows=(1,))
        fused["paths"]["1"] = "triton"
        self.assertIs(self.call("save", selected=[plain]), True)
        self.assertIs(self.call("save", selected=[fused]), True)
        self.assert_records(self.call("load"), [plain, fused])

    def test_malformed_or_truncated_cache_is_a_miss_and_can_be_replaced(self):
        for contents in (b"not a cache file", b"{"):
            with self.subTest(contents=contents):
                records = [entry()]
                self.assertIs(self.call("save", selected=records), True)
                for path in self.cache_files():
                    path.write_bytes(contents)
                self.assertEqual(self.call("load"), [])
                self.assertIs(self.call("save", selected=records), True)
                self.assert_records(self.call("load"), records)

    @unittest.skipIf(os.geteuid() == 0, "Root bypasses filesystem permission failures")
    def test_unreadable_cache_is_a_miss(self):
        self.assertIs(self.call("save", selected=[entry()]), True)
        files = self.cache_files()
        try:
            for path in files:
                path.chmod(0)
            self.assertEqual(self.call("load"), [])
        finally:
            for path in files:
                path.chmod(0o600)

    @unittest.skipIf(os.geteuid() == 0, "Root bypasses filesystem permission failures")
    def test_unwritable_cache_directory_reports_save_failure(self):
        directory = self.cache / "bigrabbit" / "fp8-gemv"
        directory.mkdir(parents=True)
        try:
            directory.chmod(0o500)
            self.assertIs(self.call("save", selected=[entry()]), False)
            self.assertEqual(self.call("load"), [])
        finally:
            directory.chmod(0o700)

if __name__ == "__main__":
    unittest.main()
