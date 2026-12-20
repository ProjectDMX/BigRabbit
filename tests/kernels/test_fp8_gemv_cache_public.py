"""CPU-only tests of the public FP8 selection-cache persistence contract."""

import importlib
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


def row(**changes):
    value = {"n": 336, "k": 10240, "act": None, "paths": {"1": "cuda"},
             "calls": [{"m": 1, "lda": 10240, "cuda_us": 4.0}]}
    value.update(changes)
    return value


class GemvCachePublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.environment = patch.dict(os.environ, {"XDG_CACHE_HOME": str(cls.root)})
        cls.environment.start()
        cls.api = importlib.import_module("bigrabbit.kernel.triton.fp8_gemv_cache")
        cls.path = cls.root / "bigrabbit/fp8-gemv/choices.json"

    @classmethod
    def tearDownClass(cls):
        cls.environment.stop()
        cls.temporary.cleanup()

    def setUp(self):
        self.identity = {"gpu": "cpu-fixture", "build": "case-a"}

    def tearDown(self):
        folder = self.root / "bigrabbit"
        if folder.is_file():
            folder.unlink()
        elif folder.exists():
            shutil.rmtree(folder)

    def test_missing_cache_is_empty(self):
        self.assertEqual(self.api.load_gemv_cache(self.identity), [])

    def test_legacy_omissions_round_trip_unchanged(self):
        legacy = row()
        self.assertTrue(self.api.save_gemv_cache(self.identity, [legacy]))
        self.assertEqual(self.api.load_gemv_cache(self.identity), [legacy])

    def test_explicit_optional_fields_and_call_metadata_round_trip(self):
        explicit = row(dtype="torch.bfloat16", prefill_paths={"128": "gemm"},
                       calls=[{"m": 1, "lda": 20480, "triton_us": 6.0,
                               "measurement": {"layout": "strided", "samples": [5.0, 7.0]}}])
        self.assertTrue(self.api.save_gemv_cache(self.identity, [explicit]))
        self.assertEqual(self.api.load_gemv_cache(self.identity), [explicit])

    def test_omitted_and_explicit_bf16_merge_in_both_orders(self):
        legacy, explicit = row(), row(dtype="torch.bfloat16")
        for old, new in ((legacy, explicit), (explicit, legacy)):
            with self.subTest(old_explicit="dtype" in old):
                self.path.unlink(missing_ok=True)
                incoming = {**new, "paths": {"1": "triton"},
                            "calls": [{"m": 1, "lda": 30720, "triton_us": 3.0}]}
                self.assertTrue(self.api.save_gemv_cache(self.identity, [old]))
                self.assertTrue(self.api.save_gemv_cache(self.identity, [incoming]))
                loaded = self.api.load_gemv_cache(self.identity)
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0].get("dtype", "torch.bfloat16"), "torch.bfloat16")
                self.assertEqual(loaded[0]["paths"], incoming["paths"])
                self.assertEqual(loaded[0]["calls"], incoming["calls"])

    def test_fp16_fp32_and_legacy_bf16_are_distinct(self):
        records = [row(), row(dtype="torch.float16", paths={"1": "gemm"}),
                   row(dtype="torch.float32", paths={"1": "triton"})]
        for selected in records:
            self.assertTrue(self.api.save_gemv_cache(self.identity, [selected]))
        self.assertCountEqual(self.api.load_gemv_cache(self.identity), records)

    def test_remeasurement_replaces_all_strides_only_for_incoming_m(self):
        retained = {"m": 65, "lda": 20480, "gemm_us": 9.0}
        old = row(paths={"1": "cuda", "65": "gemm"},
                  calls=[{"m": 1, "lda": 10240}, {"m": 1, "lda": 20480}, retained])
        replacement = {"m": 1, "lda": 30720, "triton_us": 3.0}
        self.assertTrue(self.api.save_gemv_cache(self.identity, [old]))
        self.assertTrue(self.api.save_gemv_cache(self.identity,
                                              [row(paths={"1": "triton"}, calls=[replacement])]))
        loaded = self.api.load_gemv_cache(self.identity)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["paths"], {"1": "triton", "65": "gemm"})
        self.assertCountEqual(loaded[0]["calls"], [replacement, retained])

    def test_other_shapes_activations_and_identities_survive(self):
        records = [row(), row(act="silu"), row(n=640, k=2560)]
        other_identity = {**self.identity, "build": "case-b"}
        other = row(dtype="torch.float16")
        self.assertTrue(self.api.save_gemv_cache(self.identity, records))
        self.assertTrue(self.api.save_gemv_cache(other_identity, [other]))
        updated = row(paths={"1": "triton"}, calls=[{"m": 1, "lda": 20480}])
        self.assertTrue(self.api.save_gemv_cache(self.identity, [updated]))
        self.assertCountEqual(self.api.load_gemv_cache(self.identity), [updated, *records[1:]])
        self.assertEqual(self.api.load_gemv_cache(other_identity), [other])

    def test_malformed_json_load_is_empty(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{")
        self.assertEqual(self.api.load_gemv_cache(self.identity), [])

    def test_save_io_error_returns_false(self):
        (self.root / "bigrabbit").write_text("blocks the cache directory")
        self.assertIs(self.api.save_gemv_cache(self.identity, [row()]), False)


if __name__ == "__main__":
    unittest.main()
