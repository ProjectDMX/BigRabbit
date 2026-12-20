"""Public-API GPU regression for target decode history inside resident waves.

Run this file with PYTHONPATH pointing at the production freeze under test.
Only slot mappings, copied payloads, and returned CPU routes are inspected.
"""

import unittest

import torch

from bigrabbit.moe.offload_cache import OffloadMoeCache


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class ResidentDecodeRecurrence(unittest.TestCase):
    def make_cache(self):
        cache = OffloadMoeCache(
            num_layers=2,
            num_experts=4,
            cache_size=8,
            device=torch.device("cuda"),
            cache_policy="lrfu",
            prefill_overlap=True,
            prefill_group_size=1,
            quant_format="bf16",
            decode_target="hybrid",
            hybrid_max_fetch=0,
            moe_layer_ids=tuple(range(2)),
            model_layers=2,
        )
        banks = {
            name: [
                torch.arange(64, dtype=torch.float32)
                .reshape(4, 4, 4)
                .add(bank * 128 + layer * 64)
                .to(torch.bfloat16)
                .pin_memory()
                for layer in range(2)
            ]
            for bank, name in enumerate(("gate_up", "down"))
        }
        cache.set_bank_sources(banks)
        return cache, banks

    def routes(self, expert):
        return torch.tensor([[expert]], dtype=torch.int32, device="cuda")

    def resident_use(self, cache, expert, *, record_use=True):
        cache.count_decode_routes(0, self.routes(expert), record_use=record_use)

    def hybrid_use(self, cache, layer, expert):
        ids = self.routes(expert)
        routes = cache.ensure_experts_hybrid(layer, ids, torch.ones_like(ids, dtype=torch.float32))
        cache.copy_missing()
        cache.copy_admitted(layer)
        return routes

    def open_group(self, cache):
        session = cache.open_resident_wave()
        session.begin(0)
        cache.wait_resident_copies()
        self.assertGreaterEqual(int(cache.slot_for_id[0, 0]), 0)
        return session

    def close_group(self, cache, session):
        session.complete(0, next_start_layer=1)
        session.close()
        torch.cuda.synchronize()
        self.assertEqual(int(cache.slot_for_id[0, 0]), -1)

    def assert_cpu_admission(self, cache, banks, *, expected):
        routes = self.hybrid_use(cache, 0, 0)
        cache.join_admissions()
        torch.cuda.synchronize()
        self.assertIn(0, routes.cpu_ids.flatten().tolist())
        slot = int(cache.slot_for_id[0, 0])
        self.assertEqual(slot >= 0, expected)
        if expected:
            for view, name in zip(cache.bank_views(0), ("gate_up", "down")):
                self.assertTrue(torch.equal(view[slot].cpu(), banks[name][0][0]))

    def test_resident_history_and_resets(self):
        for reset, expected in (("none", True), ("stats", True), ("full", False)):
            with self.subTest(reset=reset):
                cache, banks = self.make_cache()
                session = self.open_group(cache)
                self.resident_use(cache, 0)
                cache.join_admissions()
                self.close_group(cache, session)
                if reset == "stats":
                    cache.reset_stats()
                elif reset == "full":
                    cache.reset()
                # Prefill residency by itself must not make a first decode recurrent.
                first = self.hybrid_use(cache, 0, 1)
                cache.join_admissions()
                torch.cuda.synchronize()
                self.assertIn(1, first.cpu_ids.flatten().tolist())
                self.assertEqual(int(cache.slot_for_id[0, 1]), -1)
                self.assert_cpu_admission(cache, banks, expected=expected)

    def test_mixed_round_boundary_with_non_target_and_empty_calls(self):
        for intervening, expected in ((15, True), (16, False)):
            with self.subTest(intervening=intervening):
                cache, banks = self.make_cache()
                session = self.open_group(cache)
                self.resident_use(cache, 0)
                cache.join_admissions()
                for _ in range(intervening):
                    self.resident_use(cache, 1)
                    self.hybrid_use(cache, 1, 2)
                    cache.join_admissions()
                    self.resident_use(cache, 0, record_use=False)
                    cache.join_admissions()
                    cache.join_admissions()
                self.close_group(cache, session)
                self.assert_cpu_admission(cache, banks, expected=expected)

    def test_captured_round_replay_boundary(self):
        for replays, expected in ((15, True), (16, False)):
            with self.subTest(replays=replays):
                cache, banks = self.make_cache()
                session = self.open_group(cache)
                filler = self.routes(1)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        cache.count_decode_routes(0, filler, record_use=True)
                        cache.join_admissions()
                torch.cuda.current_stream().wait_stream(stream)
                self.resident_use(cache, 0)
                cache.join_admissions()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cache.count_decode_routes(0, filler, record_use=True)
                    cache.join_admissions()
                for _ in range(replays):
                    graph.replay()
                self.close_group(cache, session)
                self.assert_cpu_admission(cache, banks, expected=expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
