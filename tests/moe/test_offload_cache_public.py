"""Public CPU cache behavior; CUDA copy/cancellation ordering is not exercised."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch


def make_cache(layers=3, capacity=8, policy="lrfu", group_size=0):
    from bigrabbit.moe.offload_cache import OffloadMoeCache

    cache = OffloadMoeCache(num_layers=layers, num_experts=4, cache_size=capacity,
                           device=torch.device("cpu"), cache_policy=policy, decode_target="hybrid",
                           quant_format="bf16", prefill_overlap=True, prefill_group_size=group_size,
                           moe_layer_ids=tuple(range(layers)), model_layers=layers)
    sources = {"gate_up": [], "down": []}
    for layer in range(layers):
        for name, shape in (("gate_up", (4, 4)), ("down", (4, 2))):
            bank = torch.empty((4, *shape), dtype=torch.bfloat16)
            bank.copy_((torch.arange(4) + layer * 4 + 1)[:, None, None])
            sources[name].append(bank)
    cache.set_bank_sources(sources)
    return cache, sources


def state(cache):
    return cache.id_of_slot.tolist(), cache.slot_for_id.tolist()


class CpuCachePublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bigrabbit.distributed import set_tp_info

        set_tp_info(0, 1)

    def check_maps(self, cache, payload=True):
        owners, mapping = state(cache)
        self.assertEqual(len(set(owners) - {-1}), sum(owner >= 0 for owner in owners))
        for slot, owner in enumerate(owners):
            if owner >= 0:
                self.assertEqual(mapping[owner // 4][owner % 4], slot)
                if payload:
                    for name in cache.bank_schema:
                        bank = cache.pool_caches[0][name]
                        self.assertTrue(torch.all(bank[slot] == owner + 1))
        for layer, row in enumerate(mapping):
            for expert, slot in enumerate(row):
                if slot >= 0:
                    self.assertEqual(owners[slot], layer * 4 + expert)

    def check_layer(self, cache, sources, layer):
        views = cache.wait_prefill_layer(layer)
        raw = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
        mapped = raw.clone()
        cache.map_prefill_experts(layer, mapped)
        self.assertTrue(torch.equal(mapped.long(), cache.slot_for_id[layer, raw.long()].long()))
        self.assertTrue(torch.all(mapped >= 0))
        for name, bank in zip(cache.bank_schema, views):
            self.assertTrue(torch.equal(bank[mapped.long()], sources[name][layer][raw.long()]))
        self.check_maps(cache)

    def check_empty(self, cache, borrowed=None):
        self.assertTrue(torch.all(cache.id_of_slot == -1))
        self.assertTrue(torch.all(cache.slot_for_id == -1))
        if borrowed is not None:
            self.assertTrue(torch.all(cache.pool_state(0)[1][borrowed] == 0))

    def finish_stream_layer(self, cache, sources, layer):
        cache.begin_prefill()
        cache.prefetch_prefill_layer(layer)
        self.check_layer(cache, sources, layer)
        cache.release_prefill_layer(layer)
        borrowed = cache.id_of_slot >= 0
        cache.join_admissions()
        self.check_empty(cache, borrowed)

    def test_empty_stream_wave_clears_borrowed_slots_at_final_join(self):
        for policy in ("lru", "lrfu"):
            with self.subTest(policy=policy):
                cache, sources = make_cache(policy=policy)
                cache.begin_prefill()
                cache.prefetch_prefill_layer(0)
                self.check_layer(cache, sources, 0)
                cache.release_prefill_layer(0)
                self.assertEqual(sum(owner >= 0 for owner in cache.id_of_slot.tolist()), 4)
                before = cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"]
                borrowed = cache.id_of_slot >= 0
                cache.join_admissions()
                self.check_empty(cache, borrowed)
                self.assertEqual(cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"], before)

    def test_completed_stream_slots_recycle_with_current_and_next_protected(self):
        for policy in ("lru", "lrfu"):
            with self.subTest(policy=policy):
                cache, sources = make_cache(layers=4, capacity=12, policy=policy)
                initial, _ = state(cache)
                touched = set()
                previous = initial

                def observe():
                    nonlocal previous
                    owners, _ = state(cache)
                    touched.update(slot for slot, pair in enumerate(zip(previous, owners)) if pair[0] != pair[1])
                    self.assertLessEqual(len(touched), 8)
                    previous = owners
                    self.check_maps(cache)

                cache.begin_prefill()
                cache.prefetch_prefill_layer(0)
                observe()
                for layer in range(4):
                    self.check_layer(cache, sources, layer)
                    current = cache.slot_for_id[layer].clone()
                    if layer + 1 < 4:
                        cache.prefetch_prefill_layer(layer + 1)
                        observe()
                        self.assertTrue(torch.equal(cache.slot_for_id[layer], current))
                        next_slots = cache.slot_for_id[layer + 1].clone()
                        admitted = next_slots >= 0
                    cache.release_prefill_layer(layer)
                    observe()
                    if layer + 1 < 4:
                        self.assertTrue(torch.equal(cache.slot_for_id[layer + 1][admitted],
                                                    next_slots[admitted]))
                borrowed = cache.id_of_slot >= 0
                cache.join_admissions()
                self.check_empty(cache, borrowed)
                for layer in (0, 3):
                    self.finish_stream_layer(cache, sources, layer)

    def test_cancel_then_new_resident_wave_clears_each_borrowed_area(self):
        for policy in ("lru", "lrfu"):
            with self.subTest(policy=policy):
                cache, sources = make_cache(layers=4, capacity=12, policy=policy, group_size=1)
                cache.begin_prefill()
                wave = cache.open_resident_wave(max_layers=1)
                wave.begin(0)
                wave.hint_next(1)
                borrowed = cache.id_of_slot >= 0
                wave.cancel()
                self.check_empty(cache, borrowed)
                self.check_maps(cache)
                cache.begin_prefill()
                wave = cache.open_resident_wave(max_layers=1)
                for index in range(wave.stage_count):
                    stage = wave.begin(index)
                    if index + 1 < wave.stage_count:
                        wave.hint_next(index + 1)
                    for layer in range(*stage.experts):
                        self.check_layer(cache, sources, layer)
                    next_start = wave.stage(index + 1).start_layer if index + 1 < wave.stage_count else None
                    wave.complete(index, next_start_layer=next_start)
                    before = state(cache)
                    cache.join_admissions()
                    self.assertEqual(state(cache), before)
                before_bytes = cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"]
                borrowed = cache.id_of_slot >= 0
                wave.close()
                self.check_empty(cache, borrowed)
                self.assertEqual(cache.cumulative_stats_snapshot()["prefill_h2d_bytes_total"], before_bytes)
                self.check_maps(cache)

    def test_rebuild_eight_keeps_overlap_and_registered_payload(self):
        cache, sources = make_cache(layers=1)
        self.finish_stream_layer(cache, sources, 0)
        original = cache
        self.assertIsNone(cache.rebuild(8))
        self.assertIs(cache, original)
        self.assertTrue(cache.prefill_overlap)
        self.assertEqual(cache.cache_size, 8)
        self.assertTrue(all(bank.shape[0] == 8 for bank in cache.bank_views(0)))
        self.finish_stream_layer(cache, sources, 0)

    def test_rebuild_five_cold_starts_and_disables_overlap(self):
        cache, sources = make_cache(layers=1)
        self.finish_stream_layer(cache, sources, 0)
        original = cache
        self.assertIsNone(cache.rebuild(5))
        self.assertIs(cache, original)
        self.assertEqual(cache.cache_size, 5)
        self.assertFalse(cache.prefill_overlap)
        self.assertTrue(torch.all(cache.slot_for_id == -1))
        self.assertTrue(torch.all(cache.id_of_slot == -1))
        self.assertTrue(all(bank.shape[0] == 5 for bank in cache.bank_views(0)))

    def test_lrfu_cpu_planning_deduplicates_and_preserves_padding(self):
        cache, _ = make_cache()
        raw = torch.tensor([[0, 0, 3, -1], [2, 1, 2, -1]], dtype=torch.int32).repeat(128, 1)
        mapped = raw.clone()
        pointer = mapped.data_ptr()
        self.assertIsNone(cache.ensure_experts(1, mapped))
        self.assertEqual(mapped.data_ptr(), pointer)
        self.assertTrue(torch.equal(mapped[raw >= 0].long(), cache.slot_for_id[1, raw[raw >= 0].long()].long()))
        self.assertTrue(torch.all(mapped[raw < 0] == -1))
        count = int(cache.num_indices[0])
        self.assertEqual(count, 4)
        self.assertEqual(set(cache.src_indices[:count].tolist()), set(range(4)))
        self.assertEqual(len(set(cache.evict_slots[:count].tolist())), 4)
        self.check_maps(cache, payload=False)

    def test_decode_wires_logical_routes_copy_and_canonical_banks(self):
        from bigrabbit.layers.moe import OffloadMoELayer

        layer = OffloadMoELayer(0, 4, 2, 4, 2)
        hidden = torch.ones((2, 4), dtype=torch.bfloat16)
        logits = torch.zeros((2, 4))
        raw = torch.tensor([[3, 0], [1, 2]], dtype=torch.int32)
        weights = torch.tensor([[.75, .25], [.4, .6]])
        expected_weights = weights.clone()
        slots = torch.tensor([5, 1, 7, 3], dtype=torch.int32)
        banks = {"gate_up": torch.zeros((8, 4, 4), dtype=torch.bfloat16),
                 "down": torch.zeros((8, 4, 2), dtype=torch.bfloat16)}
        output = torch.full_like(hidden, 7.5)
        events = []
        case = self

        class Cache:
            decode_target = "gpu"
            bank_schema = ("gate_up", "down")
            shared = {}

            def has_resident_prefill_layer(self, layer_id):
                return False

            def is_cpu_layer(self, layer_id):
                return False

            def ensure_decode_experts(self, layer_id, ids, *, record_use):
                events.append("ensure")
                case.assertEqual(layer_id, 0)
                case.assertTrue(torch.equal(ids, raw))
                ids.copy_(slots[ids.long()])

            def copy_missing(self):
                events.append("copy")

            def bank_views(self, layer_id):
                return tuple(banks[name] for name in self.bank_schema)

            def alphas_for_slots(self, layer_id):
                return None

        class Experts:
            skips_empty_routes = True

            def run(self, hidden_states, topk_ids, topk_weights, supplied_banks, shared, **kwargs):
                events.append("math")
                case.assertEqual(events, ["ensure", "copy", "math"])
                case.assertIs(hidden_states, hidden)
                case.assertTrue(torch.equal(topk_ids, slots[raw.long()]))
                case.assertTrue(torch.equal(topk_weights, expected_weights))
                case.assertEqual(supplied_banks.keys(), banks.keys())
                for name, bank in banks.items():
                    case.assertIs(supplied_banks[name], bank)
                case.assertIs(shared, layer.offload_cache.shared)
                return output

        def route(hidden_states, router_logits):
            self.assertIs(hidden_states, hidden)
            self.assertIs(router_logits, logits)
            return weights, raw.clone()

        layer.route = route
        layer.offload_cache = Cache()
        layer.expert_method = Experts()
        layer.expert_shared = {}
        layer.expert_workspace = None
        import bigrabbit.core as core

        # Ordinary target decode: no draft routes in the batch.
        target_ctx = SimpleNamespace(batch=SimpleNamespace(
            draft_experts=None, uses_extend_path=False, is_speculative_verify=False,
            num_token_non_padded=None))
        with mock.patch.object(core, "_GLOBAL_CTX", target_ctx):
            self.assertTrue(torch.equal(layer.decode_forward(hidden, logits), output))
        self.assertTrue(torch.equal(weights, expected_weights))


if __name__ == "__main__":
    unittest.main()
