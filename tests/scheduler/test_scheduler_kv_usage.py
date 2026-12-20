from __future__ import annotations

from types import SimpleNamespace


def test_kv_usage_pages_excludes_evictable_prefix_cache():
    # A real radix manager: one running request holds 8 locked pages, one finished request left
    # 4 evictable pages in the tree. Only the locked ones count as used.
    import torch

    from bigrabbit.core import Req, SamplingParams
    from bigrabbit.engine.cache import CacheManager

    page_table = torch.zeros(4, 32, dtype=torch.int32)
    cm = CacheManager(32, 1, page_table, "radix")

    def admit(table_idx, ids):
        pend = SimpleNamespace(input_ids=torch.tensor(ids, dtype=torch.int32),
                               input_len=len(ids), mm_embeds=None, cache_group="")
        handle = cm.match_req(pend)
        req = Req(input_ids=pend.input_ids, table_idx=table_idx, cached_len=0, output_len=0,
                  uid=table_idx, sampling_params=SamplingParams(), cache_handle=handle)
        req.device_len = len(ids)
        cm.lock(handle)
        cm.allocate_paged([req])
        req.cached_len = len(ids)
        return req

    running = admit(0, list(range(1, 9)))
    finished = admit(1, list(range(100, 104)))
    with cm.lazy_free_region():
        cm.cache_req(running, finished=False)
        cm.cache_req(finished, finished=True)

    used_pages, total_pages = cm.page_usage()

    assert used_pages == 8
    assert total_pages == 32


def test_swa_token_usage_counts_window_pool():
    from bigrabbit.engine.status import TextStatus

    cases = [
        (True, None, 128, 64, (64, 128)),
        # The page-64 pool already excludes its entire sentinel page from 512 usable tokens.
        (True, None, 512, 256, (256, 512)),
        (False, None, 0, 0, None),
        (True, object(), 0, 0, None),
    ]
    for swa_paged, page_units, capacity, available, expected in cases:
        cache = SimpleNamespace(
            swa_paged=swa_paged,
            page_units=page_units,
            swa_capacity=capacity,
            swa_available_size=available,
        )
        status = TextStatus(engine=None, cache=cache, results=None)
        assert status.swa_tokens() == expected


def _fake_engine(moe=True):
    return SimpleNamespace(
        runtime=SimpleNamespace(total_bytes=2 << 30),
        moe_offload_cache=SimpleNamespace(
            cache_size=24, num_layers=8, num_experts=16, resident_bytes=1 << 30,
        ) if moe else None,
    )


def _geometry_line(monkeypatch, engine):
    from bigrabbit.engine import rebuild

    lines: list[str] = []
    monkeypatch.setattr(rebuild.logger, "info_rank0", lines.append)
    worker = SimpleNamespace(engine=engine, config=SimpleNamespace(batching_policy="legacy"))
    rebuild._log_geometry(worker, "Cache rebuilt")
    return lines[-1]


def test_log_cache_geometry_reports_all_pools(monkeypatch):
    line = _geometry_line(monkeypatch, _fake_engine())
    assert "Cache rebuilt: shared runtime 2.00 GiB" in line
    assert "MoE cache 24/128 (1.00 GiB)" in line


def test_log_cache_geometry_plain_model_shared_runtime(monkeypatch):
    line = _geometry_line(monkeypatch, _fake_engine(moe=False))
    assert "Cache rebuilt: shared runtime 2.00 GiB" in line
    assert "MoE" not in line
