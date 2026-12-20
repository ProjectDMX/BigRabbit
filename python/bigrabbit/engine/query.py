"""Build physical query buffers from device-resident logical lengths."""

import torch
import triton

from bigrabbit.engine.sample import make_device_tensor
from bigrabbit.kernel.triton.speculative_metadata import query_layout_kernel


def build_device_query(batch, engine, token_pool):
    """Host requests bound allocation; only the device descriptors address real tokens."""
    widths = [req.extend_len for req in batch.reqs]
    rows = sum(widths)
    device = engine.device
    if batch.query_indptr_device is None:
        batch.query_indptr_device = torch.cat((torch.zeros(1, dtype=torch.int32, device=device),
                                               batch.query_lengths_device.cumsum(0, dtype=torch.int32)))
    tables = make_device_tensor([req.table_idx for req in batch.reqs], torch.int32, device)
    batch.positions = torch.zeros(rows, dtype=torch.int32, device=device)
    batch.input_ids = torch.zeros(rows, dtype=torch.int32, device=device)
    batch.out_loc = torch.full((rows,), engine.dummy_location, dtype=torch.int32, device=device)
    batch.query_requests_device = torch.zeros(rows, dtype=torch.int64, device=device)
    table_rows = torch.full((rows,), engine.dummy_req.table_idx, dtype=torch.int64, device=device)
    query_layout_kernel[(batch.size,)](
        batch.query_starts_device, batch.query_indptr_device, tables, token_pool, engine.page_table,
        batch.positions, batch.input_ids, batch.out_loc, batch.query_requests_device, table_rows,
        token_pool.shape[1], engine.page_table.shape[1], triton.next_power_of_2(max(widths)))
    batch.num_token_non_padded = batch.query_indptr_device[-1]
    return table_rows, batch.positions.long()
