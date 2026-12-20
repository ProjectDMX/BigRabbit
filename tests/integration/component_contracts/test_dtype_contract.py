"""Public component contracts; no production implementation is inspected.

The Q8_0 oracle below is the published block format: fp16 scale, 32 int8s.
Table substitutes exercise lookup behavior, not disk transport.
"""
from contextlib import contextmanager

import pytest
import torch

from bigrabbit.layers.ggml_linear import GgmlEmbedding, GgmlLMHead, GgmlLinear
from bigrabbit.models.gguf.reader import GgufTensorInfo
from bigrabbit.models.gguf.tensors import fused


DTYPES = [torch.bfloat16, torch.float16, torch.float32]


@contextmanager
def default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.fixture
def tp_one(monkeypatch):
    import bigrabbit.distributed as distributed
    import bigrabbit.layers.embedding as embedding
    import bigrabbit.layers.ggml_linear as ggml_linear

    info = distributed.DistributedInfo(0, 1)
    for module in (distributed, embedding, ggml_linear):
        if hasattr(module, "get_tp_info"):
            monkeypatch.setattr(module, "get_tp_info", lambda: info)


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device("cuda", torch.cuda.current_device())


def q8_rows(rows=8):
    values = (torch.arange(rows * 32).reshape(rows, 32) % 9 - 4).to(torch.int8)
    scale = torch.tensor([2.0 ** (-4 + r % 3) for r in range(rows)], dtype=torch.float16)
    packed = torch.cat((scale.view(torch.uint8).reshape(rows, 2), values.view(torch.uint8)), dim=1)
    dense = values.float() * scale.float()[:, None]
    return packed, dense


def load_declared(module, logical_weights):
    """Materialize the public state declaration, including its zero padding."""
    declarations = module.state_dict()
    assert set(declarations) == set(logical_weights)
    supplied = {}
    snapshots = {}
    for name, declaration in declarations.items():
        source = logical_weights[name]
        assert source.ndim == declaration.ndim
        assert all(a <= b for a, b in zip(source.shape, declaration.shape))
        value = torch.zeros(declaration.shape, dtype=declaration.dtype, device=declaration.device)
        value[tuple(slice(0, size) for size in source.shape)] = source.to(value.device, value.dtype)
        supplied[name] = value
        snapshots[name] = value.clone()
    module.load_state_dict(supplied)
    assert not supplied, "load_state_dict consumes supplied keys"
    for name, actual in module.state_dict().items():
        torch.testing.assert_close(actual, snapshots[name], rtol=0, atol=0)


def info(name, tensor, ggml_type):
    return GgufTensorInfo(name, "unused.gguf", 0, tensor.numel() * tensor.element_size(), ggml_type, (32, tensor.shape[0]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("source_dtype,ggml_type,value", [
    (torch.float16, 1, 1 + 2 ** -10),
    (torch.float32, 0, 1 + 2 ** -16),
    (torch.bfloat16, 30, 1 + 2 ** -7),
])
def test_fused_keeps_float_source_precision(dtype, source_dtype, ggml_type, value):
    source = torch.full((3, 32), value, dtype=source_dtype)
    with default_dtype(dtype):
        result = dict(fused("projection", [info("part", source, ggml_type)], [source], 32))
    assert list(result) == ["projection.weight"]
    actual = result["projection.weight"]
    assert actual.is_floating_point()
    torch.testing.assert_close(actual.float(), source.float(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_merges_adjacent_types_and_preserves_packed_bytes(dtype):
    packed, _ = q8_rows(5)
    parts = [packed[:3].clone(), packed[3:].clone(), torch.full((2, 32), 1 + 2 ** -10, dtype=torch.float16)]
    infos = [info(str(i), tensor, kind) for i, (tensor, kind) in enumerate(zip(parts, [8, 8, 1]))]
    before = [part.clone() for part in parts]
    with default_dtype(dtype):
        result = dict(fused("projection", infos, parts, 32))
    assert list(result) == ["projection.weight", "projection.weight_1"]
    raw = result["projection.weight"]
    assert raw.dtype == torch.uint8
    torch.testing.assert_close(raw[:5, :34], packed, rtol=0, atol=0)
    assert torch.count_nonzero(raw[5:]) == 0
    torch.testing.assert_close(result["projection.weight_1"].float(), parts[-1].float(), rtol=0, atol=0)
    for actual, expected in zip(parts, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_float_linear_cpu_shape_dtype_and_precision(dtype):
    delta = {torch.bfloat16: 2 ** -7, torch.float16: 2 ** -10, torch.float32: 2 ** -16}[dtype]
    dense = (torch.arange(5 * 32).reshape(5, 32) % 7 - 3).to(dtype) / 8
    dense[:, 0] = 1 + delta
    with default_dtype(dtype):
        module = GgmlLinear(32, [3, 2], [0, 1])
        assert all(value.dtype == dtype for value in module.state_dict().values())
        load_declared(module, {"weight": dense[:3], "weight_1": dense[3:]})
        x = torch.zeros((2, 3, 32), dtype=dtype)
        x[..., 0] = 1
        actual = module.forward(x)
    assert actual.shape == (2, 3, 5)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, dense[:, 0].expand(2, 3, 5), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mixed_q8_float_linear(dtype, cuda_device):
    packed, dense_q8 = q8_rows(3)
    dense_float = (torch.arange(64).reshape(2, 32) % 7 - 3).to(dtype) / 8
    with default_dtype(dtype), torch.device(cuda_device):
        module = GgmlLinear(32, [3, 2], [8, 0])
        declarations = module.state_dict()
        assert declarations["weight"].dtype == torch.uint8
        assert declarations["weight_1"].dtype == dtype
        load_declared(module, {"weight": packed, "weight_1": dense_float})
        x = torch.zeros((2, 3, 32), dtype=dtype, device=cuda_device)
        x[..., 0] = 127 / 16
        x[..., 5] = -8 / 16
        actual = module.forward(x)
        expected = (x.float() @ torch.cat((dense_q8, dense_float.float())).to(cuda_device).T).to(dtype)
    assert actual.shape == (2, 3, 5)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(), (1,), (2, 3), (2, 2, 2)])
def test_packed_embedding_arbitrary_id_shape(dtype, shape, tp_one, cuda_device):
    packed, dense = q8_rows()
    count = 1
    for size in shape:
        count *= size
    ids = (torch.arange(count, device=cuda_device) % 8).reshape(shape)
    with default_dtype(dtype), torch.device(cuda_device):
        module = GgmlEmbedding(8, 32, 8)
        load_declared(module, {"weight": packed})
        actual = module.forward(ids)
    assert actual.shape == (*shape, 32)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, dense.to(cuda_device, dtype)[ids], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tied", [False, True])
def test_packed_lm_head_and_selected_vocabulary(dtype, tied, tp_one, cuda_device):
    packed, dense = q8_rows()
    with default_dtype(dtype), torch.device(cuda_device):
        embedding = None
        if tied:
            embedding = GgmlEmbedding(8, 32, 8)
            load_declared(embedding, {"weight": packed})
        module = GgmlLMHead(8, 32, 8, tied_embedding=embedding)
        if not tied:
            load_declared(module, {"weight": packed})
        x = torch.zeros((3, 32), dtype=dtype, device=cuda_device)
        x[:, 1] = 127 / 16
        x[:, 7] = -8 / 16
        expected = (x.float() @ dense.to(cuda_device).T).to(dtype)
        for rows in (None, 3, 8):
            actual = module.forward_selected(x, rows=rows)
            wanted = expected if rows is None else expected[:, :rows]
            assert actual.dtype == dtype
            assert actual.shape == wanted.shape
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_packed_embedding_two_rank_partition(dtype, monkeypatch, cuda_device):
    import bigrabbit.distributed as distributed
    import bigrabbit.layers.embedding as embedding
    import bigrabbit.layers.ggml_linear as ggml_linear

    outputs = []

    class Communicator:
        def all_reduce(self, tensor):
            return tensor

    for module in (distributed, embedding, ggml_linear):
        if hasattr(module, "DistributedCommunicator"):
            monkeypatch.setattr(module, "DistributedCommunicator", Communicator)
    packed, dense = q8_rows()
    ids = torch.tensor([[0, 4, 7], [3, 1, 5]], device=cuda_device)
    with default_dtype(dtype), torch.device(cuda_device):
        for rank in (0, 1):
            rank_info = distributed.DistributedInfo(rank, 2)
            for module in (distributed, embedding, ggml_linear):
                if hasattr(module, "get_tp_info"):
                    monkeypatch.setattr(module, "get_tp_info", lambda info=rank_info: info)
            module = GgmlEmbedding(8, 32, 8)
            load_declared(module, {"weight": packed[rank * 4:(rank + 1) * 4]})
            outputs.append(module.forward(ids))
    assert len(outputs) == 2
    assert all(value.dtype == dtype for value in outputs)
    actual = outputs[0] + outputs[1]
    torch.testing.assert_close(actual, dense.to(cuda_device, dtype)[ids], rtol=0, atol=0)


class MemoryRows:
    """Synchronous in-memory implementation of the public row-store protocol."""
    def __init__(self, packed):
        self.packed = packed
        self.total_rows, self.row_bytes = packed.shape

    def read_rows(self, ids, destination):
        assert ids.device.type == "cpu"
        selected = self.packed.index_select(0, ids.reshape(-1).long())
        destination.reshape(-1, self.row_bytes).copy_(selected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("table_kind", ["pinned", "disk"])
def test_q8_table_lookup_dtype_repeated_calls_and_capacity(dtype, table_kind, cuda_device):
    from bigrabbit.kernel.pinned import alloc_pinned_tensor
    from bigrabbit.layers.disk_table import DiskRowTable
    from bigrabbit.layers.host_table import GgmlPinnedTable

    packed, dense = q8_rows()
    if table_kind == "pinned":
        weight = alloc_pinned_tensor(*packed.shape, dtype=torch.uint8)
        weight.copy_(packed)
        table = GgmlPinnedTable(weight, 8, 32, cuda_device, dtype=dtype)
    else:
        table = DiskRowTable(MemoryRows(packed), scale=1.0, heads=2, device=cuda_device,
                             eager_token_capacity=4, graph_token_capacity=4,
                             ggml_type=8, head_dim=32, dtype=dtype)
    for tokens in (1, 4, 2):
        ids = (torch.arange(tokens * 2, device=cuda_device).reshape(tokens, 2) * 3) % 8
        actual = table.lookup(ids).clone()
        expected = dense.to(cuda_device, dtype)[ids].reshape(tokens, 64)
        assert actual.shape == (tokens, 64)
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
