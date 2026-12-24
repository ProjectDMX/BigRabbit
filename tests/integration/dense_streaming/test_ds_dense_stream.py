"""`bigrabbit.runtime.dense.DenseStream` used directly, checked against the CPU sources.

Layers of different sizes and dtypes; every read happens inside the layer's own `run` call on
the current stream, after a GPU sleep, so a slot refilled too early shows up as the wrong data.
Runs in a child process on BIGRABBIT_TEST_GPU (this file is its own child script).
"""

import json
import traceback

import pytest

from _ds import needs_gpu, run_child

SLEEP = 50_000_000  # GPU cycles before each in-layer read, long enough to expose a missing wait

# (name suffix, shape, target dtype, source dtype) per layer; sizes differ between neighbours
# so each of the two slots must hold the largest layer of its parity.
LAYERS = [
    [("attn.weight", (512, 1024), "bfloat16", "float32"), ("norm.weight", (1024,), "float32", "float32")],
    [("attn.weight", (128, 256), "bfloat16", "bfloat16")],
    [("mlp.up", (1536, 1024), "bfloat16", "bfloat16"), ("mlp.down", (1024, 768), "bfloat16", "float32"),
     ("norm.weight", (1024,), "float32", "bfloat16")],
    [("attn.weight", (896, 1024), "bfloat16", "bfloat16"), ("conv", (16, 1, 4), "bfloat16", "float32")],
    [("attn.weight", (64, 64), "bfloat16", "bfloat16")],
]
FIRST = 20  # streamed model layers start here; names are full parameter names


class Boom(Exception):
    pass


def build(torch, count):
    from bigrabbit.runtime.dense import DenseStream

    layouts, sources = [], []
    for index, layer in enumerate(LAYERS[:count]):
        layout, source = {}, {}
        for part, (suffix, shape, target, kind) in enumerate(layer):
            name = f"model.layers.{FIRST + index}.{suffix}"
            layout[name] = torch.empty(shape, dtype=getattr(torch, target), device="meta")
            # Distinct content per layer and tensor: an offset that survives BF16 rounding.
            values = torch.randn(shape, generator=torch.Generator().manual_seed(100 * index + part))
            source[name] = (values + 8 * (index + 1)).to(getattr(torch, kind))
        layouts.append(layout)
        sources.append(source)
    stream = DenseStream(layouts, torch.device("cuda"))
    views = [{name: stream.stage(name, src) for name, src in source.items()} for source in sources]
    expected = [{name: src.to(layouts[i][name].dtype) for name, src in source.items()}
                for i, source in enumerate(sources)]
    return stream, layouts, views, expected


def full_pass(torch, stream, views, raise_at=None, error=None):
    """Run every layer once; each layer snapshots its device views after a GPU sleep."""
    seen, order = [], []

    def layer(i, token):
        order.append(i)
        torch.cuda._sleep(SLEEP)
        seen.append({name: view.clone() for name, view in views[i].items()})
        if i == raise_at:
            raise error
        return token

    for i in range(len(views)):
        token = object()
        assert stream.run(i, layer, i, token=token) is token
    return seen, order


def same(torch, seen, expected):
    torch.cuda.synchronize()
    for i, (got, want) in enumerate(zip(seen, expected)):
        for name, tensor in want.items():
            assert got[name].dtype == tensor.dtype and tuple(got[name].shape) == tuple(tensor.shape), name
            assert torch.equal(got[name].cpu(), tensor), f"layer {i} {name} read wrong data"


def checks():
    import torch

    results = {}

    def check(fn):
        try:
            fn()
            results[fn.__name__] = "ok"
        except BaseException:
            results[fn.__name__] = traceback.format_exc()

    def stage_returns_device_views_and_none_for_other_names():
        stream, layouts, views, _ = build(torch, len(LAYERS))
        for layout, staged in zip(layouts, views):
            for name, meta in layout.items():
                view = staged[name]
                assert view.is_cuda and view.dtype == meta.dtype and view.shape == meta.shape, name
        assert stream.stage("model.layers.0.attn.weight", torch.zeros(512, 1024)) is None
        assert stream.stage("model.embed_tokens.weight", torch.zeros(4, 4)) is None

    def mismatched_shapes_are_refused():
        stream, layouts, _, _ = build(torch, 2)
        name = next(iter(layouts[0]))
        for shape in ((1, 1024), (1024, 512), (512 * 1024,)):  # broadcastable, transposed, flat
            try:
                stream.stage(name, torch.zeros(shape))
            except ValueError as error:
                assert str(error).startswith(f"{name}: checkpoint shape"), str(error)
                continue
            raise AssertionError(f"stage accepted shape {shape} for {tuple(layouts[0][name].shape)}")

    def sizes_follow_the_layouts():
        for count in (1, 2, len(LAYERS)):
            stream, layouts, _, _ = build(torch, count)
            per_layer = [sum(meta.numel() * meta.element_size() for meta in layout.values())
                         for layout in layouts]
            slots = max(per_layer[0::2]) + (max(per_layer[1::2]) if count > 1 else 0)
            assert stream.layers == count
            assert sum(per_layer) <= stream.host_bytes <= sum(per_layer) * 1.1 + 64 * 1024 * count, (
                count, stream.host_bytes, sum(per_layer))
            assert slots <= stream.device_bytes <= slots * 1.1 + 64 * 1024 * 2, (
                count, stream.device_bytes, slots)

    def each_layer_reads_its_own_data_over_repeated_passes():
        for count in (1, 2, len(LAYERS)):
            stream, _, views, expected = build(torch, count)
            for _ in range(3):
                seen, order = full_pass(torch, stream, views)
                assert order == list(range(count))
                same(torch, seen, expected)

    def a_failing_layer_propagates_and_a_new_pass_reads_correct_data():
        for raise_at in (0, 2):
            stream, _, views, expected = build(torch, len(LAYERS))
            error = Boom(f"layer {raise_at}")
            try:
                full_pass(torch, stream, views, raise_at=raise_at, error=error)
            except Boom as caught:
                assert caught is error
            else:
                raise AssertionError("the layer's exception did not propagate")
            for _ in range(2):
                seen, _ = full_pass(torch, stream, views)
                same(torch, seen, expected)

    for fn in (stage_returns_device_views_and_none_for_other_names, mismatched_shapes_are_refused,
               sizes_follow_the_layouts, each_layer_reads_its_own_data_over_repeated_passes,
               a_failing_layer_propagates_and_a_new_pass_reads_correct_data):
        check(fn)
    return results


NAMES = ["stage_returns_device_views_and_none_for_other_names", "mismatched_shapes_are_refused",
         "sizes_follow_the_layouts", "each_layer_reads_its_own_data_over_repeated_passes",
         "a_failing_layer_propagates_and_a_new_pass_reads_correct_data"]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return run_child("test_ds_dense_stream.py", {}, tmp_path_factory.mktemp("dense"), timeout=600)


@needs_gpu
@pytest.mark.parametrize("name", NAMES)
def test_dense_stream(results, name):
    assert results.get(name) == "ok", results.get(name)


if __name__ == "__main__":
    print("RESULT " + json.dumps(checks()), flush=True)
