"""Bind local checkpoint tensors to resident storage or fixed streaming slots."""

from pathlib import Path

import torch
from torch import nn

from bigrabbit.runtime.dense import DenseStream
from bigrabbit.runtime.shards import ShardReader


class StreamedLayer(nn.Module):
    def __init__(self, layer: nn.Module, stream: DenseStream, index: int):
        super().__init__()
        self.layer, self.stream, self.index = layer, stream, index

    def forward(self, *args, **kwargs):
        return self.stream.run(self.index, self.layer, *args, **kwargs)


def load(model: nn.Module, layers: str, folder: Path, device: torch.device, prefix: str = "", *, mode: str = "streamed-eager") -> DenseStream | None:
    """Bind ``model``'s weights from the shards in ``folder``: the ``layers`` ModuleList
    uses two staging slots unless resident. Preserve the reference FP32 exceptions."""
    blocks = model.get_submodule(layers)
    fp32 = set(model._keep_in_fp32_modules or ())
    def dtype(name):
        return torch.float32 if fp32.intersection(name.split(".")) else torch.bfloat16

    targets = model.state_dict()
    reader = ShardReader(str(folder), torch.device("cpu"))
    try:
        absent = [name for name in targets if prefix + name not in reader.names()]
        absent += [file for file in reader.files() if not Path(file).is_file()]
        if absent:
            raise FileNotFoundError(f"{folder} is incomplete; missing {len(absent)} entries, first {absent[0]}")
        stream = None if mode.startswith("resident") else DenseStream(
            [
                {name: meta.to(dtype(name)) for name, meta in block.state_dict(prefix=f"{layers}.{i}.").items()}
                for i, block in enumerate(blocks)
            ],
            device, synchronous=mode == "streamed-sync", cyclic=mode in ("streamed-cyclic", "streamed-graph"),
        )
        state = {}
        for name in targets:
            source = reader.get_tensor(prefix + name)
            if source.shape != targets[name].shape:
                raise ValueError(f"{name}: expected {targets[name].shape}, got {source.shape}")
            state[name] = stream.stage(name, source) if stream else None
            if state[name] is None:
                state[name] = source.to(device, dtype(name))
    finally:
        reader.close()
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    if stream:
        for i, block in enumerate(blocks):
            blocks[i] = StreamedLayer(block, stream, i)
    return stream
