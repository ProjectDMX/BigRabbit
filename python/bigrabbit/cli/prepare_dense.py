"""Prepare this GPU/model's FP8 dense kernels without starting an API server."""

from __future__ import annotations

import time
from dataclasses import replace


def _prepare_rank(rank: int, config) -> None:
    import torch

    from bigrabbit.distributed import DistributedInfo
    from bigrabbit.engine import Engine
    from bigrabbit.gpu_select import set_assigned_gpu
    from bigrabbit.worker.worker import bind_device

    targets = config.gpu_assigned or config.gpu or tuple(str(r) for r in range(config.tp_info.size))
    set_assigned_gpu(targets[rank])
    config = replace(config, tp_info=DistributedInfo(rank, config.tp_info.size))
    engine = None
    with torch.inference_mode():
        try:
            engine = Engine(config, *bind_device(config))
            engine.prepare_dense_kernels()
            torch.distributed.barrier(group=engine.tp_cpu_group)
        finally:
            if engine is not None:
                engine.shutdown()


def main(argv: list[str] | None = None, *, prog: str = "br prepare-dense") -> int:
    started = time.monotonic()
    import sys

    import torch.multiprocessing as mp

    from bigrabbit.gpu_select import resolve_gpu_uuids
    from bigrabbit.server.args import parse_args

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        print("Prepare dense kernels, then exit without starting an API server.\n"
              "Use the same model, GPU, dtype, TP, speculation and capacity options as br serve.\n"
              "Keep the same installation and cache directories for subsequent serves.\n"
              "br serve still prepares missing or mismatched choices automatically.\n")
    config, _ = parse_args(argv, prog=prog)
    if config.gpu:
        config = replace(config, gpu_assigned=resolve_gpu_uuids(config.gpu))
    workers = mp.spawn(_prepare_rank, args=(config,), nprocs=config.tp_info.size, join=False)
    try:
        while not workers.join():
            pass
    finally:
        for process in workers.processes:
            if process.is_alive():
                process.terminate()
        for process in workers.processes:
            process.join()
    print(f"Dense preparation completed in {time.monotonic() - started:.1f} s; "
          "br serve will reuse matching choices and compiled kernels.")
    return 0
