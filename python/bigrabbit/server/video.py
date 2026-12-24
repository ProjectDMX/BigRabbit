"""Single-GPU local video API. Run one worker process per GPU."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bigrabbit.cli.video import add_comparison_args, configure_video, video_available
from bigrabbit.gpu_select import single_gpu_arg


class VideoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    output_format: Literal["mp4", "webm"] = "mp4"
    prompt: str = Field(min_length=1, max_length=4096)
    seed: int = Field(default=42, ge=-(2**63), lt=2**64)
    steps: int = Field(default=50, ge=2, le=1000)
    width: int | None = Field(default=None, gt=0, le=4096)
    height: int | None = Field(default=None, gt=0, le=4096)
    frames: int | None = Field(default=None, gt=0, le=1024)

    @model_validator(mode="after")
    def dimensions(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("specify width and height together")
        return self


def _render(session, params):
    with TemporaryDirectory() as folder:
        container = params.pop("output_format")
        output = Path(folder) / f"video.{container}"
        metrics = session.generate(output, **params)
        durations = metrics.pop("forward_ms")
        if durations:
            metrics["median_forward_ms"] = statistics.median(durations)
            if len(durations) > 1:
                metrics["steady_forward_ms"] = statistics.median(durations[1:])
        if "fallback" in metrics:
            metrics["fallback"] = True
        return Response(output.read_bytes(), media_type=f"video/{container}",
                        headers={"X-BigRabbit-Metrics": json.dumps(metrics, separators=(",", ":"))})


def create_app(factory, max_pending=2):
    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            session = await loop.run_in_executor(pool, factory)
            app.state.session = session
            app.state.pool = pool
            app.state.pending = set()
            try:
                yield
            finally:
                await loop.run_in_executor(pool, session.shutdown)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"pending": len(app.state.pending)}

    @app.post("/v1/videos", response_class=Response)
    async def generate(body: VideoInput):
        session = app.state.session
        w, h, f, _ = session.implementation.defaults
        try:
            session.implementation.validate_shape(body.width or w, body.height or h, body.frames or f)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        pending = app.state.pending
        if len(pending) >= max_pending:
            raise HTTPException(429, "Video queue full")
        job = asyncio.get_running_loop().run_in_executor(app.state.pool, _render, session, body.model_dump())
        pending.add(job)
        job.add_done_callback(pending.discard)
        try:
            # A disconnected client must not release a running job's queue slot.
            return await asyncio.shield(job)
        except Exception as exc:
            logging.getLogger(__name__).exception("Video generation failed")
            raise HTTPException(500, "Video generation failed") from exc

    return app


def main(argv):
    import uvicorn

    p = argparse.ArgumentParser(prog="br serve --video", description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gpu", type=single_gpu_arg)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--execution", choices=("streamed-eager", "streamed-cyclic", "streamed-graph"),
                   default="streamed-cyclic")
    p.add_argument("--graph-cache-size", type=int, default=1)
    p.add_argument("--max-pending", type=int, default=2, help="running plus queued requests")
    add_comparison_args(p)
    ns = p.parse_args(argv)
    if min(ns.max_pending, ns.graph_cache_size) < 1:
        p.error("queue and cache sizes must be positive")
    if not video_available(p.prog):
        return 1
    try:
        options = configure_video(ns)
    except ValueError as exc:
        p.error(str(exc))
    from bigrabbit.scheduler.video import VideoSession

    app = create_app(lambda: VideoSession(ns.model.absolute(), ns.execution, ns.graph_cache_size, **options), ns.max_pending)
    uvicorn.run(app, host=ns.host, port=ns.port)
    return 0
