import json
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import pytest

from bigrabbit.server.video import create_app


class FakeSession:
    defaults = (128, 128, 9, 16)

    def __init__(self):
        self.implementation = self.worker = self
        self.thread = threading.get_ident()
        self.outputs = []
        self.closed = False
        self.started = threading.Event()
        self.release = threading.Event()

    def validate_shape(self, width, height, frames):
        if width % 16:
            raise ValueError("invalid width")

    def generate(self, output, prompt, **kwargs):
        assert threading.get_ident() == self.thread
        self.outputs.append(output)
        if prompt == "wait":
            self.started.set()
            assert self.release.wait(10)
        if prompt == "fail":
            raise RuntimeError("private details")
        output.write_bytes(prompt.encode())
        return dict(forward_ms=[5, 2, 4])

    def shutdown(self):
        assert threading.get_ident() == self.thread
        self.closed = True


@pytest.mark.parametrize("params", [
    {"prompt": " "}, {"output": "/tmp/clip.mp4"}, {"model": "foo"}, {"steps": 1},
    {"width": 32}, {"frames": 0}, {"width": 31, "height": 32}, {"seed": 2**64},
])
def test_validation(params):
    app = create_app(FakeSession)
    with TestClient(app) as client:
        assert client.post("/v1/videos", json={"prompt": "ok", **params}).status_code == 422
        assert not app.state.session.outputs


def test_queue_and_shutdown():
    app = create_app(FakeSession, max_pending=1)
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        session = app.state.session
        future = pool.submit(client.post, "/v1/videos", json={"prompt": "wait"})
        try:
            assert session.started.wait(10)
            assert client.get("/health").json() == {"pending": 1}
            assert client.post("/v1/videos", json={"prompt": "busy"}).status_code == 429
        finally:
            session.release.set()
        assert future.result().content == b"wait"
        error = client.post("/v1/videos", json={"prompt": "fail"})
        assert error.status_code == 500 and "private" not in error.text
        response = client.post("/v1/videos", json={"prompt": "again"})
        assert response.content == b"again"
        assert response.headers["content-type"] == "video/mp4"
        assert json.loads(response.headers["X-BigRabbit-Metrics"])["steady_forward_ms"] == 3
    assert session.closed
    assert len(set(session.outputs)) == 3
    assert all(not path.parent.exists() for path in session.outputs)


def test_session_clears_failed_request(monkeypatch, tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    from contextlib import nullcontext
    from bigrabbit.scheduler import video

    calls = []

    class Worker:
        def __init__(self, config, build):
            self.flow = build(config, self)

        def execution_stream(self):
            return nullcontext()

        def drain(self):
            calls.append("drain")

        def shutdown(self):
            self.drain()
            self.flow.shutdown()

    class Pipeline:
        def __init__(self, request, worker):
            self.request = request
            self.metrics = {}

        def generate(self):
            assert self.cache.transformer is None
            assert self.cache.graphs.entries == []
            self.cache.transformer = object()
            self.cache.graphs.entries.append(object())
            if self.request.prompt == "fail":
                raise RuntimeError("failure")

        def shutdown(self):
            calls.append("unbind")

    monkeypatch.setattr(video, "Worker", Worker)
    monkeypatch.setattr(video, "select", lambda model: Pipeline)
    session = video.VideoSession(tmp_path, "streamed-graph", 1)
    with pytest.raises(RuntimeError, match="failure"):
        session.generate(tmp_path / "out.mp4", prompt="fail", seed=0, steps=3)
    assert calls[:2] == ["drain", "unbind"]
    assert session.generate(tmp_path / "out.mp4", prompt="ok", seed=1, steps=3)["graph_cache_entries"] == 1
    session.shutdown()
    assert session.worker.flow.transformer is None
    assert not session.worker.flow.graphs.entries


def test_webm_response_and_server_only_options():
    app = create_app(FakeSession)
    with TestClient(app) as client:
        for field, value in (("output_format", "avi"), ("noise_file", "/tmp/input.npz"),
                             ("validate_schedule", "/tmp/sigmas.npz"), ("vae_dtype", "fp32"),
                             ("disable_tf32", True)):
            assert client.post("/v1/videos", json={"prompt": "rain", field: value}).status_code == 422
        assert not app.state.session.outputs
        response = client.post("/v1/videos", json={"prompt": "rain", "output_format": "webm"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/webm"
        assert app.state.session.outputs[0].suffix == ".webm"
