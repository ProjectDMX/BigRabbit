"""`br serve --stream-layers N` against a resident (N = 0) server of the same model and flags.

- `/v1/stats` reports `execution.resources.dense_stream` only when N > 0, with `layers` = N and
  the streamed host region and device slots sized from the checkpoint (plus alignment).
- Nothing else changes silently: same context, effective execution settings and fallbacks;
  Dense `auto` batching stays `legacy`.
- Greedy completions equal the resident server's, also after a client disconnects mid-stream.
"""

import http.client
import json
from urllib.parse import urlparse

import pytest

from _ds import (MODEL_08B, MODEL_4B, assert_bytes_close, complete, expected_stream, get, needs,
                 serve, stop)

FLAGS = ["--text-model-only", "--dtype", "bfloat16", "--cuda-graph-max-bs", "0",
         "--speculative-method", "none", "--max-prefill-length", "256", "--max-seq-len-override", "2048",
         "--max-running-requests", "2", "--runtime-cache-gib", "1", "--safety-config", "off",
         "--concurrency-control", "off"]
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Once upon a time in a quiet village,"]
CASES = [(MODEL_08B, 24), (MODEL_4B, 8)]
IDS = ["0.8B-all-24", "4B-cross-shard-8"]


def _session(log_dir, model, n):
    flags = FLAGS + (["--stream-layers", str(n)] if n is not None else [])
    proc, base, log = serve(log_dir, model, *flags)
    try:
        assert base, f"server exited {proc.returncode}:\n{log.read_text()[-4000:]}"
        model_id = get(base, "/v1/models")["data"][0]["id"]
        before = [complete(base, model_id, prompt, 24) for prompt in PROMPTS]
        cancelled = _disconnect_mid_stream(base, model_id)
        after = [complete(base, model_id, prompt, 24) for prompt in PROMPTS]
        return dict(models=get(base, "/v1/models"), stats=get(base, "/v1/stats"), before=before,
                    after=after, cancelled=cancelled)
    finally:
        stop(proc)


def _disconnect_mid_stream(base, model_id):
    """Read a few streamed chunks of a long completion, then drop the connection."""
    url = urlparse(base)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    body = dict(model=model_id, prompt="Write a very long essay about the ocean.", max_tokens=1500,
                temperature=0, ignore_eos=True, stream=True)
    connection.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    assert response.status == 200
    chunks = 0
    while chunks < 4:
        line = response.readline()
        assert line, "stream ended before the disconnect"
        chunks += line.startswith(b"data:")
    connection.sock.close()
    connection.close()
    return chunks


@pytest.fixture(scope="module", params=list(zip(CASES, IDS)), ids=IDS)
def pair(request, tmp_path_factory):
    (model, n), name = request.param
    if not model:
        pytest.skip("checkpoint missing")
    log_dir = tmp_path_factory.mktemp(name)
    return model, n, _session(log_dir, model, None), _session(log_dir, model, n)


def _models(session):
    """Compare the advertised model independently of the server process and start time."""
    listing = dict(session["models"])
    listing.pop("instance_id")
    listing["data"] = [{key: value for key, value in entry.items() if key != "created"}
                       for entry in listing["data"]]
    return listing


@needs(MODEL_08B, "Qwen3.5-0.8B and 4B (BIGRABBIT_TEST_QWEN35_MODEL, BIGRABBIT_DS_4B)")
def test_resident_server_reports_no_dense_stream(pair):
    _, _, resident, _ = pair
    assert "dense_stream" not in (resident["stats"]["execution"]["resources"] or {})


@needs(MODEL_08B, "Qwen3.5-0.8B and 4B (BIGRABBIT_TEST_QWEN35_MODEL, BIGRABBIT_DS_4B)")
def test_streaming_server_reports_its_buffers(pair):
    model, n, _, streamed = pair
    report = streamed["stats"]["execution"]["resources"]["dense_stream"]
    assert set(report) == {"layers", "host_bytes", "device_bytes"}
    host, device = expected_stream(model, n)
    assert report["layers"] == n
    assert_bytes_close(report["host_bytes"], host, "host_bytes")
    assert_bytes_close(report["device_bytes"], device, "device_bytes")


@needs(MODEL_08B, "Qwen3.5-0.8B and 4B (BIGRABBIT_TEST_QWEN35_MODEL, BIGRABBIT_DS_4B)")
def test_nothing_else_changes(pair):
    _, _, resident, streamed = pair
    assert resident["models"]["instance_id"] and streamed["models"]["instance_id"]
    assert resident["models"]["instance_id"] != streamed["models"]["instance_id"]
    assert _models(streamed) == _models(resident)  # no context truncation
    assert streamed["stats"]["model"]["ctx"] == resident["stats"]["model"]["ctx"]
    effective = streamed["stats"]["execution"]["effective"]
    assert effective == resident["stats"]["execution"]["effective"]
    assert effective["batching_policy"] == "legacy"
    assert not effective["cuda_graph"]["batch_sizes"]
    assert streamed["stats"]["execution"]["requested"] == resident["stats"]["execution"]["requested"]
    assert streamed["stats"]["execution"]["fallback_reasons"] == resident["stats"]["execution"]["fallback_reasons"]


@needs(MODEL_08B, "Qwen3.5-0.8B and 4B (BIGRABBIT_TEST_QWEN35_MODEL, BIGRABBIT_DS_4B)")
def test_completions_match_resident_before_and_after_a_disconnect(pair):
    _, n, resident, streamed = pair
    assert streamed["cancelled"] and resident["cancelled"]
    assert streamed["before"] == resident["before"], f"stream_layers={n} diverged"
    assert streamed["after"] == resident["after"], f"stream_layers={n} diverged after a disconnect"
