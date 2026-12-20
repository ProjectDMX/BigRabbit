"""Only the download checks add this directory to the CLI's Python path."""

import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pynvml as nv
from huggingface_hub import set_client_factory

nv.nvmlInit = nv.nvmlShutdown = lambda: None
nv.nvmlSystemGetDriverVersion = lambda: "580.0"
nv.nvmlDeviceGetCount = lambda: 1
nv.nvmlDeviceGetHandleByIndex = lambda index: index
nv.nvmlDeviceGetName = lambda device: "Test GPU"
nv.nvmlDeviceGetMemoryInfo = lambda device: SimpleNamespace(total=24 << 30, free=24 << 30)


def reply(request):
    path = request.url.path
    files = os.environ["PICKER_TEST_FILES"].split()
    if "/tree/" in path:
        entries = [{"path": f, "type": "file", "oid": f, "size": 6} for f in files]
        return httpx.Response(200, json=entries)
    if path.startswith("/api/models/"):
        entries = [{"rfilename": f, "size": 6} for f in files]
        return httpx.Response(200, json={"id": "unsloth/Qwen4-35B-A3B-GGUF", "sha": "main", "siblings": entries})
    if request.method == "HEAD":
        return httpx.Response(200, headers={"Content-Length": "6", "ETag": Path(path).name, "X-Repo-Commit": "main"})
    if request.method == "GET" and path.endswith(".gguf"):
        with (Path.home() / "requests").open("a") as log:
            print(Path(path).name, file=log)
    # Fail before any weight is written or a daemon can start.
    return httpx.Response(403)


set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(reply), trust_env=False))
