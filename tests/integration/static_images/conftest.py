import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from client import Client


@pytest.fixture(scope="session")
def server():
    return Client(os.environ.get("BR_IMAGE_URL", "http://127.0.0.1:1919"))


@pytest.fixture(scope="session")
def reference():
    return json.loads(Path(os.environ["BR_IMAGE_REFERENCE"]).read_text())


@pytest.fixture
def image_host(tmp_path):
    requested = []

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requested.append(self.path)
            super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=tmp_path)) as host:
        thread = Thread(target=host.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{host.server_port}", requested
        finally:
            host.shutdown()
            thread.join()
