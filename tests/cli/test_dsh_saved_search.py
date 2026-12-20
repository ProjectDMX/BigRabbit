import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


class Models(BaseHTTPRequestHandler):
    def do_GET(self):
        models = {"data": [{"id": "demo", "max_model_len": 8192}], "instance_id": "model-a"}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(models if self.path == "/v1/models" else {}).encode())


@pytest.mark.parametrize("old", [{"apiKey": "stale"}, {"apiKeyEnv": "DEEPSEEK_API_KEY"}])
@pytest.mark.parametrize("search_key", ["dedicated", None])
def test_dsh_saved_search(tmp_path, old, search_key):
    home = tmp_path / "dsh-home"
    home.mkdir()
    saved = home / "bigrabbit-launch.settings.yaml"
    user = home / "settings.yaml"
    original = json.dumps({"web-search-deepseek": {**old, "baseURL": "http://A", "maxUses": 2}})
    saved.write_text(original)
    user.write_text("{}\n")

    dsh = tmp_path / "dsh"
    dsh.write_text(f"""#!{sys.executable}
import json, os, sys, yaml
from pathlib import Path
if "--version" in sys.argv:
    print("0.1.5-rc.3")
    sys.exit()
patch = Path(sys.argv[sys.argv.index("--patch") + 1])
plugins = {{p["id"]: p.get("config") for p in yaml.safe_load(patch.read_text()) if "id" in p}}
settings = yaml.safe_load(Path(plugins["settings"]["path"]).read_text())
search = plugins["web-search-deepseek"]
search.update(settings.get("web-search-deepseek", {{}}))
search.setdefault("baseURL", os.getenv("DEEPSEEK_SEARCH_BASE_URL"))
key = os.getenv(search["apiKeyEnv"])
Path(__file__).with_suffix(".json").write_text(json.dumps([search, key, os.getenv("DEEPSEEK_API_KEY")]))
""")
    dsh.chmod(0o755)
    env = dict(HOME=str(tmp_path), DSH_HOME=str(home), PATH=f"{tmp_path}:{os.environ['PATH']}",
               PYTHONPATH=os.environ.get("PYTHONPATH", ""), DEEPSEEK_API_KEY="ordinary")
    if search_key:
        env.update(DEEPSEEK_SEARCH_API_KEY=search_key, DEEPSEEK_SEARCH_BASE_URL="http://B")
    with HTTPServer(("127.0.0.1", 0), Models) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            cmd = [sys.executable, "-m", "bigrabbit.cli", "launch", "dsh", "--server", url, "-y"]
            subprocess.run(cmd, env=env, check=True, timeout=30, stdin=subprocess.DEVNULL)
        finally:
            server.shutdown()

    search, key, ordinary = json.loads(dsh.with_suffix(".json").read_text())
    assert search["apiKeyEnv"] == "DEEPSEEK_SEARCH_API_KEY"
    assert not search.get("apiKey") and key == search_key and ordinary is None
    assert search["maxUses"] == 2
    if search_key:
        assert search["baseURL"] == "http://B"
    assert saved.read_text() == original
    assert user.read_text() == "{}\n"
