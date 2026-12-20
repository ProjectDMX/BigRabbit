"""Launch the public DSH profile without installing DSH or contacting a provider."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
import yaml


KEY = "DEEPSEEK_SEARCH_API_KEY"
URL = "DEEPSEEK_SEARCH_BASE_URL"
SECRET = "search-only-secret"
PROVIDER = "http://127.0.0.1:4444/anthropic"


class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        body = {
            "/v1": {},
            "/v1/models": {"data": [{"id": "Qwen3.8-Flash-Next", "context_length": 8192}]},
            "/v1/stats": {"model": {"ctx": 8192}, "safety": {"mode": "active"}},
        }[self.path]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


@pytest.mark.parametrize("search", [{}, {URL: PROVIDER}, {KEY: SECRET}, {KEY: SECRET, URL: PROVIDER}])
def test_dsh_web(tmp_path, search):
    dsh = tmp_path / "dsh"
    dsh.write_text(f"""#!{sys.executable}
import json, os, sys
if '--version' in sys.argv:
    print('0.1.5-rc.3')
else:
    with open(os.path.join(os.environ['HOME'], 'launch.json'), 'w') as out:
        json.dump([sys.argv, dict(os.environ)], out)
""")
    dsh.chmod(0o755)
    env = {
        "HOME": str(tmp_path),
        "DSH_HOME": str(tmp_path / ".dsh"),
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join(sys.path),
        "DEEPSEEK_API_KEY": "unrelated-chat-key",
        "npm_config_offline": "true",
        **search,
    }
    launch = [sys.executable, "-m", "bigrabbit.cli", "launch", "dsh"]
    with HTTPServer(("127.0.0.1", 0), Server) as server:
        local = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        try:
            proc = subprocess.run(
                launch + ["--server", local, "-y", "--", "--no-open"],
                env=env, capture_output=True, text=True, timeout=15,
            )
        finally:
            server.shutdown()
    assert proc.returncode == 0, proc.stderr
    args, child = json.loads((tmp_path / "launch.json").read_text())
    patch = Path(args[args.index("--patch") + 1]).read_text()
    plugins = {p["id"]: p for op in yaml.safe_load(patch) for p in op.get("insert", [op])}
    settings_text = Path(plugins["settings"]["config"]["path"]).read_text()
    assert SECRET not in patch + settings_text + proc.stdout + proc.stderr + str(args)
    settings = yaml.safe_load(settings_text)
    chat = settings["llm-deepseek"]
    assert chat["baseURL"] == child["DEEPSEEK_BASE_URL"] == local + "/v1"
    assert child[chat.get("apiKeyEnv", "DEEPSEEK_API_KEY")] not in {SECRET, "unrelated-chat-key"}
    assert child.get(KEY) == search.get(KEY)
    if URL in search:
        assert child[URL] == PROVIDER
    provider = "web-search-deepseek"
    config = settings.get(provider, {}) | plugins.get(provider, {}).get("config", {})
    assert config.get("apiKeyEnv") == KEY
    assert "bigrabbit-safety" in plugins
    web = plugins["bigrabbit-web"]
    if KEY in search and URL in search:
        subprocess.run(
            ["node", Path(__file__).with_name("dsh_web.mjs"), json.dumps(web)],
            env=child, check=True, timeout=5,
        )
