"""Local lifecycle control. Only the daemon owns and stops the serving process."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub.errors import LocalEntryNotFoundError

from bigrabbit.daemon import client
from bigrabbit.daemon.identity import launch_environment
from bigrabbit.ports import check_serve_ports
from bigrabbit.readiness import format_progress, wait_until_ready

from .models import Settings


def request(path: str, body: dict | None = None) -> dict:
    url = os.getenv("BIGRABBIT_DAEMON_URL", client.DEFAULT_URL)
    return client.request_json("POST" if body is not None else "GET", url, path, body=body,
                               token=os.getenv("BIGRABBIT_DAEMON_TOKEN"))


def _state_dir() -> Path:
    return Path(os.getenv("BIGRABBIT_DAEMON_DIR", Path.home() / ".bigrabbit/daemon"))


def _needs_refresh(current: dict, settings: Settings) -> bool:
    if current.get("starting") or current.get("stopping"):
        raise RuntimeError("The model is starting or stopping. Check br daemon status and retry.")
    environment = current.get("environment")
    if not current.get("daemonId") or not environment:
        raise RuntimeError("Cannot verify the local daemon or model environment. "
                           "Restart the daemon with the current br before connecting.")
    if not settings.safety_config and current.get("safetyOverride"):
        raise RuntimeError("The daemon has its own BIGRABBIT_SAFETY_CONFIG. Restart it without that "
                           "variable or specify --safety-config explicitly.")
    if not client.local_url():
        client.model_url(settings.port, current.get("host"))
        return False
    if environment == launch_environment():
        return False
    why = "The local daemon uses a different installation or CUDA environment."
    if current.get("running") or current.get("launcher") != str(_state_dir().resolve()):
        raise RuntimeError(f"{why} Stop the model if running, then restart the daemon in this environment.")
    return True


def _refresh_idle_daemon(daemon_id: str) -> None:
    import fcntl

    # The HTTP listener closes before the daemon has finished draining log clients.
    with (_state_dir() / "daemon.pid").open() as lock:
        request(f"/launcher/{daemon_id}/retire", {})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(0.1)
                continue
            print("Refreshing the idle BigRabbit daemon for this environment.", flush=True)
            return
    raise RuntimeError("The previous daemon is still shutting down. Retry br start.")


def inspect_service(settings: Settings) -> tuple[str | None, dict | None]:
    local = client.local_url()
    try:
        current = request("/engine/status")
    except client.DaemonOffline:
        if not local or not (_state_dir() / "serve.json").is_file():
            return None, None
        # The detached engine still owns its ports. Allow the daemon to adopt it first.
        current = start_daemon()
    _needs_refresh(current, settings)
    if not current.get("running"):
        return None, current
    try:
        path = settings.model_path(local_only=True)
    except LocalEntryNotFoundError:
        path = None
    if current["port"] != settings.port or path != current["model"]:
        raise RuntimeError(f"Already serving {current['model']} on port {current['port']}. "
                           "Use br daemon stop before changing models.")
    if "args" in current and current["args"] != settings.serve_args():
        raise RuntimeError("This model is already running with different settings. "
                           "Use br daemon stop before changing them.")
    return path, current


def start_daemon() -> dict:
    url = client.local_url()
    if not url:
        raise RuntimeError("Start the remote daemon before connecting.")
    state = _state_dir()
    state.mkdir(parents=True, exist_ok=True)
    log = state / "daemon.log"
    # The long-lived daemon must not apply this invocation's Safety override to later models.
    env = os.environ.copy()
    env.pop("BIGRABBIT_SAFETY_CONFIG", None)
    env["_BIGRABBIT_START_DIR"] = str(state.resolve())
    with log.open("a") as output:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "bigrabbit.cli", "daemon", "--port", str(url.port or 1900),
             "--host", "127.0.0.1" if url.hostname == "localhost" else url.hostname],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True, env=env,
        )
    deadline = time.monotonic() + 15
    while daemon.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
        try:
            return request("/engine/status")
        except client.DaemonOffline:
            continue
    raise RuntimeError(f"BigRabbit daemon did not start. See {log}")


def check_port(port: int) -> None:
    if local := client.local_url():
        check_serve_ports(port, daemon_port=local.port or 1900)


def serve(settings: Settings, path: str, *, inspected: dict | None) -> str:
    # Confirmation and downloads can take minutes. Recheck ownership before acting.
    try:
        current = request("/engine/status")
    except client.DaemonOffline:
        if inspected:
            raise RuntimeError("The daemon stopped during startup. Retry br start.") from None
        current = start_daemon()
    if inspected and current.get("daemonId") != inspected["daemonId"]:
        raise RuntimeError("The daemon changed during startup. Retry br start.")
    refresh = _needs_refresh(current, settings)
    if inspected and inspected["running"]:
        # Reconnecting must never enqueue a fresh launch behind a stop.
        if not current.get("running") or current.get("pid") != inspected["pid"]:
            raise RuntimeError("The model changed during startup. Retry br start.")
        pid = inspected["pid"]
        print("Reusing running model…", flush=True)
    else:
        if refresh:
            _refresh_idle_daemon(current["daemonId"])
            current = start_daemon()
            if _needs_refresh(current, settings):
                raise RuntimeError("The new daemon environment does not match. Check br daemon status.")
        reply = request("/engine/start", {"model": path, "port": settings.port, "args": settings.serve_args(),
                                         "daemonId": current["daemonId"]})
        pid = reply["pid"]
        print("Reusing running model…" if reply["idempotent"] else "Starting model server…", flush=True)

    async def health():
        doc = await asyncio.to_thread(request, "/engine/health")
        if not doc.get("running") or doc.get("pid", pid) != pid:
            raise RuntimeError(f"Model server exited (code {doc.get('lastExitCode')}). Check br daemon logs.")
        return doc

    last = ""
    terminal = sys.stdout.isatty()
    started = time.monotonic()

    def show(doc):
        nonlocal last
        description = format_progress(doc)
        if terminal:
            description += f"  ·  {int(time.monotonic() - started)}s"
        if description != last:
            if terminal:
                print("\r" + description.ljust(len(last)), end="", flush=True)
            else:
                print(description, flush=True)
            last = description

    try:
        asyncio.run(wait_until_ready(health, show))
    finally:
        if terminal and last:
            print()
    origin = client.model_url(settings.port, current.get("host"))
    print(f"Ready  {origin}   ·   br daemon status   ·   br daemon stop", flush=True)
    print(f"Monitor  br monitor --base-url {origin}", flush=True)
    return origin
