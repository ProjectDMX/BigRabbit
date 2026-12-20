"""The launch context belongs to the model process and survives daemon replacement."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass

from .version import DAEMON_VERSION


def model_origin(host: str, port: int) -> str:
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def launch_environment() -> dict:
    return {"prefix": sys.prefix, "version": DAEMON_VERSION,
            "visibleDevices": os.getenv("CUDA_VISIBLE_DEVICES"), "deviceOrder": os.getenv("CUDA_DEVICE_ORDER")}


@dataclass(frozen=True)
class LaunchIdentity:
    host: str
    environment: dict | None
    safety_override: bool

    @classmethod
    def capture(cls, host: str, python: str) -> LaunchIdentity:
        if python == sys.executable:
            return cls(host, launch_environment(), "BIGRABBIT_SAFETY_CONFIG" in os.environ)
        # The interpreter may be a Conda install or a symlink into a different venv.
        try:
            result = subprocess.run([python, "-m", "bigrabbit.daemon.identity"], capture_output=True,
                                    timeout=5, check=True)
            environment, override = json.loads(result.stdout)
            return cls(host, environment, override)
        except (OSError, ValueError, subprocess.SubprocessError):
            return cls(host, None, False)


if __name__ == "__main__":
    print(json.dumps([launch_environment(), "BIGRABBIT_SAFETY_CONFIG" in os.environ]))
