import shutil
import subprocess
from pathlib import Path

import pytest


def test_action_panel():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for DSH integration tests")
    subprocess.run([node, "--test", Path(__file__).with_suffix(".mjs")], check=True)
