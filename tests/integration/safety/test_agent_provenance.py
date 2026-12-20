import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("case", ["test_agent_provenance.mjs", "test_dsh_approval_recovery.mjs"])
def test_dsh_hooks(case):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for DSH integration tests")
    subprocess.run([node, "--test", Path(__file__).with_name(case)], check=True)
