import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="DSH requires Node.js")
def test_dsh_review_explanation():
    subprocess.run(["node", "--test", Path(__file__).with_suffix(".mjs")], check=True)
