"""Missing model components on the real snapshot (symlink view), exit 1, no output.

Component directories are checked together right after the GPU is bound; text_encoder shards at the start of
encoding, transformer shards at the start of denoising (after encoding has run).
"""

import pytest
from _h3 import REAL, REQUIRED, mirror, run_h3, some_shard

pytestmark = REAL
COMPONENTS = REQUIRED[1:]


def _stderr(tmp_path, model):
    m, _, stderr = run_h3(tmp_path, model, "--steps", "2")
    assert m["returncode"] == 1, stderr[-3000:]
    assert not (tmp_path / "rain.mp4").exists()
    return stderr


@pytest.mark.parametrize("drop", [[c] for c in COMPONENTS] + [["vae", "audio_vae"]], ids=lambda d: "+".join(d))
def test_missing_components_listed(tmp_path, drop):
    stderr = _stderr(tmp_path, mirror(tmp_path / "h3", drop=set(drop)))
    assert "lacks MiniMax-H3 components" in stderr, stderr[-3000:]
    for name in drop:
        assert name in stderr, stderr[-3000:]


@pytest.mark.parametrize("component", ["text_encoder", "transformer"])
def test_missing_shard(tmp_path, component):
    stderr = _stderr(tmp_path, mirror(tmp_path / "h3", drop_files=[some_shard(component)]))
    # The report names the component directory and the missing tensors, not the shard file.
    assert f"{component} is incomplete" in stderr, stderr[-3000:]
