"""Without the video extra, `br video` says how to install it (the wheel METADATA is checked by
tests/release/check_wheel_metadata.py in the wheel build)."""

from _video_cli import PLAIN_PYTHON, needs_plain_python, run_cli, video_args


@needs_plain_python
def test_video_without_extra_names_the_extra(tmp_path):
    # The packages are looked up before any model check, so a missing model directory must not mask the hint.
    out = tmp_path / "rain.mp4"
    result = run_cli(PLAIN_PYTHON, video_args(tmp_path / "no-model", out), tmp_path)
    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    assert "pip install 'bigrabbit[video]'" in result.stderr, result.stderr[-2000:]
    assert not out.exists()


@needs_plain_python
def test_video_server_without_extra(tmp_path):
    result = run_cli(PLAIN_PYTHON, ["serve", "--video", "--model", str(tmp_path)], tmp_path)
    assert result.returncode == 1
    assert "pip install 'bigrabbit[video]'" in result.stderr
