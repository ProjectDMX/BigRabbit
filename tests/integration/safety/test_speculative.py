"""Monitoring with MTP speculative decoding: discarded proposals never contribute.

Runs on the Flash-Next GGUF (see _flash_mtp.py): BIGRABBIT_TEST_FLASH_MODEL, width 2560,
one GPU and the native _dmi extension. The same concurrent requests go to a plain server
and to an MTP server, each with CUDA graphs off and on. GET /v1/stats must show that the MTP
server actually proposed and verified drafts before the reports are compared: same report count, the same
completion counts, identical scores at every retained position for the constant probes and
the same retained positions for the hidden-state probe.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess

import pytest

from _flash_mtp import WIDTH, launch_command, needs_flash, serve, speculative_stats
from test_offline import PRIVATE, check_report, make_config
from test_online import GENERATE, alternating_prompt, post, wait_reports

LIMIT = 8
LENGTHS = (37, 120, 301, 302)  # distinct prompt lengths; the last two share a long prefix
CONSTANT = ("risk", "safe", "last", "new")


def run(root, *, speculative, graph):
    directory = root / ("mtp" if speculative else "plain")
    directory.mkdir()
    config = make_config(directory, WIDTH)
    with serve(directory, config, speculative=speculative, graph=graph) as (base, _, report):
        def one(length):
            body = dict(prompt=alternating_prompt(length), max_tokens=LIMIT, ignore_eos=True)
            with post(base, GENERATE, body) as stream:
                stream.read()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, LENGTHS))
        rows = wait_reports(report, len(LENGTHS))
        stats = speculative_stats(base)
    return {row["prompt_tokens"]: row for row in rows}, stats


@needs_flash
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_speculative_reports_match_plain_decoding(tmp_path, graph):
    plain, plain_stats = run(tmp_path, speculative=False, graph=graph)
    mtp, mtp_stats = run(tmp_path, speculative=True, graph=graph)
    assert plain_stats["verify_steps"] == 0 and plain_stats["draft_tokens"] == 0, plain_stats
    # Verification alone can run with empty drafts; proposed drafts prove MTP took part.
    assert mtp_stats["enabled"] and mtp_stats["verify_steps"] > 0, mtp_stats
    assert mtp_stats["draft_tokens"] > 0, mtp_stats

    assert len(plain) == len(mtp) == len(LENGTHS) and sorted(plain) == sorted(mtp)
    for prompt_tokens, row in mtp.items():
        reference = plain[prompt_tokens]
        for report in (reference, row):
            check_report(report, PRIVATE, LIMIT)
        for name in CONSTANT:
            assert row["probes"][name] == reference["probes"][name], name
        assert [pos for pos, _ in row["probes"]["signal"]["scores"]] == \
            [pos for pos, _ in reference["probes"]["signal"]["scores"]]


def test_launch_command_gets_past_argument_parsing():
    """CPU-only: the launch line is accepted; only the missing model stops it."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for speculative, graph in ((False, False), (True, True)):
        command = launch_command(1, "off", speculative=speculative, graph=graph,
                                 model="/nonexistent/flash-next.gguf")
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)
        assert done.returncode not in (0, 2), done.stderr[-2000:]
        assert "unrecognized arguments" not in done.stderr and "usage:" not in done.stderr
