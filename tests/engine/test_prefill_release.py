import pytest

from bigrabbit.engine.cache_budget import prefill_release_blocks


BLOCK = 2 * 1024 * 1024
WAVE_USABLE = BLOCK * 15 // 16


@pytest.mark.parametrize(
    "estimated, measured, available, wave, expected",
    [
        (3 * BLOCK + 0.5, None, 2 * BLOCK, False, 2),
        (2 * BLOCK, 4 * BLOCK, BLOCK, False, 3),
        (3 * BLOCK, 2 * BLOCK, BLOCK, False, 2),
        (BLOCK, None, -1, False, 2),
        (BLOCK, 2 * BLOCK, 2 * BLOCK, True, 0),
        (2 * BLOCK, None, BLOCK, True, 2),
        (BLOCK, BLOCK + WAVE_USABLE, BLOCK, True, 1),
        (BLOCK + WAVE_USABLE + 0.5, None, BLOCK, True, 2),
    ],
)
def test_prefill_release_blocks(estimated, measured, available, wave, expected):
    assert prefill_release_blocks(
        estimated, measured, available, BLOCK, wave=wave
    ) == expected
