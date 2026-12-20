import pytest

from bigrabbit.distributed import info


@pytest.fixture(autouse=True)
def _restore_tp_info():
    # Engine.__init__ sets the process-wide TP info once; a test that builds an engine must not
    # hand its TP state to the next test.
    saved = info._TP_INFO
    yield
    info._TP_INFO = saved
