import json
import os
from pathlib import Path

from qwen4_cold_ocr_cases import check_cold_ocr
from qwen4_heldout import MATCHED, MATCHED_ANSWER, MATCHED_VOCABULARY


def test_changed_earlier_word(server):
    directory = Path(os.environ["BR_IMAGE_MATCHED_DIR"])
    request = json.loads((directory / f"{MATCHED}.json").read_text())
    answer = check_cold_ocr(server, request, MATCHED_ANSWER, MATCHED_VOCABULARY)
    print(MATCHED, repr(answer))
