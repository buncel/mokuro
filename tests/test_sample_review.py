import json

import pytest

from benchmarks.cpu.review import CORRECTIONS, FIXTURE, normalize, review
from benchmarks.ocr import split_output


def test_sample_review_counts_kana_size_and_voicing():
    assert normalize("ニャ〜！？") == normalize("ﾆｬー")
    assert normalize("がぁ") != normalize("があ")
    assert normalize("で") != normalize("て")


def test_sample_review_catches_individual_regressions_and_geometry_changes(capsys):
    pages = json.loads(FIXTURE.read_text(encoding="utf-8"))["pages"]
    corrected = []
    for page in pages:
        lines = (line for block in page["blocks"] for line in block["lines"])
        corrected.extend(CORRECTIONS.get(page["img_path"], {}).get(i, line) for i, line in enumerate(lines, 1))
    geometry, original = split_output(pages)
    review(geometry, original, corrected)
    assert "121/121 lines match, 0/604 character edits" in capsys.readouterr().out
    corrected[0] = ""
    with pytest.raises(RuntimeError, match="increased"):
        review(geometry, original, corrected)
    geometry[0]["blocks"][0]["lines_coords"] = []
    with pytest.raises(RuntimeError, match="detections"):
        review(geometry, original, corrected)
