"""Fast detector geometry and evidence checks without model downloads."""

import numpy as np
import pytest

from comic_text_detector.utils.textblock import TextBlock
from mokuro.fast_lines import refine_lines
from mokuro.page_regions import PageMask


def rect(x, y, r, b):
    return [[x, y], [r, y], [r, b], [x, b]]


def block(box, lines=None, vertical=True, size=20):
    return TextBlock(box, lines or [rect(*box)], vertical=vertical, language="ja", font_size=size)


def refine(blocks, proposals=(), scores=(), support=0, contrast=True):
    page = np.full((240, 200, 3), 255, np.uint8)
    if contrast:
        page[::3] = 0
    probabilities = np.full((120, 100), support, dtype=np.float32)
    return refine_lines(blocks, np.array(proposals), np.array(scores), probabilities, (2, 2), page)


@pytest.mark.parametrize("vertical", [False, True])
def test_ruby_is_included_in_one_reading(vertical):
    if vertical:
        lines = [rect(46, 18, 56, 91), rect(20, 10, 49, 97)]
        full = (20, 10, 56, 97)
    else:
        lines = [rect(20, 11, 50, 20), rect(10, 18, 90, 40)]
        full = (10, 11, 90, 40)
    result = refine([block(full, lines, vertical)])
    assert result[0].lines == [rect(*full)]


def test_distinct_columns_and_separate_repetitions_survive():
    lines = [rect(46, 18, 72, 91), rect(20, 10, 49, 97)]
    result = refine([block([20, 10, 72, 97], lines), block([85, 10, 114, 97])])
    assert len(result) == 2
    assert result[0].lines == lines


def test_prefer_individual_columns_over_redundant_box():
    box = [20, 10, 72, 100]
    lines = [rect(46, 10, 72, 100), rect(20, 10, 46, 100)]
    result = refine([block(box), block(box, lines)])
    assert [b.lines for b in result] == [lines]


def test_preserve_partial_overlap_and_remove_near_identical_detection():
    boxes = [[20, 10, 50, 90], [21, 11, 49, 89], [25, 65, 52, 165]]
    assert len(refine([block(box) for box in boxes])) == 2


def test_caption_fragments_and_stacked_bubbles():
    caption = [20, 10, 100, 110]
    result = refine([block(caption, [rect(60, 31, 98, 109), rect(21, 33, 59, 101)])])
    assert result[0].lines == [rect(*caption)]
    stacked = [rect(32, 35, 60, 63), rect(28, 73, 55, 106)]
    result = refine([block(caption, stacked)])
    assert result[0].lines == stacked


def test_enclosing_line_absorbs_partial_detections():
    box = [10, 12, 190, 90]
    lines = [rect(14, 16, 64, 46), rect(*box), rect(40, 55, 172, 83)]
    result = refine([block(box, lines, False)])
    assert result[0].lines == [rect(*box)]


def test_isolated_weak_box_needs_both_line_evidence_and_contrast():
    proposal = [[40, 12, 75, 90]]
    assert not refine([], proposal, [0.27])
    assert not refine([], proposal, [0.27], 0.9, False)
    recovered = refine([], proposal, [0.27], 0.9)
    assert len(recovered) == 1 and recovered[0].vertical
    assert recovered[0].xyxy == proposal[0]
    assert len(refine(recovered, proposal, [0.27], 0.9)) == 1


def test_recover_strong_missed_box_and_clip_to_page():
    result = refine([], [[-5, 25, 90, 55], [0, 24, 88, 57]], [0.8, 0.7])
    assert len(result) == 1
    assert not result[0].vertical
    assert result[0].xyxy == [0, 25, 90, 55]


def test_split_refinement_does_not_clear_confidence_for_later_lines(monkeypatch):
    raw = np.full((9, 9), 200, np.uint8)
    page = PageMask(np.zeros((9, 9, 3), np.uint8), raw, [])

    def clear(img, dense, refined, blocks, **kwargs):
        dense[:] = 0
        return refined

    monkeypatch.setattr("mokuro.page_regions.refine_mask", lambda *args, **kwargs: np.zeros_like(raw))
    monkeypatch.setattr("mokuro.page_regions.refine_undetected_mask", clear)
    assert not page().any()
    assert (page.raw == 200).all()


def test_tilted_columns_overlapping_only_in_projection_are_preserved():
    # A long diagonal column runs between the other two. Its axis-aligned
    # bounding box covers both, while its ink is separate.
    lines = [rect(43, 10, 58, 51), [[10, 10], [25, 10], [60, 190], [45, 190]], rect(10, 146, 25, 189)]
    result = refine([block([10, 10, 60, 190], lines)])
    assert result[0].lines == lines
    result = refine([block([10, 10, 60, 190], [lines[1]]), block([10, 10, 58, 189], [lines[0], lines[2]])])
    assert len(result) == 2


def test_duplicate_enclosing_short_final_column():
    box = [20, 10, 70, 110]
    lines = [rect(50, 10, 70, 110), rect(20, 10, 40, 41)]
    assert [b.lines for b in refine([block(box), block(box, lines)])] == [lines]


@pytest.mark.parametrize("stroke,join", [(None, False), (40, False), (49, True)])
def test_rejoin_split_column_only_with_centered_continuous_stroke(stroke, join):
    lines = [rect(40, 10, 60, 52), rect(10, 10, 30, 110)]
    blocks = [block([10, 10, 60, 125], lines), block([40, 57, 60, 96])]
    page = np.full((150, 100, 3), 255, np.uint8)
    if stroke is not None:
        page[38:70, stroke : stroke + 2] = 0
    result = refine_lines(blocks, [], [], None, (1, 1), page)
    assert len(result) == (1 if join else 2)
    assert result[0].lines[0] == rect(40, 10, 60, 96 if join else 52)
