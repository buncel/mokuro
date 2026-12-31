"""Exercise fast recognition without downloading either model."""

from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from mokuro import MangaPageOcr
from mokuro.fast_crops import bubble_crop, line_bounds, recognition_crop, trim_ornament


def rectangle(x, y, right, bottom):
    return np.array([[x, y], [right, y], [right, bottom], [x, bottom]], dtype=np.float32)


@pytest.fixture
def page():
    return np.full((200, 240, 3), 255, np.uint8)


def vertical(page, boxes, *, box=None, tilt=0, mask=None):
    block = SimpleNamespace(vertical=True, xyxy=box or boxes[0])
    line = rectangle(*boxes[0])
    line[3, 0] += tilt
    return recognition_crop(page, boxes, 0, line, block, mask, 64)


def test_reversed_glyphs_must_form_a_row(page):
    line = rectangle(14, 30, 86, 50)
    bounds = line_bounds(page, [line])
    block = SimpleNamespace(vertical=False, font_size=20)

    def crop():
        return recognition_crop(page, bounds, 0, line, block, None, 64)

    for x in (24, 50, 76):
        cv2.circle(page, (x, 40), 11, (0, 0, 0), -1)
    assert crop() is None  # Blank disks.
    for x in (24, 50):
        cv2.circle(page, (x, 40), 4, (255, 255, 255), -1)
    assert crop() is None  # Too few glyphs.
    cv2.circle(page, (76, 40), 4, (255, 255, 255), -1)
    result = crop()
    assert result.shape == (23, 75)
    assert result[11, 11] == 0 and result[11, 18] == 255


def test_recover_start_only_with_ink_and_adjacent_column(page):
    boxes = [(60, 40, 80, 120), (30, 20, 50, 120)]
    box = (30, 20, 80, 120)
    np.testing.assert_array_equal(vertical(page, boxes, box=box), page[40:121, 60:81])
    page[24:36, 65:74] = 0
    np.testing.assert_array_equal(vertical(page, [boxes[0], (30, 40, 50, 120)], box=box), page[40:121, 60:81])
    result = vertical(page, boxes, box=box)
    assert result.shape[1] == 64
    assert result[0:64].min() == 0


def test_remove_ink_from_both_adjacent_columns(page):
    page[:, :65] = page[:, 96:] = 0
    boxes = [(50, 30, 110, 130), (45, 30, 65, 130), (95, 30, 115, 130)]
    assert vertical(page, boxes[:-1]) is None
    assert vertical(page, boxes).min() == 255


def test_only_trim_connected_border_with_clear_gap(page):
    boxes = [(60, 40, 80, 120), (30, 40, 50, 120)]
    cv2.line(page, (40, 21), (78, 49), (0, 0, 0), 2)
    page[60:69, 67:72] = 0
    result = vertical(page, boxes)
    assert result[:12].min() == 255 and result.min() == 0
    page[47:50, 62:65] = 0  # Unconnected lettering would be removed.
    np.testing.assert_array_equal(vertical(page, boxes), page[40:121, 60:81])


def test_tilted_continuation_requires_ink_and_mask_and_stops_at_gap(page):
    boxes = [(30, 10, 50, 80)]
    mask = np.zeros(page.shape[:2], np.uint8)
    mask[82:107, 40] = 255
    mask[123:138, 40] = 255
    assert vertical(page, boxes, tilt=3, mask=Mock()) is None
    page[80:106, 38:42] = 0
    assert vertical(page, boxes, tilt=3) is None
    assert vertical(page, boxes, tilt=3, mask=np.zeros_like(mask)) is None
    assert vertical(page, boxes, tilt=10, mask=Mock()) is None
    result = vertical(page, boxes, tilt=3, mask=mask)
    assert result.shape[:2] == (int(64 * 103 / 25), 64)


def test_restore_side_marks_only_when_ink_reaches_edge(page):
    boxes = [(30, 10, 50, 80)]
    box = (28, 8, 54, 82)
    assert vertical(page, boxes, box=box) is None
    page[30:34, 51:53] = 0
    assert vertical(page, boxes, box=box).min() == 0


def test_keep_deskew_fallback_at_page_boundaries(page):
    lines = [rectangle(-10, -10, 300, 20), rectangle(241, 4, 250, 30)]
    lines[0][1, 1] += 12
    bounds = line_bounds(page, lines)
    assert bounds[0] == (0, 0, 239, 20)
    block = SimpleNamespace(vertical=False, font_size=50)
    for i, line in enumerate(lines):
        assert recognition_crop(page, bounds, i, line, block, None, 64) is None


@pytest.mark.parametrize("fast,parts,width", [(True, 1, 161), (False, 1, 70), (True, 2, 70)])
def test_replacement_preserves_geometry_and_number_of_recognitions(monkeypatch, page, fast, parts, width):
    line = rectangle(20, 10, 180, 30)
    block = SimpleNamespace(vertical=False, xyxy=[20, 10, 180, 30], lines_array=lambda: [line], font_size=20)
    monkeypatch.setattr("mokuro.manga_page_ocr.imread", lambda _: page)
    reader = MangaPageOcr(disable_ocr=True)
    reader.disable_ocr = False
    reader.fast = fast
    reader.text_detector = Mock()
    reader.text_detector.detect.return_value = ([block], None)
    reader.split_into_chunks = Mock(return_value=([page[:20, :70]] * parts, None))
    reader._recognize = Mock(return_value=["あ"] * parts)
    result = reader("page")["blocks"][0]
    reader._recognize.assert_called_once()
    assert [crop.width for crop in reader._recognize.call_args.args[0]] == [width] * parts
    assert result["lines_coords"] == [line.tolist()]
    assert result["box"] == block.xyxy
    assert result["lines"] == ["あ" * parts]


@pytest.mark.parametrize(
    "fast,vertical,clear,needs_mask",
    [(True, True, True, False), (True, True, False, True), (False, True, True, True), (True, False, True, True)],
)
def test_only_clear_vertical_gaps_bypass_refinement(fast, vertical, clear, needs_mask):
    image = np.zeros((32, 256, 3), np.uint8)
    mask = np.ones(image.shape[:2], np.uint8)
    mask[:, 120:136] = 0
    if clear:
        image[:, 120:136] = 255
    block = SimpleNamespace(vertical=vertical, get_transformed_region=lambda data, idx, height: data)
    get_mask = Mock(return_value=mask)
    chunks, cuts = MangaPageOcr.split_into_chunks(image, get_mask, block, 0, 32, max_ratio=4, fast=fast)
    assert get_mask.called == needs_mask
    assert cuts == [128]
    np.testing.assert_array_equal(np.concatenate(chunks, axis=1), image)


def test_one_unclear_split_uses_the_mask_for_the_whole_line():
    image = np.zeros((32, 384, 3), np.uint8)
    image[:, 120:136] = 255
    mask = np.ones(image.shape[:2], np.uint8)
    mask[:, 110:126] = mask[:, 248:264] = 0
    block = SimpleNamespace(vertical=True, get_transformed_region=lambda data, idx, height: data)
    get_mask = Mock(return_value=mask)
    _, cuts = MangaPageOcr.split_into_chunks(image, get_mask, block, 0, 32, max_ratio=4, fast=True)
    get_mask.assert_called_once_with()
    assert cuts == [118, 256]


def test_dot_ornament_requires_isolation_and_different_dot_sizes(page):
    column = page[:, :64]
    for x in (10, 24, 38, 52):
        cv2.circle(column, (x, 11), 6, (0, 0, 0), -1)
    assert trim_ornament(column) is column
    cv2.circle(column, (32, 38), 15, (0, 0, 0), -1)
    column[70:98, 10:18] = 0
    np.testing.assert_array_equal(trim_ornament(column), column[64:])
    column[50:70, 32] = 0
    assert trim_ornament(column) is column


def test_small_print_uses_native_pixels_and_preserves_skew_fallback(page):
    page[10:115:2, 30:47:2] = 0
    boxes = [(30, 10, 46, 114), (10, 10, 26, 114)]
    assert vertical(page, boxes[:1]) is None
    np.testing.assert_array_equal(vertical(page, boxes), page[10:115, 30:47])
    assert vertical(page, boxes, tilt=4) is None


def test_column_can_use_supporting_block_but_never_shrink_to_it(page):
    boxes = [(40, 25, 60, 170)]
    page[15:22, 62:65] = 0
    np.testing.assert_array_equal(vertical(page, boxes, box=(40, 13, 66, 172)), page[13:173, 40:67])
    assert vertical(page, boxes, box=(40, 13, 66, 142)) is None


def test_high_resolution_clipped_start_needs_ink_on_both_sides(page):
    boxes = [(50, 40, 100, 160)]
    page[32:39, 61:65] = 0
    assert vertical(page, boxes) is None
    page[40:47, 62:66] = 0
    np.testing.assert_array_equal(vertical(page, boxes), page[29:161, 50:101])
    assert vertical(page, [*boxes, (50, 12, 100, 38)]) is None


def test_tight_rows_keep_native_pixels_without_changing_isolated_title(page):
    line = rectangle(20, 40, 110, 60)
    boxes = [(20, 40, 110, 60), (20, 62, 110, 82)]
    block = SimpleNamespace(vertical=False, font_size=20)
    result = recognition_crop(page, boxes, 0, line, block, None, 64)
    np.testing.assert_array_equal(result, page[40:61, 20:111])
    assert recognition_crop(page, boxes[:1], 0, line, block, None, 64) is None


def test_dakuten_padding_stops_at_neighbor_and_page_edge(page):
    boxes = [(30, 10, 46, 114), (10, 10, 26, 114)]
    page[20:24, 46:49] = 0
    np.testing.assert_array_equal(vertical(page, boxes), page[10:115, 30:49])
    boxes[1] = (48, 10, 65, 100)
    np.testing.assert_array_equal(vertical(page, boxes), page[10:115, 30:47])
    boxes[0] = (223, 10, 239, 114)
    np.testing.assert_array_equal(vertical(page, boxes, tilt=2), page[10:115, 223:])


def test_crowded_columns_read_once_with_matching_coordinates(monkeypatch, page):
    lines = np.array([rectangle(40, 10, 60, 50), rectangle(20, 10, 40, 60)])
    block = SimpleNamespace(
        vertical=True, language="ja", font_size=20, xyxy=[20, 10, 60, 60], lines_array=lambda: lines
    )
    monkeypatch.setattr("mokuro.manga_page_ocr.imread", lambda _: page)
    reader = MangaPageOcr(disable_ocr=True)
    reader.disable_ocr = False
    reader.fast = True
    reader.text_detector = Mock()
    reader.text_detector.detect.return_value = ([block], None)
    reader._recognize = Mock(return_value=["斉藤"])
    result = reader("page")["blocks"][0]
    reader._recognize.assert_called_once()
    assert [crop.size for crop in reader._recognize.call_args.args[0]] == [(41, 51)]
    assert result["lines_coords"] == [rectangle(*block.xyxy).tolist()]
    assert result["lines"] == ["斉藤"]


def test_separate_columns_stay_separate_unless_reversed(page):
    block = SimpleNamespace(vertical=True, language="ja", font_size=20, xyxy=[20, 10, 62, 60])
    lines = np.array([rectangle(42, 10, 62, 50), rectangle(20, 10, 40, 60)])
    assert bubble_crop(page, lines, block) is None
    np.testing.assert_array_equal(bubble_crop(page, lines[::-1], block), page[10:61, 20:63])
    block.vertical = False
    assert bubble_crop(page, lines[::-1], block) is None
    block.vertical = True
    for other in (rectangle(20, 34, 42, 60), rectangle(0, 10, 20, 60)):
        assert bubble_crop(page, np.array([other, lines[0]]), block) is None
    lines[0, 3, 0] += 6
    assert bubble_crop(page, lines[::-1], block) is None


@pytest.mark.parametrize("ambiguous", [None, "text_length", "touching", "uneven"])
def test_grouped_vertical_lookup_keeps_one_crop(monkeypatch, page, ambiguous):
    from benchmarks.cpu.lookup import lookup

    # Overlapping detections, narrow ruby, and a shorter final column.
    lines = np.array([rectangle(90, 10, 112, 130), rectangle(48, 10, 98, 130), rectangle(28, 10, 50, 110)])
    block = SimpleNamespace(
        vertical=True, language="ja", font_size=30, xyxy=[26, 10, 114, 132], lines_array=lambda: lines
    )
    for x, count in [(92, 6), (60, 6), (28, 5)]:
        for i in range(count):
            page[12 + 20 * i : 30 + 20 * i, x : x + 18] = 0
        page[14:24, x + 20 : x + 26] = 0
    text = "abcdefghijklmnopq"
    if ambiguous == "text_length":
        text = text[:-1]
    if ambiguous == "touching":
        page[22, 40:100] = 0
    if ambiguous == "uneven":
        page[32:50, 60:78] = 255
        page[31:35, 60:78] = 0
    monkeypatch.setattr("mokuro.manga_page_ocr.imread", lambda _: page)
    reader = MangaPageOcr(disable_ocr=True)
    reader.disable_ocr = False
    reader.fast = True
    reader.text_detector = Mock()
    reader.text_detector.detect.return_value = ([block], None)
    reader._recognize = Mock(return_value=[text])
    result = reader("page")["blocks"][0]
    assert len(reader._recognize.call_args.args[0]) == 1
    assert result["vertical"]
    if ambiguous:
        assert result["lines"] == [text]
        assert result["lines_coords"] == [rectangle(*block.xyxy).tolist()]
        return

    assert result["lines"] == ["abcdef", "ghijkl", "mnopq"]
    assert len(result["lines_coords"]) == 3
    for start, x, count in [(0, 101, 6), (6, 69, 6), (12, 37, 5)]:
        previous = None
        for row in range(count):
            y = 21 + row * 20
            offset, highlight = lookup(result, x, y)
            assert offset == start + row
            left, top, right, bottom = highlight
            assert left <= x < right and top <= y < bottom
            assert right - left == 18
            if previous:
                assert (left, top, right) == (previous[0], previous[3], previous[2])
            previous = highlight
