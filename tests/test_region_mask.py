"""The region path must make the same grouping decisions as a dense mask."""

from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from mokuro import region_mask
from mokuro.onnx_detector import load_detector
from mokuro.region_mask import FEATURES, GRID, TILE, RegionMask, split_detector


def test_region_masks_require_fast():
    from mokuro import MangaPageOcr
    from mokuro.run import run

    for entry in (run, MangaPageOcr):
        with pytest.raises(ValueError, match="--region_masks requires --fast"):
            entry(region_masks=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_region_detector_selection(enabled):
    from mokuro.manga_page_ocr import _onnx_detector

    with (
        patch("mokuro.cache.cache") as cache,
        patch("mokuro.onnx_detector.load_detector") as regions,
        patch("mokuro.onnx_detector.OnnxPageDetector") as original,
    ):
        selected, unused = (regions, original) if enabled else (original, regions)
        assert _onnx_detector(enabled) is selected.return_value
        selected.assert_called_once_with(
            cache.comic_text_detector_onnx, **({"parallel_pages": False} if enabled else {})
        )
        unused.assert_not_called()


class MaskHead:
    """A local convolution with a known receptive field and four input strides."""

    def __init__(self):
        self.calls = []

    def run(self, names, feed):
        assert names == ["seg"]
        coarse = feed["495"][0, 0]
        self.calls.append(coarse.shape)
        for name, step in FEATURES.items():
            np.testing.assert_array_equal(feed[name][0, 0, ::step, ::step], coarse)
        # A crop without a halo gives the wrong answer at its edges.
        filtered = cv2.dilate(coarse, np.ones((7, 7), np.uint8))
        return [filtered.repeat(TILE, 0).repeat(TILE, 1)[None, None]]


def make_mask(shape=(1170, 827), padding=(300, 0), value=None):
    if value is None:
        coarse = np.random.default_rng(42).random((GRID, GRID), dtype=np.float32)
    else:
        coarse = np.full((GRID, GRID), value, np.float32)
    features = [coarse.repeat(step, 0).repeat(step, 1)[None, None] for step in FEATURES.values()]
    return RegionMask(MaskHead(), features, shape, *padding)


@pytest.mark.parametrize(
    ("shape", "padding"),
    [((1170, 827), (300, 0)), ((331, 569), (0, 428)), ((1024, 1024), (0, 0))],
)
def test_region_mask_matches_full_at_edges_and_interior(shape, padding):
    mask = make_mask(shape, padding)
    dense = make_mask(shape, padding).full
    assert not mask.session.calls
    for y, x in [(0, 0), (93, 177), (144, 16), (-17, -31), (shape[0] - 3, shape[1] - 3)]:
        key = (slice(y, y + 9), slice(x, x + 23))
        np.testing.assert_array_equal(mask[key], dense[key])
    assert len(mask.session.calls) == 5
    assert all(max(dims) < GRID for dims in mask.session.calls)
    np.testing.assert_array_equal(mask.full, dense)
    np.testing.assert_array_equal(mask[17:21, 33:35], dense[17:21, 33:35])
    assert mask.session.calls.count((GRID, GRID)) == 1


def test_borderline_grouping_score_uses_dense_result():
    mask = make_mask(value=0.1)
    run = mask.session.run

    def simulate_roundoff(names, feed):
        result = run(names, feed)
        if mask.session.calls[-1] == (GRID, GRID):
            result[0].fill(26 / 255)
        return result

    mask.session.run = simulate_roundoff
    assert mask[3:7, 8:16].mean() == 26
    assert len(mask.session.calls) == 2
    assert mask.session.calls[-1] == (GRID, GRID)


def test_scattered_requests_have_bounded_work():
    mask = make_mask()
    for _ in range(50):
        mask[100:500, 300:700]
    assert mask.session.calls[-1] == (GRID, GRID)
    assert sum(h * w for h, w in mask.session.calls) < 2 * GRID * GRID


def test_split_cached_only_after_both_graphs_are_ready(tmp_path, monkeypatch):
    def export(source, body, head):
        body.write_bytes(b"detector")
        if export_mock.call_count == 1:
            raise OSError("conversion interrupted")
        head.write_bytes(b"mask")

    path = tmp_path / "source.onnx"
    export_mock = Mock(side_effect=export)
    monkeypatch.setattr(region_mask, "_export", export_mock)
    with pytest.raises(OSError, match="interrupted"):
        split_detector(path)
    assert not list(tmp_path.iterdir())
    files = split_detector(path)
    assert [p.read_bytes() for p in files] == [b"detector", b"mask"]
    assert split_detector(path) == files
    assert export_mock.call_count == 2


@pytest.mark.parametrize("error", [ImportError(), PermissionError()])
@pytest.mark.parametrize("version", [1, 2])
def test_previous_region_cache_still_works_without_conversion(tmp_path, error, version):
    source = tmp_path / "source.onnx"
    previous = tmp_path / f"source.onnx.regions-v{version}"
    previous.mkdir()
    files = previous / "detector.onnx", previous / "mask.onnx"
    for path in files:
        path.touch()
    with patch.object(region_mask, "_export", side_effect=error):
        assert split_detector(source) == files
        files[1].unlink()
        with pytest.raises(type(error)):
            split_detector(source)


@pytest.mark.parametrize("error", [ImportError(), PermissionError(), ValueError("invalid graph")])
def test_export_failure_preserves_original_detector(tmp_path, error):
    path = tmp_path / "source.onnx"
    with patch.object(region_mask, "_export", side_effect=error), patch("mokuro.onnx_detector.OnnxPageDetector") as old:
        assert load_detector(path) is old.return_value
        old.assert_called_once_with(path)


@pytest.mark.parametrize(
    ("shape", "padding"),
    [((1170, 827), (300, 0)), ((331, 569), (0, 428)), ((1024, 1024), (0, 0))],
)
def test_split_line_halves_reconstruct_the_visible_mask(shape, padding):
    mask = make_mask(shape, padding)
    expected = make_mask(shape, padding).full
    np.testing.assert_array_equal(mask.for_splitting(), expected)
    assert len(mask.session.calls) == 2
    assert (GRID, GRID) not in mask.session.calls
    dense = mask.full
    assert mask.for_splitting() is dense
    assert len(mask.session.calls) == 3


def test_export_preserves_dynamic_mask_shapes(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    # Even an intermediate shape left over from the original page fixes
    # the output size in ONNX Runtime when requesting a smaller tile.
    monkeypatch.setattr(region_mask, "FEATURES", {"feature": 1})
    monkeypatch.setattr(region_mask, "LINE_PROBABILITY", "lines")
    nodes = [
        helper.make_node("Relu", ["images"], ["feature"]),
        helper.make_node("Identity", ["feature"], ["blk"]),
        helper.make_node("Identity", ["feature"], ["lines"]),
        helper.make_node("Relu", ["feature"], ["middle"]),
        helper.make_node("Sigmoid", ["middle"], ["seg"]),
    ]

    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 32, 32])

    graph = helper.make_graph(nodes, "regions", [tensor("images")], [tensor(n) for n in ("blk", "lines", "seg")])
    source = tmp_path / "source.onnx"
    onnx.save(helper.make_model(graph), source)
    body, head = split_detector(source)
    assert body.parent.name.endswith(".regions-v3")
    mask = onnx.shape_inference.infer_shapes(onnx.load(head)).graph
    for tensor in [*mask.input, *mask.value_info, *mask.output]:
        dims = tensor.type.tensor_type.shape.dim
        assert [d.dim_value for d in dims[:2]] == [1, 3]
        assert all(not d.HasField("dim_value") for d in dims[2:])
