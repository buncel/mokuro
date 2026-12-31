"""Compute the comic text detector's segmentation map only where grouping needs it."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from loguru import logger

# Boundary tensors in the checksum-pinned 1024 px export. One tile spans
# 16 output pixels and 4, 2, 1, 1 pixels respectively in these feature maps.
FEATURES = {"448": 4, "468": 2, "495": 1, "1053": 1}
LINE_PROBABILITY = "1179"  # input 0 of the final Concat, before the unused threshold channel
TILE = 16
GRID = 1024 // TILE

# At strides 16, 8 and 4 the mask head has one 3x3 convolution per stage.
# Its four 4x4 stride-two upsamplers also need neighboring pixels. Four
# extra coarse cells cover the receptive field on each side of a tile.
HALO = 4


def _export(source, body, head):
    import onnx

    from mokuro.compact_detector import compact_channels

    logger.info("Preparing the CPU detector and mask models for first use")
    model = onnx.shape_inference.infer_shapes(onnx.load(source))
    # Compact both branches together so their shared feature dimensions agree.
    compact_channels(model.graph)
    extractor = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model))
    detector = extractor.extract_model(["images"], ["blk", LINE_PROBABILITY, *FEATURES])
    mask = extractor.extract_model(list(FEATURES), ["seg"])
    # The mask head is fully convolutional. Let ORT infer spatial extents
    # for each crop, retaining static batch and channel dimensions.
    del mask.graph.value_info[:]
    for tensor in [*mask.graph.input, *mask.graph.output]:
        for dim in tensor.type.tensor_type.shape.dim[2:]:
            dim.ClearField("dim_value")
    for submodel, path in [(detector, body), (mask, head)]:
        onnx.checker.check_model(submodel, full_check=True)
        onnx.save(submodel, path)


def split_detector(source):
    """Build both subgraphs from the verified original once per cache."""
    directory = source.with_name(source.name + ".regions-v3")
    body, head = directory / "detector.onnx", directory / "mask.onnx"
    if body.is_file() and head.is_file():
        return body, head
    try:
        with TemporaryDirectory(dir=source.parent) as tmp:
            stage = Path(tmp) / "regions"
            stage.mkdir()
            _export(source, stage / body.name, stage / head.name)
            try:
                stage.rename(directory)
            except OSError:
                # A concurrent process may have finished the same conversion.
                if not (body.is_file() and head.is_file()):
                    raise
    except (ImportError, OSError):
        # A previous installation can still run offline without the exporter
        # or write access to the cache.
        for suffix in (".regions-v2", ".regions-v1"):
            old = source.with_name(source.name + suffix)
            previous = old / body.name, old / head.name
            if all(path.is_file() for path in previous):
                logger.warning(
                    "Using the previous region models. Install onnx>=1.16 and allow cache writes to upgrade."
                )
                return previous
        raise
    return body, head


def _bounds(region, size, extent):
    """Map a slice of the original page to tiles in the padded detector image."""
    start, stop, _ = region.indices(size)
    # Include one extra pixel for the bilinear resize at each edge, then
    # round outwards to keep the phase of every stride-two layer intact.
    lo = (start * extent // size - 1) // TILE
    hi = ((stop * extent + size - 1) // size + TILE) // TILE
    return max(0, lo - HALO), min(GRID, hi + HALO)


class RegionMask:
    """Supply NumPy slices to group_output and a dense array for long lines."""

    def __init__(self, session, features, shape, dw, dh):
        self.session = session
        self.features = features
        self.height, self.width = shape[:2]
        self.extent_x, self.extent_y = 1024 - dw, 1024 - dh
        self.tiles_used = 0
        self._dense = None

    def _predict(self, x0, y0, x1, y1):
        inputs = {
            name: array[:, :, y0 * step : y1 * step, x0 * step : x1 * step]
            for (name, step), array in zip(FEATURES.items(), self.features, strict=True)
        }
        result = self.session.run(["seg"], inputs)[0][0, 0]
        return (result * 255).astype(np.uint8)

    def _resize(self, raw):
        return cv2.resize(raw[: self.extent_y, : self.extent_x], (self.width, self.height))

    def _render(self, x0, y0, x1, y1):
        # Resize in the original coordinate frame. Resizing a cropped mask
        # directly would shift samples by fractions of a pixel.
        raw = np.zeros((1024, 1024), np.uint8)
        raw[y0 * TILE : y1 * TILE, x0 * TILE : x1 * TILE] = self._predict(x0, y0, x1, y1)
        return self._resize(raw)

    @property
    def full(self):
        if self._dense is None:
            self._dense = self._resize(self._predict(0, 0, GRID, GRID))
        return self._dense

    def for_splitting(self):
        """Bound peak memory when a long line needs the entire visible mask."""
        if self._dense is not None:
            return self._dense
        # The long axis has no padding. Join both halves before resizing,
        # discarding each halo so no edge pixels leak into the split decision.
        half = GRID // 2
        stop = half + HALO
        start = half - HALO
        short = min(self.extent_x, self.extent_y)
        limit = min(GRID, (short + TILE - 1) // TILE + HALO)
        if self.extent_y >= self.extent_x:
            first = self._predict(0, 0, limit, stop)[: half * TILE]
            second = self._predict(0, start, limit, GRID)[HALO * TILE :]
            return self._resize(np.vstack((first, second)))
        first = self._predict(0, 0, stop, limit)[:, : half * TILE]
        second = self._predict(start, 0, GRID, limit)[:, HALO * TILE :]
        return self._resize(np.hstack((first, second)))

    def __getitem__(self, key):
        if self._dense is not None:
            return self._dense[key]
        y, x = key
        x0, x1 = _bounds(x, self.width, self.extent_x)
        y0, y1 = _bounds(y, self.height, self.extent_y)
        self.tiles_used += (x1 - x0) * (y1 - y0)
        # Bound repeated work on pages with many scattered detections.
        if x1 <= x0 or y1 <= y0 or self.tiles_used >= GRID * GRID:
            return self.full[key]
        region = self._render(x0, y0, x1, y1)[key]
        # Convolution rounding can depend on tile size. Near group_output's
        # 0.1 threshold, resolve the decision using the full spatial shape.
        if region.size and abs(region.mean() - 0.1 * 255) <= 1:
            return self.full[key]
        return region
