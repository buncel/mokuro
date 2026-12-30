"""CPU path for the 1024px ONNX export of comic-text-detector.

The pinned detector imports torch and torchvision even for NumPy inputs.
Keep its thresholds, corner ordering and coordinate transforms here so that
forced CPU runs can use the same runtime for detection and recognition.
"""

import os

import cv2
import numpy as np
import pyclipper
from loguru import logger
from shapely.geometry import Polygon

from comic_text_detector.utils.imgproc_utils import letterbox
from mokuro.fast_lines import refine_lines
from mokuro.page_regions import page_regions


def _text_boxes(prediction, scale):
    boxes, labels, scores = _proposals(prediction, scale, 0.4)
    return boxes, labels, scores.round(3)


def _proposals(prediction, scale, threshold):
    # YOLO first filters objectness, then the best class score per box.
    proposals = prediction[prediction[:, 4] > threshold]
    confidence = proposals[:, 5:] * proposals[:, 4:5]
    scores = confidence.max(axis=1)
    ids = np.argsort(-scores, kind="stable")[:30000]
    ids = ids[scores[ids] > threshold]
    labels = confidence[ids].argmax(axis=1).astype(np.int32)
    center, half_size = proposals[ids, :2], proposals[ids, 2:4] * 0.5
    boxes = np.concatenate((center - half_size, center + half_size), axis=1)
    # Match torchvision.ops.nms with the detector's per-class offset.
    offset = boxes + labels[:, None].astype(np.float32) * 4096
    area = np.prod(offset[:, 2:] - offset[:, :2], axis=1)
    remaining = np.arange(len(ids))
    keep = []
    while remaining.size and len(keep) < 300:
        i, rest = remaining[0], remaining[1:]
        keep.append(i)
        xy0 = np.maximum(offset[i, :2], offset[rest, :2])
        xy1 = np.minimum(offset[i, 2:], offset[rest, 2:])
        intersection = np.prod(np.maximum(xy1 - xy0, 0), axis=1)
        remaining = rest[intersection <= 0.35 * (area[i] + area[rest] - intersection)]
    boxes *= np.asarray(scale * 2, dtype=np.float32)
    return boxes[keep].astype(np.int32), labels[keep], scores[ids][keep]


def _corners(rect):
    left_top, left_bottom, right_top, right_bottom = sorted(cv2.boxPoints(rect), key=lambda point: point[0])
    if left_top[1] > left_bottom[1]:
        left_top, left_bottom = left_bottom, left_top
    if right_top[1] > right_bottom[1]:
        right_top, right_bottom = right_bottom, right_top
    return np.array([left_top, right_top, right_bottom, left_bottom])


def _text_lines(probabilities):
    # SegDetectorRepresenter.boxes_from_bitmap, restricted to inference.
    height, width = probabilities.shape
    contours, _ = cv2.findContours((probabilities > 0.3).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours[:1000]:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < 2:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [contour], 1, offset=(-x, -y))
        score = cv2.mean(probabilities[y : y + h, x : x + w], region)[0]
        if np.float32(score) <= np.float32(0.6):
            continue
        points = _corners(rect)
        poly = Polygon(points)
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(points, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = np.array(offset.Execute(poly.area * 1.5 / poly.length), dtype=np.int32)
        corners = _corners(cv2.minAreaRect(expanded.reshape(-1, 1, 2)))
        yield np.clip(np.round(corners), 0, (width, height))


class OnnxPageDetector:
    device = "cpu"

    def __init__(self, path):
        self.session = self._session(path)

    @staticmethod
    def _session(path, *, dynamic=False, threads=3):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(threads, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        # The mask requests vary in shape. Avoid keeping a separate
        # allocation plan for every region size in a large collection.
        options.enable_mem_pattern = not dynamic
        options.add_session_config_entry("session.set_denormal_as_zero", "1")
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def _predict(self, pixels, shape, dw, dh):
        boxes, mask, maps = self.session.run(["blk", "seg", "det"], {"images": pixels})
        return boxes, (mask[0, 0] * 255).astype(np.uint8), maps

    def detect(self, img):
        page, _, (dw, dh) = letterbox(img, (1024, 1024))
        # preprocess_img reverses the channels twice on the original torch path.
        pixels = np.ascontiguousarray(page.transpose(2, 0, 1)[None], dtype=np.float32)
        pixels /= 255
        boxes, mask, maps = self._predict(pixels, img.shape, dw, dh)
        scale = (img.shape[1] / (1024 - dw), img.shape[0] / (1024 - dh))
        boxes, labels, scores = _proposals(boxes[0], scale, 0.18)
        strong = scores > 0.4
        primary = boxes[strong], labels[strong], scores[strong].round(3)
        lines = np.asarray(list(_text_lines(maps[0, 0])))
        blocks, page_mask = page_regions(img, primary, lines, mask, scale, dw, dh)
        # Keep the lazy mask's reference to the final block list.
        blocks[:] = refine_lines(blocks, boxes, scores, maps[0, 0], scale, img)
        return blocks, page_mask


class RegionPageDetector(OnnxPageDetector):
    def __init__(self, body, head, *, parallel_pages=False):
        # Concurrent pages share the sessions. Avoid nested CPU thread pools.
        threads = 1 if parallel_pages else 3
        self.parallel_pages = parallel_pages
        self.session = self._session(body, threads=threads)
        self.mask_session = self._session(head, dynamic=True, threads=threads)

    def _predict(self, pixels, shape, dw, dh):
        from mokuro.region_mask import RegionMask

        boxes, maps, *features = self.session.run(None, {"images": pixels})
        return boxes, RegionMask(self.mask_session, features, shape, dw, dh), maps


def load_detector(path, *, parallel_pages=False):
    from mokuro.region_mask import split_detector

    try:
        detector = RegionPageDetector(*split_detector(path), parallel_pages=parallel_pages)
    except ImportError:
        logger.warning("Using the original ONNX detector. Install onnx>=1.16 to prepare region masks.")
    except Exception as exc:  # noqa: BLE001 - optional ONNX and runtime errors differ across versions.
        # A read-only cache, an incompatible exporter, or a damaged derived
        # model should not prevent use of the original verified export.
        logger.warning(f"Using the original ONNX detector because region setup failed ({exc})")
    else:
        logger.info("Using the 1024 px CPU detector with on-demand region masks")
        return detector
    return OnnxPageDetector(path)
