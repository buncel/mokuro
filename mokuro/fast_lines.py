"""Reconcile the fast detector's box and line predictions before recognition."""

import cv2
import numpy as np

from comic_text_detector.utils.textblock import TextBlock, sort_textblk_list


def _rectangle(box):
    x, y, right, bottom = box
    return [[x, y], [right, y], [right, bottom], [x, bottom]]


def _intersection(low, high, start, end):
    return np.maximum(0, np.minimum(high, end) - np.maximum(low, start)).prod(axis=-1)


def _coverage(polygon, others):
    """Fraction of each actual text polygon covered by the other."""
    polygon = np.asarray(polygon, dtype=np.float32)
    others = np.asarray(others, dtype=np.float32)
    common = np.array([cv2.intersectConvexConvex(polygon, other)[0] for other in others])
    areas = np.array([cv2.contourArea(other) for other in others])
    return common / max(1, cv2.contourArea(polygon)), common / np.maximum(1, areas)


def _join_fragments(block):
    """Give the recognizer one crop when the detector split a single reading."""
    if len(block.lines) < 2:
        return
    lines = block.lines_array()
    # Express horizontal ruby above a row as vertical ruby on the right.
    aligned = lines if block.vertical else lines[:, :, ::-1] * (-1, 1)
    low, high = aligned.min(1), aligned.max(1)
    width, height = (high - low).T
    if min(width.min(), height.min()) <= 0:
        return

    if len(lines) == 2 and block.language == "ja":
        small, main = np.argsort(width)
        gap = low[small, 0] - high[main, 0]
        overlap = min(high[:, 1]) - max(low[:, 1])
        # Furigana has a smaller type size and runs alongside the base
        # characters. Keep its pixels, without reading the guide twice.
        if (
            width[small] <= 0.55 * width[main]
            and -0.65 * width[small] <= gap <= 0.5 * width[small]
            and overlap >= 0.9 * height[small]
            and height[small] >= 2 * width[small]
        ):
            block.lines = [_rectangle([*lines.min((0, 1)), *lines.max((0, 1))])]
            return

    if len(lines) >= 3:
        # A single enclosing line and several partial detections of the
        # same lettering sometimes survive grouping together.
        area = width * height
        i = area.argmax()
        # Bounding rectangles can overlap even for distinct parallel
        # columns tilted relative to the page. Check the actual polygons.
        if np.all(_intersection(low, high, low[i], high[i]) >= 0.9 * area):
            _, covered = _coverage(lines[i], lines)
            if (covered >= 0.9).all():
                block.lines = [block.lines[i]]
                return

    # A whole row can be missing at the top of a short vertical caption.
    # Require the columns to share a vertical span, so separate bubbles
    # stacked one above the other are never joined here.
    x, y, right, bottom = block.xyxy
    size = block.font_size
    if (
        block.vertical
        and block.language == "ja"
        and len(lines) <= 4
        and low[:, 1].min() - y >= 0.6 * size
        and low[:, 1].max() < high[:, 1].min()
        and bottom - y <= 5 * size
        and (right - x) * (bottom - y) <= 22 * size**2
    ):
        block.lines = [_rectangle(block.xyxy)]


def _duplicates(blocks, bounds):
    """Find single-box fallbacks already covered by other detected lines."""
    skip = set()
    for i, (low, high) in enumerate(bounds):
        if len(low) != 1:
            continue
        for j, candidate in enumerate(blocks):
            if i == j or j in skip or blocks[i].vertical != candidate.vertical:
                continue
            a, b, c, d = candidate.xyxy
            if c <= low[0, 0] or d <= low[0, 1] or a >= high[0, 0] or b >= high[0, 1]:
                continue
            cover, other = _coverage(blocks[i].lines[0], candidate.lines)
            # Either the same line twice, or a whole box overlapping
            # multiple columns that were also detected individually.
            same = (cover > 0.65) & (other > 0.65) & (np.maximum(cover, other) > 0.9)
            inside = cover[other > 0.85]
            if same.any() or (len(inside) >= 2 and inside.sum() > 0.72):
                skip.add(i)
                break
    return skip


def refine_lines(blocks, boxes, scores, probabilities, scale, img):
    """Resolve overlaps and consider isolated, previously unassigned boxes."""
    for block in blocks:
        _join_fragments(block)
    lines = [block.lines_array() for block in blocks]
    bounds = [(a.min(1), a.max(1)) for a in lines]
    skip = _duplicates(blocks, bounds)
    result = [block for i, block in enumerate(blocks) if i not in skip]
    occupied = [pair for i, pair in enumerate(bounds) if i not in skip]
    if occupied:
        low, high = (np.concatenate(z) for z in zip(*occupied, strict=True))
    else:
        low = high = np.empty((0, 2))
    height, width = img.shape[:2]
    added = []
    for box, score in zip(boxes, scores, strict=True):
        # The primary grouping already considered proposals above 0.4.
        # Only strong confidence warrants overriding a rejection there.
        if np.float32(0.4) < score < 0.6:
            continue
        x, y, r, b = np.clip(box, 0, (width - 1, height - 1, width - 1, height - 1))
        w, h = int(r - x), int(b - y)
        if min(w, h) < 8 or max(w, h) > 12 * min(w, h):
            continue
        # Use the existing line probability map to corroborate a weak
        # proposal. Never ask the segmentation head for another region.
        if score <= np.float32(0.4):
            u, v, right, bottom = np.maximum(0, (box / (scale * 2)).astype(int))
            patch = probabilities[v:bottom, u:right]
            if not patch.size or patch.max() < 0.7 or patch.mean() < 0.03:
                continue
        overlap = _intersection(low, high, [x, y], [r, b])
        if (overlap > 0.15 * np.minimum(w * h, (high - low).prod(axis=1))).any():
            continue
        if np.ptp(img[y:b, x:r]) < 48:
            continue
        rect = [x, y, r, b]
        added.append(TextBlock(rect, [_rectangle(rect)], vertical=h > w, font_size=min(w, h), language="ja"))
        low = np.vstack((low, [x, y]))
        high = np.vstack((high, [r, b]))
    return sort_textblk_list(result + added, width, height) if added else result
