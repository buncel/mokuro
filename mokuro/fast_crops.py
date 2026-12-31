"""Choose source regions for fast OCR."""

import cv2
import numpy as np


def trim_ornament(crop):
    """Skip an isolated cluster of filled dots leading a long caption."""
    width = crop.shape[1]
    if width < 24 or len(crop) < 3 * width:
        return crop
    cell = crop[:width, :, 1]
    gap = max(2, width // 16)
    if cell[-gap:].min() < 192 or cell[0].min() < 192:
        return crop
    # A decorative imprint can be mistaken for a duplicate first kanji.
    # Reject strokes, hollow symbols, and rows of punctuation.
    _, _, stats, _ = cv2.connectedComponentsWithStats((cell < 128).astype(np.uint8))
    dots = stats[1:]
    if len(dots) < 4:
        return crop
    for _, _, w, h, area in dots:
        if min(w, h) < width / 8 or not 0.65 * w <= h <= 1.55 * w or not 0.6 * w * h <= area <= 0.9 * w * h:
            return crop
    areas = sorted(dots[:, cv2.CC_STAT_AREA])
    if areas[-1] < 3 * areas[-2]:
        return crop
    return crop[width:]


def _circled_text(img, x, y, right, bottom):
    """Isolate a row of reversed glyphs such as white kana in black circles."""
    w, h = right - x, bottom - y
    if w < 0.75 * h or w < 24:
        return None

    # Work at source resolution. The detected line can clip the outer disks,
    # while the detector's generic padding can include part of a larger title.
    pad = min(h // 2, w // 3)
    left, top = max(0, x - pad), max(0, y - pad)
    gray = cv2.cvtColor(img[top : bottom + pad + 1, left : right + pad + 1], cv2.COLOR_BGR2GRAY)
    dark = cv2.threshold(gray, 105, 255, cv2.THRESH_BINARY_INV)[1]
    contours, tree = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    circles = []
    for i, contour in enumerate(contours):
        if tree[0, i, 2] < 0:  # No enclosed foreground glyph.
            continue
        u, v, a, b = cv2.boundingRect(contour)
        if min(a, b) < max(10, 0.12 * h) or not 0.75 * b <= a <= 1.33 * b:
            continue
        if not x <= left + u + a / 2 <= right or abs(top + v + b / 2 - y - h / 2) > 0.25 * h:
            continue
        # A filled disk covers about pi/4 of its bounding rectangle.
        if 0.60 * a * b <= cv2.contourArea(contour) <= 0.86 * a * b:
            circles.append((u, v, a, b))

    if len(circles) < 3:
        return None
    circles.sort()
    start, row, width, height = circles[0]
    end = start + width
    for u, v, a, b in circles[1:]:
        if not 0.7 * height <= b <= 1.35 * height or abs(v + b / 2 - row - height / 2) > 0.3 * height:
            return None
        if not -0.1 * height <= u - end <= 0.6 * height:
            return None
        end = u + a
    if end - start < w / 2:
        return None
    lo = min(v for _, v, _, _ in circles)
    hi = max(v + b for _, v, _, b in circles)
    return cv2.bitwise_not(gray[lo:hi, start:end])


def _border_height(img, x, y, width):
    """Find a bubble edge entering the first character cell from outside."""
    if min(x, y) < width or not np.any(img[y, x : x + width, 1] < 128):
        return 0
    ink = img[y - width : y + width, x - width : x + 2 * width, 1] < 128
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    cell = labels[width:, width : 2 * width + 1]
    # Only remove a single continuous stroke that extends far outside the
    # crop in BOTH directions, then leaves a clear gap before the lettering.
    label = cell[0, cell[0] != 0][0]
    _, top, w, h, _ = stats[label]
    if w < width * 1.5 or h < width or top > width / 2:
        return 0
    end = np.flatnonzero((cell == label).any(axis=1))[-1] + 1
    if not width / 4 < end <= width - 2 or cell[end : end + 2].any():
        return 0
    if ((cell[:end] != 0) & (cell[:end] != label)).any():
        return 0
    return int(end)


def _vertical(img, bounds, index, box, line, mask):
    x, y, right, bottom = bounds[index]
    w, h = right - x, bottom - y
    if w < 6 or h < w or h > 13 * w or abs(line[0, 0] - line[3, 0]) > 0.3 * w:
        return None
    left, top, end, _ = box
    top = max(0, int(top))
    margin = max(1, round(w / 10))
    if len(bounds) > 1:
        # A wide detection sometimes includes both neighboring columns. Trim
        # only if both narrower lines overlap it for most of its length.
        a, b = x, right
        for u, v, r, s in bounds:
            if r - u >= w * 0.75 or min(bottom, s) - max(y, v) < h / 2:
                continue
            if u < x < r:
                a = max(a, r)
            if u < right < r:
                b = min(b, u)
        if x < a < b < right and b - a >= w * 0.4:
            return img[y : bottom + 1, a : b + 1]

        if y == top and h >= 2 * w:
            cut = _border_height(img, x, y, w)
            if cut:
                return img[y + cut : bottom + 1, x : right + 1]

        # Restore a clipped start only inside a text block, with a neighboring
        # column near the top and ink in the missing portion of this column.
        if not (0.5 * w <= y - top <= 1.75 * w and h >= 2 * w):
            return None
        if not any(r <= x and v - top <= 0.5 * w for _, v, r, _ in bounds):
            return None
        if not 0.10 <= np.mean(img[top:y, x:right, 1] < 128) <= 0.45:
            return None
        y = max(0, top - 1)
        bottom += 1
    elif h >= 2 * w and abs(line[0, 0] - line[3, 0]) >= 0.05 * w:
        # Check a tilted caption for text continuing into the drawing.
        # First reject whitespace and solid backgrounds without running the
        # on-demand mask head. Never follow a gap into another caption.
        if mask is None or bottom + w > img.shape[0]:
            return None
        center = slice(x + w // 6, right - w // 6)
        band = img[bottom : bottom + w, center, 1]
        if any(not 0.05 <= np.mean(section < 128) <= 0.45 for section in np.array_split(band, 2)):
            return None
        strip = mask[bottom : bottom + 3 * w, center]
        active = np.flatnonzero(strip.max(axis=1) > 127)
        if not len(active) or active[0] > w / 3:
            return None
        gaps = np.flatnonzero(np.diff(active) > w / 2)
        length = active[gaps[0]] if len(gaps) else active[-1]
        if length < w:
            return None
        bottom += int(length) + w // 3
    elif left < x and right < end and end - left < 1.8 * w and h >= 2 * w:
        # Small side marks such as dakuten can fall just outside a tight line.
        if not np.any(img[y : bottom + 1, right - 1 : right + margin + 1, 1] < 128):
            return None
        y = max(0, y - margin)
        bottom += margin
    else:
        return None
    return img[y : bottom + 1, max(0, x - margin) : right + margin + 1]


def line_bounds(img, lines):
    height, width = img.shape[:2]
    bounds = []
    for line in lines:
        x, y = line.min(axis=0).astype(int)
        right, bottom = line.max(axis=0).astype(int)
        bounds.append((max(0, int(x)), max(0, int(y)), min(width - 1, int(right)), min(height - 1, int(bottom))))
    return bounds


def _ink_runs(active):
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    return edges.reshape(-1, 2)


def bubble_columns(crop, lines, block):
    """Locate separately tappable columns inside a single recognition crop."""
    x, y, _, _ = block.xyxy
    size = block.font_size
    ink = crop[:, :, 1] < 128
    # Furigana can share a detection with the next column. Require a clear
    # gutter and count only full-width columns supported by the detector.
    spans = [(a, b) for a, b in _ink_runs(ink.any(axis=0)) if b - a >= 0.5 * size]
    if len(spans) != len(lines):
        return None

    columns = []
    centers = sorted(lines[:, :, 0].mean(axis=1), reverse=True)
    for (a, b), center in zip(reversed(spans), centers, strict=True):
        width = b - a
        if abs(x + (a + b) / 2 - center) > 0.4 * width:
            return None
        rows = _ink_runs(ink[:, a:b].any(axis=1))
        if len(rows) < 2:
            return None
        top, bottom = rows[0, 0], rows[-1, 1]
        pitch = (bottom - top) / len(rows)
        if not 0.8 * width <= pitch <= 1.5 * width:
            return None
        # Reject internal gaps in kanji and irregular spacing. The reader
        # divides each exported line into equal-sized character cells.
        expected = top + (np.arange(len(rows)) + 0.5) * pitch
        if np.max(abs(rows.mean(axis=1) - expected)) > 0.2 * pitch:
            return None
        left, right = int(x + a), int(x + b)
        top, bottom = int(y + top), int(y + bottom)
        columns.append((len(rows), [[left, top], [right, top], [right, bottom], [left, bottom]]))
    return columns


def bubble_crop(img, lines, block):
    """Read crowded vertical columns together when splitting can duplicate kana."""
    if not block.vertical or not 2 <= len(lines) <= 5 or block.language != "ja":
        return None
    size = block.font_size
    x, y, r, b = map(int, block.xyxy)
    w, h = r - x, b - y
    if size < 6 or min(w, h) <= 0 or w * h > 30 * size**2 or h > 9 * size or w > 1.6 * size * len(lines):
        return None
    low, high = lines.min(1), lines.max(1)
    # These columns must share a start and occupy one compact block.
    if np.ptp(low[:, 1]) > size or low[:, 1].max() >= high[:, 1].min():
        return None
    if np.max(abs(lines[:, 0, 0] - lines[:, 3, 0])) > 0.25 * size:
        return None
    # A block can include another column that has its own detection.
    # Do not read it again, or reach across a gap between bubbles.
    if low[:, 0].min() - x > 0.5 * size or r - high[:, 0].max() > 0.5 * size:
        return None
    if w * h > 2 * (high - low).prod(1).sum():
        return None

    # Japanese columns normally run right to left. Read the group once
    # if their order is reversed or their interiors overlap. With a short
    # pair or a narrow ruby column, even touching edges can pick up kana.
    left = lines[:, [0, 3], 0].mean(1)
    right = lines[:, [1, 2], 0].mean(1)
    order = np.argsort(-(left + right))
    gaps = left[order[:-1]] - right[order[1:]]
    close = (len(lines) == 2 and h <= 3 * size) or min(right - left) < 0.7 * size
    in_order = np.all(np.diff(order) > 0)
    overlap = 0 if close else 0.2 * size
    if gaps.max() > 0.7 * size or (in_order and gaps.min() > -overlap):
        return None
    if x < 0 or y < 0 or r >= img.shape[1] or b >= img.shape[0]:
        return None
    return img[y : b + 1, x : r + 1]


def recognition_crop(img, bounds, index, line, block, mask, text_height):
    """Return an upright replacement or None to keep the usual transformed crop."""
    x, y, r, b = bounds[index]
    w, h = r - x, b - y
    # Leave steeply rotated lines to the usual perspective transform.
    # Bound contour and connected-component work on high resolution scans.
    if min(w, h) < 4 or w * h > 1_000_000:
        return None
    if not block.vertical:
        if abs(line[1, 1] - line[0, 1]) > 0.25 * h:
            return None
        circles = _circled_text(img, x, y, r, b)
        if circles is not None:
            return circles
        # Generic horizontal padding can pick up framing rules or an
        # adjacent line when the block contains several font sizes.
        if 3 * h <= w < 6 * h and len(bounds) > 1 and block.font_size > 1.5 * h:
            pad = round(h / 10)
            return img[y : b + 1, max(0, x - pad) : r + pad + 1]
        # For small type, avoid interpolating twice. The detector also
        # pads short English labels heavily, sometimes including other rows.
        compact = getattr(block, "language", None) == "eng" and w < 3 * h and line[0, 1] == line[1, 1]
        if w >= 6 * h or (h <= 0.65 * w and ((len(bounds) > 1 and h <= 32) or compact)):
            return img[y : b + 1, x : r + 1]
        return None
    tilt = abs(line[0, 0] - line[3, 0])
    if len(bounds) == 1 and tilt < 0.12 * w:
        # A wider block prediction can include a clipped first kana or
        # voicing marks. Limit growth so the crop stays in this column.
        left, top, right, bottom = map(int, block.xyxy)
        if (
            left <= x < r <= right
            and top <= y < b <= bottom
            and right - left < 2 * w
            and 0.85 * w <= h < 12 * w
            and bottom - top < 1.45 * h
            and (right - left > 1.5 * w or 0.4 * w < y - top < w)
        ):
            return img[max(0, top) : bottom + 1, max(0, left) : right + 1]
    crop = _vertical(img, bounds, index, block.xyxy, line, mask)
    if crop is not None:
        return cv2.resize(crop, (text_height, max(1, int(text_height * crop.shape[0] / crop.shape[1]))))
    # Tight, small type in adjacent columns loses detail in a second
    # resize. Keep the transform for short, isolated or rotated lettering.
    if len(bounds) > 1 and 6 <= w <= 32 and 2.5 * w <= h <= 13 * w and tilt <= min(3, round(w / 8)):
        # A tight column can leave dakuten just outside the right edge.
        # Stop before the next column, even if it also contains black ink.
        margin = round(0.15 * w)
        end = min(r + margin, img.shape[1] - 1)
        for i, (left, top, right, bottom) in enumerate(bounds):
            if i == index or y >= bottom or top >= b:
                continue
            if tilt > 1 and left <= r and right >= x:
                return None  # Keep the perspective transform for touching columns.
            if right > r:
                end = min(end, left - 1)
        if end > r:
            strip = img[y : b + 1, r : end + 1, 1] < 128
            # On skewed columns the rectangular bounds already include
            # extra ink. Allow only a blank pixel of padding there.
            if tilt > 1:
                if not strip[:, 1].any():
                    r += 1
            elif end == r + margin and strip[:, 0].any() and strip[:, 1:].any():
                r = end
        return img[y : b + 1, x : r + 1]
    if w > 32 and h >= 2 * w and tilt <= 0.12 * w:
        top = max(0, y - round(w * 0.22))
        # Never borrow marks from a preceding fragment of the same column.
        if any(i != index and a < r and c > x and d > top and t < y for i, (a, t, c, d) in enumerate(bounds)):
            return None
        if (img[y : y + 2, x:r, 1] < 128).any() and (img[top:y, x:r, 1] < 128).any():
            return img[top : b + 1, x : r + 1]
    return None
