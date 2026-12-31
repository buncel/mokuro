"""Check vertical dictionary lookup positions on the privately supplied scan."""

import argparse
import hashlib
import json
from pathlib import Path

from mokuro import MangaPageOcr

PAGE_SHA256 = "e89438efc1752eb594bdb797f7a3ae0a109a8253a27298dbda783c24a3f9cb82"
TEXT_SHA256 = "5801433a16ede6f4b17666b9c7e5018a1c5a1568791f08a4c12e5603e18577bb"
# Visually reviewed character centers in reading order, independent of detections.
CENTERS = [(x, y) for x, count in [(929, 6), (876, 6), (823, 5)] for y in range(1094, 1094 + count * 35, 35)]


def lookup(block, x, y):
    """Match Jidoujisho's nearest vertical line and proportional character offset."""
    best = None
    start = 0
    for line, text in zip(block["lines_coords"], block["lines"], strict=True):
        xs, ys = zip(*line, strict=True)
        top, bottom = min(ys), max(ys)
        if text and bottom > top:
            dx = max(min(xs) - x, x - max(xs), 0)
            dy = max(top - y, y - bottom, 0)
            height = (bottom - top) / len(text)
            index = max(0, min(len(text) - 1, int((y - top) / height)))
            highlight = (min(xs), top + index * height, max(xs), top + (index + 1) * height)
            candidate = (dx, dy, start + index, highlight)
            best = candidate if best is None else min(best, candidate)
        start += len(text)
    return best[2:] if best else (None, None)


def score(page):
    if (page["img_width"], page["img_height"]) != (1125, 1600):
        raise ValueError("Expected the original 1125 x 1600 scan")
    matches = highlights = 0
    for index, (x, y) in enumerate(CENTERS):
        hits = []
        for block in page["blocks"]:
            left, top, right, bottom = block["box"]
            if left <= x < right and top <= y < bottom and any(block["lines"]):
                hits.append(((right - left) * (bottom - top), block))
        if not hits:
            continue
        block = min(hits, key=lambda hit: hit[0])[1]
        text = "".join(block["lines"])
        if block["vertical"] and hashlib.sha256(text.encode()).hexdigest() == TEXT_SHA256:
            offset, highlight = lookup(block, x, y)
            matches += offset == index
            if highlight:
                # A vertical flag alone can still produce a wide horizontal
                # strip when all columns are exported as one line.
                left, top, right, bottom = highlight
                highlights += (
                    left <= x < right and top <= y < bottom and 24 <= right - left <= 45 and 25 <= bottom - top <= 45
                )
    return matches, highlights


def report(label, page):
    matches, highlights = score(page)
    print(
        f"{label}: {matches}/{len(CENTERS)} lookup positions, {highlights}/{len(CENTERS)} single-character highlights"
    )
    return matches == highlights == len(CENTERS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Original page 160 JPEG")
    parser.add_argument("--saved", type=Path, help="Optional original .mokuro volume for comparison")
    args = parser.parse_args()
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != PAGE_SHA256:
        parser.error("Expected the original page 160 JPEG")
    if args.saved:
        page = json.loads(args.saved.read_text(encoding="utf-8"))["pages"][159]
        report("Saved", page)
    page = MangaPageOcr(force_cpu=True, fast=True)(args.image)
    if not report("Fresh", page):
        raise SystemExit("Incorrect wording or character positions")


if __name__ == "__main__":
    main()
