"""Check speech bubble wording on intact Japanese comic pages."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from benchmarks.cpu.review import normalize

PDF_SHA256 = "a2ad133db82a21cefce1acccb5548de10d2d74118c1519d86ede8566b02ca8b4"
# Include quiet pages when measuring volume throughput.
DEVELOPMENT = set(range(7, 15)) | set(range(16, 207, 6))
HOLDOUT = set(range(19, 205, 12))
PAGES = sorted(DEVELOPMENT | HOLDOUT)
HORIZONTAL = list(range(1, 12))  # Pepper&Carrot 39, excluding the title and credits
SOURCE_SIZE = (1414, 2000)
COLOR_SIZE = (1200, 1660)


def prepare(pdf, output, width):
    import cv2
    import numpy as np
    import pymupdf

    digest = hashlib.sha256()
    with pdf.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != PDF_SHA256:
        raise ValueError("Expected the Japanese volume 1 PDF from https://www.densho810.com/free/")

    output.mkdir(parents=True, exist_ok=False)
    with pymupdf.open(pdf) as doc:
        for number in PAGES:
            image = doc.extract_image(doc[number - 1].get_images()[0][0])
            raw = image["image"]
            path = output / f"{number:03d}.jpg"
            if width == 1414:
                path.write_bytes(raw)
            else:
                page = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                height = round(page.shape[0] * (width / page.shape[1]))
                page = cv2.resize(page, (width, height), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(path), page, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                    raise OSError(path)


def wording(page, rect, source_size=SOURCE_SIZE):
    """Compare the entire bubble, including repeated lines in export order."""
    x, y, right, bottom = rect
    width, height = source_size
    chunks = []
    for block in page["blocks"]:
        for line, text in zip(block["lines_coords"], block["lines"], strict=True):
            u, v = (sum(values) / len(values) for values in zip(*line, strict=True))
            if x <= u * width / page["img_width"] < right and y <= v * height / page["img_height"] < bottom:
                chunks.append(text)
    return normalize("".join(chunks))


def read_volume(path, horizontal=False):
    pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
    numbers = HORIZONTAL if horizontal else PAGES
    digits = 2 if horizontal else 3
    expected = [f"{n:0{digits}d}.jpg" for n in numbers]
    if [page["img_path"] for page in pages] != expected:
        raise ValueError(f"Expected the {len(numbers)} original page numbers in order")
    sizes = {(page["img_width"], page["img_height"]) for page in pages}
    allowed = {COLOR_SIZE} if horizontal else {(w, round(2000 * w / 1414)) for w in (720, 1000, 1414)}
    if len(sizes) != 1 or not sizes <= allowed:
        raise ValueError("Unexpected or inconsistent page dimensions")
    return dict(zip(numbers, pages, strict=True))


def compare(before, after, horizontal=False):
    if next(iter(before.values()))["img_width"] != next(iter(after.values()))["img_width"]:
        raise ValueError("Compare volumes at the same resolution")
    manifest = "horizontal.csv" if horizontal else "bubbles.csv"
    source_size = COLOR_SIZE if horizontal else SOURCE_SIZE
    scores = {}
    with Path(__file__).with_name(manifest).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            number = int(row["page"])
            rect = [int(row[key]) for key in ("left", "top", "right", "bottom")]
            words = [wording(volume[number], rect, source_size) for volume in (before, after)]
            match = [hashlib.sha256(text.encode()).hexdigest() == row["sha256"] for text in words]
            group = "development" if number in DEVELOPMENT else "holdout"
            scores.setdefault("horizontal" if horizontal else group, []).append(match)
            if match[0] != match[1]:
                print("fixed" if match[1] else "regressed", number, rect)
    for name, pairs in scores.items():
        old, new = zip(*pairs, strict=True)
        print(name, len(pairs), "bubbles,", sum(old), "->", sum(new), "exact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, metavar="NEW_DIRECTORY")
    action.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--pdf", type=Path, help="Japanese volume 1 of ブラックジャックによろしく by 佐藤秀峰")
    parser.add_argument("--horizontal", action="store_true", help="Compare Pepper&Carrot episode 39 (Japanese)")
    parser.add_argument("--width", type=int, choices=(720, 1000, 1414), default=1414)
    args = parser.parse_args()
    if args.prepare:
        if args.horizontal:
            parser.error("Use the original horizontal JPEG files directly with mokuro, then --compare --horizontal")
        if not args.pdf:
            parser.error("--prepare requires --pdf")
        prepare(args.pdf, args.prepare, args.width)
    else:
        before, after = (read_volume(path, args.horizontal) for path in args.compare)
        compare(before, after, args.horizontal)


if __name__ == "__main__":
    main()
