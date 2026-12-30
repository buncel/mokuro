"""Evaluate both detection and recognition on sheets of JMangaBench crops."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from benchmarks.cpu.review import distance, normalize

SOURCES = {
    "Read": ("main", "db00a61759f289f6b6f33c91bbe4c3d87da8f72c"),
    "Hard": ("crops", "a2a769d3998d32977c489125e4c509b1234d8e7b"),
}
# Lock both development rounds before sampling the final, disjoint check.
ROUNDS = [
    ("dev", "Read", 192),
    ("test", "Read", 384),
    ("dev", "Hard", 96),
    ("test", "Hard", 192),
    ("confirm", "Hard", 192),
    ("confirm", "Read", 384),
]
SIDE = 4
CELL = 256


def samples(metadata, split):
    def rank(row):
        page = hashlib.sha256(f"mokuro-v1:{row['page_id']}".encode()).digest()
        return page, hashlib.sha256(row["key"].encode()).digest()

    pools = {name: sorted((r for r in rows if r["rating"] == "g"), key=rank) for name, rows in metadata.items()}
    used = set()
    for phase, name, count in ROUNDS:
        for row in pools[name]:
            if row["page_id"] in used:
                continue
            used.add(row["page_id"])
            if phase == split:
                yield name, row
            count -= 1
            if not count:
                break
        if count:
            raise ValueError(f"Insufficient distinct {name} pages for {phase}")
    if split == "dialogue":
        # Keep all dialogue on the remaining pages, including short replies.
        # The page exclusion applies to both prior sources and all rounds.
        rows = (row for row in pools["Read"] if row["page_id"] not in used and row["role"] == "d")
        for row in sorted(rows, key=lambda row: hashlib.sha256(row["key"].encode()).digest()):
            yield "Read", row


def source(root, name, filename, download):
    folder, revision = SOURCES[name]
    rel = f"{folder}/{filename}"
    path = root / name / rel
    if download and not path.is_file():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            f"muscgab/JMangaBench_{name}", rel, repo_type="dataset", revision=revision, local_dir=root / name
        )
    return path


def prepare(rows, output, root, download):
    import cv2
    import numpy as np

    output.mkdir(parents=True, exist_ok=False)
    for i, (name, row) in enumerate(rows):
        cell = i % SIDE**2
        if cell == 0:
            sheet = np.full((CELL * SIDE, CELL * SIDE, 3), 255, dtype=np.uint8)
        path = source(root, name, row["file_name"], download)
        crop = cv2.imread(str(path))
        if crop is None:
            raise ValueError(f"Missing or invalid crop {path}")
        h, w = crop.shape[:2]
        scale = min(224 / max(h, w), max(1, 64 / min(h, w)))
        h, w = max(1, round(h * scale)), max(1, round(w * scale))
        y = cell // SIDE * CELL + (CELL - h) // 2
        x = cell % SIDE * CELL + (CELL - w) // 2
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        sheet[y : y + h, x : x + w] = cv2.resize(crop, (w, h), interpolation=method)
        if cell == SIDE**2 - 1 or i == len(rows) - 1:
            target = output / f"{i // SIDE**2:03d}.png"
            if not cv2.imwrite(str(target), sheet):
                raise OSError(target)


def readings(pages, count):
    if len(pages) != (count + SIDE**2 - 1) // SIDE**2:
        raise ValueError("Incorrect sheet count")
    texts = [""] * (len(pages) * SIDE**2)
    for i, page in enumerate(pages):
        if page["img_path"] != f"{i:03d}.png" or page["img_width"] != CELL * SIDE or page["img_height"] != CELL * SIDE:
            raise ValueError("Unexpected page order or dimensions")
        for block in page["blocks"]:
            for line, text in zip(block["lines_coords"], block["lines"], strict=True):
                x, y = (int(sum(coords) / len(coords) // CELL) for coords in zip(*line, strict=True))
                if not (0 <= x < SIDE and 0 <= y < SIDE):
                    raise ValueError("Line outside page")
                texts[i * SIDE**2 + y * SIDE + x] += text
    return texts[:count]


def literal(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def compare(rows, before, after):
    for dataset in SOURCES:
        for mode in (normalize, literal):
            errors = []
            for (name, row), a, b in zip(rows, before, after, strict=True):
                if name != dataset or not (target := mode(row["text"])):
                    continue
                errors.append((len(target), distance(target, mode(a)), distance(target, mode(b))))
            if not errors:
                continue
            length, old, new = zip(*errors, strict=True)
            print(dataset, mode.__name__, len(errors), "crops,", sum(length), "characters")
            for label, values in (("before", old), ("after", new)):
                print(f"  {label}  {values.count(0)} exact, {sum(values)} edits, CER {sum(values) / sum(length):.2%}")
            print("  improved", sum(a > b for _, a, b in errors), "worse", sum(a < b for _, a, b in errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test", "confirm", "dialogue"), default="confirm")
    parser.add_argument("--download", action="store_true", help="Fetch missing benchmark files from Hugging Face")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, help="New directory for input images")
    action.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"), help="Two .mokuro files")
    args = parser.parse_args()
    metadata = {}
    for name in SOURCES:
        with source(args.root, name, "metadata.jsonl", args.download).open(encoding="utf-8") as f:
            metadata[name] = [json.loads(line) for line in f]
    rows = list(samples(metadata, args.split))
    if args.prepare:
        prepare(rows, args.prepare, args.root, args.download)
    else:
        results = [readings(json.loads(path.read_text(encoding="utf-8"))["pages"], len(rows)) for path in args.compare]
        compare(rows, *results)


if __name__ == "__main__":
    main()
