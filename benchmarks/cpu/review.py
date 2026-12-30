"""Score the AI-reviewed wording on the six bundled JPEG pages."""

import json
import re
import unicodedata
from pathlib import Path

# Reuse the original test fixture as a transcript, with visual corrections
# keyed by image and one-based line number within that page. Only used here.
FIXTURE = Path(__file__).resolve().parents[2] / "tests/data/expected_results/test0/vol1.mokuro"
CORRECTIONS = {
    "000b.jpg": {
        6: "さっそくご主人さまに",
        9: "ダイアリー",
        11: "にゃん",
        13: "猫大好き作者『がぁさん』の新連載・猫マンガスタート♡",
        15: "トカゲハンター・ナナ",
        19: "",  # Illustration, no text.
    },
    "001a.jpg": {1: "すごいのハッケン！！", 4: "ベッドの下なら", 5: "ジャマされずに"},
    "001b.jpg": {2: "せっかくつかまえた", 8: "弟子のプリン", 9: "１さい", 21: "これでいつでも", 29: "そんけ〜の"},
    "002a.jpg": {7: "ってか", 14: "ネズミ算式…", 19: "遠くまで", 21: "おでかけ？", 22: "これからのキセツ…"},
    "002b.jpg": {5: "そう呼ぶ", 8: "この辺り一帯は", 15: "ニャ〜♡"},
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text.replace("〜", "~"))
    return "".join(c for c in re.sub("~+", "ー", text) if unicodedata.category(c)[0] in "LN")


def distance(a, b):
    """Levenshtein distance in normalized characters."""
    costs = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (x != y)))
        costs = row
    return costs[-1]


def review(geometry, original, updated):
    """Require the reviewed detections and flag any line whose wording gets worse."""
    pages = json.loads(FIXTURE.read_text(encoding="utf-8"))["pages"]
    expected = []
    for page, actual in zip(pages, geometry, strict=True):
        name = page["img_path"]
        coords = [b["lines_coords"] for b in page["blocks"]]
        if name != actual["img_path"] or coords != [b["lines_coords"] for b in actual["blocks"]]:
            raise RuntimeError(f"Sample review requires the original JPEG detections on {name}")
        lines = (text for block in page["blocks"] for text in block["lines"])
        for i, text in enumerate(lines, 1):
            expected.append((name, i, normalize(CORRECTIONS.get(name, {}).get(i, text))))

    scores = []
    for (name, i, reference), before, after in zip(expected, original, updated, strict=True):
        if not reference:
            continue
        old = distance(reference, normalize(before))
        new = distance(reference, normalize(after))
        if old or new:
            print(f"{name} line {i}  {before!r} -> {after!r}  reference {reference!r}  edits {old} -> {new}")
        scores.append((len(reference), old, new))

    lengths, baseline, candidate = zip(*scores, strict=True)
    for label, errors in [("baseline", baseline), ("candidate", candidate)]:
        print(f"{label}  {errors.count(0)}/{len(errors)} lines match, {sum(errors)}/{sum(lengths)} character edits")
    if any(new > old for _, old, new in scores):
        raise RuntimeError("Character errors increased on a reviewed line")
