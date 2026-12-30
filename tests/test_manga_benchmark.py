import csv
import json
from itertools import chain
from pathlib import Path

import pytest

from benchmarks.cpu import bubbles, manga


def test_sample_partitions_are_stable_and_page_disjoint(monkeypatch):
    monkeypatch.setattr(manga, "ROUNDS", [("dev", "A", 2), ("test", "A", 2), ("confirm", "B", 2)])

    def rows(n):
        return [{"rating": "g", "page_id": i, "key": f"{i}_{j}"} for i in range(n) for j in range(3)]

    metadata = {"A": rows(4), "B": rows(6)}
    metadata["A"].append({"rating": "s", "page_id": -1, "key": "extra"})
    splits = ("dev", "test", "confirm")
    selection = [list(manga.samples(metadata, phase)) for phase in splits]
    assert {row["page_id"] for _, row in chain.from_iterable(selection)} == set(range(6))
    for items in metadata.values():
        items.reverse()
    assert selection == [list(manga.samples(metadata, phase)) for phase in splits]


def test_sheet_reading_counts_missing_and_duplicate_outputs():
    a = [[40, 20], [60, 20], [60, 50], [40, 50]]
    b = [[x + 512, y + 256] for x, y in a]
    page = {
        "img_path": "000.png",
        "img_width": 1024,
        "img_height": 1024,
        "blocks": [{"lines_coords": [a, b, b], "lines": ["左", "ここ", "ここ"]}],
    }
    values = manga.readings([page], 16)
    assert (values[0], values[6], values.count("")) == ("左", "ここここ", 14)
    with pytest.raises(ValueError, match="sheet count"):
        manga.readings([page], 32)
    page["img_path"] = "other.png"
    with pytest.raises(ValueError, match="page order"):
        manga.readings([page], 16)


def test_punctuation_sensitive_score_preserves_symbols():
    assert manga.literal(" ＯＫ！") == "OK!"
    assert manga.literal("本…") != manga.literal("本")


def test_dialogue_excludes_previous_pages_but_keeps_multiple_replies(monkeypatch):
    monkeypatch.setattr(manga, "ROUNDS", [("dev", "Hard", 1)])
    rows = [
        {"rating": rating, "page_id": i, "key": str(key), "role": role}
        for key, (rating, i, role) in enumerate(
            [("g", 1, "d"), ("g", 2, "d"), ("g", 2, "d"), ("g", 3, "n"), ("s", 4, "d")]
        )
    ]
    selected = list(manga.samples({"Hard": rows[:1], "Read": rows}, "dialogue"))
    assert sorted(row["key"] for _, row in selected) == ["1", "2"]


def test_partial_sheet_ignores_padding():
    a = [[40, 20], [60, 20], [60, 50], [40, 50]]
    b = [[x + 256, y] for x, y in a]
    page = {
        "img_path": "000.png",
        "img_width": 1024,
        "img_height": 1024,
        "blocks": [{"lines_coords": [a, b], "lines": ["左", "外"]}],
    }
    assert manga.readings([page], 1) == ["左"]


def test_scaled_bubble_includes_repetitions_in_export_order():
    a = [[40, 20], [60, 20], [60, 50], [40, 50]]
    b = [[x + 30, y] for x, y in a]
    page = {
        "img_width": 720,
        "img_height": 1018,
        "blocks": [{"lines_coords": [b, a, b], "lines": ["ダ！", "ム", "ダ"]}],
    }
    assert bubbles.wording(page, (90, 40, 170, 100)) == "ダムダ"
    assert bubbles.wording(page, (110, 40, 170, 100)) == "ダダ"
    assert bubbles.wording(page, (195, 40, 280, 100)) == ""


@pytest.mark.parametrize(
    "filename,numbers,size,count",
    [
        ("bubbles.csv", bubbles.PAGES, bubbles.SOURCE_SIZE, 226),
        ("horizontal.csv", bubbles.HORIZONTAL, bubbles.COLOR_SIZE, 53),
    ],
)
def test_bubble_manifest_and_page_split(filename, numbers, size, count):
    assert not bubbles.DEVELOPMENT & bubbles.HOLDOUT
    assert len(bubbles.PAGES) == 56
    with Path(bubbles.__file__).with_name(filename).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count
    if filename == "bubbles.csv":
        assert sum(int(row["page"]) in bubbles.HOLDOUT for row in rows) == 82
    boxes = set()
    for row in rows:
        p, x, y, r, b = (int(row[k]) for k in ("page", "left", "top", "right", "bottom"))
        assert p in numbers and 0 <= x < r <= size[0] and 0 <= y < b <= size[1]
        for page, left, top, right, bottom in boxes:
            if p == page:
                assert r <= left or right <= x or b <= top or bottom <= y
        assert len(bytes.fromhex(row["sha256"])) == 32
        boxes.add((p, x, y, r, b))
    assert len(boxes) == len(rows)


def test_volume_rejects_wrong_dimensions_or_missing_pages(tmp_path):
    path = tmp_path / "pages.mokuro"
    pages = [{"img_path": f"{n:03d}.jpg", "img_width": 1414, "img_height": 2000} for n in bubbles.PAGES]
    path.write_text(json.dumps({"pages": pages}))
    assert list(bubbles.read_volume(path)) == bubbles.PAGES
    pages[0]["img_width"] = 720
    path.write_text(json.dumps({"pages": pages}))
    with pytest.raises(ValueError, match="dimensions"):
        bubbles.read_volume(path)
    path.write_text(json.dumps({"pages": pages[1:]}))
    with pytest.raises(ValueError, match="page numbers"):
        bubbles.read_volume(path)


def test_horizontal_bubbles_are_scored_separately(tmp_path, capsys):
    path = tmp_path / "h.mokuro"
    pages = [
        {"img_path": f"{n:02d}.jpg", "img_width": 1200, "img_height": 1660, "blocks": []} for n in bubbles.HORIZONTAL
    ]
    path.write_text(json.dumps({"pages": pages}))
    volume = bubbles.read_volume(path, horizontal=True)
    bubbles.compare(volume, volume, horizontal=True)
    assert "horizontal 53 bubbles, 0 -> 0 exact" in capsys.readouterr().out
