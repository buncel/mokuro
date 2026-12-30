from itertools import chain

import pytest

from benchmarks.cpu import manga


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
