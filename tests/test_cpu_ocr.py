import json
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch

from comic_text_detector.inference import postprocess_yolo
from comic_text_detector.utils.db_utils import SegDetectorRepresenter
from mokuro import MokuroGenerator
from mokuro.cache import cache
from mokuro.fast_ocr import MODEL, _ParallelOCR
from mokuro.onnx_detector import _text_boxes, _text_lines
from mokuro.volume import VolumeCollection


@pytest.mark.parametrize("empty", [False, True])
def test_onnx_box_postprocessing_matches_torch(empty):
    # Overlapping duplicate, overlapping second class, low class score,
    # low objectness, fractional coordinates and a separated block.
    predictions = np.array(
        [
            [20, 40, 8, 24, 0.9, 0.9, 0.1],
            [21, 40, 8, 24, 0.8, 0.8, 0.2],
            [20, 40, 8, 24, 0.85, 0.1, 0.9],
            [20, 50, 8, 24, 0.6, 0.55, 0.1],
            [20, 70, 8, 24, 0.3, 0.1, 0.95],
            [85.2, 65.8, 11.6, 7, 0.95, 0.2, 0.9],
        ],
        dtype=np.float32,
    )
    if empty:
        predictions[:, 4] = 0
    scale = (0.8, 1.25)
    expected = postprocess_yolo(torch.from_numpy(predictions.copy()[None]), 0.4, 0.35, scale)
    for result, reference in zip(_text_boxes(predictions, scale), expected, strict=True):
        np.testing.assert_array_equal(result, reference)


def test_onnx_contours_match_pinned_detector():
    bitmap = np.zeros((128, 128), dtype=np.float32)
    assert list(_text_lines(bitmap)) == []
    bitmap[5:35, 3:12] = 0.8
    bitmap[0:10, 52:90] = 0.9
    bitmap[42:60, 53:76] = 0.5
    bitmap[80:81, 5:9] = 0.99
    cv2.fillPoly(bitmap, [np.array([[40, 90], [81, 80], [86, 90], [45, 100]])], 0.83)
    boxes, scores = SegDetectorRepresenter(thresh=0.3)(bitmap.shape, bitmap[None, None])
    np.testing.assert_array_equal(list(_text_lines(bitmap)), boxes[0][scores[0] > 0.6])


def test_detector_download_rejects_bad_file_without_publishing(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(cache, "root", tmp_path)
    with patch("mokuro.cache.requests.get") as request:
        request.return_value.__enter__.return_value.iter_content.return_value = [b"bad model"]
        with pytest.raises(ValueError, match="checksum"):
            _ = cache.comic_text_detector_onnx
    assert not list(tmp_path.iterdir())


def make_volume(tmp_path, count=3):
    root = tmp_path / "volume"
    root.mkdir()
    for i in range(count):
        (root / f"{i}.jpg").touch()
    collection = VolumeCollection()
    collection.add_path_in(root)
    return next(iter(collection))


def reader_for(prepare_page, monkeypatch, device="cpu", cpus=4):
    reader = Mock(text_detector=SimpleNamespace(device=device), prepare_page=prepare_page)
    monkeypatch.setattr("mokuro.mokuro_generator.MangaPageOcr", Mock(return_value=reader))
    monkeypatch.setattr("mokuro.mokuro_generator.os.cpu_count", lambda: cpus)
    return reader


def test_overlap_is_bounded_and_preserves_cache_and_order(tmp_path, monkeypatch):
    volume = make_volume(tmp_path, 4)
    volume.path_ocr_cache.mkdir(parents=True)
    (volume.path_ocr_cache / "1.json").write_text('{"label":"manual"}', encoding="utf-8")
    prepared, finished = [], []
    recognizing = Event()
    next_detected = Event()

    def prepare(path):
        prepared.append(path.stem)
        if path.stem == "2":
            assert recognizing.wait(timeout=5)
            next_detected.set()
        if path.stem == "3":
            assert "0" in finished

        def recognize():
            if path.stem == "0":
                recognizing.set()
                assert next_detected.wait(timeout=5)
            finished.append(path.stem)
            return {"label": path.stem, "ocr_model": MODEL}

        return recognize

    reader_for(prepare, monkeypatch)
    MokuroGenerator(fast=True).process_volume(volume)
    assert prepared == finished == ["0", "2", "3"]
    pages = json.loads(volume.path_mokuro.read_text(encoding="utf-8"))["pages"]
    assert [p["label"] for p in pages] == ["0", "manual", "2", "3"]


@pytest.mark.parametrize("stage", ["prepare", "recognize", "last"])
@pytest.mark.parametrize("ignore", [True, False])
def test_pipeline_respects_error_policy(tmp_path, monkeypatch, stage, ignore):
    volume = make_volume(tmp_path)
    failed = "2" if stage == "last" else "1"

    def prepare(path):
        if path.stem == failed and stage == "prepare":
            raise ValueError("bad detection")

        def recognize():
            if path.stem == failed:
                raise ValueError("bad recognition")
            return {"blocks": [], "ocr_model": MODEL}

        return recognize

    reader_for(prepare, monkeypatch)
    generator = MokuroGenerator(fast=True)
    if ignore:
        generator.process_volume(volume, ignore_errors=True)
        pages = json.loads(volume.path_mokuro.read_text(encoding="utf-8"))["pages"]
        assert [p["img_path"] for p in pages] == [f"{i}.jpg" for i in range(3) if str(i) != failed]
    else:
        with pytest.raises(ValueError, match="bad "):
            generator.process_volume(volume)
        assert not volume.path_mokuro.exists()
    assert (volume.path_ocr_cache / "0.json").exists()
    assert not (volume.path_ocr_cache / f"{failed}.json").exists()


@pytest.mark.parametrize(("device", "cpus"), [("cpu", 2), ("cuda", 8), ("mps", 8)])
def test_small_cpu_and_accelerators_keep_sequential_path(tmp_path, monkeypatch, device, cpus):
    volume = make_volume(tmp_path, 2)
    prepare = Mock()
    reader = reader_for(prepare, monkeypatch, device=device, cpus=cpus)
    reader.return_value = {"blocks": [], "ocr_model": MODEL}
    MokuroGenerator(fast=True).process_volume(volume)
    prepare.assert_not_called()
    assert reader.call_count == 2


def test_offline_fast_mode_without_detector_does_not_download(tmp_path, monkeypatch):
    from mokuro import MangaPageOcr

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(cache, "root", tmp_path)
    with (
        patch("mokuro.cache.requests.get") as request,
        patch("mokuro.fast_ocr.check_dependencies"),
        patch("mokuro.fast_ocr.load_fast_ocr") as recognize,
        pytest.raises(FileNotFoundError, match="unavailable offline"),
    ):
        MangaPageOcr(fast=True, force_cpu=True)
    request.assert_not_called()
    recognize.assert_not_called()


def test_offline_fast_mode_falls_back_to_local_torch_detector(tmp_path, monkeypatch):
    from mokuro import MangaPageOcr

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(cache, "root", tmp_path)
    (tmp_path / "comictextdetector.pt").touch()
    with (
        patch("mokuro.cache.requests.get") as request,
        patch("mokuro.fast_ocr.check_dependencies"),
        patch("mokuro.fast_ocr.load_fast_ocr"),
        patch("mokuro.detection.PageDetector") as detector,
    ):
        reader = MangaPageOcr(fast=True, force_cpu=True)
    request.assert_not_called()
    assert reader.text_detector is detector.return_value
    assert detector.call_args.kwargs["device"] == "cpu"


@pytest.mark.parametrize(("cpus", "batch", "parallel"), [(2, 4, False), (8, 1, False), (8, 4, True)])
def test_cpu_fast_initializes_detector_before_recognizer(monkeypatch, cpus, batch, parallel):
    from mokuro import MangaPageOcr

    calls = []
    monkeypatch.setattr("mokuro.fast_ocr.check_dependencies", lambda: None)
    monkeypatch.setattr(
        "mokuro.manga_page_ocr._onnx_detector", lambda regions: calls.append(("detector", regions)) or object()
    )
    monkeypatch.setattr("os.cpu_count", lambda: cpus)
    monkeypatch.setattr("mokuro.fast_ocr.load_fast_ocr", lambda **kw: calls.append(kw) or object())
    MangaPageOcr(fast=True, force_cpu=True, batch_size=batch)
    assert calls == [("detector", False), {"parallel": parallel}]


def test_parallel_recognizer_isolates_inputs_and_preserves_order():
    barrier = Barrier(2, timeout=5)

    class Reader:
        def __init__(self):
            self.backend = SimpleNamespace(sess=object(), buf=[])

        def __call__(self, images):
            self.backend.buf[:] = images
            barrier.wait()
            return self.backend.buf.copy()

    reader = Reader()
    ocr = _ParallelOCR(reader, [])
    assert ocr.worker.backend.sess is reader.backend.sess
    assert ocr.worker.backend.buf is not reader.backend.buf
    for batch in [[4, 3, 1], [1, 2, 4, 3]]:
        assert ocr(batch) == batch


def test_parallel_recognizer_propagates_errors_and_recovers():
    class Reader:
        def __init__(self):
            self.backend = SimpleNamespace(buf=[])

        def __call__(self, images):
            if None in images:
                raise ValueError("invalid crop")
            return images

    ocr = _ParallelOCR(Reader(), [])
    with pytest.raises(ValueError, match="invalid crop"):
        ocr([None, 1])
    assert ocr([2]) == [2]
    assert ocr([3, 4]) == [3, 4]
