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
        "mokuro.manga_page_ocr._onnx_detector",
        lambda regions, **kwargs: calls.append(("detector", regions)) or object(),
    )
    monkeypatch.setattr("os.cpu_count", lambda: cpus)
    monkeypatch.setattr("mokuro.fast_ocr.load_fast_ocr", lambda **kw: calls.append(kw) or object())
    MangaPageOcr(fast=True, force_cpu=True, batch_size=batch)
    assert calls == [("detector", True), {"parallel": parallel, "parallel_pages": False}]


def test_parallel_recognizer_isolates_inputs_and_preserves_order(monkeypatch):
    barrier = Barrier(2, timeout=5)

    def predict(_, data):
        barrier.wait()
        return [np.full(65, data[0])]

    monkeypatch.setattr("mokuro.fast_ocr._grayscale_inputs", lambda image, table: [image])
    vocab = SimpleNamespace(decode=lambda rows: [row[0] for row in rows])
    reader = _ParallelOCR(SimpleNamespace(run=predict), vocab, 2, None)
    for batch in [[4, 3], [1, 2, 4, 3]]:
        assert reader(batch) == batch


def test_parallel_recognizer_propagates_errors_and_recovers(monkeypatch):
    def predict(_, data):
        if data is None:
            raise ValueError("invalid crop")
        return [np.full(65, data)]

    monkeypatch.setattr("mokuro.fast_ocr._grayscale_inputs", lambda image, table: image)
    vocab = SimpleNamespace(decode=lambda rows: [row[0] for row in rows])
    reader = _ParallelOCR(SimpleNamespace(run=predict), vocab, 2, None)
    with pytest.raises(ValueError, match="invalid crop"):
        reader([None, 1])
    assert reader([2]) == [2]
    assert reader([3, 4]) == [3, 4]


@pytest.mark.parametrize("shape", [(64, 64), (7, 89), (91, 13), (64, 512), (1, 1), (1024, 64)])
def test_fast_grayscale_matches_original_patches(shape):
    from PIL import Image

    from mokuro.fast_ocr import _grayscale_inputs, _normalization_table

    backend = pytest.importorskip("manga_ocr_nar_small.preprocess")
    pixels = np.random.default_rng(42).integers(256, size=shape, dtype=np.uint8)
    image = Image.fromarray(pixels)
    expected = backend.empty_inputs()
    backend.preprocess(image.convert("RGB"), expected)
    count = int(expected["H"][0] * expected["W"][0])
    actual = _grayscale_inputs(image, _normalization_table())
    assert actual.keys() == {"P", "R", "C", "H", "W"}
    for key, array in actual.items():
        np.testing.assert_array_equal(array, expected[key][:count], strict=True)


@pytest.mark.parametrize(("cpus", "page_count", "crops"), [(8, 6, 4), (9, 8, 6), (32, 8, 6)])
def test_concurrent_pages_use_ready_crops_and_preserve_order(tmp_path, monkeypatch, cpus, page_count, crops):
    from mokuro.fast_ocr import region_workers

    volume = make_volume(tmp_path, page_count + 2)
    volume.path_ocr_cache.mkdir(parents=True)
    (volume.path_ocr_cache / "1.json").write_text('{"label":"manual"}', encoding="utf-8")
    barrier = Barrier(page_count, timeout=5)
    released = Event()

    def process(path):
        if int(path.stem) <= page_count:
            barrier.wait()
        if path.stem == "0":
            # The next page must be allowed to start before this slow one finishes.
            assert released.wait(timeout=5)
        if int(path.stem) == page_count + 1:
            released.set()
        return {"label": path.stem, "blocks": [], "ocr_model": MODEL}

    reader = reader_for(Mock(), monkeypatch, cpus=cpus)
    assert region_workers() == (page_count, crops)
    reader.text_detector.parallel_pages = True
    reader.side_effect = process
    MokuroGenerator(fast=True, region_masks=True).process_volume(volume)
    pages = json.loads(volume.path_mokuro.read_text(encoding="utf-8"))["pages"]
    assert [p["label"] for p in pages] == ["0", "manual", *map(str, range(2, page_count + 2))]
    assert reader.call_count == page_count + 1
    reader.prepare_page.assert_not_called()


def test_progress_counts_only_saved_or_reused_pages(tmp_path, monkeypatch):
    volume = make_volume(tmp_path, 5)
    volume.path_ocr_cache.mkdir(parents=True)
    (volume.path_ocr_cache / "0.json").write_text('{"label":"manual"}', encoding="utf-8")
    reader = reader_for(Mock(), monkeypatch, cpus=8)
    reader.text_detector.parallel_pages = True
    reader.return_value = {"blocks": [], "ocr_model": MODEL}
    count = 0

    def update(n=1):
        nonlocal count
        count += n
        assert count <= len(list(volume.path_ocr_cache.glob("*.json")))

    with patch("mokuro.mokuro_generator.tqdm") as bar:
        bar.return_value.__enter__.return_value.update.side_effect = update
        MokuroGenerator(fast=True, region_masks=True).process_volume(volume)
    assert count == 5


@pytest.mark.parametrize("ignore", [True, False])
def test_concurrent_page_error(tmp_path, monkeypatch, ignore):
    volume = make_volume(tmp_path, 5)

    def process(path):
        if path.stem == "2":
            raise ValueError("bad crop")
        return {"blocks": [], "ocr_model": MODEL}

    reader = reader_for(Mock(), monkeypatch, cpus=8)
    reader.text_detector.parallel_pages = True
    reader.side_effect = process
    generator = MokuroGenerator(fast=True, region_masks=True)
    if ignore:
        generator.process_volume(volume, ignore_errors=True)
        pages = json.loads(volume.path_mokuro.read_text(encoding="utf-8"))["pages"]
        assert [p["img_path"] for p in pages] == ["0.jpg", "1.jpg", "3.jpg", "4.jpg"]
    else:
        with pytest.raises(ValueError, match="bad crop"):
            generator.process_volume(volume)
        assert not volume.path_mokuro.exists()
    assert not (volume.path_ocr_cache / "2.json").exists()


@pytest.mark.parametrize(
    "fast,device,model,expected",
    [
        (None, "cpu", "kha-white/manga-ocr-base", True),
        (None, "cpu", "local-model", False),
        (None, "cuda", "kha-white/manga-ocr-base", False),
        (None, "mps", "kha-white/manga-ocr-base", False),
        (False, "cpu", "kha-white/manga-ocr-base", False),
        (True, "cuda", "kha-white/manga-ocr-base", True),
    ],
)
def test_recognizer_selection(fast, device, model, expected):
    from mokuro.manga_page_ocr import _use_fast

    with patch("mokuro.fast_ocr.check_dependencies") as check:
        assert _use_fast(fast, device, model) is expected
        assert check.called == expected


def test_missing_optional_backend_only_fails_for_explicit_request():
    from mokuro.manga_page_ocr import _use_fast

    with patch("mokuro.fast_ocr.check_dependencies", side_effect=ImportError("missing backend")):
        assert not _use_fast(None, "cpu", "kha-white/manga-ocr-base")
        with pytest.raises(ImportError, match="missing backend"):
            _use_fast(True, "cpu", "kha-white/manga-ocr-base")


@pytest.mark.parametrize("options,regions", [({}, True), ({"region_masks": False}, False)])
def test_default_cpu_pipeline_uses_installed_backend(tmp_path, monkeypatch, options, regions):
    volume = make_volume(tmp_path, 4)
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    with (
        patch("mokuro.fast_ocr.check_dependencies"),
        patch("mokuro.manga_page_ocr._onnx_detector") as detector,
        patch("mokuro.fast_ocr.load_fast_ocr") as recognize,
        patch("mokuro.MangaPageOcr.prepare_page", return_value=lambda: {"blocks": []}),
    ):
        detector.return_value = SimpleNamespace(device="cpu", parallel_pages=regions)
        generator = MokuroGenerator(force_cpu=True, **options)
        generator.process_volume(volume)
        assert generator.fast and generator.mpocr.batch_size == 16
        detector.assert_called_once_with(regions, parallel_pages=regions)
        recognize.assert_called_once_with(parallel=True, parallel_pages=regions)


@pytest.mark.parametrize(
    ("platform", "library", "device", "driver", "skip"),
    [
        ("linux", "libtorch_cuda.so", None, False, True),
        ("linux", "libtorch_cuda.so", None, True, False),
        ("linux", "libtorch_cuda.so", "/dev/nvidiactl", False, False),
        ("linux", "libtorch_cuda.so", "/dev/dxg", False, False),
        ("linux", "libtorch_hip.so", None, False, False),
        ("linux", "unknown", None, False, False),
        ("darwin", "libtorch_cuda.so", None, False, False),
    ],
)
def test_cuda_wheel_driver_probe(tmp_path, platform, library, device, driver, skip):
    from mokuro.manga_page_ocr import _cuda_wheel_without_driver

    libs = tmp_path / "torch/lib"
    libs.mkdir(parents=True)
    (libs / library).touch()
    dist = SimpleNamespace(locate_file=tmp_path.joinpath)
    with (
        patch("sys.platform", platform),
        patch("os.path.exists", side_effect=lambda path: path == device),
        patch("ctypes.CDLL", side_effect=None if driver else OSError("no driver")) as load,
    ):
        assert _cuda_wheel_without_driver(dist) is skip
        if driver or skip:
            load.assert_called_once_with("libcuda.so.1")
        else:
            load.assert_not_called()


def test_fast_cpu_startup_can_skip_torch(monkeypatch):
    import sys

    from mokuro.manga_page_ocr import _device

    monkeypatch.delitem(sys.modules, "torch")
    dist = SimpleNamespace(version="2.16.0")
    with (
        patch("importlib.metadata.distribution", return_value=dist),
        patch("mokuro.manga_page_ocr._cuda_wheel_without_driver", return_value=True) as probe,
    ):
        assert _device(False, True) == "cpu"
        probe.assert_called_once_with(dist)
        assert "torch" not in sys.modules


def test_loaded_torch_still_selects_accelerator():
    from mokuro.manga_page_ocr import _device

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch("mokuro.manga_page_ocr._cuda_wheel_without_driver") as probe,
    ):
        assert _device(False, True) == "cuda"
        assert _device(True, True) == "cpu"
        probe.assert_not_called()


def test_cached_exports_share_one_scan_and_pick_up_later_edits(tmp_path):
    from mokuro.legacy.overlay_generator import generate_legacy_html
    from mokuro.utils import load_json

    volume = make_volume(tmp_path, 2)
    volume.path_ocr_cache.mkdir(parents=True)
    page = {"img_width": 32, "img_height": 64, "blocks": []}
    for i in range(2):
        (volume.path_ocr_cache / f"{i}.json").write_text(json.dumps(page), encoding="utf-8")

    generator = MokuroGenerator()
    with (
        patch.object(volume, "get_img_paths", wraps=volume.get_img_paths) as scan,
        patch("mokuro.mokuro_generator.load_json", wraps=load_json) as read,
        patch("mokuro.legacy.overlay_generator.load_json", side_effect=AssertionError("duplicate read")),
    ):
        pages = generator.process_volume(volume)
        generate_legacy_html(volume, pages=pages)
        scan.assert_called_once()
        assert read.call_count == 2

    output = volume.path_mokuro.with_suffix(".html")
    html = output.read_bytes()
    generate_legacy_html(volume)
    assert output.read_bytes() == html

    manual = volume.path_ocr_cache / "0.json"
    page["img_width"] = 123
    manual.write_text(json.dumps(page), encoding="utf-8")
    generate_legacy_html(volume, pages=generator.process_volume(volume))
    assert "width:123;" in output.read_text(encoding="utf-8")
    assert load_json(volume.path_mokuro)["pages"][0]["img_width"] == 123
    assert load_json(manual) == page
