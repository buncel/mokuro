import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from mokuro import MangaPageOcr
from mokuro.run import run


class FakeBlock:
    xyxy = (0, 0, 10, 20)
    font_size = 12

    def __init__(self, vertical, widths):
        self.vertical = vertical
        self.widths = widths

    def lines_array(self):
        return np.arange(8 * len(self.widths)).reshape(-1, 4, 2)


def make_reader(batch_size):
    reader = MangaPageOcr(disable_ocr=True, batch_size=batch_size)
    reader.disable_ocr = False
    return reader


def test_chunks_across_batches_keep_orientation_and_order(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (10, 20)).save(path)
    reader = make_reader(2)
    blocks = [FakeBlock(True, [[9, 3], [5]]), FakeBlock(False, [[8], [6]])]
    reader.text_detector = Mock()
    reader.text_detector.detect.return_value = (blocks, None)

    def split(img, mask, block, index, **kwargs):
        return [np.zeros((2, w, 3), dtype=np.uint8) for w in block.widths[index]], []

    reader.split_into_chunks = split
    batches = []

    def recognize(crops):
        batches.append([crop.size for crop in crops])
        return [str(max(crop.size)) for crop in crops]

    reader._recognize_batch = recognize
    result = reader(path)
    assert batches == [[(2, 3), (2, 5)], [(6, 2), (8, 2)], [(2, 9)]]
    assert [block["lines"] for block in result["blocks"]] == [["93", "5"], ["8", "6"]]
    assert [block["lines_coords"] for block in result["blocks"]] == [block.lines_array().tolist() for block in blocks]


def test_batch_uses_same_grayscale_and_postprocessing():
    reader = make_reader(4)
    crops = [Image.new("RGB", (2, 3), color) for color in ("red", "blue")]

    def preprocess(images, return_tensors):
        assert return_tensors == "pt"
        assert all(image.mode == "RGB" for image in images)
        return SimpleNamespace(pixel_values=torch.tensor([image.getpixel((0, 0)) for image in images]))

    def generate(pixels, max_length):
        assert max_length == 300
        assert not torch.is_grad_enabled()
        assert pixels.tolist() == [[76] * 3, [29] * 3]
        return torch.tensor([[2, 42, 3], [2, 23, 3]])

    def decode(row, skip_special_tokens):
        assert skip_special_tokens
        return " テ ス ト … " if row[1] == 42 else "2"

    reader.mocr = SimpleNamespace(
        processor=preprocess,
        model=SimpleNamespace(device="cpu", generate=generate),
        tokenizer=SimpleNamespace(decode=decode),
    )
    assert reader._recognize(crops) == ["テスト．．．", "２"]


def test_oom_reduces_batch_and_retries_only_unfinished_crops():
    reader = make_reader(4)
    crops = [Image.new("L", (1, width)) for width in range(1, 9)]
    batches = []

    def recognize(images):
        widths = [im.height for im in images]
        batches.append(widths)
        if widths == [5, 6, 7, 8]:
            raise torch.cuda.OutOfMemoryError()
        return [str(w) for w in widths]

    reader._recognize_batch = recognize
    assert reader._recognize(crops) == list("12345678")
    assert batches == [[1, 2, 3, 4], [5, 6, 7, 8], [5, 6], [7, 8]]
    assert reader.batch_size == 2


def test_empty_page_and_single_crop_mode():
    reader = make_reader(1)
    reader.mocr = Mock(return_value="字")
    assert reader._recognize([]) == []
    reader.mocr.assert_not_called()
    crops = [Image.new("L", (2, 1)), Image.new("L", (1, 1))]
    assert reader._recognize(crops) == ["字", "字"]
    assert [call.args[0] for call in reader.mocr.call_args_list] == crops


@pytest.mark.parametrize("size", [0, -1, 2.5])
def test_bad_batch_size(size):
    with pytest.raises(ValueError, match="batch_size"):
        run(batch_size=size)
    with pytest.raises(ValueError, match="batch_size"):
        make_reader(size)


def test_cached_run_does_not_import_inference_libraries(tmp_path, input_data_root):
    # A cache hit must still produce the reader file and legacy HTML.
    source = input_data_root / "test3_convert_legacy_ocr"
    shutil.copytree(source, tmp_path, dirs_exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from mokuro.run import run
run(sys.argv[1], disable_confirmation=True)
assert not {'torch', 'manga_ocr', 'transformers', 'comic_text_detector', 'numpy', 'PIL', 'cv2'} & sys.modules.keys()
""",
            str(tmp_path / "vol1"),
        ],
        check=True,
    )
    assert (tmp_path / "vol1.mokuro").is_file()
    assert (tmp_path / "vol1.html").is_file()


def test_only_split_lines_request_a_mask():
    image = np.zeros((8, 24, 3), dtype=np.uint8)
    mask = np.ones((8, 24), dtype=np.uint8)
    mask[:, 10:14] = 0
    get_mask = Mock(return_value=mask)
    block = Mock()
    block.get_transformed_region.side_effect = lambda array, index, height: array
    crops, cuts = MangaPageOcr.split_into_chunks(image, get_mask, block, 0, 8, max_ratio=3)
    assert cuts == [] and crops[0] is image
    get_mask.assert_not_called()
    actual, cuts = MangaPageOcr.split_into_chunks(image, get_mask, block, 0, 8, max_ratio=2)
    get_mask.assert_called_once_with()
    assert len(actual) == 2 and cuts == [12]
    np.testing.assert_array_equal(np.concatenate(actual, axis=1), image)


def test_refinement_is_memoized_for_each_page(monkeypatch):
    from mokuro import detection, page_regions

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    detector = detection.PageDetector.__new__(detection.PageDetector)
    detector.input_size = (8, 8)
    detector.conf_thresh = detector.nms_thresh = 0.5
    detector.device = "cpu"
    detector.half = False
    detector._predict = Mock(return_value=(None, mask, None))
    detector.seg_rep = Mock(return_value=([np.empty((0, 4, 2))], [np.empty(0)]))
    monkeypatch.setattr(detection, "postprocess_yolo", Mock(return_value=[]))
    monkeypatch.setattr(page_regions, "group_output", Mock(return_value=[]))
    refine = Mock(return_value=mask)
    refine_extra = Mock(return_value=mask)
    monkeypatch.setattr(page_regions, "refine_mask", refine)
    monkeypatch.setattr(page_regions, "refine_undetected_mask", refine_extra)
    _, first = detector.detect(img)
    refine.assert_not_called()
    refine_extra.assert_not_called()
    assert first() is first()
    refine.assert_called_once()
    refine_extra.assert_called_once()
    _, second = detector.detect(img)
    second()
    assert refine.call_count == refine_extra.call_count == 2


def test_unrelated_errors_do_not_retry():
    reader = make_reader(4)
    reader._recognize_batch = Mock(side_effect=RuntimeError("bad input"))
    with pytest.raises(RuntimeError, match="bad input"):
        reader._recognize([Image.new("L", (1, 1))] * 4)
    reader._recognize_batch.assert_called_once()


def test_fast_mode_preserves_crop_order_and_normalizes_punctuation():
    reader = make_reader(2)
    reader.fast = True
    reader.mocr = Mock(side_effect=[[" 猫 … ", "１２"], ["A.・"]])
    crops = [Image.new("RGB", (width, 8)) for width in (20, 10, 12)]
    assert reader._recognize(crops) == ["猫．．．", "１２", "Ａ．．"]
    assert [[image.width for image in call.args[0]] for call in reader.mocr.call_args_list] == [[20, 10], [12]]


def test_fast_mode_does_not_replace_cached_edits_without_no_cache(tmp_path):
    import json

    from mokuro import MokuroGenerator
    from mokuro.fast_ocr import MODEL
    from mokuro.volume import VolumeCollection

    path = tmp_path / "volume"
    path.mkdir()
    Image.new("L", (4, 8)).save(path / "page.png")
    collection = VolumeCollection()
    collection.add_path_in(path)
    volume = next(iter(collection))
    original = {"img_width": 4, "img_height": 8, "blocks": [], "note": "edited"}
    volume.path_ocr_cache.mkdir(parents=True)
    cache_file = volume.path_ocr_cache / "page.json"
    cache_file.write_text(json.dumps(original), encoding="utf-8")
    generator = MokuroGenerator(fast=True)
    generator.mpocr = Mock(return_value={**original, "ocr_model": MODEL})
    generator.process_volume(volume)
    generator.mpocr.assert_not_called()
    assert json.loads(cache_file.read_text(encoding="utf-8")) == original
    generator.process_volume(volume, no_cache=True)
    generator.mpocr.assert_called_once()
    assert json.loads(cache_file.read_text(encoding="utf-8"))["ocr_model"] == MODEL


@pytest.mark.parametrize("options", [{"disable_ocr": True}, {"pretrained_model_name_or_path": "my/custom-model"}])
def test_fast_mode_rejects_conflicting_options(options):
    with pytest.raises(ValueError, match="--fast"):
        run(fast=True, **options)
    with pytest.raises(ValueError, match="--fast"):
        MangaPageOcr(fast=True, **options)


@torch.no_grad()
def test_detector_keeps_the_same_line_probabilities():
    from comic_text_detector.basemodel import TEXTDET_INFERENCE, DBHead
    from mokuro.detection import PageDetector

    # Compare against the actual pinned head on a small synthetic feature
    # pyramid. No downloaded weights or GPU are needed.
    head = DBHead(64, act="leaky").eval()
    features = (torch.randn(1, 128, 4, 4), torch.randn(1, 256, 2, 2), torch.randn(1, 256, 2, 2))
    expected = head(*features, step_eval=False)
    detector = PageDetector.__new__(PageDetector)
    detector.net = SimpleNamespace(
        blk_det=Mock(return_value=(["boxes"], [])),
        text_seg=Mock(return_value=("mask", features)),
        text_det=head,
    )

    boxes, mask, maps = detector._predict(None)
    detector.net.text_seg.assert_called_once_with(forward_mode=TEXTDET_INFERENCE)
    assert (boxes, mask) == ("boxes", "mask")
    assert torch.equal(maps, expected[:, :1])
