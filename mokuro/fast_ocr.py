"""Optional non-autoregressive Japanese OCR for CPUs."""

import os
import re
from pathlib import Path
from typing import NamedTuple

from loguru import logger

MODEL = "muscgab/manga-ocr-nar-small-distil"
REVISION = "573f07297d851cb4d192ebb0d35180a33536c142"


def check_dependencies():
    """Fail before downloading a detector if the optional install is missing."""
    from importlib.util import find_spec

    for package in ("onnxruntime", "manga_ocr_nar_small", "huggingface_hub", "jaconv"):
        if find_spec(package) is None:
            raise ImportError(f"Missing {package}. Install --fast with pip install -r requirements-fast.txt")


def _grayscale_inputs(image, table):
    """Pack only valid patches, with the pinned backend's RGB channel order."""
    import cv2
    import numpy as np
    from manga_ocr_nar_small.preprocess import PATCH, resized_size
    from PIL import Image

    _, h, w, width, height = resized_size(image.height, image.width)
    pixels = np.asarray(image.resize((width, height), Image.Resampling.BICUBIC))
    # The input is already grayscale. Keep the corner pixels twice as in
    # the reference RGB implementation, including its median truncation.
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    canvas = np.full((h * PATCH, w * PATCH), int(np.median(border)), np.uint8)
    canvas[:height, :width] = pixels
    n = h * w
    tiles = canvas.reshape(h, PATCH, w, PATCH).transpose(0, 2, 1, 3).reshape(n, PATCH * PATCH)
    patches = np.empty((n, 3, PATCH * PATCH), np.float32)
    for channel, values in enumerate(table):
        patches[:, channel] = cv2.LUT(tiles, values)
    indices = np.arange(n, dtype=np.int32)
    return {
        "P": patches.reshape(n, -1),
        "R": indices // w,
        "C": indices % w,
        "H": np.array([h], dtype=np.int32),
        "W": np.array([w], dtype=np.int32),
    }


class _ParallelOCR:
    """Share one stateless ONNX session and return each batch in crop order."""

    def __init__(self, session, vocab, workers, table):
        from concurrent.futures import ThreadPoolExecutor

        self.session = session
        self.vocab = vocab
        self.table = table
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _read(self, image):
        inputs = _grayscale_inputs(image, self.table)
        return self.session.run(None, inputs)[0].reshape(65).tolist()

    def __call__(self, images):
        return self.vocab.decode(self.pool.map(self._read, images))


def _normalization_table():
    import numpy as np
    from manga_ocr_nar_small.preprocess import MEAN, STD

    pixels = np.arange(256, dtype=np.float32)[None, :]
    return (pixels / 255.0 - MEAN[:, None]) / STD[:, None]


def _session(model):
    import onnxruntime as ort

    from mokuro.cache import cache
    from mokuro.ocr_graph import optimized_graph

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    def open_session(path):
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    try:
        graph = optimized_graph(model, cache.root)
        if graph != model:
            return open_session(graph)
    except Exception as exc:  # noqa: BLE001 - optional exporter, cache or runtime failure
        logger.warning(f"Using the original OCR graph because the optimized graph was unavailable ({exc})")
    return open_session(model)


class RegionWorkers(NamedTuple):
    pages: int
    crops: int


def region_workers() -> RegionWorkers:
    """Bound simultaneous pages and crops. Each active detector needs its own scratch space."""
    return RegionWorkers(8, 6) if (os.cpu_count() or 1) > 8 else RegionWorkers(6, 4)


def load_fast_ocr(*, parallel=False, parallel_pages=False):
    try:
        from huggingface_hub import hf_hub_download
        from manga_ocr_nar_small import MangaOcrNarSmall
        from manga_ocr_nar_small.backends.onnx import onnx_file
    except ImportError as exc:
        raise ImportError("Install the --fast dependencies with pip install -r requirements-fast.txt") from exc

    logger.info(f"Using {MODEL} on CPU (model weights licensed CC BY-NC-SA 4.0)")

    # Only download the vocabulary, configuration and compatible ONNX graph.
    # No model repository Python code is loaded.
    def download(filename):
        return Path(hf_hub_download(MODEL, filename, revision=REVISION))

    root = download("config.json").parent
    download("nar_vocabulary_6817.json")
    model = download(onnx_file(root))
    if parallel:
        from manga_ocr_nar_small.vocab import Vocab

        vocab = Vocab(root / "nar_vocabulary_6817.json")
        workers = region_workers().crops if parallel_pages else min(4, max(2, (os.cpu_count() or 1) // 2))
        return _ParallelOCR(_session(model), vocab, workers, _normalization_table())
    return MangaOcrNarSmall(backend="onnx", model_dir=root, threads=min(2, os.cpu_count() or 1))


def recognize_fast(ocr, crops):
    import jaconv

    # Mokuro has always converted the crops to grayscale before recognition.
    images = [crop.convert("L") for crop in crops]
    lines = []
    for line in ocr(images):
        # Keep the Japanese punctuation and character width conventions
        # of Manga OCR without importing its separate inference stack.
        text = "".join(line.split()).replace("…", "...")
        text = re.sub(r"[・.]{2,}", lambda m: "." * len(m[0]), text)
        lines.append(jaconv.h2z(text, ascii=True, digit=True))
    return lines
