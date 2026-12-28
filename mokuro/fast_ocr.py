"""Optional non-autoregressive Japanese OCR for CPUs."""

import os
import re
from pathlib import Path

from loguru import logger

MODEL = "muscgab/manga-ocr-nar-small-distil"
REVISION = "573f07297d851cb4d192ebb0d35180a33536c142"


def check_dependencies():
    """Fail before downloading a detector if the optional install is missing."""
    from importlib.util import find_spec

    for package in ("onnxruntime", "manga_ocr_nar_small", "huggingface_hub", "jaconv"):
        if find_spec(package) is None:
            raise ImportError(f"Missing {package}. Install --fast with pip install -r requirements-fast.txt")


def load_fast_ocr():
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
    download(onnx_file(root))
    return MangaOcrNarSmall(backend="onnx", model_dir=root, threads=min(2, os.cpu_count() or 1))


def recognize_fast(ocr, crops):
    import jaconv

    # Mokuro supplies BGR crops. The NAR backend expects RGB images.
    images = [crop.convert("L").convert("RGB") for crop in crops]
    lines = []
    for line in ocr(images):
        # Keep the Japanese punctuation and character width conventions
        # of Manga OCR without importing its separate inference stack.
        text = "".join(line.split()).replace("…", "...")
        text = re.sub(r"[・.]{2,}", lambda m: "." * len(m[0]), text)
        lines.append(jaconv.h2z(text, ascii=True, digit=True))
    return lines
