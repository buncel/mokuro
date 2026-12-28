"""Benchmark native preprocessing against the pinned model on actual text crops."""

import ctypes
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from manga_ocr_nar_small.preprocess import empty_inputs, preprocess, resized_size
from PIL import Image

from mokuro import MangaPageOcr

HERE = Path(__file__).resolve().parent


def collect_crops():
    crops = []

    class Collector(MangaPageOcr):
        def _recognize(self, images):
            crops.extend(image.convert("L") for image in images)
            return [""] * len(images)

    page = Collector(force_cpu=True, fast=True)
    for path in sorted((HERE.parents[1] / "tests/data/input/test0/vol1").glob("*.jpg")):
        page(path)
    if not crops:
        raise RuntimeError("No crops found")
    return crops


def build(folder):
    library = Path(folder) / "pack.so"
    subprocess.run(
        ["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", HERE / "pack.cpp", "-o", library],
        check=True,
    )
    pack = ctypes.CDLL(str(library)).pack_ocr
    array = np.ctypeslib.ndpointer
    pack.argtypes = [
        array(np.uint8, ndim=2, flags="C_CONTIGUOUS"),
        *([ctypes.c_int] * 4),
        array(np.float32, shape=(324, 588), flags="C_CONTIGUOUS"),
        *([array(np.int32, shape=(324,), flags="C_CONTIGUOUS")] * 2),
    ]
    pack.restype = ctypes.c_int

    def native(image, out):
        _, h, w, width, height = resized_size(image.height, image.width)
        pixels = np.asarray(image.resize((width, height), Image.Resampling.BICUBIC))
        if pack(pixels, width, height, w, h, out["P"], out["R"], out["C"]):
            raise ValueError("Invalid input shape")
        out["H"][0], out["W"][0] = h, w

    return native


def main():
    crops = collect_crops()
    reference, result = empty_inputs(), empty_inputs()
    with TemporaryDirectory() as folder:
        native = build(folder)
        for image in crops:
            preprocess(image, reference)
            native(image, result)
            # The distilled model receives only the valid prefix of P, R and C.
            n = int(reference["H"][0] * reference["W"][0])
            for name in ("P", "R", "C", "H", "W"):
                np.testing.assert_array_equal(result[name][:n], reference[name][:n])

        times = {preprocess: [], native: []}
        for trial in range(5):
            for fn in reversed(times) if trial % 2 else times:
                start = perf_counter()
                for image in crops:
                    fn(image, result)
                times[fn].append(perf_counter() - start)
        print(f"{len(crops)} matching crops. Median preprocessing time over five trials")
        for fn, durations in times.items():
            print(f"{fn.__name__} {median(durations):.3f}s")


if __name__ == "__main__":
    main()
