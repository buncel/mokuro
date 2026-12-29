"""Check CPU inputs and all 65 predicted character IDs before text normalization."""

from statistics import median
from time import perf_counter

import numpy as np
from manga_ocr_nar_small.preprocess import empty_inputs, preprocess

from benchmarks.cpu.packing import collect_crops
from mokuro.fast_ocr import _grayscale_inputs, load_fast_ocr


def compare(crops):
    reference = load_fast_ocr(parallel=False)
    candidate = load_fast_ocr(parallel=True)
    buf = empty_inputs()
    for image in crops:
        preprocess(image.convert("RGB"), buf)
        n = int(buf["H"][0] * buf["W"][0])
        inputs = _grayscale_inputs(image, candidate.table)
        for key, array in inputs.items():
            np.testing.assert_array_equal(array, buf[key][:n], strict=True)
        expected = reference.backend.sess.run(None, {key: buf[key][:n] for key in inputs})[0]
        np.testing.assert_array_equal(candidate._read(image), expected.reshape(65))

    print(f"{len(crops)} matching crop inputs and {65 * len(crops)} matching character IDs")
    times = {"reference": [], "grayscale": []}
    for trial in range(5):
        for name in reversed(times) if trial % 2 else times:
            start = perf_counter()
            for image in crops:
                if name == "reference":
                    preprocess(image, buf)
                else:
                    _grayscale_inputs(image, candidate.table)
            times[name].append(perf_counter() - start)
    for name, measurements in times.items():
        print(f"{name} median preprocessing time over five trials: {median(measurements):.3f}s")


if __name__ == "__main__":
    compare(collect_crops())
