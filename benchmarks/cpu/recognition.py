"""Check CPU inputs and all 65 predicted character IDs before text normalization."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
from manga_ocr_nar_small.preprocess import empty_inputs, preprocess

from benchmarks.cpu.packing import collect_crops
from mokuro.fast_ocr import _grayscale_inputs, load_fast_ocr, region_workers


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


def compare_graphs(crops, baseline):
    """Time just the projection graphs on identical, already packed crops."""
    import onnxruntime as ort

    candidate = load_fast_ocr(parallel=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {
        "baseline": ort.InferenceSession(str(baseline), options, providers=["CPUExecutionProvider"]),
        "current": candidate.session,
    }
    inputs = [_grayscale_inputs(image, candidate.table) for image in crops]
    times = {key: [] for key in sessions}
    cpu = {key: [] for key in sessions}
    workers = region_workers().crops
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def run(session):
            return list(pool.map(lambda feed: session.run(None, feed)[0], inputs))

        expected = run(sessions["baseline"])
        np.testing.assert_array_equal(run(sessions["current"]), expected, strict=True)
        for trial in range(6):
            for name in reversed(sessions) if trial % 2 else sessions:
                start, used = perf_counter(), process_time()
                results = run(sessions[name])
                times[name].append(perf_counter() - start)
                cpu[name].append(process_time() - used)
                np.testing.assert_array_equal(results, expected, strict=True)
    print(f"{len(inputs)} crops, {np.size(expected)} identical IDs, {workers} workers, six alternating pairs")
    for name in sessions:
        print(f"{name} median elapsed {median(times[name]):.3f}s, median CPU {median(cpu[name]):.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-graph", type=Path, help="Compare inference with this cached ONNX file")
    args = parser.parse_args()
    if args.baseline_graph:
        compare_graphs(collect_crops(), args.baseline_graph)
    else:
        compare(collect_crops())
