"""Measure CPU time by stage during fresh parallel OCR on a copy of a volume."""

import argparse
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time, thread_time
from unittest.mock import patch

from mokuro import MokuroGenerator, fast_ocr, manga_page_ocr
from mokuro.volume import VolumeCollection


def profile(volume):
    # Each session runs single-threaded in this pipeline. Thread CPU time
    # excludes waits and avoids counting the other workers' work twice.
    generator = MokuroGenerator(force_cpu=True, fast=True, region_masks=True)
    generator.init_models(parallel_pages=True)
    reader = generator.mpocr
    detector = reader.text_detector
    if not getattr(detector, "parallel_pages", False) or not isinstance(reader.mocr, fast_ocr._ParallelOCR):
        raise RuntimeError("Profiling requires the parallel region detector and recognizer")

    samples = {}

    def instrument(stack, name, obj, method):
        original = getattr(obj, method)
        durations = samples[name] = []

        def timed(*args, **kwargs):
            start = thread_time()
            result = original(*args, **kwargs)
            durations.append(thread_time() - start)
            return result

        stack.enter_context(patch.object(obj, method, timed))

    with ExitStack() as stack:
        instrument(stack, "Decode", manga_page_ocr, "imread")
        instrument(stack, "Detector", detector.session, "run")
        instrument(stack, "Masks", detector.mask_session, "run")
        instrument(stack, "Pack crops", fast_ocr, "_grayscale_inputs")
        instrument(stack, "Recognizer", reader.mocr.session, "run")
        start, cpu = perf_counter(), process_time()
        generator.process_volume(volume, no_cache=True)
        elapsed, total = perf_counter() - start, process_time() - cpu

    pages = len(samples["Detector"])
    print(f"{pages} pages in {elapsed:.3f}s ({pages / elapsed:.2f} pages/s), {total:.2f} CPU seconds")
    print(f"{'Stage':<14} {'Calls':>7} {'CPU (s)':>10} {'Share':>8}")
    other = total
    for name, durations in samples.items():
        seconds = sum(durations)
        other -= seconds
        print(f"{name:<14} {len(durations):>7} {seconds:>10.2f} {seconds / total:>8.1%}")
    print(f"{'Other':<14} {'':>7} {other:>10.2f} {other / total:>8.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path, help="Directory of page images")
    args = parser.parse_args()
    if not args.volume.is_dir():
        parser.error("Expected a directory of page images")
    if (os.cpu_count() or 1) < 8:
        parser.error("Parallel page processing requires at least eight logical CPUs")
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
    with TemporaryDirectory() as work:
        path = shutil.copytree(args.volume, Path(work) / "volume")
        volumes = VolumeCollection()
        volumes.add_path_in(path)
        volume = next(iter(volumes))
        if len(volume.get_img_paths()) < 4:
            parser.error("Parallel page processing requires at least four pages")
        profile(volume)


if __name__ == "__main__":
    main()
