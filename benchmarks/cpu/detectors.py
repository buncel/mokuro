"""Compare experimental CPU detectors with the pinned 1024 px export on the same images."""

import argparse
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from mokuro import MangaPageOcr
from mokuro.cache import cache
from mokuro.onnx_detector import OnnxPageDetector, RegionPageDetector
from mokuro.region_mask import split_detector
from mokuro.utils import imread

SAMPLE = Path(__file__).resolve().parents[2] / "tests/data/input/test0/vol1"


def rewrite(source, destination, shuffle):
    """Prune the unused threshold map and optionally rearrange stride-two kernels."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(source)
    graph = model.graph
    concat = graph.node[-1]
    if concat.op_type != "Concat" or concat.output[0] != "det" or len(concat.input) != 2:
        raise ValueError("Expected the pinned two-channel detector export")
    graph.output[-1].type.tensor_type.shape.dim[1].dim_value = 1
    concat.CopyFrom(helper.make_node("Identity", [concat.input[0]], ["det"]))

    # Walk back from all three outputs so shared layers survive pruning.
    needed = {value.name for value in graph.output}
    retained = []
    for layer in reversed(graph.node):
        if needed.intersection(layer.output):
            retained.append(layer)
            needed.update(layer.input)
    weights = {t.name: t for t in graph.initializer if t.name in needed}
    del graph.node[:]

    def constant(name, values):
        weights[name] = numpy_helper.from_array(values, name)
        return name

    def emit(kind, inputs, output, **attributes):
        graph.node.append(helper.make_node(kind, inputs, [output], **attributes))
        return output

    for layer in reversed(retained):
        if not shuffle or layer.op_type != "ConvTranspose":
            graph.node.append(layer)
            continue

        # A stride-two transposed convolution has four output pixel phases.
        # Each phase is a convolution on the smaller input grid. Reverse each
        # spatial kernel to go from scattering to gathering input pixels.
        kernel, *bias = (numpy_helper.to_array(weights[key]) for key in layer.input[1:])
        channels_in, channels_out, height, width = kernel.shape
        k = height // 2
        pad = k - 1
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in layer.attribute}
        if (
            height not in (2, 4)
            or height != width
            or attrs["strides"] != [2, 2]
            or attrs["pads"] != [pad] * 4
            or attrs["group"] != 1
            or attrs["dilations"] != [1, 1]
        ):
            raise ValueError(f"Unexpected transposed convolution in {layer.name}")
        phases = kernel.reshape(channels_in, channels_out, k, 2, k, 2).transpose(3, 5, 1, 0, 2, 4)
        packed = phases[..., ::-1, ::-1].reshape(4 * channels_out, channels_in, k, k)
        inputs = [layer.input[0], constant(layer.input[1], packed)]
        if bias:
            inputs.append(constant(layer.input[2], np.tile(bias[0], 4)))
        name = layer.output[0]
        low = emit("Conv", inputs, name + "_low", kernel_shape=[k, k], pads=[pad] * 4)
        high = emit("DepthToSpace", [low], name + "_high" if pad else name, blocksize=2, mode="DCR")
        if pad:
            # Remove the one-pixel border produced by the 4x4 padded kernels.
            limits = [("_start", [1, 1]), ("_end", [-1, -1]), ("_axes", [2, 3])]
            args = [constant(name + suffix, np.array(values, np.int64)) for suffix, values in limits]
            emit("Slice", [high, *args], name)

    del graph.initializer[:]
    graph.initializer.extend(weights.values())
    onnx.checker.check_model(model)
    onnx.save(model, destination)


class AlternateDetector(OnnxPageDetector):
    """Reuse the exact same image transforms, thresholds and postprocessing."""

    def __init__(self, path, engine):
        threads = min(3, os.cpu_count() or 1)
        if engine == "opencv":
            cv2.setNumThreads(threads)
            self.net = cv2.dnn.readNetFromONNX(str(path))
        else:
            import openvino as ov

            self.net = ov.Core().compile_model(
                str(path),
                "CPU",
                {
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_PRECISION_HINT": "f32" if engine == "openvino" else "bf16",
                    "INFERENCE_NUM_THREADS": threads,
                    "ENABLE_CPU_PINNING": False,
                    "CPU_DENORMALS_OPTIMIZATION": True,
                },
            )
        self.engine = engine

    @property
    def session(self):
        return self

    def run(self, names, feed):
        if self.engine == "opencv":
            self.net.setInput(feed["images"])
            return self.net.forward(names)
        outputs = self.net(feed, share_inputs=True, share_outputs=True)
        return [outputs[self.net.output(name)] for name in names]


def measure(detector, image, times):
    start = perf_counter()
    blocks, _ = detector.detect(image)
    times.append(perf_counter() - start)
    return [(list(b.xyxy), b.font_size, b.vertical, b.lines_array().tolist()) for b in blocks]


class CropReader(MangaPageOcr):
    """Run the actual page preparation path without loading a recognizer."""

    def __init__(self, detector):
        super().__init__(disable_ocr=True)
        self.disable_ocr = False
        self.text_detector = detector

    def _recognize(self, crops):
        self.crops = [(crop.mode, crop.size, crop.tobytes()) for crop in crops]
        return [""] * len(crops)


def check_crops(pages, original, candidate):
    # Keep this second pass outside detector timings. In particular, long
    # lines may trigger mask refinement and split into multiple images.
    before, after = CropReader(original), CropReader(candidate)
    count = 0
    for path in pages:
        if before(path) != after(path) or before.crops != after.crops:
            raise SystemExit(f"Page data or OCR crops differed on {path}")
        count += len(before.crops)
    print(f"Identical page geometry and {count} pixel-identical OCR crops across {len(pages)} pages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["regions", "prune", "shuffle", "openvino", "bf16", "opencv"])
    parser.add_argument("--volume", type=Path, default=SAMPLE)
    parser.add_argument("--check-crops", action="store_true", help="Also compare every crop after long-line splitting")
    args = parser.parse_args()
    pages = sorted(p for p in args.volume.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".avif"})
    if not pages:
        parser.error("No input pages")
    with TemporaryDirectory() as folder:
        source = cache.comic_text_detector_onnx
        original = OnnxPageDetector(source)
        if args.engine == "regions":
            # Fail loudly here if the split failed. The CLI can fall back to
            # the original graph, which would invalidate this comparison.
            candidate = RegionPageDetector(*split_detector(source))
        elif args.engine in {"prune", "shuffle"}:
            path = Path(folder) / "modified.onnx"
            rewrite(source, path, args.engine == "shuffle")
            candidate = OnnxPageDetector(path)
        else:
            candidate = AlternateDetector(source, args.engine)
        # Exclude first-use costs. Use benchmarks/ocr.py for end-to-end times.
        for detector in (original, candidate):
            detector.detect(imread(pages[0]))
        timings = {"original": [], args.engine: []}
        different = []
        for i, page in enumerate(pages):
            image = imread(page)
            order = list(timings) if i % 2 == 0 else list(reversed(timings))
            a, b = [measure(original if key == "original" else candidate, image, timings[key]) for key in order]
            if a != b:
                different.append(str(page))
        for key, times in timings.items():
            print(f"{key} mean {sum(times) / len(times):.3f}s, median {median(times):.3f}s per page")
        print(f"Geometry differed on {len(different)}/{len(pages)} pages")
        if different:
            raise SystemExit("\n".join(different))
        if args.check_crops:
            check_crops(pages, original, candidate)


if __name__ == "__main__":
    main()
