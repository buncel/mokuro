# CPU experiments

The normal CLI needs none of these benchmark tools. Run them from the fork root
with the detector submodule and the fast OCR environment installed. They use
the six bundled JPEG pages by default and write no OCR results to your volumes.

## What shipped

At `e6ef3862`, CPU fast mode gained an ONNX detector and began preparing the
next page while reading crops. At `fe8b6795`, it began splitting each batch
into two independent groups on machines with at least four logical CPUs. Each
group gets one inference thread and its own scratch space. Both use the same
weights. The results are reassembled in input order. The model, resolution,
crop budget and text normalization stay the same.

For a complete CLI comparison, including startup and export, see the
[performance section](../../README.md#comparing-two-checkouts). The benchmark
checks every page, coordinate and line, including on cache hits.

Five alternating pairs on the six JPEG pages gave these times in seconds.
The baseline was `3e8dfece` and the candidate was `fe8b6795`. Weights
were cached for both. Each fresh run started without page results.

| Pair | Fresh before | Fresh after | Cached before | Cached after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 22.003 | 17.243 | 0.276 | 0.216 |
| 2 | 22.137 | 12.954 | 0.241 | 0.188 |
| 3 | 22.679 | 15.448 | 0.521 | 0.172 |
| 4 | 19.564 | 11.869 | 0.252 | 0.162 |
| 5 | 21.891 | 14.038 | 0.243 | 0.206 |
| Median | 22.003 | 14.038 | 0.252 | 0.188 |

```bash
python benchmarks/ocr.py /path/to/3e8dfece --force-cpu --both-fast --runs 5
```

## What else we measured

These are exploratory measurements on a shared nine-vCPU Xeon Platinum 8573C.
Use the paired CLI results for the overall speedup. Isolated timings below
cover different amounts of work and cannot be added together.

### Recognition

One pass over 126 preprocessed crops, corresponding to 125 lines after
joining split text. The reference was the previous fast mode at the full
324-patch budget. These comparisons use raw decoded text before punctuation
normalization. A changed reading can be an improvement or a regression.

| ONNX Runtime configuration | Time | Different crops |
| --- | ---: | ---: |
| One crop at a time, two inference threads | 7.82 s | 0 |
| Two crops at once, one thread each | 4.68 s | 0 |
| Three crops at once, one thread each | 5.11 s | 0 |
| Two inference threads, spinning disabled | 7.57 s | 0 |
| 162 patches, two inference threads | 4.54 s | 33 |
| 81 patches, two inference threads | 3.27 s | 121 |

OpenVINO 2026.5.1 with an FP32 hint changed 2 of the first 24 readings of
the quantized recognizer. All 126 input crops had distinct image bytes, so
deduplicating identical crops would have saved no work on this sample.

### C++ preprocessing

```bash
python -m benchmarks.cpu.packing
```

This Linux benchmark compiles [pack.cpp](pack.cpp) in a temporary directory
using a C++17 compiler. It uses Pillow for the same bicubic resize, then
combines median border padding, a normalization lookup table and patch
packing in one loop over grayscale pixels. It compares all valid input
tensors bit for bit with the pinned recognizer before timing five trials.
All 126 crops matched. Median preparation time fell from 0.321 s to
0.076 s (4.22×). That saves about a quarter second before accounting
for overlap with detection. The CLI keeps the portable implementation
to avoid a native build dependency for this small potential gain.

### Detection

```bash
python -m pip install onnx openvino
python -m benchmarks.cpu.detectors prune
python -m benchmarks.cpu.detectors shuffle
python -m benchmarks.cpu.detectors opencv
python -m benchmarks.cpu.detectors openvino
python -m benchmarks.cpu.detectors bf16
```

Add `--volume /path/to/images` to test another folder. Each command warms
both detectors, alternates their order, and reports geometry differences
with a nonzero exit code. This checks block and line coordinates, font size
and orientation. It does not check the mask used when splitting long lines.

The `prune` experiment removes the second probability map, which is unused by
the line finder. The `shuffle` experiment also rewrites stride-two transposed
convolutions as four smaller convolutions packed into one layer, followed
by pixel rearrangement. It operates on a temporary model file. These
operations are mathematically equivalent but floating-point rounding can
change the result near a threshold.

In one alternating trial on four JPEG pages after warm-up, the median
detector times were 1.08 s for the stock ONNX export, 0.89 s for the
rewritten graph, 1.06 s for OpenVINO FP32 on the pruned graph and 3.39 s
for OpenCV DNN. The OpenVINO command above uses the original export for a
direct runtime comparison. The rewritten graph preserved geometry on the
six JPEG pages, but it requires a conversion step and more validation.
OpenVINO with a BF16 hint changed geometry on all six. An end-to-end
OpenVINO detector trial was stopped after the first page took 66 s.

Static, per-channel INT8 quantization of the rewritten convolution layers
also changed geometry on all six pages. One page went from 19 lines to
18 and another from three to four, so the total line count alone would
have hidden the regression. This was an exploratory calibration on just
two pages. No quantized detector is installed.

## References

- [ONNX Runtime threading and spin control](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [ONNX Runtime concurrent session calls](https://github.com/microsoft/onnxruntime/issues/114)
- [ONNX Runtime static quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [OpenVINO inference precision](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/precision-control.html)
- [Shi et al. on sub-pixel and transposed convolution](https://arxiv.org/abs/1609.07009)
- [ONNX DepthToSpace layout](https://onnx.ai/onnx/operators/onnx__DepthToSpace.html)
- [Manga OCR NAR models and evaluation](https://github.com/muscgab/manga-ocr-nar)
