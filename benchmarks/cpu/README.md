# CPU experiments

The normal CLI needs none of these benchmark tools. Run them from the fork root
with the detector submodule and the fast OCR environment installed. They use
the six bundled JPEG pages by default and write no OCR results to your volumes.

## Startup and cached exports

On Linux the fast path can skip the initial PyTorch import when a CUDA
wheel is installed, neither the NVIDIA nor WSL device is present and
the system cannot load the CUDA driver. Other accelerator builds still
use PyTorch's device check. The startup saving applies once per process.
For cached pages the CLI now shares one image scan and one JSON read per
page between the .mokuro and HTML exports. Each run reads edits from disk.

We alternated fresh CLI processes with `c4ac503` on a Ryzen AI MAX+ 395
with the Linux CUDA 13.2 PyTorch wheel, no NVIDIA driver and prepared
ONNX graphs. We used automatic device selection, `--disable_confirmation`
and the default HTML export. Fresh runs added `--no_cache`. Every run
produced byte-identical .mokuro and HTML files for the same input paths
and volume IDs.

| Input | Pairs | Median before | Median after |
| --- | ---: | ---: | ---: |
| Six bundled JPEGs, fresh | 5 | 2.72 s | 1.57 s |
| 178 JPEGs, fresh | 3 | 19.88 s | 18.91 s |
| Same 178 JPEGs, cached | 7 | 0.14 s | 0.12 s |

Median peak resident memory on the full fresh volume fell from 3.15 GiB
to 2.70 GiB. CPU-only PyTorch wheels and `--force_cpu` already skipped the
device probe, so those configurations only benefit from the export changes.

## CPU profiling

Run this from the checkout with at least eight logical CPUs and a directory
of at least four pages. The profiler copies the directory to temporary storage
and runs fresh OCR there, leaving your page results alone.

```bash
python -m benchmarks.cpu.stages /path/to/volume
```

The measured interval starts after model initialization and includes page
JSON and .mokuro output. The parallel region pipeline uses single-threaded
ONNX sessions. The profiler measures CPU time on each calling thread,
excluding waits. Percentages are shares of total process CPU time. Workers
overlap, so their times can add up to more than the elapsed time. Other
work includes page layout analysis, crop extraction, scheduling and export.

### Smaller upsampling layers

The v3 region export checks the weights of each bias-free transposed
convolution and the scale, bias, mean and variance of its batch normalization
layer. It drops a channel only when every one of those values is zero or
subnormal under the detector's flush-to-zero setting. It rounds the retained
width up to a multiple of 16. Two of the most expensive layers shrink from
256 and 128 channels to 32 each. Both branches are converted together before
splitting the model so that the detector and mask head agree on their shared
feature shapes. The v3 cache takes 31.9 MB. Older caches stay intact.

Ordinary grayscale and RGB JPEGs now decode directly to BGR with OpenCV.
Pillow still handles other formats, CMYK, JPEGs with missing end markers
and decoder failures. The new path ignores EXIF rotation to preserve the
coordinate system used by existing exports.

### Full-volume comparison

We ran three alternating pairs against `3a25eeb` on a Ryzen AI MAX+ 395
(16 cores, 32 threads) with ONNX Runtime 1.32.0. Both versions used the
default CLI, cached model files and fresh page OCR on the same 178 JPEGs.
Timings include startup and JSON, .mokuro and HTML export. Peak memory is
the median of the process high-water marks reported by GNU time.

| Metric | Before | With v3 and JPEG decoding |
| --- | ---: | ---: |
| Elapsed time in run order (s) | 25.14, 24.50, 24.20 | 22.77, 22.74, 21.04 |
| Median elapsed time (s) | 24.50 | 22.74 |
| Median CPU time (s) | 218.47 | 197.13 |
| Median peak memory (GiB) | 4.94 | 3.07 |

All 178 page records matched, including the 1,571 blocks, 2,983 lines and
their coordinates. A separate profile of the updated pipeline attributed
56.8% of CPU time to 3,067 recognition calls, 31.0% to 178 detector calls,
6.9% to 561 mask calls, 1.3% to packing crops and 0.4% to decoding.
The mix depends on the number of text regions and their layout.

On the six bundled JPEGs the raw line probabilities differed by at most
0.00000155, and 35 pixels in the full-size 8-bit masks differed by one
level. Floating-point rounding can change with layer width. All 121
reviewed lines still matched the transcription. Across the JPEG, WebP
and AVIF versions, the exported geometry and all 376 lines matched
`3a25eeb`. The two JPEG decoders also produced identical BGR pixels for
all 184 JPEGs tested.

## Vertical dictionary lookups

Run this optional check with the original 1125 × 1600 JPEG and its saved
178-page volume. The page and transcription stay outside the repository.
The benchmark verifies the scan digest and runs fresh CPU OCR in memory.

```bash
python -m benchmarks.cpu.lookup /path/to/0160_B.jpg --saved /path/to/volume.mokuro
```

A caption on reader page 160 (printed page 158) contains three columns of
6, 6 and 5 characters. The saved export has the correct wording and vertical
flag, but one rectangle spans all three columns. The benchmark checks the
wording digest, then simulates Jidoujisho's nearest-line lookup at each
character center. It also checks that the highlight fits one printed
character. The saved export selected 1 of 17 positions correctly and drew
0 of 17 single-character highlights. The revised export passed both checks
at all 17 positions.

A comparison with `400a1b3` on the same CPU and model files preserved the
joined text of all 1,571 blocks across 178 pages. Only this caption's line
breaks and coordinates changed. This check measures one reported layout problem. Synthetic tests in `tests/test_fast_crops.py`
exercise the same lookup geometry without the private scan.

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

## Speech bubble accuracy

Fast mode now keeps small voicing marks at the edge of a vertical column,
reads crowded Japanese columns together when they risk duplicating furigana,
and rejoins a split column when a narrow central stroke spans the break.
It also drops an enclosing detection that repeats the same columns. A group
read in one pass has one exported rectangle and one text entry. No second
recognition pass or vocabulary substitutions are involved.

### Complete pages

We compared fresh CPU runs against `8755dcf`. The first sample uses
[ブラックジャックによろしく by 佐藤秀峰](https://www.densho810.com/free/),
Japanese volume 1. The 40 development pages are PDF pages 7–14 and every
sixth page from 16 through 202. A further 16 pages, every twelfth page from
19 through 199, were held back until the changes were selected. Twelve of
the 56 pages had no scored dialogue. They still count for timing.

We also checked the 11 story pages of David Revoy's
[Pepper&Carrot, episode 39](https://www.peppercarrot.com/ja/webcomic/ep39_The-Tavern.html),
Japanese translation by guruguru. This separate check covers horizontal
Japanese in a colour webcomic. It includes connected bubbles and bold
lettering. We excluded singing, sound effects, text outside bubbles and
punctuation-only reactions.

| Page set | Dialogue regions | Exact before | Exact after |
| --- | ---: | ---: | ---: |
| Volume 1, original 1414 px, development | 144 | 139 | 143 |
| Volume 1, original 1414 px, held out | 82 | 79 | 80 |
| Same volume, 1000 px, development | 144 | 139 | 143 |
| Same volume, 1000 px, held out | 82 | 78 | 79 |
| Same volume, 720 px, development | 144 | 139 | 143 |
| Same volume, 720 px, held out | 82 | 79 | 80 |
| Colour webcomic, original 1200 px, horizontal | 53 | 43 | 43 |

The smaller JPEGs reuse the same 226 references. Each width gained five
exact readings and lost none. At original size, fixes included ムタ → ムダ,
reading 斉藤 without inserting its pronunciation, and removing an entire
repeated sentence on held-out page 139. The three remaining errors include
reading 瘤 as 溜 and two long vowel marks. A long dash can be ambiguous.
Horizontal dialogue still has row merging and reading order errors.

The [scorer](bubbles.py) checks the entire wording in export order using
line centres inside the annotated rectangles. A missed region scores as
empty. Extra lines inside a region count against it. Text outside the
rectangles does not affect the score. Connected lobes can form one dialogue
region. [Normalization](review.py) ignores punctuation and whitespace,
normalizes character width and treats wavy prolongation marks as long vowels.
It preserves small kana and voicing marks. References were visually
transcribed by AI and have no independent human verification. The two CSVs
store only page numbers, rectangles and SHA-256 digests of the normalized
words. They allow reproducible exact scores without publishing page images
or transcripts. Two titles cannot establish accuracy across all manga.

### Dialogue crops from other pages

The `dialogue` split uses all 538 general-rated dialogue crops from the
135 remaining page IDs in the pinned [JMangaBench Read](https://github.com/muscgab/JMangaBench_Read)
sample pool that have dialogue. It excludes every page used in the 1,440
earlier selections across both datasets. Multiple replies on a page count
separately. We used these crops only for evaluation. There are 514 vertical,
15 horizontal and 9 square crops. Published references vary in review status.
Only 80 have the dataset's gold flag.

| Dialogue sample | Exact before | Exact after | Character edits before | Character edits after |
| --- | ---: | ---: | ---: | ---: |
| Printed, 435 | 385 | 391 | 171 | 148 |
| Non-printed, 103 | 48 | 47 | 177 | 178 |
| All, 5,549 normalized characters | 433 | 438 | 348 (6.27%) | 326 (5.87%) |
| Including punctuation, 6,421 characters | 353 | 358 | 618 (9.62%) | 591 (9.20%) |

Seven readings improved by edit distance and one got worse. Handwritten
ごめん became ごめめ on `11306597_3`. On the 80 gold crops, exact matches
stayed at 42 and edits fell from 118 to 116. These are custom sheet tests
using the procedure below, outside the official benchmark protocol.

### Reproduce the dialogue checks

Install `pymupdf` for PDF extraction. Download and unpack the
[volume 1 Japanese PDF](https://www.densho810.com/free/dl/001bj.zip).
Run in Bash from the candidate checkout, with the fast dependencies available
in both checkouts. Use a fresh work directory per width. Adding `--width 720`
or `--width 1000` to the preparation step uses area downsampling and JPEG
quality 85.

```bash
work=$(mktemp -d)
python -m benchmarks.cpu.bubbles --pdf /path/to/001bj.pdf --prepare "$work/pages"
flags=(--fast --force_cpu --region_masks --no_cache --disable_confirmation)
compare_pages() {
    cp -R "$work/pages" "$work/before"
    (cd /path/to/8755dcf && python -m mokuro "$work/before" "${flags[@]}") &&
    python -m mokuro "$work/pages" "${flags[@]}" &&
    python -m benchmarks.cpu.bubbles --compare "$work/before.mokuro" "$work/pages.mokuro" "$@"
}
compare_pages
```

For the horizontal check, keep the function and flags above. Download
the original Japanese web JPEGs and verify the combined checksum.

```bash
work=$(mktemp -d)
mkdir "$work/pages"
url=https://www.peppercarrot.com/0_sources/ep39_The-Tavern/low-res/ja_Pepper-and-Carrot_by-David-Revoy_E39P
for n in {01..11}; do
    curl -fLsS "$url$n.jpg" -o "$work/pages/$n.jpg" || break
done
digest=a7dd1a1f4a60c069504bd1fcda2179066648eb75ec664fdfaaadd9ad097bb4d1
[[ $(cat "$work/pages"/*.jpg | sha256sum) == "$digest  -" ]] && compare_pages --horizontal
```

For the 538 crops, follow the [external check](#external-manga-check) with
`--split dialogue` on both calls to `benchmarks.cpu.manga` and use `8755dcf`
as the baseline. The final sheet contains ten labelled cells.

### End-to-end CPU speed

Three alternating pairs on nine Xeon Platinum 8573C vCPUs with ONNX
Runtime 1.32.0 included startup, fresh recognition and all exports. Model
weights and derived graphs were cached. Times below are median wall seconds
per page. The ranges overlap, so small speed differences are inconclusive.

| Input | Before | After |
| --- | ---: | ---: |
| Volume 1, 56 original pages | 0.393 | 0.365 |
| Bundled JPEG, WebP and AVIF, 18 files | 0.605 | 0.570 |
| Colour comic, 11 story pages | 0.937 | 0.882 |

Only the sampled manga volume averaged under half a second per page.
Different layouts can change the number of text regions per page.

## External manga check

We sampled 960 [JMangaBench Read](https://huggingface.co/datasets/muscgab/JMangaBench_Read)
and 480 [JMangaBench Hard](https://huggingface.co/datasets/muscgab/JMangaBench_Hard)
crops. [The script](manga.py) pins the revisions, filters for rating `g` and
uses each page ID at most once across both sources. The first 288 examples
(`dev`) and the next 576 (`test`) informed the changes. In particular, tilted
columns can overlap in a rectangular projection, so the detector now checks
the actual polygons. We reserved the final 576 (`confirm`) for evaluation.

We placed 16 crops on each 1024 × 1024 white sheet and ran the full fast CLI.
Each line goes to the cell containing its center. We concatenate lines in
export order, counting missing and repeated text in the edit distance. The
artificial spacing and backgrounds differ from real pages. We use the
published labels, which include transcriptions without human review. These
figures measure this pipeline outside the official JMangaBench protocol.

| Held-out set | Scored crops | Characters | Exact at `f647d37` | Exact now | Character error before | Character error now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Read | 384 | 3,902 | 279 | 287 | 11.20% | 10.33% |
| Hard | 191 | 634 | 50 | 58 | 60.41% | 55.52% |
| Combined | 575 | 4,536 | 329 | 345 | 18.08% | 16.64% |

The [sample review normalization](review.py) leaves one punctuation-only
reference empty. Of the remaining 575, 22 improved and six got worse.
For example, the detector recovered ガチャ and stopped repeating いっただきま〜,
but ココア lost a コ. On Hard, 95 scored cells still had no normalized
output, including 66 of the 103 sound effects. Counting punctuation too,
with NFKC normalization and whitespace removed, errors
fell from 1,086 to 1,010 in 5,296 characters across all 576 crops.

Separate full-page spot checks showed 元ノうたち changing to 元ノラたち
on [a manga demo page](https://kha-white.github.io/manga-demo/UchiNoNyan%27sDiary/003a.jpg)
and 会講を始めます！ changing to 会議を始めます！ on
[a Koharu fixture](https://github.com/mayocream/koharu/blob/HEAD/crates/koharu-ml/benches/fixtures/object_detection/1.jpg).
The second page also gained a previously missed アヤネ.

We timed five pairs on nine Xeon Platinum 8573C vCPUs with
ONNX Runtime 1.32.0. Weights and derived models were cached. Every run
included startup, fresh OCR and JSON, HTML and .mokuro export.

| Seconds per file | Median at `f647d37` | Median now | Mean before | Mean now |
| --- | ---: | ---: | ---: | ---: |
| 36 held-out sheets | 0.582 | 0.557 | 0.590 | 0.600 |
| Six bundled pages in JPEG, WebP and AVIF, 18 files | 0.608 | 0.553 | 0.596 | 0.581 |

The final two pairs were slower for both versions. The ranges overlap and
the sheet mean rose by 1.7%, so a small slowdown is possible. All runs of
each version gave identical pages. The changes reuse the detector outputs
and run recognition once per crop. The number of crops can change.

To repeat the accuracy check, install the fast dependencies in both checkouts
and `huggingface_hub` for downloading the data. Run from the candidate checkout.
Use the same `--split` for both script calls if changing the default `confirm`.

```bash
work=$(mktemp -d)
python -m benchmarks.cpu.manga --root "$work/data" --download --prepare "$work/pages"
cp -R "$work/pages" "$work/before"
flags=(--fast --force_cpu --region_masks --no_cache --disable_confirmation)
(cd /path/to/f647d37 && python -m mokuro "$work/before" "${flags[@]}")
python -m mokuro "$work/pages" "${flags[@]}"
python -m benchmarks.cpu.manga --root "$work/data" --compare "$work/before.mokuro" "$work/pages.mokuro"
```

## Fast recognition accuracy

At `f647d37`, fast mode began using the source image to recover missing strokes at the
edges of detected lines. It can isolate white glyphs inside black disks,
remove a connected speech bubble border, and recover clipped characters
from adjacent columns or a short continuation of the segmentation mask.
The detector still supplies the exported line coordinates. These changes
affect only the pixels passed to recognition. They add no second OCR pass
and use no dictionary or text replacements.

| Image | Earlier fast reading | Updated reading | What changed |
| --- | --- | --- | --- |
| 000b.jpg | ２０２０ | ダイアリー | Isolated the row of disks and inverted it |
| 001a.jpg | ツドの下なら | ベッドの下なら | Recovered ink above the column |
| 001a.jpg | すごいのハッ | すごいのハッケン！！ | Followed the mask past the end of a tilted line |
| 002a.jpg | ふってか | ってか | Removed a connected border stroke |
| 002a.jpg | おてかけ？ | おでかけ？ | Included the dakuten at the right edge |

For long vertical captions the splitter first looks for a white gap across
the full width of the crop, with ink on both sides. If any split lacks
such a gap, it refines the usual mask. This avoided a full-page mask on
`000b.jpg`. The first crop also excludes an isolated cluster of filled
dots that the recognizer interpreted as an extra 猫.

To repeat the comparison, prepare the models in both checkouts and run
this command from the updated checkout.

```bash
python benchmarks/ocr.py /path/to/4e1defbc --force-cpu --both-region-masks --runs 5 --review-sample
```

The review uses [visual corrections](review.py) to the existing JPEG test
fixture. It requires matching detections and fails if the character edit
distance increases on any scored line. Without `--review-sample`, comparing
two fast checkouts still requires identical output. The reference,
[normalization and limitations](../../README.md#reading-accuracy-on-the-sample-pages)
apply only to these six pages, which also informed the crop adjustments.
At `8755dcf`, twelve of the 13 incorrect readings matched. The later
speech bubble changes fixed the final kana, bringing the sample to 121 of
121 matching lines. Punctuation can still differ, including a missing ellipsis
after ネズミ算式.

### Timing the crop adjustments

We alternated five pairs of fresh CLI processes against `4e1defbc` on a
shared nine-vCPU Xeon Platinum 8573C with ONNX Runtime 1.32.0. Both used
`--fast --force_cpu --region_masks --no_cache`, prepared model files and
the same page order. Timings include startup, OCR, page JSON, .mokuro
and HTML export. The 18 files are JPEG, WebP and AVIF versions of the
same six pages. All 375 lines kept their detection geometry.

| Volume | Previous total seconds | Updated total seconds | Median seconds per page |
| --- | --- | --- | --- |
| Six JPEGs | 4.556, 3.903, 4.207, 4.323, 4.517 | 4.133, 3.917, 4.257, 4.092, 4.470 | 0.721 → 0.689 |
| 18 files | 9.713, 9.961, 9.634, 11.078, 9.289 | 9.662, 9.101, 9.615, 9.284, 9.196 | 0.540 → 0.516 |

Median CPU time went from 22.06 to 20.90 seconds on the JPEGs
and from 69.19 to 63.26 seconds on the larger volume. The final
CLI overlaps detector checksum verification with importing NumPy and
OpenCV. Both graphs still wait for verification. The timing ranges
overlap, so small differences can vary with host load.

## Compact detector

The verified 1024 px model contains convolution filters whose coefficients
are all exactly zero. Some still have a subnormal FP32 bias. The CPU detector
already sets `session.set_denormal_as_zero`, so these channels produce zero.
One 512-channel layer alone has 473 such filters. The converter keeps 48
channels there, including nine inactive ones to suit the runtime's vectorized
kernels. It keeps every filter with a nonzero coefficient or normal bias.

The conversion follows the same channel order through activations, residual
connections, concatenations and upsampling. It checks both graphs before
publishing them together under `.regions-v2`. The two files total 35.3 MB,
down from 94.6 MB. The source download, detector thresholds, OCR model,
input resolution and patch budget are unchanged.

### Complete CLI timings

We alternated three pairs of fresh processes against `7f964cb5` on a shared
nine-vCPU Xeon Platinum 8573C. Both checkouts used ONNX Runtime 1.32.0 and
prepared models. The clock includes startup, image decoding, detection,
recognition, page JSON, .mokuro and HTML export. Every run used
`--fast --force_cpu --region_masks --no_cache`.

| Volume | Previous elapsed seconds | New elapsed seconds | Median seconds per page | Time saved |
| --- | --- | --- | --- | ---: |
| Six JPEGs | 7.716, 7.733, 9.433 | 5.561, 5.573, 4.987 | 1.289 → 0.927 | 28% |
| 18 files | 19.180, 17.019, 16.248 | 12.127, 11.553, 11.219 | 0.946 → 0.642 | 32% |

On 18 files, median total CPU time fell from 102.7 to 77.6 seconds. Peak
resident memory ranged from 2,707 to 2,863 MiB in the new version. The
fastest of these three runs took 0.623 seconds per page. The shared
host's load and the number of lines on each page matter.

### Separating the effects

Keeping the previous six page and four crop workers, the compact graph
alone reduced the median from 0.965 to 0.723 seconds per page in a separate
three-pair test on the 18 files. Peak memory ranged from 2,350 to 2,682 MiB.

Eight page and six crop workers finished in 11.201, 11.941 and 11.790
seconds in tuning runs on that volume. Peak memory reached 3,183 MiB.
Mokuro now uses these limits above eight logical CPUs. On eight logical
CPUs it keeps the smaller pool. Worker limits are heuristics based on the
nine-vCPU test host. Further limits on concurrent detector calls and replacing
transposed convolutions with convolution and pixel shuffle gave inconsistent
gains.

### Accuracy checks

The 18 input files are JPEG, WebP and AVIF encodings of six pages. We also
checked eight derived inputs, including a blank image, cropped panels and
two page spreads. All 529 crops after long-line splitting were identical
pixel for pixel, in order, and the page geometry matched the previous
region detector. The CLI reproduced all 375 lines and their coordinates.
On the six JPEGs, box predictions were bit-identical.
Different convolution shapes changed some line probabilities by up to
0.0000024. No pixels crossed the 0.3 threshold in that comparison.

These are regression checks on a small sample. Near-threshold predictions
on other pages or CPUs can differ. See the [panel review](../../README.md#reading-accuracy-on-the-sample-pages)
for the existing fast recognizer's errors.

To repeat the historical comparison, use a checkout of `7f964cb5` with its submodule
initialized. Run from `4e1defbc` after preparing both models.

```bash
python benchmarks/ocr.py /path/to/7f964cb5 --force-cpu --both-region-masks --runs 3
volume=$(mktemp -d)
for format in test0 test1_webp test4_avif; do
    cp -R "tests/data/input/$format/vol1" "$volume/$format"
done
python benchmarks/ocr.py /path/to/7f964cb5 --force-cpu --both-region-masks --runs 3 --volume "$volume"
```

## Recognizer matrices

The v2 recognizer cache uses smaller matrix products in all six gated
encoder layers. Each pair of 1,536-column outputs is processed in four
groups of 384 columns. Each group uses the original sigmoid, multiplication
order and quantization parameters. The next layer receives the concatenated
8-bit results in the original order. This reduces the size of the temporary
floating-point arrays without splitting any dot products.

Eleven decoder projections also use separate constant matrices for each
output group. This removes 25 runtime slices. Each column keeps its original
scale and zero point. The conversion is limited to the two checksum-pinned
model files. It leaves v1 intact. The optional exporter writes the new graph
to a temporary file before replacing the cache entry.

To compare with an earlier cache, run the following command using its path.
It packs crops from the six bundled JPEGs once, warms both sessions, checks
every output ID and times six alternating pairs. Inference uses the same
shared crop worker count for each version.

```bash
python -m benchmarks.cpu.recognition --baseline-graph /path/to/previous-graph.onnx
```

On a Ryzen AI MAX+ 395 with ONNX Runtime 1.32.0 and six crop workers,
the median inference time for the 126 bundled crops fell from 0.682 s
to 0.633 s. All 8,190 IDs matched. A separate set of 300 prepared crops
from a full volume took 1.588 s with v1 and 1.504 s with v2, measured
as the median of five alternating pairs.

On the same machine, the following three alternating pairs compared
the default CLI at `c3892b2` with v2 on that full volume. Each
process used a prepared graph, ran fresh OCR on the same 178 JPEGs and
exported JSON, .mokuro and HTML. One earlier pair overlapped a separate
verification job and is excluded.

| Metric | v1 | v2 |
| --- | ---: | ---: |
| Elapsed seconds in run order | 21.42, 20.96, 21.27 | 20.34, 20.25, 20.32 |
| Median elapsed seconds | 21.27 | 20.32 |
| Median CPU seconds | 183.14 | 175.91 |

The signed-weight model produced identical page records on all 178 pages.
A separate check compared the 65 output IDs per crop before decoding. All
199,355 IDs matched on 3,067 crops. The unsigned-weight variant is covered
by synthetic graph tests. These results depend on CPU and document layout.
The shorter six-page CLI comparison did not show a speedup. Median fresh
time over three pairs rose from 1.664 s to 1.717 s, including startup.
All 125 lines and their coordinates matched.

## Parallel recognition

At `7f964cb5`, the CPU path began using a shared pool of up to four recognition workers.
Each worker resizes one grayscale crop and creates all three model channels
using a table of float32 normalization values. Each crop has its own inputs.
Workers can finish in any order. The caller collects their predictions in
crop order before joining long lines.

The optional ONNX export moves twelve splits out of the encoder. It divides
the constant matrices by output column, along with their per-channel scales
and zero points. This avoids copying large intermediate arrays on every crop.
It retains all input features, the original attention calculation and the
324-patch budget. Only the pinned exports can be converted. The first
conversion took about 0.9 s and created a 31 MB cache file on the test host.

At this revision, with region masks and at least eight logical CPUs, up to
six pages shared the detector and recognition pool. Each page uses one detector thread.
The CLI also defaults OpenCV to a single thread for this mode, respecting
`OPENCV_FOR_THREADS_NUM`. A batch size below four keeps the smaller pipeline.

### Complete command

Each timing includes startup, image decoding, detection, OCR, writing page
JSON and exporting both the .mokuro and HTML files. Models and converted
graphs were present before timing. Each fresh process used `--no_cache`,
`--fast --force_cpu --region_masks` and the default batch size. The host
had nine shared Xeon Platinum 8573C vCPUs and ONNX Runtime 1.32.0.

| Input and revision | Elapsed seconds | Median seconds per page |
| --- | --- | ---: |
| Six JPEGs, previous fast mode (`c3fc7638`) | 9.005, 10.755, 11.229 | 1.79 |
| Six JPEGs, `7f964cb5` | 7.816, 7.603, 6.499, 7.247 | 1.24 |
| 18 files, previous fast mode (`c3fc7638`) | 21.395, 26.301, 34.701 | 1.46 |
| 18 files, `7f964cb5` | 16.790, 16.095, 17.370, 17.745, 17.021 | 0.95 |

The 18-file case was a single volume containing JPEG, WebP and AVIF
versions of the same six pages. Peak resident memory for the new version
ranged from 2,536 to 2,982 MiB on that volume, compared with about 1 GiB
before. Median total CPU time went from 82.9 to 100.0 CPU seconds. Running more
work concurrently saved wall time at the cost of more CPU time and RAM.
The table includes the repeats after the progress display change. Results
vary with CPU load, page layout and text density.

All 125 lines per format, coordinates and other page data matched the
previous fast mode. This checks regressions on six distinct pages. It
does not establish the accuracy of the original readings.

### Reproducing the checks

Run these commands from the fork root with the fast dependencies installed.
Use a checkout of `c3fc7638` with its detector submodule for the baseline.

```bash
python -m pip install 'onnx>=1.16'
python -m benchmarks.cpu.recognition
python benchmarks/ocr.py /path/to/c3fc7638 --both-region-masks --force-cpu --runs 3
volume=$(mktemp -d)
for format in test0 test1_webp test4_avif; do
    cp -R "tests/data/input/$format/vol1" "$volume/$format"
done
python benchmarks/ocr.py /path/to/c3fc7638 --both-region-masks --force-cpu --runs 3 --volume "$volume"
```

The recognition check compares all five model inputs and the 65 output IDs
for every crop, including positions after the first end-of-text token. All
126 crop inputs and 8,190 IDs matched. Eight additional layouts derived from
these pages also matched on 149 crops and 9,685 IDs. Median preprocessing
time over five trials on the original crops fell from 0.391 to 0.110 s.
A fused attention experiment changed two readings on these crops, so
the current path keeps the original attention operations.
Splitting the feed-forward layer into smaller groups of image patches also
took longer in a separate trial.

## Region masks

The 1024 px fast CPU detector now uses region masks by default.
Use `--fast --force_cpu --region_masks=False` to run the dense detector.

The original CPU export computes three outputs on every page. Mokuro needs
the text boxes and line probabilities immediately. It consults the
segmentation mask only for unassigned lines, boxes without lines and long
lines that need splitting.

The new path separates the mask head at four shared feature maps. The
detector still sees the entire padded 1024 px page. When grouping asks for
a mask slice, Mokuro evaluates the head on the corresponding features with
64 extra pixels of context on each available side. It converts the output
to the original page coordinate system before testing the mask score.
Near the acceptance threshold it repeats the decision with a full mask.
When many requests accumulate, it switches to a single full mask for the
remaining queries. Long lines use two overlapping sections joined before
resizing and refinement, unless a full mask is already available.

The first run splits the checksum-verified export in the local model cache.
The initial implementation used about 95 MB for the pair of models. The
[compact version](#compact-detector) uses 35 MB. No additional weights are fetched.
For a direct comparison, use the same Python environment for both revisions.

```bash
python -m pip install 'onnx>=1.16'
python -m benchmarks.cpu.detectors regions --check-crops
python benchmarks/ocr.py /path/to/aafa54f0 --force-cpu --both-fast --region-masks --runs 5
```

On a shared nine-vCPU Xeon Platinum 8573C, two runs of warmed detection and
grouping gave these per-page times in seconds on the six JPEG pages.

| Run | Original mean | Region mean | Original median | Region median |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.521 | 0.725 | 1.379 | 0.679 |
| 2 | 1.292 | 0.674 | 1.256 | 0.657 |

With the test suite running concurrently, the means rose to 2.082 s and
1.292 s respectively. The detector benchmark excludes
image decoding, long-line splitting, recognition and export. The optional
`--check-crops` pass compares the size, order and pixels of every crop
after long-line splitting outside the timed section. Add
`--volume /path/to/images` to try it on another volume. The CLI
benchmark includes all of these and checks page output against the
previous version in fresh processes.

Before the parallel recognition changes, five alternating pairs with the
model files already cached gave these fresh OCR times in seconds on the
bundled JPEG pages.

| Pair | Original ONNX detector | Region masks |
| --- | ---: | ---: |
| 1 | 15.768 | 12.529 |
| 2 | 12.414 | 11.022 |
| 3 | 10.656 | 10.959 |
| 4 | 11.390 | 11.634 |
| 5 | 11.352 | 10.060 |
| Median | 11.390 | 11.022 |

The median fell from 1.90 to 1.84 s per page, with two slower pairs.
Running three volumes in a single process (18 files total) gave mixed
results as well. The original took 39.877 s and region masks took 30.349 s.
In reverse order, region masks took 34.622 s and the original took 29.534 s.
Recognition overlaps detection, so the stage timings cannot be added.
The [newer measurements](#parallel-recognition) include the additional
recognition and scheduling changes.

The three volumes contain the same six pages in JPEG, WebP and AVIF.
For each format, all 125 lines, coordinates and other page data matched
the previous fast mode, as did the HTML bytes. All 126 JPEG crops were
pixel-identical, including both halves of a split line. Eight more layouts
derived from those pages yielded 149 pixel-identical crops. These comparisons
test for regressions on a small sample. They do not measure accuracy
against independently transcribed manga.

Trimming even 128 pixels from the padded input changed coordinates on one
page, so the input size stayed fixed. An earlier prototype always generated
one dense mask when splitting long lines and took 13.856 s at the median
against 11.344 s for the baseline. The final implementation splits that
work into overlapping sections and disables ONNX Runtime memory pattern
caching for the variable-size mask head.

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
and orientation. Add `--check-crops` to verify the resulting OCR inputs too.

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
