# mokuro

Read Japanese manga with selectable text inside a browser.

**See demo: https://kha-white.github.io/manga-demo**

https://user-images.githubusercontent.com/22717958/164993274-3e8d1650-9be3-457d-84cb-f92f9598cd5a.mp4

<sup>Demo contains excerpt from [Manga109-s dataset](http://www.manga109.org/en/download_s.html). うちの猫’ず日記 © がぁさん</sup>

mokuro is aimed towards Japanese learners, who want to read manga in Japanese with a pop-up dictionary like [Yomitan](https://github.com/themoeway/yomitan).
It works like this:
1. Perform text detection and OCR for each page.
2. After processing a whole volume, generate a .mokuro file, which contains OCR results and metadata. All processing is done offline (before reading).
3. Load the .mokuro file together with manga images in [web reader](https://reader.mokuro.app/), which serves both as a manga reader and a catalog for processed series and volumes.

Alternatively, you can still use the old method from mokuro 0.1.*:
Instead of a .mokuro file, generate an HTML file, which you can open in a browser.
You can transfer the resulting HTML file together with manga images to another device (e.g. your mobile phone) and read there.
This method is still supported for backward compatibility, but it is recommended to use the new .mokuro format and the web reader.
For details, see [Legacy HTML vs. new .mokuro format](#legacy-html-vs-new-mokuro-format).

mokuro uses [comic-text-detector](https://github.com/dmMaze/comic-text-detector) for text detection
and [manga-ocr](https://github.com/kha-white/manga-ocr) for OCR.

Try running on your manga in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kha-white/mokuro/blob/master/notebooks/mokuro_demo.ipynb)

See also:
- [mokuro-reader](https://github.com/Gnathonic/mokuro-reader), a web reader for mokuro, developed now by Gnathonic and formerly by ZXY101
- [Mokuro2Pdf](https://github.com/Kartoffel0/Mokuro2Pdf), cli Ruby script to generate pdf files with selectable text from Mokuro's html overlay
- [Xelieu's guide](https://lazyguidejp.github.io/jp-lazy-guide/setupMangaOnPC/), a comprehensive guide on setting up a reading and mining workflow with manga-ocr/mokuro (and many other useful tips)

# Installation

You need Python 3.10 or newer. Please note, that the newest Python release might not be supported due to a PyTorch dependency, 
which often breaks with new Python releases and needs some time to catch up.
Refer to [PyTorch website](https://pytorch.org/get-started/locally/) for a list of supported Python versions.

Some users have reported problems with Python installed from Microsoft Store. If you see an error:
`ImportError: DLL load failed while importing fugashi: The specified module could not be found.`,
try installing Python from the [official site](https://www.python.org/downloads).

If you want to run with GPU, install PyTorch as described [here](https://pytorch.org/get-started/locally/#start-locally),
otherwise this step can be skipped.

To install this fork with its pinned text detector, run these commands from the checkout.

```bash
git submodule sync --recursive
git submodule update --init --recursive
python -m pip install -e .
```

For faster noncommercial CPU recognition, also install
[`requirements-fast.txt`](#fast-cpu-recognition). The `mokuro` package on
PyPI installs the upstream release.

# Usage

## Run on one volume

```bash
mokuro /path/to/manga/vol1
```

This will generate `/path/to/manga/vol1.html` file, which you can open in a browser.

If your path contains spaces, enclose it in double quotes, like this:

```bash
mokuro "/path/to/manga/volume 1"
```

## Run on multiple volumes

```bash
mokuro /path/to/manga/vol1 /path/to/manga/vol2 /path/to/manga/vol3
```

For each volume, a separate HTML file will be generated.

## Run on a directory containing multiple volumes

If your directory structure looks somewhat like this:
```
manga_title/
├─vol1/
├─vol2/
├─vol3/
└─vol4/
```

You can process all volumes by running:

```bash
mokuro --parent_dir manga_title/
```

## OCR performance

Mokuro groups text crops of similar shape on each page. Standard Manga OCR
uses batches of 4 on CPU, 32 on CUDA and ROCm, and 8 on MPS. With the
optional fast dependencies installed, CPU runs default to batches of 16
and the distilled recognizer described below. On a CUDA or ROCm out-of-memory
error, Mokuro halves the batch and retries the unfinished crops. Use
`--batch_size=1` for the original one-crop-at-a-time recognition path.

The CLI defaults to at most three OpenMP threads to reduce contention in the
decoder. It respects an existing `OMP_NUM_THREADS` or `MKL_NUM_THREADS` setting.
The Python API leaves thread settings to the caller. Fully cached runs skip
loading the detector and OCR libraries. Within one run, the .mokuro and
legacy HTML exports share a single image scan and the same page data.
The next run reads the cache again to pick up hand edits.

### Fast CPU recognition

Installing `requirements-fast.txt` enables automatic CPU use of
[manga-ocr-nar-small-distil](https://huggingface.co/muscgab/manga-ocr-nar-small-distil)
by muscgab. **For noncommercial use only.** The weights are licensed
[CC BY-NC-SA 4.0](https://huggingface.co/muscgab/manga-ocr-nar-small-distil/blob/main/LICENSE_MODEL).
The model reads up to 65 characters per crop in one pass on CPU. Text can differ,
especially on sound effects, long lines and stylized lettering. The detector
still uses the usual device selection. Install the optional backend from the
fork checkout and run it on a new volume.

```bash
python -m pip install -r requirements-fast.txt
mokuro /path/to/volume
```

The CLI and Python API choose this recognizer on CPU when installed.
Use `--fast=False` (`fast=False` in Python) to keep standard Manga OCR.
Standard Manga OCR is also the default for CUDA, ROCm, MPS, custom model
paths and installations without the fast dependencies. An explicit `--fast`
requires the optional packages and selects CPU recognition even with a GPU
detector. Use `--force_cpu` to run both stages on CPU.

On Linux with a CUDA build of PyTorch and no NVIDIA driver, the fast CPU
path can skip importing PyTorch for device detection. This saves startup
time on short runs. See the [startup benchmarks](benchmarks/cpu/README.md#startup-and-cached-exports).

At the default 1024 px detector size, fast CPU mode runs both models in ONNX Runtime.
On machines with at least four logical CPUs it detects the next page
while recognizing the current page. Up to four workers share one OCR
model and prepare grayscale crops independently. CPU fast mode submits
up to 16 crops per batch by default. Use `--batch_size=1` to process one
crop at a time. Other detector sizes and GPU detection use PyTorch.

If `onnx` is installed, the parallel recognizer also caches an optimized
copy of the pinned graph (about 31 MB on disk). It processes large encoder
matrices in smaller groups of columns and splits decoder weights once
during conversion. The image size, patch budget and model weights stay
the same. If conversion is unavailable, Mokuro can still use the previous
cache or the original graph. See the [recognizer benchmark](benchmarks/cpu/README.md#recognizer-matrices).

The first run downloads the recognizer and vocabulary. CPU fast mode also
downloads a checksum-verified ONNX export of the detector (95 MB) once.
With `HF_HUB_OFFLINE=1`, it can fall back to the cached PyTorch detector
if the ONNX file is missing. Both modes reuse existing page results to
protect manual corrections. To deliberately replace them with fresh
predictions, add `--no_cache`. Pages recognized with the distilled model include the
model ID in `ocr_model`.

### CPU region masks

Fast CPU recognition uses on-demand region masks by default. The detector
keeps its full 1024 px input and computes a segmentation mask only where
grouping, crop adjustment or splitting needs it. The first run splits the verified
ONNX export into two cached models and removes inactive channels from
convolutions and upsampling layers. The new files use 32 MB of disk space.
Upgrading leaves the older region models intact. Mokuro can still use them
if the exporter is missing or the cache is read-only. If region setup fails,
it falls back to the original detector.

On eight logical CPUs, this detector can process up to six pages at once
with four shared recognition workers. Above eight logical CPUs the limits
rise to eight pages and six workers. Each extra page needs scratch space.
The larger pool used about 3 GB of RAM in our tests. Set `--batch_size=2`
to keep the one-page lookahead and limit recognition to two crops at once.
Use `--region_masks=False` to keep the original dense fast detector.
To measure time spent on detection and recognition for your own pages,
see [CPU profiling](benchmarks/cpu/README.md#cpu-profiling).

At `4e1defbc` on a shared nine-vCPU Xeon, the complete command took a median of **0.64 s
per page** for one 18-file volume and **0.93 s per page** for six JPEGs.
The larger test uses the same six pages in three formats. Model files were
already prepared and each run did fresh OCR. The outputs matched the prior
fast mode on those pages. See the [end-to-end measurements](benchmarks/cpu/README.md#compact-detector)
for timing, memory use and accuracy checks.

### Vertical dictionary lookups

Fast OCR can read crowded Japanese columns together. When the character
positions are clear, Mokuro exports a separate line for each column so a
dictionary tap selects the character under it. See the [lookup benchmark](benchmarks/cpu/README.md#vertical-dictionary-lookups)
for geometry and wording checks. Existing exports retain their saved coordinates
until you reprocess them. Back up any hand edits before using `--no_cache`.

### Comparing two checkouts

Use the same Python environment and locally cached model weights for both
checkouts. From this checkout, run the following command with the path to the
original checkout, including its detector submodule.

```bash
python benchmarks/ocr.py /path/to/original-mokuro --runs 3
```

The benchmark defaults to standard Manga OCR on six bundled pages. Pass `--volume /path/to/images`
to try another image directory or `--force-cpu` to test CPU inference. Each CLI
process runs on a temporary copy. Timings include startup, processing and
writing both .mokuro and HTML output. The benchmark reports fresh and cached
medians separately and fails if page data, text or geometry differ. With
`--fast` it counts lines that differ from standard OCR and still checks the
page order, coordinates and repeatability of each mode. To compare two
versions of fast mode and require identical page data, use
`--both-fast --force-cpu` for dense masks. To compare the default fast CPU pipeline
in both checkouts, use `--both-region-masks --force-cpu`.

On the six bundled pages, three fresh CPU runs of the original fork
(`9f79b128`) took 190.0–255.8 s (median 245.4 s). With `--fast`, three
runs took 17.1–22.6 s (median 22.3 s, **11.0× faster**). All 125 lines
retained the same geometry. At `2833221` the default recognizer reproduced
all the original text in a separate 52.7 s run.

In a separate comparison of CPU fast mode at `3e8dfece` and `fe8b6795`,
five paired runs with alternating checkout order gave these medians.

| Six-page CLI run | Previous fast mode | Updated fast mode | Speedup |
| --- | ---: | ---: | ---: |
| Fresh OCR | 22.003 s | 14.038 s | 1.57× |
| Cached pages | 0.252 s | 0.188 s | 1.34× |

Fresh runs varied from 19.6–22.7 s before and 11.9–17.2 s after. The
page data and HTML also matched the previous fast mode on JPEG, WebP
and AVIF versions of these same six pages (125 lines per format).

See the [CPU experiments](benchmarks/cpu/README.md) for the individual
runs and benchmarks of C++ preprocessing, alternative runtimes and detector
graph changes.

The tests used nine virtual CPUs on a Xeon Platinum 8573C, PyTorch 2.9.1,
Transformers 4.57.6, Manga OCR 0.1.16 and ONNX Runtime 1.32.0. Weights were
already downloaded. Other hardware and page layouts may give different results.

### Reading accuracy on the sample pages

Fast mode adjusts the pixels sent to recognition for clipped columns,
bubble borders and white letters inside dark circles. The ONNX detector
can merge duplicate regions, keep furigana with its base text and recover
isolated lettering. These changes can affect line coordinates and counts.
The recognizer runs once per crop. Cached pages keep their
existing text. To try the changes, use a fresh copy of a volume or add
`--no_cache` if you are willing to replace the saved OCR and any manual edits.

An AI visual review compared readings with the printed Japanese on the six
bundled JPEG pages. It scored 121 detected lines containing words or digits, excluding three
punctuation-only regions and one false detection. The comparison ignored
punctuation, normalized character width and treated wavy prolongation marks as
long vowels. Kana size and voicing counted.

| Matches to the panel wording | Original | Fast at `4e1defbc` | Fast at `8755dcf` | Fast now |
| --- | ---: | ---: | ---: | ---: |
| Speech and thought bubbles | 48/50 | 48/50 | 49/50 | 50/50 |
| Other detected text | 52/71 | 60/71 | 71/71 | 71/71 |
| Character error rate | 39/604 (6.5%) | 27/604 (4.5%) | 1/604 (0.17%) | 0/604 |

The same six pages guided the adjustments. This is a regression check on
those pages, with no independent human verification. It does not measure
undetected text or predict accuracy on other books. The last kana size mismatch
changed from `奴だなぁ` to the printed `奴だなあ`.
See the [examples, timings and review command](benchmarks/cpu/README.md#fast-recognition-accuracy).

The [speech bubble benchmark](benchmarks/cpu/README.md#speech-bubble-accuracy)
checks complete dialogue on 56 manga pages, 11 colour comic pages and a
separate set of 538 dialogue crops. Compared with `8755dcf`, exact wording
rose from 218 to 223 of 226 regions on the original manga pages. On the
16 pages held back from tuning, 79 of 82 became 80 of 82. Horizontal
dialogue in the colour comic stayed at 43 of 53. Printed dialogue improved
on the crops, while one handwritten reading got worse.

An earlier check used 1,440 labeled crops from different manga pages. On the 576
held back for the final comparison, the normalized character error rate
fell from 18.08% to 16.64%. Six readings got worse. The [external manga
check](benchmarks/cpu/README.md#external-manga-check) covers the data split,
limitations of testing on sheets of crops, CPU timings and reproduction steps.

## Other options

```
--pretrained_model_name_or_path: Name or path of the manga-ocr model.
--fast: Require distilled recognition. Selected automatically on CPU when installed. Use --fast=False to opt out.
--region_masks: Compute masks on demand (default with the 1024 px fast CPU detector).
--batch_size: Maximum text crops per OCR batch. Set to 1 for single-crop recognition.
--force_cpu: Force the use of CPU even if CUDA is available.
--disable_confirmation: Disable confirmation prompt. If False, the user will be prompted to confirm the list of volumes to be processed.
--disable_ocr: Disable OCR processing. Generate mokuro/HTML files without OCR results.
--ignore_errors: Continue processing volumes even if an error occurs.
--no_cache: Do not use cached OCR results from previous runs (_ocr directories).
--unzip: Extract volumes in zip/cbz format in their original location.
--disable_html: Disable legacy HTML output. If True, acts as if --unzip is True.
--as_one_file: Applies only to legacy HTML. If False, generate separate CSS and JS files instead of embedding them in the HTML file.
--version: Print the version of mokuro and exit.
```

## Legacy HTML vs. new .mokuro format

Before version 0.2.0, mokuro generated a separate HTML file for each processed volume, which caused some usability issues:
- HTML files contained both the OCR results and the whole web reader GUI, so in order to update the GUI, all volumes needed to be updated with a new mokuro version
- images were stored separately and linked in HTML files, so any change in the directory structure could break the links
- transferring the manga to another device required transferring both the HTML files and the images
- there was no unified GUI for a whole catalog containing multiple volumes
- on some mobile devices, some workarounds were needed to open HTML files

Starting from version 0.2.0, a new .mokuro format is introduced, which is generated for each volume and contains only the OCR results and metadata necessary for the web reader GUI.
Web reader is now a separate web app, which can open manga volumes with their associated .mokuro files.

The old HTML format is still generated for backward compatibility, but it will not be developed further, and it is recommended to use the new .mokuro format and the web reader.

# Contact
For any inquiries, please feel free to contact me at kha-white@mail.com

# Acknowledgments

- https://github.com/dmMaze/comic-text-detector
- https://github.com/juvian/Manga-Text-Segmentation
