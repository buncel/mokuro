"""Time the complete Mokuro CLI on identical, isolated copies of a volume."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def measure(checkout, directory, options, cached):
    output = directory.with_suffix(".mokuro")
    command = [sys.executable, "-m", "mokuro", str(directory), "--disable_confirmation", *options]
    if cached:
        directory.with_suffix(".html").unlink()
    else:
        command.append("--no_cache")
    start = perf_counter()
    subprocess.run(command, cwd=checkout, check=True)
    elapsed = perf_counter() - start
    # The CLI logs volume errors and may still exit successfully.
    pages = json.loads(output.read_text(encoding="utf-8"))["pages"]
    if not pages or not directory.with_suffix(".html").is_file() or not any(p["blocks"] for p in pages):
        raise RuntimeError(f"No complete OCR and HTML output from {checkout}")
    return elapsed, pages


def split_output(pages):
    lines = []
    for page in pages:
        page.pop("ocr_model", None)
        for block in page["blocks"]:
            text = block.pop("lines")
            if len(text) != len(block["lines_coords"]):
                raise RuntimeError("Missing or extra lines")
            lines.extend(text)
    return pages, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Checkout of the original fork with its detector submodule")
    parser.add_argument("--volume", type=Path, default=ROOT / "tests/data/input/test0/vol1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--force-cpu", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast", action="store_true", help="Compare the optional CPU recognizer with the original")
    modes.add_argument("--both-fast", action="store_true", help="Use --fast on both checkouts")
    parser.add_argument(
        "--review-sample",
        action="store_true",
        help="Compare wording against the reviewed JPEGs and fail on any line with more character errors",
    )
    modes.add_argument("--model", help="Hugging Face model ID or absolute path to the model")
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument("--region-masks", action="store_true", help="Use region masks on the fast candidate only")
    masks.add_argument("--both-region-masks", action="store_true", help="Use --fast --region_masks on both checkouts")
    args = parser.parse_args()
    if args.both_region_masks:
        if args.fast or args.model:
            parser.error("--both-region-masks cannot be combined with --fast or --model")
        args.both_fast = True
    if args.region_masks and not (args.both_fast or args.fast):
        parser.error("--region-masks requires --both-fast or --fast")
    if args.review_sample and not args.both_fast:
        parser.error("--review-sample requires --both-fast or --both-region-masks")
    if args.runs < 1:
        parser.error("--runs must be positive")
    options = ["--force_cpu"] if args.force_cpu else []
    if args.model:
        options.append(f"--pretrained_model_name_or_path={args.model}")

    checkouts = {"baseline": args.baseline.resolve(), "candidate": ROOT}
    timings = {"fresh": {key: [] for key in checkouts}, "cached": {key: [] for key in checkouts}}
    outputs = {}
    for run in range(args.runs):
        order = list(checkouts) if run % 2 == 0 else list(reversed(checkouts))
        for name in order:
            with tempfile.TemporaryDirectory() as work:
                volume = Path(work) / "volume"
                shutil.copytree(args.volume, volume)
                # Pin the compared modes even when optional packages change
                # the defaults. Older checkouts predate one or both options.
                flags = options.copy()
                package = checkouts[name] / "mokuro"
                fast = args.both_fast or (args.fast and name == "candidate")
                if fast:
                    flags.append("--fast")
                    if args.both_region_masks or (name == "candidate" and args.region_masks):
                        flags.append("--region_masks")
                    elif (package / "region_mask.py").is_file():
                        flags.append("--region_masks=False")
                elif (package / "fast_ocr.py").is_file():
                    flags.append("--fast=False")
                for mode in timings:
                    elapsed, pages = measure(checkouts[name], volume, flags, cached=mode == "cached")
                    print(f"{name} {mode} run {run + 1}: {elapsed:.3f}s", flush=True)
                    if pages != outputs.setdefault(name, pages):
                        raise RuntimeError(f"{name} {mode} is inconsistent with its first run")
                    timings[mode][name].append(elapsed)

    if args.both_fast and not args.review_sample and outputs["baseline"] != outputs["candidate"]:
        raise RuntimeError("Fast page data changed")
    geometry, original = split_output(outputs["baseline"])
    new_geometry, updated = split_output(outputs["candidate"])
    if geometry != new_geometry:
        raise RuntimeError("Page order, detection or geometry changed")
    changed = sum(a != b for a, b in zip(original, updated, strict=True))
    print(f"Identical geometry on {len(geometry)} pages, {changed}/{len(original)} lines differ")
    if args.review_sample:
        if __package__:
            from .cpu.review import review
        else:
            from cpu.review import review

        review(geometry, original, updated)
    elif changed and not args.fast:
        raise RuntimeError("Standard recognition output changed")
    for mode, times in timings.items():
        before, after = median(times["baseline"]), median(times["candidate"])
        print(f"{mode} median: {before:.3f}s -> {after:.3f}s ({before / after:.2f}x)")


if __name__ == "__main__":
    main()
