import os
import sys

from loguru import logger

from mokuro import __version__
from mokuro.utils import imread


def validate_options(batch_size, fast, disable_ocr, pretrained_model_name_or_path, region_masks=False):
    if region_masks and not fast:
        raise ValueError("--region_masks requires --fast")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    if fast and (disable_ocr or pretrained_model_name_or_path != "kha-white/manga-ocr-base"):
        raise ValueError("--fast cannot be combined with --disable_ocr or a custom Manga OCR model")


def _cuda_wheel_without_driver(dist):
    """Only skip the Linux CUDA probe when the driver library is absent."""
    if sys.platform != "linux":
        return False

    libs = dist.locate_file("torch/lib")
    if not (libs / "libtorch_cuda.so").is_file() or (libs / "libtorch_hip.so").is_file():
        return False
    # Leave native NVIDIA devices and WSL to PyTorch even when their
    # driver is outside the dynamic loader's usual search path.
    if os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/dxg"):
        return False

    import ctypes

    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return True
    return False


def _device(force_cpu, fast):
    if force_cpu:
        return "cpu"
    if fast and "torch" not in sys.modules:
        from importlib.metadata import PackageNotFoundError, distribution

        try:
            dist = distribution("torch")
        except PackageNotFoundError:
            return "cpu"
        if dist.version.endswith("+cpu") or _cuda_wheel_without_driver(dist):
            return "cpu"

    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _use_fast(fast, device, model):
    if fast is False or (fast is None and (device != "cpu" or model != "kha-white/manga-ocr-base")):
        return False

    from mokuro.fast_ocr import check_dependencies

    try:
        check_dependencies()
    except ImportError:
        if fast:
            raise  # An explicit request should explain what to install.
        return False
    return True


def _onnx_detector(region_masks=False, *, parallel_pages=False):
    from concurrent.futures import ThreadPoolExecutor

    from mokuro.cache import cache

    # Check the 95 MB detector while importing NumPy and OpenCV on cold
    # starts. Still wait for verification before opening either graph.
    with ThreadPoolExecutor(max_workers=1) as pool:
        detector = pool.submit(lambda: cache.comic_text_detector_onnx)
        from mokuro.onnx_detector import OnnxPageDetector, load_detector

    try:
        path = detector.result()
    except (OSError, ValueError) as exc:
        # A failed download should never trigger a second download, especially offline.
        if not cache.torch_detector_path.is_file():
            raise
        logger.warning(f"Could not load ONNX weights ({exc}). Using the cached PyTorch detector.")
        return None
    return load_detector(path, parallel_pages=parallel_pages) if region_masks else OnnxPageDetector(path)


class MangaPageOcr:
    def __init__(
        self,
        pretrained_model_name_or_path="kha-white/manga-ocr-base",
        force_cpu=False,
        detector_input_size=1024,
        text_height=64,
        max_ratio_vert=16,
        max_ratio_hor=8,
        anchor_window=2,
        disable_ocr=False,
        batch_size=None,
        fast=None,
        region_masks=None,
        parallel_pages=False,
    ):
        validate_options(batch_size, fast, disable_ocr, pretrained_model_name_or_path, region_masks)
        self.fast = False
        self.batch_size = batch_size
        self.text_height = text_height
        self.max_ratio_vert = max_ratio_vert
        self.max_ratio_hor = max_ratio_hor
        self.anchor_window = anchor_window
        self.disable_ocr = disable_ocr

        if self.disable_ocr:
            return

        device = _device(force_cpu, fast is not False)
        fast = _use_fast(fast, device, pretrained_model_name_or_path)
        self.fast = fast
        if self.batch_size is None:
            self.batch_size = {"cpu": 16 if fast else 4, "cuda": 32, "mps": 8}[device]
        logger.info(f"Initializing text detector, using device {device}")
        if fast:
            from mokuro.fast_ocr import load_fast_ocr

            # Initialize the detector first. ONNX Runtime applies its
            # denormal setting only when the first session is created.
            use_onnx = device == "cpu" and detector_input_size == 1024
            if region_masks is None:
                region_masks = use_onnx
            if region_masks and not use_onnx:
                logger.warning("Ignoring --region_masks. It requires CPU detection and a detector input size of 1024.")
            self.text_detector = _onnx_detector(region_masks, parallel_pages=parallel_pages) if use_onnx else None
            parallel = device == "cpu" and self.batch_size > 1 and (os.cpu_count() or 1) >= 4
            self.mocr = load_fast_ocr(
                parallel=parallel,
                parallel_pages=parallel_pages and getattr(self.text_detector, "parallel_pages", False),
            )
            if self.text_detector is not None:
                return

        import torch

        from mokuro.cache import cache
        from mokuro.detection import PageDetector

        if device == "cpu" and fast:
            # ONNX Runtime can reset the detector's flush-to-zero setting.
            torch.set_flush_denormal(True)
        self.text_detector = PageDetector(
            model_path=cache.comic_text_detector, input_size=detector_input_size, device=device, act="leaky"
        )
        if device == "cpu":
            self.text_detector.net.to(memory_format=torch.channels_last)
        if not fast:
            from manga_ocr import MangaOcr

            logger.info(f"Manga OCR batch size: {self.batch_size}")
            self.mocr = MangaOcr(pretrained_model_name_or_path, force_cpu)

    def __call__(self, img_path):
        recognize = self.prepare_page(img_path)
        return recognize()

    def prepare_page(self, img_path):
        """Detect text and return a callable that recognizes only the extracted crops."""
        img = imread(img_path)
        H, W, *_ = img.shape
        result = {"version": __version__, "img_width": W, "img_height": H, "blocks": []}

        if self.disable_ocr:
            return lambda: result

        import cv2
        from PIL import Image

        if self.fast:
            from mokuro.fast_crops import bubble_columns, bubble_crop, line_bounds, recognition_crop, trim_ornament
            from mokuro.fast_ocr import MODEL

            result["ocr_model"] = MODEL

        crops = []
        destinations = []
        grouped = []
        blk_list, mask_refined = self.text_detector.detect(img)
        for blk in blk_list:
            result_blk = {
                "box": list(blk.xyxy),
                "vertical": blk.vertical,
                "font_size": blk.font_size,
                "lines_coords": [],
                "lines": [],
            }

            lines = blk.lines_array()
            if self.fast:
                bubble = bubble_crop(img, lines, blk)
                if bubble is not None:
                    columns = bubble_columns(bubble, lines, blk)
                    if columns:
                        grouped.append((result_blk, columns))
                    x, y, r, b = result_blk["box"]
                    result_blk["lines_coords"].append([[x, y], [r, y], [r, b], [x, b]])
                    result_blk["lines"].append("")
                    crops.append(Image.fromarray(bubble))
                    destinations.append((result_blk["lines"], 0))
                    result["blocks"].append(result_blk)
                    continue
                bounds = line_bounds(img, lines)
            for line_idx, line in enumerate(lines):
                if blk.vertical:
                    max_ratio = self.max_ratio_vert
                else:
                    max_ratio = self.max_ratio_hor

                line_crops, _ = self.split_into_chunks(
                    img,
                    mask_refined,
                    blk,
                    line_idx,
                    textheight=self.text_height,
                    max_ratio=max_ratio,
                    anchor_window=self.anchor_window,
                    fast=self.fast,
                )

                result_blk["lines_coords"].append(line.tolist())
                result_blk["lines"].append("")
                if self.fast and len(line_crops) == 1:
                    replacement = recognition_crop(
                        img, bounds, line_idx, line, blk, getattr(mask_refined, "raw", None), self.text_height
                    )
                    if replacement is not None:
                        crops.append(Image.fromarray(replacement))
                        destinations.append((result_blk["lines"], line_idx))
                        continue
                for part, line_crop in enumerate(line_crops):
                    if blk.vertical:
                        line_crop = cv2.rotate(line_crop, cv2.ROTATE_90_CLOCKWISE)
                        if self.fast and part == 0 and len(line_crops) > 1:
                            line_crop = trim_ornament(line_crop)
                    crops.append(Image.fromarray(line_crop))
                    destinations.append((result_blk["lines"], line_idx))

            result["blocks"].append(result_blk)

        def recognize():
            for (lines, line_idx), text in zip(destinations, self._recognize(crops), strict=True):
                lines[line_idx] += text
            for block, columns in grouped:
                text = block["lines"][0]
                if sum(count for count, _ in columns) != len(text):
                    continue
                block["lines"], block["lines_coords"] = [], []
                for count, coords in columns:
                    block["lines"].append(text[:count])
                    block["lines_coords"].append(coords)
                    text = text[count:]
            return result

        return recognize

    def _recognize(self, crops):
        if self.fast:
            from mokuro.fast_ocr import recognize_fast

            texts = []
            for start in range(0, len(crops), self.batch_size):
                texts.extend(recognize_fast(self.mocr, crops[start : start + self.batch_size]))
            return texts

        import torch

        if self.batch_size == 1 or len(crops) <= 1 or not hasattr(torch, "inference_mode"):
            return [self.mocr(crop) for crop in crops]

        # Beam search waits for the longest sequence. Group similarly shaped
        # crops, then scatter the results back before concatenating split lines.
        order = sorted(range(len(crops)), key=lambda i: max(crops[i].size) / min(crops[i].size))
        texts = [""] * len(crops)
        start = 0
        while start < len(order):
            indices = order[start : start + self.batch_size]
            try:
                batch = self._recognize_batch([crops[i] for i in indices])
            except getattr(torch.cuda, "OutOfMemoryError", ()):
                if len(indices) == 1:
                    raise
                self.batch_size = len(indices) // 2
                logger.warning(f"Insufficient GPU memory, reducing batch size to {self.batch_size}")
                continue
            for i, text in zip(indices, batch, strict=True):
                texts[i] = text
            start += len(indices)
        return texts

    def _recognize_batch(self, crops):
        from mokuro.recognition import recognize_batch

        return recognize_batch(self.mocr, crops)

    @staticmethod
    def split_into_chunks(img, mask_refined, blk, line_idx, textheight, max_ratio=16, anchor_window=2, *, fast=False):
        line_crop = blk.get_transformed_region(img, line_idx, textheight)

        h, w, *_ = line_crop.shape
        ratio = w / h

        if ratio <= max_ratio:
            return [line_crop], []

        else:
            import numpy as np

            # Symmetric Gaussian window centered between the two middle pixels.
            offsets = np.arange(2 * textheight) - (textheight - 0.5)
            k = np.exp(-(offsets**2) / (2 * (textheight / 8) ** 2))

            num_chunks = int(np.ceil(ratio / max_ratio))
            anchors = np.linspace(0, w, num_chunks + 1)[1:-1]
            anchor_window *= textheight

            def cuts(mask):
                density = np.convolve(mask.sum(axis=0), k, "same")
                points = []
                for anchor in anchors:
                    n0 = max(0, int(anchor) - anchor_window // 2)
                    n1 = min(w, int(anchor) + anchor_window // 2)
                    points.append(n0 + density[n0:n1].argmin())
                return points

            if fast and blk.vertical and line_crop.ndim == 3:
                # On plain paper, require a full-width white gap at every
                # proposed cut. Otherwise use the usual refined mask.
                ink = line_crop.min(axis=2) < 192
                points = cuts(ink)
                gap = max(1, textheight // 32)
                if all(
                    textheight <= p <= w - textheight
                    and not ink[:, p - gap : p + gap].any()
                    and ink[:, p - textheight : p].any()
                    and ink[:, p : p + textheight].any()
                    for p in points
                ):
                    return np.split(line_crop, points, axis=1), points

            if callable(mask_refined):
                mask_refined = mask_refined()
            cut_points = cuts(blk.get_transformed_region(mask_refined, line_idx, textheight))
            return np.split(line_crop, cut_points, axis=1), cut_points
