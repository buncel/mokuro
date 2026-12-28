import numpy as np
from loguru import logger
from PIL import Image

from mokuro import __version__
from mokuro.utils import imread


def validate_options(batch_size, fast, disable_ocr, pretrained_model_name_or_path):
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    if fast and (disable_ocr or pretrained_model_name_or_path != "kha-white/manga-ocr-base"):
        raise ValueError("--fast cannot be combined with --disable_ocr or a custom Manga OCR model")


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
        fast=False,
    ):
        validate_options(batch_size, fast, disable_ocr, pretrained_model_name_or_path)
        self.fast = fast
        self.batch_size = batch_size
        self.text_height = text_height
        self.max_ratio_vert = max_ratio_vert
        self.max_ratio_hor = max_ratio_hor
        self.anchor_window = anchor_window
        self.disable_ocr = disable_ocr

        if not self.disable_ocr:
            # Cached volumes and --disable_ocr don't need the ML stack.
            import torch

            from mokuro.cache import cache
            from mokuro.detection import PageDetector

            if not force_cpu and torch.cuda.is_available():
                device = "cuda"
            elif not force_cpu and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            if self.batch_size is None:
                self.batch_size = {"cpu": 4, "cuda": 32, "mps": 8}[device]
            logger.info(f"Initializing text detector, using device {device}")
            self.text_detector = PageDetector(
                model_path=cache.comic_text_detector, input_size=detector_input_size, device=device, act="leaky"
            )
            if fast:
                from mokuro.fast_ocr import load_fast_ocr

                self.mocr = load_fast_ocr()
                if device == "cpu":
                    # ONNX session creation can reset the detector's
                    # flush-to-zero setting, making its convolutions very slow.
                    torch.set_flush_denormal(True)
            else:
                from manga_ocr import MangaOcr

                logger.info(f"Manga OCR batch size: {self.batch_size}")
                self.mocr = MangaOcr(pretrained_model_name_or_path, force_cpu)

            if device == "cpu":
                # Both recognizers use the same convolutional page detector.
                self.text_detector.net.to(memory_format=torch.channels_last)

    def __call__(self, img_path):
        img = imread(img_path)
        H, W, *_ = img.shape
        result = {"version": __version__, "img_width": W, "img_height": H, "blocks": []}

        if self.disable_ocr:
            return result

        import cv2

        if self.fast:
            from mokuro.fast_ocr import MODEL

            result["ocr_model"] = MODEL

        crops = []
        destinations = []
        blk_list, mask_refined = self.text_detector.detect(img)
        for blk in blk_list:
            result_blk = {
                "box": list(blk.xyxy),
                "vertical": blk.vertical,
                "font_size": blk.font_size,
                "lines_coords": [],
                "lines": [],
            }

            for line_idx, line in enumerate(blk.lines_array()):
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
                )

                result_blk["lines_coords"].append(line.tolist())
                result_blk["lines"].append("")
                for line_crop in line_crops:
                    if blk.vertical:
                        line_crop = cv2.rotate(line_crop, cv2.ROTATE_90_CLOCKWISE)
                    crops.append(Image.fromarray(line_crop))
                    destinations.append((result_blk["lines"], line_idx))

            result["blocks"].append(result_blk)

        for (lines, line_idx), text in zip(destinations, self._recognize(crops), strict=True):
            lines[line_idx] += text
        return result

    def _recognize(self, crops):
        import torch

        if self.fast:
            from mokuro.fast_ocr import recognize_fast

            texts = []
            for start in range(0, len(crops), self.batch_size):
                texts.extend(recognize_fast(self.mocr, crops[start : start + self.batch_size]))
            return texts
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
    def split_into_chunks(img, mask_refined, blk, line_idx, textheight, max_ratio=16, anchor_window=2):
        line_crop = blk.get_transformed_region(img, line_idx, textheight)

        h, w, *_ = line_crop.shape
        ratio = w / h

        if ratio <= max_ratio:
            return [line_crop], []

        else:
            # Symmetric Gaussian window centered between the two middle pixels.
            offsets = np.arange(2 * textheight) - (textheight - 0.5)
            k = np.exp(-(offsets**2) / (2 * (textheight / 8) ** 2))

            if callable(mask_refined):
                mask_refined = mask_refined()
            line_mask = blk.get_transformed_region(mask_refined, line_idx, textheight)
            num_chunks = int(np.ceil(ratio / max_ratio))

            anchors = np.linspace(0, w, num_chunks + 1)[1:-1]

            line_density = line_mask.sum(axis=0)
            line_density = np.convolve(line_density, k, "same")
            # Only the argmin matters. Scaling by the maximum would also
            # divide by zero for empty masks.
            anchor_window *= textheight

            cut_points = []
            for anchor in anchors:
                anchor = int(anchor)

                n0 = np.clip(anchor - anchor_window // 2, 0, w)
                n1 = np.clip(anchor + anchor_window // 2, 0, w)

                p = line_density[n0:n1].argmin()
                p += n0

                cut_points.append(p)

            return np.split(line_crop, cut_points, axis=1), cut_points
