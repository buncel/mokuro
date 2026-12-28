"""Batched Manga OCR inference. Imported only on an OCR cache miss."""

import inspect

import torch
import transformers
from manga_ocr.ocr import post_process
from packaging.version import Version


def _beam_cache(model):
    # Older Transformers versions use tuple caches or manage them internally.
    config = getattr(model, "generation_config", None)
    if (
        config is None
        or config.use_cache is False
        or (config.num_beams or 1) <= 1
        or getattr(config, "cache_implementation", None) is not None
        or model.config.decoder.model_type != "bert"
        or Version(transformers.__version__) < Version("4.57")
    ):
        return {}

    from transformers import DynamicCache, EncoderDecoderCache

    class ImageCache(DynamicCache):
        def reorder_cache(self, beam_idx):
            # Beams only compete within a crop. All beams for that crop have
            # identical image keys and values, so reordering them is a no-op.
            pass

    # Text states still need the ordinary beam reordering. Never share either
    # cache between batches. Transformers renamed this argument in 5.x.
    name = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    return {name: EncoderDecoderCache(DynamicCache(), ImageCache())}


def recognize_batch(ocr, crops):
    # Match MangaOcr.__call__, including grayscale conversion, the full beam
    # search and per-crop Japanese normalization.
    with torch.inference_mode():
        images = [crop.convert("L").convert("RGB") for crop in crops]
        # Older manga-ocr releases call the same component feature_extractor.
        processor = getattr(ocr, "processor", None) or ocr.feature_extractor
        pixels = processor(images, return_tensors="pt").pixel_values
        ids = ocr.model.generate(pixels.to(ocr.model.device), max_length=300, **_beam_cache(ocr.model)).cpu()
        return [post_process(ocr.tokenizer.decode(row, skip_special_tokens=True)) for row in ids]
