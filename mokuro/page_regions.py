"""Finish page geometry and refine masks only for lines that need splitting."""

from functools import cache

import cv2
import numpy as np

from comic_text_detector.utils.textblock import group_output
from comic_text_detector.utils.textmask import REFINEMASK_ANNOTATION, refine_mask, refine_undetected_mask


def page_regions(img, boxes, lines, mask, scale, dw, dh):
    height, width = img.shape[:2]
    lines = (lines.astype(np.float64) * scale).astype(np.int32) if lines.size else []
    if isinstance(mask, np.ndarray):
        mask = cv2.resize(mask[: mask.shape[0] - dh, : mask.shape[1] - dw], (width, height))
    blocks = group_output(boxes, lines, width, height, mask)

    @cache
    def refined_mask():
        dense = mask if isinstance(mask, np.ndarray) else mask.for_splitting()
        refined = refine_mask(img, dense, blocks, refine_mode=REFINEMASK_ANNOTATION)
        return refine_undetected_mask(img, dense, refined, blocks, refine_mode=REFINEMASK_ANNOTATION)

    return blocks, refined_mask
