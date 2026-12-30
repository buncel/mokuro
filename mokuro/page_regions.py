"""Finish page geometry and refine masks only for lines that need splitting."""

from functools import cached_property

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

    return blocks, PageMask(img, mask, blocks)


class PageMask:
    """Allow small raw mask queries without refining the whole page."""

    def __init__(self, img, raw, blocks):
        self.img, self.raw, self.blocks = img, raw, blocks

    @cached_property
    def refined(self):
        dense = self.raw if isinstance(self.raw, np.ndarray) else self.raw.for_splitting()
        refined = refine_mask(self.img, dense, self.blocks, refine_mode=REFINEMASK_ANNOTATION)
        # The detector clears already-refined pixels in place. Later
        # captions on this page still need the original probabilities.
        return refine_undetected_mask(self.img, dense.copy(), refined, self.blocks, refine_mode=REFINEMASK_ANNOTATION)

    def __call__(self):
        return self.refined
