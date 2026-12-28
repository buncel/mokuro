"""Text detection with on-demand mask refinement for splitting long lines."""

from functools import cache

import cv2
import numpy as np
import torch

from comic_text_detector.inference import TextDetector, postprocess_mask, postprocess_yolo, preprocess_img
from comic_text_detector.utils.textblock import group_output
from comic_text_detector.utils.textmask import REFINEMASK_ANNOTATION, refine_mask, refine_undetected_mask


class PageDetector(TextDetector):
    @torch.no_grad()
    def detect(self, img):
        """Torch path from comic_text_detector.inference.TextDetector.__call__.

        Keep the pinned detector's thresholds and coordinate transforms. Its
        public call always refines every mask, even when no line needs a cut.
        """
        pixels, _, dw, dh = preprocess_img(img, input_size=self.input_size, device=self.device, half=self.half)
        boxes, mask, maps = self.net(pixels)

        height, width = img.shape[:2]
        scale = (width / (self.input_size[0] - dw), height / (self.input_size[1] - dh))
        boxes = postprocess_yolo(boxes, self.conf_thresh, self.nms_thresh, scale)
        mask = postprocess_mask(mask)
        lines, scores = self.seg_rep(self.input_size, maps)
        lines = lines[0][scores[0] > 0.6]
        lines = (lines.astype(np.float64) * scale).astype(np.int32) if lines.size else []
        mask = cv2.resize(mask[: mask.shape[0] - dh, : mask.shape[1] - dw], (width, height))
        blocks = group_output(boxes, lines, width, height, mask)

        @cache
        def refined_mask():
            refined = refine_mask(img, mask, blocks, refine_mode=REFINEMASK_ANNOTATION)
            return refine_undetected_mask(img, mask, refined, blocks, refine_mode=REFINEMASK_ANNOTATION)

        return blocks, refined_mask
