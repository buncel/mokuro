"""Text detection with on-demand mask refinement for splitting long lines."""

import torch

from comic_text_detector.basemodel import TEXTDET_INFERENCE
from comic_text_detector.inference import TextDetector, postprocess_mask, postprocess_yolo, preprocess_img
from mokuro.page_regions import page_regions


class PageDetector(TextDetector):
    def _predict(self, pixels):
        # Match the pinned TextDetBase and DBHead inference path. The line
        # extractor reads only channel 0, so skip the threshold branch and
        # the concatenation of two full-resolution maps.
        proposals, features = self.net.blk_det(pixels, detect=True)
        mask, (f80, f40, u40) = self.net.text_seg(*features, forward_mode=TEXTDET_INFERENCE)
        head = self.net.text_det
        u80 = head.upconv3(torch.cat((f40, u40), dim=1))
        x = head.upconv4(torch.cat((f80, u80), dim=1))
        maps = head.binarize(head.conv(x)).sigmoid()
        return proposals[0], mask, maps

    @torch.no_grad()
    def detect(self, img):
        """Torch path from comic_text_detector.inference.TextDetector.__call__.

        Keep the pinned detector's thresholds and coordinate transforms. Its
        public call always refines every mask, even when no line needs a cut.
        """
        pixels, _, dw, dh = preprocess_img(img, input_size=self.input_size, device=self.device, half=self.half)
        boxes, mask, maps = self._predict(pixels)

        height, width = img.shape[:2]
        scale = (width / (self.input_size[0] - dw), height / (self.input_size[1] - dh))
        boxes = postprocess_yolo(boxes, self.conf_thresh, self.nms_thresh, scale)
        mask = postprocess_mask(mask)
        lines, scores = self.seg_rep(self.input_size, maps)
        lines = lines[0][scores[0] > 0.6]
        return page_regions(img, boxes, lines, mask, scale, dw, dh)
