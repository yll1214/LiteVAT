"""Inference-only FFN routing; thresholds must be validated for each checkpoint."""
import math
import torch


class ReliableFFN:
    def __init__(self, blocks, config):
        self.blocks = blocks
        self.config = config
        self.enabled = bool(config.ENABLED)
        self.layers = tuple(config.LAYERS)
        if any(type(i) is not int or not 0 <= i < len(blocks) for i in self.layers):
            raise ValueError('FFN bypass layer outside backbone')
        if config.CONFIRM_FRAMES < 1 or config.REFRESH_INTERVAL < 1 or not 1 <= config.REFRESH_FRAMES <= config.REFRESH_INTERVAL:
            raise ValueError('Invalid FFN confirmation/refresh settings')
        self.reset()

    def dense(self):
        for block in self.blocks:
            block.skip_ffn = False
        self.skipped = 0

    def reset(self):
        self.streak = 0
        self.previous = None
        self.frames = 0
        self.dense()

    def prepare(self):
        self.dense()
        self.frames += 1
        c = self.config
        if not self.enabled or any(b.training for b in self.blocks):
            return
        refresh = (self.frames - 1) % c.REFRESH_INTERVAL < c.REFRESH_FRAMES
        eligible = self.previous is not None and self.previous[0] >= c.MIN_CONFIDENCE and self.previous[1] >= c.MIN_MARGIN
        self.streak = self.streak + 1 if eligible and not refresh else 0
        if self.streak >= c.CONFIRM_FRAMES:
            for i in self.layers:
                self.blocks[i].skip_ffn = True
            self.skipped = len(self.layers)

    def observe(self, boxes, scores, selected):
        # Existing detached CPU predictions only. No ground truth or GPU sync added.
        boxes = boxes.float()
        scores = torch.as_tensor(scores).float()
        selected = int(selected)
        target = boxes[selected]
        # bbox_map is normalized cx,cy,w,h.
        lo = boxes[:, :2] - boxes[:, 2:] / 2
        hi = boxes[:, :2] + boxes[:, 2:] / 2
        inter = (torch.minimum(hi, hi[selected]) - torch.maximum(lo, lo[selected])).clamp(min=0).prod(-1)
        area = boxes[:, 2:].clamp(min=0).prod(-1)
        iou = inter / (area + area[selected] - inter).clamp(min=1e-8)
        competitors = scores[(iou < self.config.COMPETITOR_IOU) & torch.isfinite(scores)]
        confidence = float(scores[selected])
        margin = confidence - float(competitors.max()) if competitors.numel() else -1.0
        valid = torch.isfinite(target).all() and (target[2:] > 0).all()
        self.previous = (confidence, margin) if valid and math.isfinite(confidence) and math.isfinite(margin) else None
        return self.previous
