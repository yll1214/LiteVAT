"""复用跟踪器的区域特征与语言间隔，维护固定身份锚点。"""
import math
import numpy as np


class IdentityMemory:
    def __init__(self):
        self.anchor = self.pending = self.semantic_anchor = None
        self.pending_count = 0
        self.state = dict(available=False, factor=.5, state='unavailable')

    def reset_pending(self):
        self.pending = None
        self.pending_count = 0

    def update(self, evidence):
        self.state = self._describe(evidence)
        return self.state

    def _describe(self, evidence):
        if not isinstance(evidence, dict):
            return dict(available=False, factor=.5, state='unavailable')
        vector = np.asarray(evidence.get('embedding', []), dtype=float)
        margin = evidence.get('language_margin')
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            return dict(available=False, factor=.5, state='invalid_embedding')
        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:
            return dict(available=False, factor=.5, state='invalid_embedding')
        vector = vector/norm
        margin = float(margin) if margin is not None and math.isfinite(margin) else None
        if self.anchor is None:
            if self.pending is None or self.pending.shape != vector.shape or np.dot(self.pending,vector) < .85:
                self.pending, self.pending_count = vector, 1
            else:
                self.pending_count += 1
            if self.pending_count >= 3 and (margin is None or margin >= 0):
                self.anchor = self.pending.copy()
                self.semantic_anchor = margin
            return dict(available=True,factor=.5,state='warming_up')
        if self.anchor.shape != vector.shape:
            return dict(available=False,factor=0.,state='embedding_shape_changed')
        similarity = float(np.clip(np.dot(self.anchor,vector),-1.,1.))
        appearance = float(np.clip((similarity-.55)/.30,0.,1.))
        semantic = 1.
        if margin is not None and self.semantic_anchor is not None:
            semantic = math.exp(-max(0.,self.semantic_anchor-margin-.03)/.10)
        factor = appearance*semantic
        return dict(available=True,factor=factor,state='conflict' if factor < .3 else 'consistent',
                    appearance_cosine=similarity,appearance_factor=appearance,
                    language_margin=margin,language_factor=semantic)
