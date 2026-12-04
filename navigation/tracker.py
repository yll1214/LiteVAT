"""MVLM 模型适配；置信度只供显示，模型内部评分保持不变。"""

from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

MVLM_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def working_directory(directory):
    """Only used during model construction, before any worker thread starts."""
    old = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(old)


class MVLMTracker:
    """BGR 转 RGB 推理，返回有效框与可选的显示用置信度。"""

    def __init__(self, language, tracker_param="mvlm_TF_margin", checkpoint=None, device="auto"):
        import torch
        started = time.monotonic()
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Target language must be nonempty")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("tracker device must be auto, cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA tracker requested, but CUDA is unavailable")
        actual_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        # 留出 CPU 给 Gazebo、DDS 与控制线程，避免 BLAS/OpenMP 过度抢占。
        threads = int(os.environ.get('MVLM_CPU_THREADS', '4'))
        if threads < 1:
            raise ValueError('MVLM_CPU_THREADS must be positive')
        torch.set_num_threads(threads)
        self.device = actual_device
        print(f'[Tracker] python={sys.executable}; torch={torch.__version__}; '
              f'device={actual_device}; CPU threads={threads}', flush=True)
        if actual_device == 'cpu':
            print('[Tracker] WARNING: CUDA unavailable/CPU selected; slow inference may '
                  'make observations expire. Check CUDA in this terminal.', flush=True)
        checkpoint = Path(checkpoint or MVLM_ROOT / "MVLM_TF.pth.tar").expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MVLM checkpoint not found: {checkpoint}")
        sys.path.insert(0, str(MVLM_ROOT))
        # Model construction happens before the perception thread starts.
        old_device = os.environ.get("MVLM_DEVICE")
        try:
            os.environ["MVLM_DEVICE"] = actual_device
            with working_directory(MVLM_ROOT):
                parameters = importlib.import_module("lib.test.parameter.mvlm")
                params = parameters.parameters(tracker_param, str(checkpoint), workspace_dir=str(MVLM_ROOT))
                template_free = bool(params.cfg.MODEL.ENCODER.TEMPLATE_FREE)
                if not template_free:
                    raise ValueError("Natural-language navigation requires a template-free config")
                params.debug = False
                params.save_all_boxes = False
                params.device = actual_device
                tracker_class = importlib.import_module("lib.test.tracker.mvlm").get_tracker_class()
                self.tracker = tracker_class(params, dataset_name="airsim")
        finally:
            if old_device is None:
                os.environ.pop("MVLM_DEVICE", None)
            else:
                os.environ["MVLM_DEVICE"] = old_device
        # Baseline configs also need the final candidate index for scalar confidence.
        # Observation only: this does not turn on FFN bypass in the baseline.
        self.tracker.margin_bypass.observe = True
        self.tracker.navigation_identity_enabled = True
        self.last_identity_evidence = None
        self.language = language.strip()
        self.initialized = False
        self.frame_shape = None
        self.load_seconds = time.monotonic()-started
        print(f"[Tracker] MVLM {tracker_param}; device={actual_device}; mode=NL; checkpoint={checkpoint}", flush=True)
        print(f'[Tracker] model ready in {self.load_seconds:.2f}s; config root={MVLM_ROOT}', flush=True)

    @staticmethod
    def _rgb(frame):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("MVLM navigation expects an HxWx3 uint8 BGR frame")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _valid_box(self, bbox):
        try:
            box = np.asarray(bbox, dtype=float)
        except (TypeError, ValueError):
            return False
        if box.shape != (4,) or not np.isfinite(box).all() or min(box[2:]) <= 1:
            return False
        h, w = self.frame_shape
        return min(box[:2]) >= 0 and box[0] + box[2] <= w and box[1] + box[3] <= h

    def initialize(self, frame):
        rgb = self._rgb(frame)
        self.frame_shape = rgb.shape[:2]
        h, w = self.frame_shape
        bbox = [w*.25, h*.25, w*.5, h*.5]  # 首次 NL 推理仍全图搜索。
        if not self._valid_box(bbox):
            raise ValueError("Initialization bbox must fit the processed image and have positive size")
        self.tracker.initialize(rgb, {"init_bbox": list(map(float, bbox)),
                                      "init_nlp": self.language})
        self.initialized = True

    def track(self, frame):
        if not self.initialized:
            raise RuntimeError('Tracker must be initialized first')
        rgb = self._rgb(frame)
        if rgb.shape[:2] != self.frame_shape:
            raise ValueError('Image resolution changed after initialization')
        result = self.tracker.track(rgb, {})
        self.last_identity_evidence = result.get('navigation_identity')
        bbox = result.get('target_bbox')
        self.last_diagnostics = dict(rejection_reason=None, classification_score=None)
        if not self._valid_box(bbox):
            self.last_diagnostics['rejection_reason'] = 'invalid_bbox'
            return None, None
        # 和 fu 一样：分数不可用/很低时，只影响显示，不丢弃有效框。
        confidence = None
        try:
            scores = result.get('conf_score')
            if isinstance(scores, (list, tuple)):
                scores = scores[0] if scores else None
            if hasattr(scores, 'detach'):
                scores = scores.detach().cpu().numpy()
            index = (self.tracker.margin_bypass.previous or {}).get('selected_index')
            scores = np.asarray(scores).reshape(-1)
            if index is not None and 0 <= int(index) < len(scores):
                value = float(scores[int(index)])
                if np.isfinite(value) and 0 <= value <= 1:
                    confidence = value
        except (TypeError, ValueError, IndexError, OverflowError):
            pass
        self.last_diagnostics['classification_score'] = confidence
        return list(map(float,bbox)), confidence

    def reacquire(self):
        self.tracker.flag = True
        self.tracker.kmem = self.tracker.kmvlm = None
        self.tracker.margin_bypass.reset()
        return True
