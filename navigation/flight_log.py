"""严格 JSON 日志及按单调时钟统计的滑动窗口速率，不参与飞行控制。"""
from collections import deque
from datetime import datetime, timezone
import json
import math
import numpy as np


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_row(stream, row):
    stream.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False)+'\n')


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


class WindowRates:
    def __init__(self, window_s=2.):
        self.window_s = window_s
        self.samples = deque()

    def update(self, now, processed_count, camera_count):
        self.samples.append((now, processed_count, camera_count))
        while len(self.samples) > 2 and self.samples[1][0] <= now-self.window_s:
            self.samples.popleft()
        first = self.samples[0]
        span = now-first[0]
        return dict(window_s=span,
                    control_hz=(len(self.samples)-1)/span if span > 0 else None,
                    processed_fps=(processed_count-first[1])/span if span > 0 else None,
                    camera_received_fps=(camera_count-first[2])/span if span > 0 else None)
