"""按真实视觉吞吐与控制开销自动调频，不等待模型或改变预测有效期。"""
from collections import deque
import math


class AdaptiveControlRate:
    minimum_hz, maximum_hz = 10., 30.
    window_s, warmup_s = 3., 2.
    slew_hz_per_s, work_fraction = 2., .25

    def __init__(self, initial_hz=20.):
        self.hz = min(self.maximum_hz,max(self.minimum_hz,initial_hz))
        self.goal_hz = self.hz
        self.samples = deque()
        self.started = self.adjusted = None
        self.processed_fps = None
        self.work_ema_s = None

    def record_work(self, seconds):
        if math.isfinite(seconds) and seconds >= 0:
            self.work_ema_s = (seconds if self.work_ema_s is None else
                               .9*self.work_ema_s+.1*seconds)

    def update(self, now, observation):
        if self.started is None:
            self.started = self.adjusted = now
        if observation is not None:
            stamp = observation.result_monotonic_s
            stamp = now if stamp is None else stamp
            previous = self.samples[-1] if self.samples else None
            if math.isfinite(stamp) and stamp <= now:
                if previous is None or (observation.frame_id > previous[1] and stamp > previous[0]):
                    self.samples.append((stamp,observation.frame_id))
        while len(self.samples)>2 and self.samples[1][0]<=now-self.window_s:
            self.samples.popleft()
        if len(self.samples)>=2:
            first,last = self.samples[0],self.samples[-1]
            self.processed_fps = (last[1]-first[1])/max(now-first[0],1e-6)
        elapsed = now-self.adjusted
        if now-self.started >= self.warmup_s and elapsed >= 1.:
            # 每帧之间提供约两次动作计算，仍保留最低控制更新频率。
            target = 2*(self.processed_fps or 0.)
            if self.work_ema_s is not None and self.work_ema_s>0:
                target = min(target,self.work_fraction/self.work_ema_s)
            target = min(self.maximum_hz,max(self.minimum_hz,target))
            # 目标变化需要越过滞环；实际频率持续平缓趋近已确定的目标。
            if abs(target-self.goal_hz)>=max(1.,.15*self.goal_hz):
                self.goal_hz = target
            step = self.slew_hz_per_s*min(elapsed,1.)
            self.hz += min(step,max(-step,self.goal_hz-self.hz))
            self.adjusted = now
        return self.hz

    def snapshot(self):
        return dict(mode='automatic',target_control_hz=self.hz,goal_control_hz=self.goal_hz,
                    processed_fps_estimate=self.processed_fps,control_work_ema_s=self.work_ema_s,
                    minimum_hz=self.minimum_hz,maximum_hz=self.maximum_hz,
                    slew_hz_per_s=self.slew_hz_per_s)
