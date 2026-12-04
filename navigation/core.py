"""相机内参、观测有效期与速度/加速度/jerk 有界控制。"""
from dataclasses import asdict, dataclass
import math
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if (self.width < 2 or self.height < 2
                or not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
                or min(self.fx, self.fy) <= 0
                or not 0 <= self.cx < self.width or not 0 <= self.cy < self.height):
            raise ValueError('Invalid camera dimensions or intrinsics')

    @classmethod
    def from_hfov(cls, width, height, hfov_deg=90.):
        if not 1 < hfov_deg < 179:
            raise ValueError('hfov_deg must be between 1 and 179')
        focal = width/(2*math.tan(math.radians(hfov_deg)/2))
        return cls(width, height, focal, focal, (width-1)/2, (height-1)/2)

    def resized(self, width, height):
        sx, sy = width/self.width, height/self.height
        return Camera(width, height, self.fx*sx, self.fy*sy,
                      (self.cx+.5)*sx-.5, (self.cy+.5)*sy-.5)


@dataclass
class PlannerConfig:
    control_hz: float = 20.
    max_forward_speed: float = 3.
    forward_gain: float = 1.5
    max_acceleration: float = .5
    max_jerk: float = 1.
    max_yaw_rate: float = .6
    max_yaw_acceleration: float = 1.
    max_yaw_jerk: float = 3.
    response_time: float = .45
    yaw_gain: float = .8
    pixel_deadband: float = .025
    target_y_fraction: float = .5
    target_filter_tau: float = .25
    max_target_jump: float = .35
    reacquire_frames: int = 3
    max_observation_age: float = 1.
    observation_grace_s: float = .25
    confirmation_memory_s: float = .6
    prediction_horizon_s: float = .25

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
        for key in ('max_forward_speed', 'forward_gain', 'max_acceleration', 'max_jerk',
                    'max_yaw_rate', 'max_yaw_acceleration', 'max_yaw_jerk',
                    'response_time', 'max_observation_age', 'reacquire_frames'):
            if getattr(self,key) <= 0:
                raise ValueError(f'{key} must be positive')
        if not 2 <= self.control_hz <= 100 or int(self.reacquire_frames) != self.reacquire_frames:
            raise ValueError('Invalid control frequency or confirmation count')
        if not 0 <= self.target_y_fraction <= 1:
            raise ValueError('Invalid target_y_fraction')
        if not self.observation_grace_s <= min(.25,self.confirmation_memory_s):
            raise ValueError('observation_grace_s must not exceed 0.25s or confirmation memory')
        if self.confirmation_memory_s > self.max_observation_age:
            raise ValueError('confirmation_memory_s must not exceed max_observation_age')
        if not 0 < self.prediction_horizon_s <= .25:
            raise ValueError('prediction_horizon_s must be in (0, 0.25]')


@dataclass
class Observation:
    timestamp: float
    frame_id: int
    bbox: Optional[Sequence[float]]
    confidence: Optional[float] = None  # 仅用于显示，不参与控制门限。
    relocalized: bool = False
    perception_seconds: Optional[dict] = None
    tracker_diagnostics: Optional[dict] = None
    result_monotonic_s: Optional[float] = None
    source_image: Optional[dict] = None
    identity_evidence: Optional[dict] = None


class MotionFilter:
    """前进和偏航的速度、加速度、jerk 限制；侧向/垂直为零，高度由 PX4 保持。"""
    def __init__(self, config):
        self.config = config
        self.velocity = np.zeros(4)
        self.acceleration = np.zeros(4)
        self.limits = np.array([config.max_forward_speed,0.,0.,config.max_yaw_rate])
        self.acc_limits = np.array([config.max_acceleration]*3+[config.max_yaw_acceleration])
        self.jerk_limits = np.array([config.max_jerk]*3+[config.max_yaw_jerk])

    def step(self, desired, dt):
        if not np.isfinite(dt) or not 0 < dt <= .5:
            raise ValueError('Control dt must be in (0, .5]')
        desired = np.asarray(desired,dtype=float)
        if desired.shape != (4,) or not np.isfinite(desired).all():
            raise ValueError('Desired command must contain four finite values')
        desired = np.clip(desired,-self.limits,self.limits)
        omega = 2/self.config.response_time
        jerk = omega**2*(desired-self.velocity)-2*omega*self.acceleration
        proposed = self.acceleration+np.clip(jerk,-self.jerk_limits,self.jerk_limits)*dt
        # 为消除加速度预留空间，避免在速度边界上硬裁剪而破坏 jerk 约束。
        jdt = self.jerk_limits*dt
        upper = -jdt+np.sqrt(jdt**2+2*self.jerk_limits*np.maximum(0,self.limits-self.velocity))
        lower = jdt-np.sqrt(jdt**2+2*self.jerk_limits*np.maximum(0,self.limits+self.velocity))
        lo = np.maximum.reduce([-self.acc_limits,self.acceleration-jdt,lower])
        hi = np.minimum.reduce([self.acc_limits,self.acceleration+jdt,upper])
        if np.any(lo > hi+1e-8):
            raise RuntimeError('Infeasible motion filter state')
        self.acceleration = np.clip(proposed,lo,hi)
        self.velocity += self.acceleration*dt
        return self.velocity.copy()
