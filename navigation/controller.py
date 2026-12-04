"""RGB 跟随：固定使用方位—尺度联合预测、身份检查与有界运动滤波。"""
import math
import numpy as np
from .core import MotionFilter
from .identity import IdentityMemory
from .joint_prediction import JointPrediction, angle


class ImageSpacePlanner:
    def __init__(self, camera, config):
        self.camera, self.config = camera, config
        self.motion = MotionFilter(config)
        self._last_frame = self._last_observation_time = self._last_control_time = None
        self._target = None
        self._reason = 'waiting_for_target'
        self.reference_height = None
        self._box = self._box_time = self._last_good_time = None
        self._stable = 0
        self._scale_rate = 0.
        self._scale_safe = False
        self._edge_factor = 0.
        self._scale_gate_reason = 'confirming'
        self._prediction = None
        self._identity = IdentityMemory()
        self._budget_record = None
        self._edge_margin = 0.
        self._previous_yaw = None
        self._measured_yaw_rate = 0.
        self._joint = JointPrediction()
        self._joint_record = None

    def needs_reacquisition(self, now):
        return self._last_good_time is not None and now-self._last_good_time > self.config.confirmation_memory_s

    def _can_coast(self, now):
        return (self._reason in ('target_lost','geometry_outlier','prediction_outlier')
                and self._last_good_time is not None
                and 0 <= now-self._last_good_time <= self.config.observation_grace_s
                and self._stable >= self.config.reacquire_frames and self._scale_safe)

    def _reject(self, reason, timestamp):
        self._reason = reason
        if not self._can_coast(timestamp):
            self._scale_safe = False
        expired = self._last_good_time is None or timestamp-self._last_good_time > self.config.confirmation_memory_s
        if self._stable < self.config.reacquire_frames or expired or reason == 'invalid_bbox':
            self._stable = 0
        self._scale_gate_reason = 'invalid_observation'
        return False

    def _accept_observation(self, obs):
        self._last_frame = obs.frame_id
        c,cam = self.config,self.camera
        if obs.relocalized:
            self._box = self._box_time = None
            self._stable = 0
            self._scale_safe = False
            self._scale_rate = 0.
        if obs.bbox is None:
            return self._reject('target_lost',obs.timestamp)
        try:
            box = np.asarray(obs.bbox,dtype=float)
        except (ValueError,TypeError):
            return self._reject('invalid_bbox',obs.timestamp)
        if box.shape != (4,) or not np.isfinite(box).all():
            return self._reject('invalid_bbox',obs.timestamp)
        x,y,w,h = box
        if min(w,h) <= 1 or min(x,y) < 0 or x+w > cam.width or y+h > cam.height:
            return self._reject('invalid_bbox',obs.timestamp)
        # 不使用 obs.confidence 筛选有效框。
        uv = np.array([x+w/2,y+h*c.target_y_fraction])
        dt = None if self._box_time is None else obs.timestamp-self._box_time
        reset = self._box is None or dt is None or not 0 < dt <= c.confirmation_memory_s
        if not reset:
            old = self._box
            old_uv = old[:2]+old[2:]*[.5,c.target_y_fraction]
            jump_limit = min(c.max_target_jump*math.hypot(cam.width,cam.height),
                             max(.04*math.hypot(cam.width,cam.height),1.5*max(old[2:])))
            if np.linalg.norm(uv-old_uv) > jump_limit or abs(h-old[3]) > max(.2*old[3],8.):
                return self._reject('geometry_outlier',obs.timestamp)
        yaw = (obs.source_image or {}).get('received_yaw_rad')
        identity = self._identity.update(obs.identity_evidence)
        if yaw is not None and math.isfinite(yaw):
            world = math.atan2(uv[0]-cam.cx,cam.fx)+float(yaw)
            if not self._joint.update(obs.timestamp,world,math.log(h/cam.height),identity,reset=reset):
                return self._reject('prediction_outlier',obs.timestamp)
            if reset:
                self._identity.reset_pending()
        else:
            self._joint = JointPrediction()
        if reset:
            self._stable = 1
            self._scale_rate = 0.
            self._target = np.r_[uv,h/cam.height]
        else:
            self._stable += 1
            previous_height = float(self._target[2])
            alpha = 1. if c.target_filter_tau == 0 else -math.expm1(-dt/c.target_filter_tau)
            self._target += alpha*(np.r_[uv,h/cam.height]-self._target)
            rate = math.log(self._target[2]/previous_height)/dt
            beta = -math.expm1(-dt/max(c.target_filter_tau,1/c.control_hz))
            self._scale_rate += beta*(rate-self._scale_rate)
        edge = min(x/cam.width,y/cam.height,(cam.width-x-w)/cam.width,(cam.height-y-h)/cam.height)
        self._edge_margin = float(edge)
        self._edge_factor = float(np.clip((edge-.01)/.05,0.,1.))
        self._scale_safe = self._stable >= c.reacquire_frames and edge > .01
        self._scale_gate_reason = ('edge' if edge <= .01 else 'confirming' if self._stable < c.reacquire_frames
                                   else 'edge_slowdown' if edge < .06 else 'ready')
        self._box,self._box_time = box.copy(),obs.timestamp
        if self.reference_height is None and self._scale_safe:
            self.reference_height = float(h/cam.height)
        self._last_observation_time = self._last_good_time = obs.timestamp
        self._reason = 'tracking'
        return True

    def _desired(self, now=None, current_yaw=None):
        c,cam = self.config,self.camera
        u,_,height = self._target
        offset = u-cam.cx
        if abs(offset) < c.pixel_deadband*cam.width:
            offset = 0.
        bearing = math.atan2(offset,cam.fx)
        joint = (self._joint.timestamp is not None
                 and self._joint.samples >= c.reacquire_frames and now is not None
                 and current_yaw is not None and math.isfinite(current_yaw))
        authority,scale_rate = 1.,self._scale_rate
        if joint:
            turn_rate = max(abs(self.motion.velocity[3]),abs(self._measured_yaw_rate))
            self._joint_record = self._joint.predict(now,current_yaw,c.prediction_horizon_s,
                                                     turn_rate,self._edge_margin)
            self._budget_record = dict(self._joint_record,maximum_s=c.prediction_horizon_s,
                                       identity=dict(self._identity.state),method='joint_prediction')
            bearing = self._joint_record['bearing_rad']
            height = self._joint_record['height_fraction']
            scale_rate = self._joint_record['scale_rate_per_s']
            authority = self._joint_record['authority']
            self._prediction = dict(self._joint_record,
                                   center_u_px=cam.cx+cam.fx*math.tan(bearing))
        desired = np.zeros(4)
        desired[3] = np.clip(c.yaw_gain*bearing,-c.max_yaw_rate,c.max_yaw_rate)
        if self._scale_safe and self.reference_height is not None:
            error = math.log(self.reference_height/height)
            drive = max(0.,error-.05-max(0.,scale_rate)*c.response_time)
            # 接近增益与最高速度分开；适度转弯连续减速，不设 0.5rad 停走开关。
            desired[0] = min(c.max_forward_speed,c.forward_gain*drive)*math.cos(bearing)**2*self._edge_factor
            turn_rate = max(abs(desired[3]),abs(self.motion.velocity[3]))
            if turn_rate > 1e-6:
                desired[0] = min(desired[0],c.max_acceleration/turn_rate)
        return desired*authority

    def step(self, obs, now, dt=None, current_yaw=None):
        c = self.config
        dt = 1/c.control_hz if dt is None else dt
        if not np.isfinite([now,dt]).all() or not 0 < dt <= .5:
            raise ValueError('Invalid control time/dt')
        if self._last_control_time is not None and now <= self._last_control_time:
            raise ValueError('Control timestamps must be strictly increasing')
        self._last_control_time = now
        if current_yaw is not None and math.isfinite(current_yaw):
            if self._previous_yaw is not None:
                self._measured_yaw_rate = angle(current_yaw-self._previous_yaw)/dt
            self._previous_yaw = current_yaw
        fresh = obs is not None and np.isfinite(obs.timestamp) and 0 <= now-obs.timestamp <= c.max_observation_age
        if not fresh:
            self._reason = 'stale_observation' if obs else 'waiting_for_target'
        elif obs.frame_id != self._last_frame:
            if self._last_observation_time is not None and obs.timestamp < self._last_observation_time:
                self._reason = 'out_of_order_observation'
            else:
                self._accept_observation(obs)
        desired = np.zeros(4)
        self._prediction = None
        self._budget_record = None
        self._joint_record = None
        coasting = fresh and self._can_coast(now)
        if fresh and (self._reason == 'tracking' or coasting):
            desired = self._desired(now,current_yaw)
        if self._joint_record is not None:
            if self._joint_record['authority'] <= 0:
                self._reason = 'prediction_expired'
                coasting = False
        desired = np.clip(desired,-self.motion.limits,self.motion.limits)
        previous_acc = self.motion.acceleration.copy()
        command = self.motion.step(desired,dt)
        record = dict(timestamp=float(now), frame_id=obs.frame_id if obs else None, dt=float(dt),
                    status='coasting' if coasting else self._reason, observation_reason=self._reason,
                    desired_velocity_mps=desired[:3].tolist(),
                    action_3d=dict(frame='body_forward_right_up',velocity_mps=command[:3].tolist(),
                                   yaw_rate_rad_s=float(command[3]),duration_s=float(dt)),
                    acceleration=self.motion.acceleration.tolist(),
                    jerk=((self.motion.acceleration-previous_acc)/dt).tolist())
        record.update(reference_height_fraction=self.reference_height,
                      bearing_prediction=self._prediction,
                      prediction_enabled=True,
                      prediction_budget=self._budget_record,
                      joint_prediction=self._joint_record,
                      identity_evidence=dict(self._identity.state),
                      filtered_target_uv_height_fraction=None if self._target is None else self._target.tolist(),
                      target_height_fraction=None if self._target is None else float(self._target[2]),
                      scale_rate_per_s=float(self._scale_rate),stable_frames=int(self._stable),
                      last_good_age_s=None if self._last_good_time is None else now-self._last_good_time,
                      scale_gate_reason=self._scale_gate_reason,edge_speed_factor=self._edge_factor)
        return record
