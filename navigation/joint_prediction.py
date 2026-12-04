"""异步方位/对数尺度状态；仅使用现有框、相机朝向和身份证据。"""
import math


def angle(value):
    return math.atan2(math.sin(value), math.cos(value))


class JointPrediction:
    def __init__(self):
        self.timestamp = None
        self.bearing = self.scale = self.bearing_rate = self.scale_rate = 0.
        self.bearing_error = self.scale_error = 0.
        self.samples = 0
        self.last_update = None

    def update(self, timestamp, bearing, log_scale, identity, reset=False):
        dt = 0. if self.timestamp is None else timestamp-self.timestamp
        reset = reset or self.timestamp is None or not 0 < dt <= .6
        eb = es = 0.
        if reset and self.timestamp is not None and identity.get('state') == 'conflict':
            self.last_update = dict(accepted=False,reason='identity_conflict_on_reset')
            return False
        if not reset:
            pb = self.bearing+self.bearing_rate*dt
            ps = self.scale+self.scale_rate*dt
            eb, es = angle(bearing-pb), log_scale-ps
            # 外观变化本身不停车；只有身份冲突与显著运动异常共同出现才隔离。
            suspect = (identity.get('state') == 'conflict' and
                       (abs(eb) > max(.08,4*self.bearing_error) or
                        abs(es) > max(.15,4*self.scale_error)))
            if suspect:
                self.last_update = dict(accepted=False,reason='identity_and_motion_conflict',
                                        bearing_residual_rad=eb,log_scale_residual=es)
                return False
            # alpha-beta 更新；速率来自事前残差，按时间常数适配不同视觉帧率。
            alpha = -math.expm1(-dt/.08)
            beta = .5*alpha*alpha
            self.bearing = pb+alpha*eb
            self.scale = ps+alpha*es
            self.bearing_rate = max(-.8,min(.8,self.bearing_rate+beta*eb/dt))
            self.scale_rate = max(-1.,min(1.,self.scale_rate+beta*es/dt))
            self.bearing_error = .8*self.bearing_error+.2*abs(eb)
            self.scale_error = .8*self.scale_error+.2*abs(es)
        else:
            self.bearing,self.scale = bearing,log_scale
            self.bearing_rate = self.scale_rate = 0.
            self.bearing_error = self.scale_error = 0.
            self.samples = 0
        self.timestamp = timestamp
        self.samples += 1
        self.last_update = dict(accepted=True,reason='reset' if reset else 'updated',
                                bearing_residual_rad=eb,log_scale_residual=es)
        return True

    def predict(self, now, yaw, maximum_s, turn_rate, edge_margin):
        age = max(0.,now-self.timestamp)
        # 误差容限是工程预算，尚不是经过覆盖率校准的概率置信区间。
        motion = 1./(1.+(self.bearing_error/.06)**2+(self.scale_error/.12)**2)
        turn = 1./(1.+(abs(turn_rate)/.6)**2)
        edge = max(0.,min(1.,(edge_margin-.01)/.05))
        horizon = maximum_s*motion*turn*edge
        # 超出预算后冻结外推终点并用 smoothstep 衰减请求，禁止退回旧框全速前进。
        extrapolation = min(age,horizon)
        fade_s = .15
        q = max(0.,min(1.,(age-horizon)/fade_s))
        authority = 1.-q*q*(3.-2.*q)
        bearing = max(-1.2,min(1.2,angle(self.bearing+self.bearing_rate*extrapolation-yaw)))
        height = math.exp(max(-12.,min(0.,self.scale+self.scale_rate*extrapolation)))
        return dict(active=authority>0.,age_s=age,horizon_s=extrapolation,
                    effective_horizon_s=horizon,authority=authority,
                    bearing_rad=bearing,height_fraction=height,
                    scale_rate_per_s=self.scale_rate,world_bearing_rate_rad_s=self.bearing_rate,
                    bearing_error_ema_rad=self.bearing_error,log_scale_error_ema=self.scale_error,
                    motion_factor=motion,turn_factor=turn,edge_factor=edge,
                    update=self.last_update)
