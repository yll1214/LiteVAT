"""PX4 NED 控制、Gazebo 图像输入及 Offboard 起飞/悬停。"""
import math
import os
import threading
import time

import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image, CameraInfo
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleStatus,
                          VehicleCommand, VehicleLocalPosition, VehicleAttitude)

CAMERA_TOPIC = '/world/default/model/x500_mono_cam_0/link/camera_link/sensor/camera/image'
CAMERA_INFO_TOPIC = CAMERA_TOPIC.rsplit('/', 1)[0]+'/camera_info'
ATTITUDE_TOPIC = '/fmu/out/vehicle_attitude'
LOCAL_POS_TOPIC = '/fmu/out/vehicle_local_position_v1'
STATUS_TOPIC = '/fmu/out/vehicle_status_v4'
TAKEOFF_HEIGHT = float(os.environ.get('TAKEOFF_HEIGHT', '2.0'))
CMD_ARM, CMD_SET_MODE = 400, 176
MODE_OFFBOARD, MODE_POSCTL = 6, 3
HB_DT, PRESTREAM_SEC, CMD_RETRY_SEC = .02, 2., .5
TAKEOFF_THRESH, STABILIZE_SEC = .15, 2.
POSE_TIMEOUT, STATUS_TIMEOUT = 1., 2.5


class TelemetryError(RuntimeError):
    """保留遥测快照，便于在退出后定位是哪一路数据失效。"""
    def __init__(self, state):
        self.state = state
        super().__init__(f'PX4 telemetry unavailable: {state}')


def ros_image_to_bgr(msg):
    h, w, step = msg.height, msg.width, msg.step
    if h == 0 or w == 0 or step == 0:
        return None
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc in ('bgr8', '8uc3'):
        img = arr.reshape(h, w, 3) if step == w*3 else arr.reshape(h, step)[:, :w*3].reshape(h, w, 3)
    elif enc == 'rgb8':
        img = arr.reshape(h, w, 3) if step == w*3 else arr.reshape(h, step)[:, :w*3].reshape(h, w, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif enc in ('mono8', '8uc1'):
        img = cv2.cvtColor(arr.reshape(h, step)[:, :w], cv2.COLOR_GRAY2BGR)
    else:
        return None
    return np.ascontiguousarray(img)


def bgr_to_image_msg(img, stamp):
    h, w = img.shape[:2]
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = 'camera'
    msg.height, msg.width = h, w
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = w * 3
    # 避免 data=bytes 触发 ROS 消息 setter 的逐字节 Python 校验。
    msg.data.frombytes(img.tobytes())
    return msg


class PX4IO(Node):
    def __init__(self, control_hz=20.0):
        super().__init__('mvlm_runner')
        self.control_hz = control_hz
        self.cur_n = self.cur_e = self.cur_z = 0.0
        self.cur_yaw = 0.0
        self.home_n = self.home_e = 0.0
        self.z_lock = 0.0
        self.pos_ok = self.home_set = False
        self.nav_state = self.arming_state = 0
        self.cam_info = None
        self.cur_vn = self.cur_ve = self.cur_vz = 0.0
        self._pos_t = self._att_t = self._status_t = 0.0
        self._hold_xy = None
        self._rest_since = None
        self._yaw_target = None
        self._last_send_t = None
        self.control_mode = 'position'

        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._frame_t = 0.0
        self._frame_seq = 0
        self._last_capture_seq = 0
        self.capture_timing = {}
        self.capture_metadata = {}
        self.last_setpoint = None
        self.position_sample = self.attitude_sample = None
        self._image_messages = 0
        self._last_image_error = None

        self._closed = False
        self._hb_stop = threading.Event()

        sensor_qos = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                                durability=QoSDurabilityPolicy.VOLATILE,
                                history=QoSHistoryPolicy.KEEP_LAST, depth=1)
        cb = ReentrantCallbackGroup()
        self.create_subscription(VehicleStatus, STATUS_TOPIC, self._on_status, sensor_qos, callback_group=cb)
        self.create_subscription(VehicleLocalPosition, LOCAL_POS_TOPIC, self._on_pos, sensor_qos, callback_group=cb)
        self.create_subscription(VehicleAttitude, ATTITUDE_TOPIC, self._on_att, sensor_qos, callback_group=cb)
        self.create_subscription(Image, CAMERA_TOPIC, self._on_image, sensor_qos, callback_group=cb)
        self.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, self._on_cam_info, sensor_qos, callback_group=cb)

        self.pub_offboard = self.create_publisher(OffboardControlMode, 'fmu/in/offboard_control_mode', sensor_qos)
        self.pub_setpoint = self.create_publisher(TrajectorySetpoint, 'fmu/in/trajectory_setpoint', sensor_qos)
        self.pub_cmd      = self.create_publisher(VehicleCommand, 'fmu/in/vehicle_command', sensor_qos)
        self.pub_debug    = self.create_publisher(Image, '/mvlm/tracked_image', sensor_qos)

        self._executor = MultiThreadedExecutor(num_threads=3)
        self._executor.add_node(self)
        threading.Thread(target=self._executor.spin, daemon=True).start()
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()

    # ---- 回调 ----
    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _on_status(self, msg):
        self.nav_state, self.arming_state = msg.nav_state, msg.arming_state
        self._status_t = time.monotonic()

    def _on_pos(self, msg):
        self._position_flags = dict(xy_valid=bool(msg.xy_valid),z_valid=bool(msg.z_valid),
                                    finite=bool(np.isfinite([msg.x,msg.y,msg.z]).all()))
        if not all(self._position_flags.values()):
            self.pos_ok = False
            return
        self.pos_ok = True
        self._pos_t = time.monotonic()
        self.cur_n, self.cur_e, self.cur_z = msg.x, msg.y, msg.z
        self.cur_vn, self.cur_ve, self.cur_vz = msg.vx, msg.vy, msg.vz
        self.position_sample = dict(received_monotonic_s=self._pos_t,
            timestamp_px4_us=int(msg.timestamp),position_ned_m=[msg.x,msg.y,msg.z],
            velocity_ned_mps=[msg.vx,msg.vy,msg.vz],
            xy_reset_counter=getattr(msg,'xy_reset_counter',None),
            z_reset_counter=getattr(msg,'z_reset_counter',None))
        if not self.home_set:
            self.home_n, self.home_e = self.cur_n, self.cur_e
            self.home_set = True

    def _on_att(self, msg):
        w, x, y, z = msg.q
        if not np.isfinite(msg.q).all():
            return
        self.cur_yaw = math.atan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z))
        self._att_t = time.monotonic()
        self.attitude_sample = dict(received_monotonic_s=self._att_t,
            timestamp_px4_us=int(msg.timestamp),quaternion_wxyz=list(msg.q),yaw_rad=self.cur_yaw)

    def _on_image(self, msg):
        self._image_messages += 1
        # 回调只交换消息引用；颜色转换放到感知线程，避免占用遥测回调线程。
        with self._frame_lock:
            self._latest_frame = msg
            self._frame_t = time.monotonic()
            self._frame_yaw = getattr(self,'cur_yaw',None)
            self._frame_seq += 1

    def _on_cam_info(self, msg):
        self.cam_info = msg

    def _heartbeat_loop(self):
        while not self._hb_stop.is_set():
            try:
                m = OffboardControlMode()
                m.timestamp = self._now_us()
                # 高度始终采用位置控制；水平是否采用速度由 setpoint 的 NaN 决定。
                m.position = True
                self.pub_offboard.publish(m)
            except Exception:
                pass
            self._hb_stop.wait(HB_DT)

    # ---- 发布 ----
    def _send_command(self, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.timestamp = self._now_us()
        m.param1, m.param2 = float(p1), float(p2)
        m.command = cmd
        m.target_system = m.target_component = 1
        m.source_system = m.source_component = 1
        m.from_external = True
        self.pub_cmd.publish(m)

    def _send_setpoint(self, n, e, z, yaw_rate=0.0, velocity=None):
        m = TrajectorySetpoint()
        m.timestamp = self._now_us()
        m.position = [float(n), float(e), float(z)]
        m.velocity = [float('nan')] * 3 if velocity is None else list(velocity)
        m.acceleration = m.jerk = [float('nan')] * 3
        if self._yaw_target is None:
            self._yaw_target = self.cur_yaw
        m.yaw = float(self._yaw_target)
        m.yawspeed = float(yaw_rate)
        self.pub_setpoint.publish(m)
        self.last_setpoint = dict(published_monotonic_s=time.monotonic(),
                                 position_ned_m=list(m.position),velocity_ned_mps=list(m.velocity),
                                 yaw_rad=m.yaw,yaw_rate_rad_s=m.yawspeed)

    def publish_tracked(self, frame_bgr, bbox=None, text=None):
        """把画好 bbox 的帧发布到 /mvlm/tracked_image"""
        if self.pub_debug.get_subscription_count() == 0:
            return
        img = frame_bgr.copy()
        if bbox is not None:
            try:
                x, y, w, h = map(int, bbox)
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            except Exception:
                pass
        if text:
            cv2.putText(img, text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        try:
            self.pub_debug.publish(bgr_to_image_msg(img, self.get_clock().now().to_msg()))
        except Exception:
            pass

    # ---- 对外接口 ----
    def capture(self, timeout=10.0):
        started = time.monotonic()
        with self._frame_lock:
            seq = self._last_capture_seq
        deadline = started + timeout
        while time.monotonic() < deadline:
            with self._frame_lock:
                if self._frame_seq > seq and self._latest_frame is not None:
                    seq = self._frame_seq
                    self._last_capture_seq = seq
                    message, timestamp = self._latest_frame, self._frame_t
                    received_yaw = getattr(self,'_frame_yaw',None)
                else:
                    message = None
            if message is not None:
                decoding = time.monotonic()
                try:
                    frame = ros_image_to_bgr(message)
                    if frame is None:
                        raise ValueError(f'unsupported/empty image: {message.encoding}')
                    self._last_image_error = None
                    result = frame.copy()
                    self.capture_timing = dict(wait_s=decoding-started,
                                               decode_s=time.monotonic()-decoding,
                                               camera_frame_seq=seq)
                    self.capture_metadata = dict(sequence=seq,width=message.width,height=message.height,
                        received_yaw_rad=received_yaw,
                        frame_id=message.header.frame_id,
                        stamp_ros_s=message.header.stamp.sec+message.header.stamp.nanosec*1e-9)
                    return result, timestamp
                except Exception as exc:
                    self._last_image_error = f'{type(exc).__name__}: {exc}'
            time.sleep(0.01)
        try:
            publishers = self.count_publishers(CAMERA_TOPIC)
            image_topics = [name for name, types in self.get_topic_names_and_types()
                            if 'sensor_msgs/msg/Image' in types][:10]
        except Exception:
            publishers, image_topics = 'unknown', []
        raise TimeoutError(
            f'no frame from {CAMERA_TOPIC} in {timeout}s; '
            f'ROS publishers={publishers}, received_image_messages={self._image_messages}, '
            f'decode_error={self._last_image_error}; visible_image_topics={image_topics}. '
            'Check Gazebo is unpaused, the exact gz topic name, and bridge output. '
            'If SHM transport fails, try navigation/fastdds_udp.xml on BOTH bridge and runner.')

    def wait_position(self, timeout=60.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            now = time.monotonic()
            if (self.pos_ok and self.home_set and now-self._pos_t < 1.0
                    and self._att_t > 0 and now-self._att_t < 1.0
                    and self._status_t > 0 and now-self._status_t < 1.0):
                return
            time.sleep(0.05)
        raise TimeoutError('PX4 position/attitude/status not ready or stale; check topic versions')

    def start_flight(self):
        self._yaw_target = self.cur_yaw
        # 预发 setpoint
        t0 = time.monotonic()
        while time.monotonic() - t0 < PRESTREAM_SEC:
            self._send_setpoint(self.cur_n, self.cur_e, self.cur_z)
            time.sleep(HB_DT)

        # ARM + OFFBOARD
        self.z_lock = self.cur_z - TAKEOFF_HEIGHT
        t0, last_cmd, last_print = time.monotonic(), 0.0, time.monotonic()
        while True:
            self._send_setpoint(self.cur_n, self.cur_e, self.cur_z)
            now = time.monotonic()
            if now - last_cmd >= CMD_RETRY_SEC:
                last_cmd = now
                if self.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                    self._send_command(CMD_ARM, 1.0)
                if self.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                    self._send_command(CMD_SET_MODE, 1.0, float(MODE_OFFBOARD))
            if now - last_print >= 2.0:
                last_print = now
                print(f'[PX4] wait arm={self.arming_state} nav={self.nav_state}',
                      flush=True)
            if (self.arming_state == VehicleStatus.ARMING_STATE_ARMED
                    and self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD):
                break
            if now - t0 > 15.0:
                raise RuntimeError(
                    f'arm/offboard timeout: arm={self.arming_state} nav={self.nav_state}')
            time.sleep(HB_DT)
        print('[PX4] armed & offboard', flush=True)

        # 起飞
        t0 = time.monotonic()
        while True:
            self._send_setpoint(self.home_n, self.home_e, self.z_lock)
            if abs(self.cur_z - self.z_lock) < TAKEOFF_THRESH:
                break
            if time.monotonic() - t0 > 25.0:
                raise RuntimeError('takeoff timeout (25s)')
            time.sleep(HB_DT)
        print(f'[PX4] reached z={self.cur_z:.2f}', flush=True)

        # 稳定
        t0 = time.monotonic()
        while time.monotonic() - t0 < STABILIZE_SEC:
            self._send_setpoint(self.home_n, self.home_e, self.z_lock)
            time.sleep(HB_DT)
        print('[PX4] stabilized', flush=True)

    def telemetry_status(self, now=None):
        now = time.monotonic() if now is None else now
        ages = {name:max(0.,now-timestamp) if timestamp else None for name,timestamp in
                (('position_age_s',self._pos_t),('attitude_age_s',self._att_t),('status_age_s',self._status_t))}
        faults = []
        if not self.pos_ok:
            faults.append('invalid_position')
        for name,limit in (('position_age_s',POSE_TIMEOUT),('attitude_age_s',POSE_TIMEOUT),
                           ('status_age_s',STATUS_TIMEOUT)):
            if ages[name] is None or ages[name] > limit:
                faults.append(name)
        return dict(**ages,position_valid=bool(self.pos_ok),nav_state=int(self.nav_state),
                    arming_state=int(self.arming_state),faults=faults,
                    position_flags=getattr(self,'_position_flags',None),
                    pose_timeout_s=POSE_TIMEOUT,status_timeout_s=STATUS_TIMEOUT)

    def send_tracking(self, action_3d):
        now = time.monotonic()
        if self.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            raise RuntimeError(f'PX4 left OFFBOARD: nav={self.nav_state}, arm={self.arming_state}')
        state = self.telemetry_status(now)
        if state['faults']:
            raise TelemetryError(state)
        vel = action_3d.get('velocity_mps') or [0.0, 0.0, 0.0]
        yaw_rate = float(action_3d.get('yaw_rate_rad_s', 0.0))
        vf, vr = float(vel[0]), float(vel[1])
        if not np.isfinite([vf, vr, yaw_rate]).all():
            raise ValueError('Non-finite tracking command')
        dt = 1.0/self.control_hz if self._last_send_t is None else now-self._last_send_t
        self._last_send_t = now
        if not 0 < dt <= .5:
            raise RuntimeError(f'PX4 command interval invalid: {dt:.3f}s')
        if self._yaw_target is None:
            self._yaw_target = self.cur_yaw
        self._yaw_target = math.atan2(math.sin(self._yaw_target+yaw_rate*dt),
                                     math.cos(self._yaw_target+yaw_rate*dt))
        cy, sy = math.cos(self.cur_yaw), math.sin(self.cur_yaw)
        vn, ve = vf*cy - vr*sy, vf*sy + vr*cy
        command_speed = math.hypot(vf, vr)
        measured_speed = math.hypot(self.cur_vn, self.cur_ve)
        # 先以速度控制制动，接近静止并持续 0.4s 后才锁位置。
        # 悬停退出门限略高，防止滤波器零点附近的小指令反复切模式。
        if command_speed < .01 and measured_speed < .10:
            if self._rest_since is None:
                self._rest_since = now
        else:
            self._rest_since = None
        keep_hold = self._hold_xy is not None and command_speed < .03
        settled = self._rest_since is not None and now-self._rest_since >= .4
        if keep_hold or settled:
            self.hold(yaw_rate)
        else:
            self._hold_xy = None
            self.control_mode = 'velocity_xy/position_z'
            # PX4 TrajectorySetpoint 使用世界 NED，不能直接填机体系速度。
            self._send_setpoint(float('nan'), float('nan'), self.z_lock,
                                yaw_rate, [float(vn), float(ve), float('nan')])

    def hold(self, yaw_rate=0.0):
        if self._hold_xy is None:
            self._hold_xy = (self.cur_n, self.cur_e)
        self.control_mode = 'hold'
        self._send_setpoint(*self._hold_xy, self.z_lock, yaw_rate)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                for _ in range(20):
                    self._send_command(CMD_SET_MODE, 1.0, float(MODE_POSCTL))
                    time.sleep(0.05)
                    if self.nav_state == VehicleStatus.NAVIGATION_STATE_POSCTL:
                        break
                confirmed = self.nav_state == VehicleStatus.NAVIGATION_STATE_POSCTL
                print('[PX4] POSCTL confirmed' if confirmed else
                      f'[PX4] POSCTL requested; not confirmed (last nav={self.nav_state})',flush=True)
        except Exception:
            pass
        finally:
            self._hb_stop.set()
            try:
                self._executor.shutdown(timeout_sec=2.0)
            except Exception:
                pass
