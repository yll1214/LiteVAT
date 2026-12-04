"""PX4/Gazebo 入口：python -m offboard_control.navigation.runner 'the person in green'。"""
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

import cv2
import rclpy

from .controller import ImageSpacePlanner
from .core import Camera, Observation, PlannerConfig
from .px4_io import HB_DT, PX4IO
from .tracker import MVLM_ROOT, MVLMTracker
from .flight_log import WindowRates, utc_now, write_row, clean
from .rate_control import AdaptiveControlRate

CAMERA_HFOV = 1.736
PROCESS_HEIGHT = int(os.environ.get('PROCESS_HEIGHT','480'))
TARGET_HEIGHT_FRACTION = float(os.environ.get('TARGET_HEIGHT_FRACTION','.40'))
MAX_SECONDS = 600.


def load_planner_cfg():
    return PlannerConfig(**json.loads(Path(__file__).with_name('config_2d.json').read_text()))


def processing_size(frame, max_h):
    h,w = frame.shape[:2]
    height = min(max_h,300) if h < 300 else min(h,max_h)
    return max(2,round(w*height/h)),height


def build_camera(node, w, h):
    deadline = time.monotonic()+3.
    while node.cam_info is None and time.monotonic() < deadline:
        time.sleep(.1)
    info = node.cam_info
    if info is not None:
        try:
            k = info.k
            return Camera(info.width,info.height,float(k[0]),float(k[4]),float(k[2]),float(k[5])).resized(w,h)
        except ValueError:
            print('[Camera] invalid camera_info; using fallback',flush=True)
    return Camera.from_hfov(w,h,math.degrees(CAMERA_HFOV))


class PerceptionWorker:
    """独立推理，只交换最新结果；置信度不参与有效框判定。"""
    def __init__(self, source, camera, tracker, output_dir=None):
        self.source,self.camera,self.tracker = source,camera,tracker
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.latest = self.error = None
        self.recover = False
        self.output_dir = output_dir
        self.thread = threading.Thread(target=self._run,daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        last_reacquire,frame_id = -math.inf,0
        frame_log = None
        try:
            if self.output_dir is not None:
                frame_log = (self.output_dir/'observations.jsonl').open('a',buffering=1)
            while not self.stop_event.is_set():
                cycle_started = time.monotonic()
                frame,timestamp = self.source.capture()
                captured = time.monotonic()
                frame = cv2.resize(frame,(self.camera.width,self.camera.height))
                resized = time.monotonic()
                with self.lock:
                    recover = self.recover
                relocalized = False
                if not self.tracker.initialized:
                    self.tracker.initialize(frame)
                elif recover and timestamp-last_reacquire >= 2.:
                    relocalized = self.tracker.reacquire()
                    last_reacquire = timestamp
                tracking_started = time.monotonic()
                bbox,confidence = self.tracker.track(frame)
                finished = time.monotonic()
                timing = dict(self.source.capture_timing,capture=captured-timestamp,
                              tracking=finished-captured,resize_s=resized-captured,
                              initialize_s=tracking_started-resized,
                              model_tracking_s=finished-tracking_started)
                obs = Observation(timestamp,frame_id,bbox,confidence,relocalized,
                                  timing,self.tracker.last_diagnostics,finished,
                                  dict(getattr(self.source,'capture_metadata',{})))
                obs.identity_evidence = getattr(self.tracker,'last_identity_evidence',None)
                with self.lock:
                    self.latest = obs
                score = '--' if confidence is None else f'{confidence:.2f}'
                with suppress(Exception):
                    self.source.publish_tracked(frame,bbox,f'conf={score} infer={finished-captured:.2f}s')
                with self.lock:
                    obs.perception_seconds = dict(timing,debug_publish_s=time.monotonic()-finished,
                                                   cycle_s=time.monotonic()-cycle_started)
                if frame_log is not None:
                    write_row(frame_log,dict(schema_version=2,utc=utc_now(),
                        frame_id=frame_id,received_monotonic_s=timestamp,result_monotonic_s=finished,
                        source_image=obs.source_image,bbox_xywh_px=bbox,confidence=confidence,
                        identity_evidence_available=isinstance(obs.identity_evidence,dict),
                        language_margin=(obs.identity_evidence or {}).get('language_margin'),
                        relocalized=relocalized,timing_s=obs.perception_seconds,
                        tracker_diagnostics=obs.tracker_diagnostics))
                frame_id += 1
        except Exception:
            with self.lock:
                self.error = traceback.format_exc()
        finally:
            if frame_log is not None:
                frame_log.close()

    def get(self):
        with self.lock:
            return self.latest,self.error

    def request_reacquisition(self, recover):
        with self.lock:
            self.recover = recover

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=6.)


def diagnostic(record, obs, node, elapsed, device):
    status,gate = record['status'],record['scale_gate_reason']
    stop = (status if status != 'tracking' else gate if gate not in ('ready','edge_slowdown')
            else 'target_size_or_alignment' if record['desired_velocity_mps'][0] <= 0 else 'none')
    box = obs.bbox if obs is not None else None
    center = None if box is None else [float(box[0]+box[2]/2),float(box[1]+box[3]/2)]
    prediction = record.get('bearing_prediction')
    return dict(schema_version=2,utc=utc_now(),control_monotonic_s=record['timestamp'],
        elapsed=elapsed,status=status,stop_reason=stop,device=device,
        drone=dict(position_ned_m=[node.cur_n,node.cur_e,node.cur_z],
                   position_sample=getattr(node,'position_sample',None),
                   attitude_sample=getattr(node,'attitude_sample',None),
                   home_ne_m=[node.home_n,node.home_e],height_lock_ned_m=node.z_lock,
                   speed_horizontal_mps=math.hypot(node.cur_vn,node.cur_ve)),
        target=dict(observed_center_uv_px=center,
                    filtered_uv_height_fraction=record.get('filtered_target_uv_height_fraction'),
                    observation_received_monotonic_s=obs.timestamp if obs else None,
                    result_monotonic_s=obs.result_monotonic_s if obs else None,
                    source_image=obs.source_image if obs else None,
                    predicted_center_uv_px=None if prediction is None else
                        [prediction['center_u_px'],record['filtered_target_uv_height_fraction'][1]],
                    predicted_position_ned_m=None,bearing_prediction=prediction,
                    prediction_budget=record.get('prediction_budget'),
                    joint_prediction=record.get('joint_prediction'),
                    identity_evidence=record.get('identity_evidence'),
                    prediction_enabled=record.get('prediction_enabled',False),
                    prediction_active=prediction is not None,
                    position_3d_available=False),
        sent_setpoint=getattr(node,'last_setpoint',None),
        age=record['timestamp']-obs.timestamp if obs else -1,
        age_scope='ROS image reception to control',
        perception_timing=obs.perception_seconds if obs else None,
        control_compute_s=record.get('control_compute_s'),command_publish_s=record.get('command_publish_s'),
        camera_received_count=getattr(node,'_image_messages',None),
        inference_s=(obs.perception_seconds or {}).get('tracking',0.) if obs else 0.,
        confidence=obs.confidence if obs else None,confidence_used_for_control=False,
        bbox=obs.bbox if obs else None,
        rejection=(obs.tracker_diagnostics or {}).get('rejection_reason') if obs else None,
        frame_id=record['frame_id'],dt=record['dt'],action=record['action_3d'],
        desired_velocity_mps=record['desired_velocity_mps'],scale_gate=gate,
        target_height_fraction=record['target_height_fraction'],
        stable_frames=record['stable_frames'],scale_rate_per_s=record['scale_rate_per_s'],
        last_good_age_s=record['last_good_age_s'],observation_reason=record['observation_reason'],
        edge_speed_factor=record['edge_speed_factor'],nav=node.nav_state,control=node.control_mode,
        measured_velocity_ned=[node.cur_vn,node.cur_ve,node.cur_vz],
        measured_yaw=node.cur_yaw,target_yaw=node._yaw_target,
        acceleration=record['acceleration'],jerk=record['jerk'],telemetry=node.telemetry_status())


def run(language, output_dir):
    if PROCESS_HEIGHT < 224:
        raise ValueError('PROCESS_HEIGHT must be at least 224')
    if not math.isfinite(TARGET_HEIGHT_FRACTION) or not 0 < TARGET_HEIGHT_FRACTION < .8:
        raise ValueError('TARGET_HEIGHT_FRACTION must be between 0 and 0.8')
    config = load_planner_cfg()
    rate_control = AdaptiveControlRate(config.control_hz)
    tracker = MVLMTracker(language,device=os.environ.get('TRACKER_DEVICE','auto'))
    node,worker = PX4IO(rate_control.hz),None
    started = None
    try:
        node.wait_position()
        first,_ = node.capture()
        w,h = processing_size(first,PROCESS_HEIGHT)
        camera = build_camera(node,w,h)
        planner = ImageSpacePlanner(camera,config)
        planner.reference_height = TARGET_HEIGHT_FRACTION
        metadata = dict(schema_version=2,utc=utc_now(),language=language,device=tracker.device,
                        planner_config=asdict(config),processing_camera=asdict(camera),
                        target_height_fraction=TARGET_HEIGHT_FRACTION,
                        camera_info_received=node.cam_info is not None,
                        original_camera_info=None if node.cam_info is None else dict(
                            width=node.cam_info.width,height=node.cam_info.height,
                            k=list(node.cam_info.k),d=list(node.cam_info.d),
                            r=list(node.cam_info.r),p=list(node.cam_info.p),
                            distortion_model=node.cam_info.distortion_model),
                        prediction_enabled=True,joint_prediction=True,async_perception=True,
                        control_hz=rate_control.hz,offboard_hz=1/HB_DT,
                        rate_control=rate_control.snapshot(),position_3d_available=False)
        (output_dir/'metadata.json').write_text(json.dumps(clean(metadata),ensure_ascii=False,indent=2))
        print(f'[Planner] confidence gate=OFF; max speed={config.max_forward_speed:.1f}m/s; '
              f'forward gain={config.forward_gain:.2f}; target size={TARGET_HEIGHT_FRACTION:.2f}; '
              f'joint prediction=ON; horizon<={config.prediction_horizon_s:.2f}s; '
              f'perception=async latest; control=auto '
              f'{rate_control.minimum_hz:.0f}-{rate_control.maximum_hz:.0f}Hz '
              f'(initial {rate_control.hz:.1f}Hz); '
              f'offboard={1/HB_DT:.1f}Hz',flush=True)
        node.start_flight()
        worker = PerceptionWorker(node,camera,tracker,output_dir)
        worker.start()
        dt = 1/rate_control.hz
        started = deadline = time.monotonic()
        last_tick,last_print = None,started-1.
        rates,control_tick = WindowRates(),0
        last_frame = None
        with (output_dir/'diagnostics.jsonl').open('a',buffering=1) as log:
            while time.monotonic()-started < MAX_SECONDS:
                now = time.monotonic()
                if now < deadline:
                    time.sleep(min(deadline-now,dt))
                    continue
                actual_dt = dt if last_tick is None else now-last_tick
                last_tick = now
                if actual_dt > .5:
                    raise RuntimeError(f'control loop stalled {actual_dt:.3f}s')
                obs,error = worker.get()
                if error:
                    raise RuntimeError('perception failed:\n'+error)
                target_hz = rate_control.update(now,obs)
                node.control_hz = target_hz
                dt = 1/target_hz
                planning = time.monotonic()
                record = planner.step(obs,now,actual_dt,current_yaw=getattr(node,'cur_yaw',None))
                record['control_compute_s'] = time.monotonic()-planning
                recover = (record['status'] in ('target_lost','invalid_bbox','geometry_outlier','prediction_outlier')
                           and planner.needs_reacquisition(now))
                worker.request_reacquisition(recover)
                publishing = time.monotonic()
                node.send_tracking(record['action_3d'])
                record['command_publish_s'] = time.monotonic()-publishing
                row = diagnostic(record,obs,node,now-started,tracker.device)
                control_tick += 1
                row['control_tick'] = control_tick
                row['new_observation'] = obs is not None and obs.frame_id != last_frame
                last_frame = obs.frame_id if obs else None
                row['rates'] = rates.update(now,obs.frame_id+1 if obs else 0,node._image_messages)
                row['rates']['configured_control_hz'] = target_hz
                row['rates']['initial_control_hz'] = config.control_hz
                row['rates']['control_interval_s'] = actual_dt
                row['rate_control'] = rate_control.snapshot()
                write_row(log,row)
                if now-last_print >= 1.:
                    last_print = now
                    action = row['action']
                    print(f'{row["elapsed"]:6.1f}s {row["status"]:20s} age={row["age"]:.2f} '
                          f'v={action["velocity_mps"][0]:.2f} yaw={action["yaw_rate_rad_s"]:.3f} '
                          f'fps={row["rates"]["processed_fps"] or 0.:.1f} '
                          f'control_hz={row["rates"]["control_hz"] or 0.:.1f} '
                          f'target_hz={target_hz:.1f} '
                          f'control={row["control"]} stop={row["stop_reason"]}',flush=True)
                completed = time.monotonic()
                rate_control.record_work(completed-now)
                deadline = max(deadline+dt,completed)
    except Exception as exc:
        failure = dict(error_type=type(exc).__name__,message=str(exc),
                       elapsed=None if started is None else time.monotonic()-started,
                       telemetry=getattr(exc,'state',node.telemetry_status()))
        with suppress(OSError):
            with (output_dir/'failure.json').open('w') as log:
                json.dump(failure,log,ensure_ascii=False,indent=2)
        print(f'[ERROR before cleanup] {failure}',file=sys.stderr,flush=True)
        raise
    finally:
        with suppress(Exception):
            node.hold()
        if worker:
            worker.close()
        node.close()
        node.destroy_node()


def main():
    try:
        language = ' '.join(sys.argv[1:]).strip() if len(sys.argv)>1 else input('目标描述：').strip()
    except (EOFError,KeyboardInterrupt):
        return 1
    if not language:
        print('需要目标描述')
        return 1
    output_dir = MVLM_ROOT/'navigation'/'outputs'/datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True,exist_ok=True)
    print(f'[Language] {language}\n[Output] {output_dir}',flush=True)
    rclpy.init()
    try:
        run(language,output_dir)
    except KeyboardInterrupt:
        print('Stopped by user.')
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
