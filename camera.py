import cv2
import operating_profile as profile
import time
import os
import threading
import copy
import csv
from collections import deque
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
import math

import queue

import mediapipe as mp
import numpy as np
from pipeline_runtime import (SourceFrame, VideoTimestampClock, MediaPipeTimestampClock, PresentationVideoCapture,
                              PresentationWriter, LiveEquivalentPacer, LIVE_MAX_GAP_SECONDS)
from live_stream_hub import LiveStreamHub
from live_camera import LiveCapture
from alert_video import AlertClipWriter, SealedVideoWriter, warm_up as alert_video_warm_up
import media_crypto
from threat_levels import ThreatLedger, BehaviourEvents, DepartureEvidence, DepartureRule, attention_heads, eligible_head_track, visible_edges, LEVEL_NAMES, NOTIFY_US, WATCH_MATCH_SIMILARITY, WATCH_CONFIRMATIONS
# Person-level association and per-person behaviour state (added 2026-11-18).
from association_overlay import AssociationOverlay
from mediapipe_attention import MediapipeAttention, viewer_direction, viewer_vector
from unattributed_hands import UnattributedHandTracker, PREFIX as UNATTRIBUTED_HAND_PREFIX
from person_behaviour import (PersonBehaviour, UNATTRIBUTED, head_direction_label, hand_box_roi_overlap,
                              hand_association_fields, build_persons_state, roi_subject_for_hand)
from visualization import (PersonAnnotation, PersonLayout, draw_hand_markers, external_fallback,
                           normalize_metadata, pack_frame, placement_metadata)
from recording_storage import reserve_pair, remove_empty
from hand_detectors import (HAND_MODES, BOX_HAND_MODES, PINTO_MODES, SINGLE_PASS_MODES,
                            hand_mode_config, recording_stem, load_pinto, release_pinto, preferred_device,
                            associate_hand)

from ultralytics import YOLO
from ultralytics.trackers.basetrack import BaseTrack

# Behavioural learning layer (advisory only, added 2026-11-23). It only READS what this loop already computed and
# is called after alerts are published; Eyecept runs unchanged if it is missing, fails, or is switched off
# (EYECEPT_BEHAVIOUR_LEARNING=off). See behaviour_learning/README.md.
try:
    import behaviour_learning
except Exception as _behaviour_import_error:
    behaviour_learning = None
    print(f'[BEHAVIOUR] layer not loaded: {_behaviour_import_error}', flush=True)

# Ultralytics keeps its ID counter on a process-global class, even when each
# stream owns a separate tracker. Swap it under a lock for each track call.
person_tracker_lock = threading.Lock()

def track_people(model, inference_frame, tracker_state, imgsz=320, device='intel:gpu'):
    with person_tracker_lock:
        previous_counter = BaseTrack._count
        BaseTrack._count = tracker_state.get('next_counter', 0)
        try:
            return model.track(inference_frame, persist=True, tracker='botsort_eyecept.yaml',
                               imgsz=imgsz, classes=[0], conf=tracker_state.get('confidence', 0.25),
                               device=device, verbose=False)
        finally:
            tracker_state['next_counter'] = BaseTrack._count
            BaseTrack._count = previous_counter

# Switch head model using HEAD_MODEL=mediapipe or HEAD_MODEL=directmhp.
profile.validate_environment()
HEAD_MODEL = profile.HEAD if profile.production() else os.getenv("HEAD_MODEL", "mediapipe").lower()
if HEAD_MODEL not in ("mediapipe", "directmhp"):
    raise ValueError(f"Unknown HEAD_MODEL: {HEAD_MODEL}")


import torch
import torch.nn.functional as F

from pi_torchreid.utils import FeatureExtractor

# Model placement (LOCAL / AUTO / NVIDIA_REQUIRED) is decided centrally; see execution_backends.py.
import execution_backends as backends
backends.configure_torch()

import json


from model.query import (
    create_alert,
    get_security_fields,
    log_sms, send_sms_gateway,
)
from sms_delivery import queue_level3_sms

# A/B debugging: selection is per camera; no hand backend runs concurrently.
hand_debug_settings = {}
HAND_YOLO_WEIGHTS = os.path.join(os.path.dirname(__file__), 'hand_models', 'weights', 'hand_yolo.pt')
HAGRID_YOLOV10_WEIGHTS = os.path.join(os.path.dirname(__file__), 'hand_models', 'weights', 'YOLOv10n_hands.pt')
HAND_YOLO11_POSE_WEIGHTS = os.path.join(os.path.dirname(__file__), 'hand_models', 'weights', 'hand_yolo11_pose.pt')

def set_hand_debug_mode(camera_id, model=None, video_path=None, session_id=None, original_filename=None, reid_mode=None,
                        estimated_hands=False, person_debug=False, head_arrows=False, *, departure_rule=DepartureRule()):
    if model is None:
        model = profile.HAND if profile.production() else 'mediapipe'
    if reid_mode is None:
        reid_mode = profile.REID if profile.production() else 'legacy'
    profile.validate_selection(model, reid_mode)
    if model not in HAND_MODES:
        raise ValueError('Unsupported hand model')
    if video_path is not None and not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)
    if reid_mode not in ('legacy', 'experiment_d', 'managed'):
        raise ValueError('Unsupported ReID mode')
    camera_id = int(camera_id)
    replay_state = (get_camera_state(camera_id, replay=True, session_id=session_id)
                    if video_path else None)
    with camera_states_lock:
        if replay_state is not None:
            replay_state['stream_id'] += 1
        key = (camera_id, session_id) if session_id is not None else camera_id
        hand_debug_settings[key] = {'model': model, 'video': video_path, 'session_id': session_id,
                                    'original_filename': original_filename, 'reid_mode': reid_mode,
                                    'estimated_hands': bool(estimated_hands),
                                    'person_debug': bool(person_debug), 'head_arrows': bool(head_arrows),
                                    **departure_rule.settings()}

def get_hand_debug_mode(camera_id, session_id=None):
    with camera_states_lock:
        key = (int(camera_id), session_id) if session_id is not None else int(camera_id)
        return dict(hand_debug_settings.get(key, {'model':profile.HAND if profile.production() else 'yolo_verified',
                                                  'video':None, 'session_id':session_id,
                                                  'reid_mode':profile.REID if profile.production() else 'legacy',
                                                  'estimated_hands': False, 'person_debug': False,
                                                  'head_arrows': False, **DepartureRule().settings()}))

camera_states = {}
replay_camera_states = {}
camera_states_lock = threading.Lock()


def get_camera_state(camera_id, replay=False, session_id=None):
    with camera_states_lock:
        states = replay_camera_states if replay else camera_states
        key = (camera_id, session_id) if replay and session_id is not None else camera_id
        if key not in states:
            states[key] = {
                "roi": None,
                "roi_version": 0,
                "stream_id": 0
            }

        return states[key]


def claim_replay_stream(camera_id, session_id):
    """Bind a replay response to the current configuration before streaming starts."""
    with camera_states_lock:
        key = (camera_id, session_id) if session_id is not None else camera_id
        config = hand_debug_settings.get(key)
        if config is None or not config['video']:
            return None
        state = replay_camera_states[key]
        state['stream_id'] += 1
        return dict(config, stream_id=state['stream_id'])


def stop_camera_stream(camera_id, replay=None, session_id=None):

    if replay is None:
        replay = bool(get_hand_debug_mode(camera_id)['video'])
    state = get_camera_state(camera_id, replay=replay, session_id=session_id)

    with camera_states_lock:
        state["stream_id"] += 1
        if not replay and (capture := live_captures.get(camera_id)) is not None:
            capture.stopping.set()


live_stream_hub = LiveStreamHub(lambda camera_id: stop_camera_stream(camera_id, replay=False))


camera_source = None

last_alert_time = {}

live_captures = {}


def live_capture_status(camera_id):
    with camera_states_lock:
        capture = live_captures.get(camera_id)
    return capture.status() if capture is not None else 'checking'


ALERT_COOLDOWN = 15

# =========================
# Hand
# =========================
HAND_MEDIUM_TIME_LIMIT = 3
HAND_HIGH_TIME_LIMIT = 5
HAND_LOST_GRACE = 3.0

# Head attention toward the protected ROI: a person starts attending when the smoothed 2D angle between the head
# direction and the ROI is at most ATTENTION_ENTRY_DEG, and stops after it stays above ATTENTION_EXIT_DEG for 0.2 s.
# 25/35 degrees (previously 20/30) was chosen on the supplied IP/USB recordings and the scripted T3 trials: it also
# recognises natural viewing (looking down or slightly sideways at the object), while the time credited to people who
# face each other across the object grows only slightly. EYECEPT_ATTENTION_ENTRY_DEG / EYECEPT_ATTENTION_EXIT_DEG
# override it (0 < entry < exit <= 90).
def _attention_angles(default=(25.0, 35.0)):
    try:
        entry = float(os.getenv('EYECEPT_ATTENTION_ENTRY_DEG', default[0]))
        exit_ = float(os.getenv('EYECEPT_ATTENTION_EXIT_DEG', default[1]))
    except ValueError:
        return default
    return (entry, exit_) if 0 < entry < exit_ <= 90 else default


ATTENTION_ENTRY_DEG, ATTENTION_EXIT_DEG = _attention_angles()

# =========================
# Head 
# =========================

FACE_POSE_POINTS = {
    1: (0.0, 0.0, 0.0),
    152: (0.0, -63.6, -12.5),
    33: (-43.3, 32.7, -26.0),
    263: (43.3, 32.7, -26.0),
    61: (-28.9, -28.9, -24.1),
    291: (28.9, -28.9, -24.1),
    199: (0.0, -41.2, -7.1)
}


# for to turn off alerts for now
ENABLE_HAND_ALERTS = True
# Preserve the installation's default opt-out. The Android gateway is only used by live Level 3.
ENABLE_SMS_ALERTS = os.getenv('EYECEPT_SMS_ENABLED', '0').lower() in ('1', 'true', 'yes', 'on')

def publish_hand_alert(replay_mode, *, monitoring_replay=False, **alert):
    """Only Monitoring uploads create replay alerts. SMS is reserved for live alarms."""
    if ENABLE_HAND_ALERTS and (not replay_mode or monitoring_replay):
        if alert.get('level') not in (2, 3):
            return None
        if replay_mode and monitoring_replay and alert['level'] == 3 and os.getenv('EYECEPT_MP4_SMS_DEMO') == '1':
            alert['reason'] += ' [Demo SMS simulated]'
        alert_id = create_alert(**alert)
        if replay_mode:
            return alert_id
        if alert_id is not None and alert['level'] == 3 and ENABLE_SMS_ALERTS:
            # The local alert has already been delivered. The SMS goes out from a background sender (one message
            # per officer per alert, bounded retries), so a slow or unreachable gateway never pauses this camera.
            recipients = [(user_id, normalize_saudi_number(phone)) for user_id, phone in get_security_fields() if phone]
            queued = queue_level3_sms(alert_id, recipients, alert['reason'])
            print(f'[SMS] alert {alert_id}: queued for {queued} Field Security Officer(s)', flush=True)
        return alert_id
    return None

#old ver
#mp_hands = mp.solutions.hands

#new ver
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
VisionRunningMode = mp.tasks.vision.RunningMode

# =========================
# Head 
# =========================
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions


# =========================
# YOLO + PER-CAMERA TRACKING
# =========================

camera_yolo_models = {}
camera_yolo_models_lock = threading.Lock()




def get_camera_yolo_model(camera_id):

    with camera_yolo_models_lock:

        if camera_id not in camera_yolo_models:
            camera_yolo_models[camera_id] = YOLO(
                "yolov8n_openvino_model/"
            )

        return camera_yolo_models[camera_id]

# =========================
# PERSON RE-ID
# =========================
''' OLD CODE 
reid_extractor = FeatureExtractor(
    model_name="osnet_x1_0",
    device="cpu"
)
'''

reid_model_path = os.path.join(
    os.path.dirname(__file__),
    "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
)

class _OsnetEmbedder:
    """OSNet on the backend chosen by EYECEPT_EXECUTION_MODE (LOCAL: CPU as before).

    Embeddings always come back on the CPU, so normalization, similarity, thresholds and every
    Managed ReID decision run exactly as before; only the network itself moves to the GPU.
    """
    def __init__(self, selection):
        self.selection = selection
        self.extractor = FeatureExtractor(
            model_name="osnet_x1_0",
            model_path=reid_model_path,
            device=selection.device
        )
        backends.record(selection)
        if selection.cuda:
            backends.verify_torch_module(selection, self.extractor.model)
            try:
                warm = self.extractor([np.zeros((256, 128, 3), dtype=np.uint8)])
            except Exception as exc:
                message = f'OSNet could not run on {selection.device}: {type(exc).__name__}: {exc}'
                backends.record_failure('osnet', None, message)
                raise backends.AcceleratorUnavailable(message) from exc
            backends.verify_torch_output(selection, warm, extra='warm-up crop')

    def __call__(self, crops):
        with backends.guard(self.selection):
            features = self.extractor(crops)
        return features.cpu() if self.selection.cuda else features


reid_selection = backends.select('osnet', runtime='torch', local_backend='PyTorch CPU', local_device='cpu')
reid_extractor = _OsnetEmbedder(reid_selection)

reid_lock = threading.Lock()

###so sends 1 sms only
sms_sent = False




def set_roi(x1, y1, x2, y2, camera_id=1, replay=False, session_id=None):

    state = get_camera_state(camera_id, replay=replay, session_id=session_id)

    state["roi"] = (
        int(x1),
        int(y1),
        int(x2),
        int(y2)
    )

    state["roi_version"] += 1


def reset_roi(camera_id=1, replay=False, session_id=None):

    state = get_camera_state(camera_id, replay=replay, session_id=session_id)

    state["roi"] = None
    state["roi_version"] += 1


def set_camera(src):
    global camera_source

    camera_source = src





def get_camera():
    return camera_source



def point_inside_roi(x, y, current_roi):
    if not current_roi:
        return False

    x1, y1, x2, y2 = current_roi

    return (
        x1 <= x <= x2 and
        y1 <= y <= y2
    )


def person_inside_roi(person, current_roi):

    if not current_roi:
        return False

    x1, y1, x2, y2, conf = person
    rx1, ry1, rx2, ry2 = current_roi

    intersection_x1 = max(x1, rx1)
    intersection_y1 = max(y1, ry1)
    intersection_x2 = min(x2, rx2)
    intersection_y2 = min(y2, ry2)

    if (
        intersection_x2 <= intersection_x1
        or intersection_y2 <= intersection_y1
    ):
        return False

    intersection_area = (
        (intersection_x2 - intersection_x1) *
        (intersection_y2 - intersection_y1)
    )

    person_area = (
        (x2 - x1) *
        (y2 - y1)
    )

    if person_area <= 0:
        return False

    overlap_ratio = (
        intersection_area / person_area
    )

    return overlap_ratio >= 0.20

def face_inside_roi(face_landmarks, frame, current_roi):
    if not current_roi:
        return False

    h, w = frame.shape[:2]
    nose = face_landmarks[1]
    x = int(nose.x * w)
    y = int(nose.y * h)

    return point_inside_roi(x, y, current_roi)


def head_looks_toward_roi(head_pose, face_landmarks, frame, current_roi):

    if head_pose is None or face_landmarks is None or current_roi is None:
        return False

    h, w = frame.shape[:2]

    # Nose position
    nose = face_landmarks[1]
    nose_x = nose.x * w
    nose_y = nose.y * h

    # Center of the selected ROI
    x1, y1, x2, y2 = current_roi
    roi_x = (x1 + x2) / 2
    roi_y = (y1 + y2) / 2

    # ROI position relative to the nose
    dx = roi_x - nose_x
    dy = roi_y - nose_y

    horizontal_tolerance = w * 0.32
    vertical_tolerance = h * 0.32

    direction = head_pose["direction"]

    if direction == "Looking Left":
        return (
            dx > 0
            and abs(dx) >= 15
            and abs(dx) >= abs(dy) * 0.35
        )

    elif direction == "Looking Right":
        return (
            dx < 0
            and abs(dx) >= 15
            and abs(dx) >= abs(dy) * 0.35
        )

    elif direction == "Looking Up":
        return (
            dy < 0
            and abs(dy) >= 10
            and abs(dy) >= abs(dx) * 0.35
        )

    elif direction == "Looking Down":
        return (
            dy > 0
            and abs(dy) >= 10
            and abs(dy) >= abs(dx) * 0.35
        )

    elif direction == "Looking Forward":
        return (
            abs(dx) <= horizontal_tolerance
            and abs(dy) <= vertical_tolerance
        )

    return False

# DirectMHP head direction as the CAMERA VIEWER sees it (person_behaviour.head_direction_label).
# Verified 2026-11-18: DirectMHP's official forward axis (dx = -sin(yaw), dy = -cos(yaw)*sin(pitch)),
# which the head-ROI geometry below already uses, matches the true facing direction. The former label
# used the subject's own left/right, and the raw pitch sign - reversed for heads turned away from the
# camera, so people looking down were shown as UP. Thresholds (25 deg / 15 deg / 150 deg) are unchanged.
DIRECTMHP_PITCH_POSITIVE_IS_DOWN = False   # kept for reference only; no longer used


def directmhp_direction_label(yaw, pitch):
    """Approximate head direction in the camera image (not verified gaze): LEFT/RIGHT/UP/DOWN of the
    image, FORWARD = toward the camera, AWAY = turned away; combined e.g. 'LEFT + DOWN'."""
    return head_direction_label(yaw, pitch)


# Diagnostic projection follows the forward/Z-axis convention in
# DirectMHP's official demos/image.py (yaw sign inverted for drawing).
# It shows image-plane head orientation, NOT calibrated 3D gaze to an ROI.
def draw_directmhp_forward_axis(frame, head):
    x1, y1, x2, y2 = head["box"]  # Website-preview coordinates.
    cx = int(round((x1 + x2) * 0.5))
    cy = int(round((y1 + y2) * 0.5))

    yaw = np.deg2rad(float(head["yaw"]))
    pitch = np.deg2rad(float(head["pitch"]))
    # DirectMHP official plot_3axis_Zaxis:
    # y = -yaw; x3 = size*sin(y); y3 = -size*cos(y)*sin(pitch).
    # The horizontal projection at +yaw therefore points screen LEFT.
    vx = -float(np.sin(yaw))
    vy = -float(np.cos(yaw) * np.sin(pitch))

    # Proportional to the head box; maximum line length kept modest.
    axis_scale = float(np.clip(max(x2 - x1, y2 - y1) * 1.15, 40, 90))
    dx, dy = vx * axis_scale, vy * axis_scale
    endpoint = (int(round(cx + dx)), int(round(cy + dy)))
    endpoint = (int(np.clip(endpoint[0], 0, frame.shape[1] - 1)),
                int(np.clip(endpoint[1], 0, frame.shape[0] - 1)))

    # When near frontal, the forward axis points mostly out of the
    # image plane. Do not invent an upward arrow or direction.
    cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
    if np.hypot(dx, dy) >= 7:
        cv2.arrowedLine(frame, (cx, cy), endpoint, (0, 255, 255), 2,
                        tipLength=0.24)



# Debug-only image-plane geometry. Evaluate the ENTIRE ROI rectangle,
# not just the center. This is NOT calibrated 3D gaze.
def roi_debug_rectangle_geometry(head, roi):
    """Return (minimum_angle_deg, target_point, ray_intersects_rectangle).

    The forward ray is infinite in the image plane. The drawn yellow arrow's
    visual length does not determine attention. None means ambiguous geometry.
    """
    if head is None or roi is None:
        return None, None, False
    a, b, c, d = head['box']
    hx, hy = (a + c) * .5, (b + d) * .5
    x1, y1, x2, y2 = (float(v) for v in roi)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None, None, False
    # The ROI containing the head has no meaningful 2D pointing angle.
    if x1 <= hx <= x2 and y1 <= hy <= y2:
        return None, None, False

    yaw = np.deg2rad(float(head['yaw']))
    pitch = np.deg2rad(float(head['pitch']))
    vx, vy = -float(np.sin(yaw)), -float(np.cos(yaw) * np.sin(pitch))
    vm = float(np.hypot(vx, vy))
    if not np.isfinite(vm) or vm < .12:
        return None, None, False  # Frontal axis nearly zero in 2D.
    ux, uy = vx / vm, vy / vm

    # Intersect forward ray H + t * U, t >= 0, with the rectangle.
    tmin, tmax = 0.0, float('inf')
    for origin, direction, lo, hi in ((hx, ux, x1, x2),
                                      (hy, uy, y1, y2)):
        if abs(direction) < 1e-9:
            if not lo <= origin <= hi:
                tmax = -1.0
                break
        else:
            t0, t1 = (lo - origin) / direction, (hi - origin) / direction
            tmin = max(tmin, min(t0, t1))
            tmax = min(tmax, max(t0, t1))
    if tmax >= tmin and tmax >= 0:
        return 0.0, (hx + tmin * ux, hy + tmin * uy), True

    # For a convex rectangle seen from outside, the nearest *direction*
    # lies at one of its corners if the forward ray does not intersect it.
    best_error, best_point = float('inf'), None
    for px, py in ((x1,y1), (x2,y1), (x2,y2), (x1,y2)):
        dx, dy = px - hx, py - hy
        dm = float(np.hypot(dx, dy))
        if dm < 1e-9:
            continue
        dot = float(np.clip((ux * dx + uy * dy) / dm, -1., 1.))
        angle = float(np.rad2deg(np.arccos(dot)))
        if angle < best_error:
            best_error, best_point = angle, (px, py)
    return (best_error if best_point is not None else None), best_point, False


def roi_debug_angle_error(head, roi):
    """Minimum 2D angle from head-facing direction to ANY part of the ROI."""
    return roi_debug_rectangle_geometry(head, roi)[0]


def roi_debug_update(state, timestamp, fresh, head, roi, matched_track):
    """Small single-person state machine, no GPU operations or extra models."""
    if roi is None:
        state.clear()
        state.update(mode='NO ROI', total=0.0, last=None, lost=None,
                     away=None, track=None, angles=None, smoothed=None)
        return
    if 'mode' not in state:
        state.update(mode='NOT FACING', total=0.0, last=None, lost=None,
                     away=None, track=None, angles=None, smoothed=None)
    max_gap = state.get('max_gap', .5)
    if not fresh:
        # No new prediction: a recent result may still be in flight.
        if state['last'] is not None and timestamp - state['last'] > max_gap:
            if state['lost'] is None:
                state['lost'] = state['last'] + max_gap
            if state['mode'] == 'ATTENDING':
                state['mode'] = 'LOST / PAUSED'
            if timestamp - state['lost'] > 1.5:
                state.update(mode='SESSION ENDED', total=0.0, last=None,
                             track=None, smoothed=None)
        return

    if head is None or matched_track is None:
        if state['lost'] is None:
            state['lost'] = timestamp
        if state['mode'] == 'ATTENDING':
            state['mode'] = 'LOST / PAUSED'
        if timestamp - state['lost'] > 1.5:
            state.update(mode='SESSION ENDED', total=0.0, last=None,
                         track=None, smoothed=None)
        return

    if state['track'] is not None and state['track'] != matched_track:
        state.update(mode='NOT FACING', total=0.0, last=None, lost=None,
                     away=None, track=matched_track, smoothed=None)
    else:
        state['track'] = matched_track

    if state['lost'] is not None and timestamp - state['lost'] > 1.5:
        state.update(mode='NOT FACING', total=0.0, last=None,
                     away=None, smoothed=None)
    state['lost'] = None

    # Smooth one NEW completed prediction, never reused preview frames.
    yaw = float(head['yaw'])
    pitch = float(head['pitch'])
    prior = state.get('smoothed')
    if prior is None:
        sy, sp = yaw, pitch
    else:
        delta = (yaw - prior[0] + 180) % 360 - 180
        sy = (prior[0] + .65 * delta + 180) % 360 - 180
        sp = .65 * pitch + .35 * prior[1]
    state['smoothed'] = (sy, sp)
    error = roi_debug_angle_error({**head, 'yaw':sy, 'pitch':sp}, roi)
    state['angles'] = error
    previous = state['last']
    state['last'] = timestamp

    if error is None:
        state['mode'] = 'UNCERTAIN (2D)'
        return
    if state['mode'] in ('ATTENDING', 'LOST / PAUSED'):
        if error > ATTENTION_EXIT_DEG:
            if state['away'] is None:
                state['away'] = timestamp
            if timestamp - state['away'] >= .20:
                state.update(mode='SESSION ENDED', total=0.0, away=None)
        else:
            state['away'] = None
            state['mode'] = 'ATTENDING'
            if previous is not None and timestamp - previous <= max_gap:
                state['total'] += max(0., timestamp-previous)
    elif error <= ATTENTION_ENTRY_DEG:
        state['mode'] = 'ATTENDING'
        state['away'] = None
    else:
        state['mode'] = 'NOT FACING'
        state['away'] = None

def calculate_head_pose(face_landmarks, frame):

    h, w = frame.shape[:2]

    image_points = []
    model_points = []

    for landmark_id, model_point in FACE_POSE_POINTS.items():

        landmark = face_landmarks[landmark_id]

        image_points.append(
            (
                landmark.x * w,
                landmark.y * h
            )
        )

        model_points.append(model_point)

    image_points = np.array(
        image_points,
        dtype=np.float64
    )

    model_points = np.array(
        model_points,
        dtype=np.float64
    )

    focal_length = w

    center = (
        w / 2,
        h / 2
    )

    camera_matrix = np.array(
        [
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ],
        dtype=np.float64
    )

    distortion = np.zeros(
        (4, 1),
        dtype=np.float64
    )

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(
        rotation_vector
    )

    angles, _, _, _, _, _ = cv2.RQDecomp3x3(
        rotation_matrix
    )

    
    # Raw angles from OpenCV
    raw_pitch = float(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    # Normalize pitch around zero instead of +/-180
    pitch = ((raw_pitch + 90) % 180) - 90

    return {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "raw_pitch": raw_pitch,
        "direction": "Calibrating..."
    }



    


def hand_inside_roi(hand_landmarks, frame, current_roi):
    if not current_roi:
        return False

    h, w = frame.shape[:2]

    for landmark in hand_landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)

        if point_inside_roi(x, y, current_roi):
            return True

    return False


# Hybrid hand validation: body landmarks are supporting evidence, not mandatory.
# The fallback is deliberately conservative; morphology is NOT a second classifier.
def hand_shape_evidence(hand, handedness_score=None):
    """Return (strong_open_hand_evidence, reason, metrics) from 21 hand points."""
    if len(hand) != 21:
        return False, 'incomplete hand landmarks', {}
    p = np.array([[lm.x, lm.y] for lm in hand], dtype=float)
    if not np.isfinite(p).all():
        return False, 'invalid landmark coordinates', {}
    palm = np.linalg.norm(p[5] - p[17])
    wrist_to_middle = np.linalg.norm(p[0] - p[9])
    if palm < 0.008 or wrist_to_middle < 0.008:
        return False, 'tiny / collapsed hand geometry', {'palm': round(float(palm), 3)}
    # Extended fingers: fingertip should be further from its MCP than its PIP.
    # This recognizes an open hand without requiring every finger to be extended.
    extended = sum(np.linalg.norm(p[tip] - p[mcp]) > 1.25 *
                   np.linalg.norm(p[pip] - p[mcp])
                   for mcp, pip, tip in ((5, 6, 8), (9, 10, 12),
                                         (13, 14, 16), (17, 18, 20)))
    score_ok = handedness_score is not None and handedness_score >= 0.90
    good = extended >= 3 and score_ok
    metrics = {'extended_fingers': int(extended),
               'handedness_score': (round(float(handedness_score), 3)
                                    if handedness_score is not None else None),
               'palm': round(float(palm), 3)}
    if good:
        return True, 'isolated: strong open-hand evidence', metrics
    return False, f'isolated: shape={extended}/4 score={handedness_score if handedness_score is not None else "n/a"}', metrics


# Optional independent crop classifier is implemented in hand_verifier.py and
# loads its trained weights from hand_models/weights/model.pt.
HAND_VERIFIER_PATH = os.path.join(os.path.dirname(__file__), "hand_models", "weights", "model.pt")
HAND_VERIFIER_POSITIVE = 0.85
HAND_VERIFIER_NEGATIVE = 0.85
HAND_VERIFIER_REJECT_HITS = 2
HAND_VERIFIER_CACHE_SECONDS = 0.40
HAND_VERIFIER_CAPTURE = os.getenv("EYECEPT_CAPTURE_HAND_CROPS", "0") == "1"
HAND_VERIFIER_CAPTURE_INTERVAL = 0.70


def hand_candidate_crop(image_bgr, landmarks, padding=0.55):
    """Return a pixel crop around landmarks, including nearby visual context."""
    ih, iw = image_bgr.shape[:2]
    if len(landmarks) != 21:
        return None
    coords = np.asarray([(lm.x * iw, lm.y * ih) for lm in landmarks], dtype=float)
    if not np.isfinite(coords).all():
        return None
    xlo, ylo = coords.min(axis=0)
    xhi, yhi = coords.max(axis=0)
    side = max(xhi-xlo, yhi-ylo, 30.0)
    half = side * (0.5 + padding)
    cx, cy = (xlo+xhi)*0.5, (ylo+yhi)*0.5
    xa, ya = max(0, int(cx-half)), max(0, int(cy-half))
    xb, yb = min(iw, int(cx+half)), min(ih, int(cy+half))
    if xb-xa < 24 or yb-ya < 24:
        return None
    return image_bgr[ya:yb, xa:xb].copy()


def combine_hand_verification(findings, image_bgr, classifier,
                              capture_time, capture_state, camera_id,
                              decision_state=None):
    """Verify MediaPipe hand candidates through hand_verifier.py crop API."""
    if classifier is None or not findings:
        return findings
    height, width = image_bgr.shape[:2]
    boxes = []
    valid_indices = []
    crops = {}
    for index, (hand, _pose_status, _pose_reason) in enumerate(findings):
        crop = hand_candidate_crop(image_bgr, hand)
        if crop is None:
            continue
        crops[index] = crop
        coords = np.asarray([(lm.x * width, lm.y * height) for lm in hand], dtype=float)
        x1, y1 = np.floor(coords.min(axis=0)).astype(int)
        x2, y2 = np.ceil(coords.max(axis=0)).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((int(x1), int(y1), int(x2), int(y2)))
        valid_indices.append(index)

    verifier_results = {}
    cache = decision_state if decision_state is not None else {}
    cache['entries'] = cache.get('entries', {})
    cache['next_id'] = cache.get('next_id', 0)
    matched_ids = set()
    candidate_ids = {}
    for index in valid_indices:
        hand = findings[index][0]
        coords = np.asarray([(lm.x * width, lm.y * height) for lm in hand], dtype=float)
        center = coords.mean(axis=0)
        best_id, best_dist = None, float('inf')
        for track_id, entry in cache['entries'].items():
            if track_id in matched_ids or capture_time - entry['time'] > HAND_TRACK_MAX_GAP_S:
                continue
            dist = float(np.linalg.norm(center - entry['center']))
            if dist < 75 and dist < best_dist:
                best_id, best_dist = track_id, dist
        if best_id is None:
            cache['next_id'] += 1
            best_id = cache['next_id']
            cache['entries'][best_id] = {'center': center, 'time': capture_time,
                                         'reject_hits': 0, 'prediction': None,
                                         'verified_at': float('-inf')}
        entry = cache['entries'][best_id]
        entry['center'], entry['time'] = center, capture_time
        matched_ids.add(best_id)
        candidate_ids[index] = best_id

    # Reuse recent verifier output per tracked hand; refresh periodically only.
    indices_to_verify = [i for i in valid_indices
                         if capture_time - cache['entries'][candidate_ids[i]]['verified_at']
                         >= HAND_VERIFIER_CACHE_SECONDS]
    boxes_to_verify = [boxes[valid_indices.index(i)] for i in indices_to_verify]
    if boxes_to_verify:
        try:
            from hand_verifier import verify_boxes
            predictions = verify_boxes(image_bgr, boxes_to_verify, padding=0.55,
                                       model_variant='three_class')
            for index, prediction in zip(indices_to_verify, predictions):
                verifier_results[index] = prediction
                entry = cache['entries'][candidate_ids[index]]
                label = prediction.get('label', '')
                confidence = max(float(prediction.get('p_arm', 0.0)),
                                 float(prediction.get('p_not_hand', 0.0)))
                if label in ('arm', 'not_hand') and confidence >= HAND_VERIFIER_NEGATIVE:
                    entry['reject_hits'] += 1
                else:
                    entry['reject_hits'] = 0
                entry['prediction'] = prediction
                entry['verified_at'] = capture_time
        except Exception as exc:
            print(f'[HAND VERIFY] inference failed: {exc}', flush=True)
    for index in valid_indices:
        if index not in verifier_results:
            verifier_results[index] = cache['entries'][candidate_ids[index]].get('prediction')

    result = []
    for index, (hand, pose_status, pose_reason) in enumerate(findings):
        crop = crops.get(index)
        prediction = verifier_results.get(index)
        label = prediction.get('label', 'unverified') if prediction else 'unverified'
        p_hand = float(prediction.get('p_hand', 0.0)) if prediction else 0.0
        p_arm = float(prediction.get('p_arm', 0.0)) if prediction else 0.0
        p_not_hand = float(prediction.get('p_not_hand', 0.0)) if prediction else 0.0
        if label == 'hand' and p_hand >= HAND_VERIFIER_POSITIVE:
            status = 'VALID'
            reason = f'independent hand verifier {p_hand:.2f}; {pose_reason}'
        elif pose_status == 'VALID':
            # Strong MediaPipe hand-shape evidence plus an aligned pose wrist
            # is sufficient; a middling crop score must not downgrade a real hand.
            status = 'VALID'
            reason = (f'pose-confirmed hand; verifier {label} '
                      f'{max(p_hand, p_arm, p_not_hand):.2f}')
        elif ((label == 'not_hand' and p_not_hand >= HAND_VERIFIER_NEGATIVE) or
              (label == 'arm' and p_arm >= HAND_VERIFIER_NEGATIVE)):
            reject_hits = cache['entries'][candidate_ids[index]]['reject_hits']
            if reject_hits >= HAND_VERIFIER_REJECT_HITS and pose_status != 'VALID':
                status = 'REJECTED'
                reason = f'verifier rejected {reject_hits} consecutive checks; {pose_reason}'
            else:
                status = 'UNCERTAIN'
                reason = (f'verifier rejection pending '
                          f'{reject_hits}/{HAND_VERIFIER_REJECT_HITS}; {pose_reason}')
        else:
            status = 'UNCERTAIN' if prediction else pose_status
            confidence = max(p_hand, p_arm, p_not_hand)
            reason = (f'verifier uncertain {confidence:.2f}; {pose_reason}'
                      if prediction else pose_reason)
        # Explicit opt-in to save local crops for dataset labeling.
        # No capture by default; images are never uploaded by this function.
        if (HAND_VERIFIER_CAPTURE and crop is not None and
                capture_time - capture_state[0] >= HAND_VERIFIER_CAPTURE_INTERVAL):
            folder = os.path.join(os.path.dirname(__file__),
                                  'hand_verifier_unlabeled')
            os.makedirs(folder, exist_ok=True)
            out = os.path.join(folder, f'cam{camera_id}_{time.time_ns()}.jpg')
            cv2.imwrite(out, crop)
            capture_state[0] = capture_time
        result.append((hand, status, reason))
    return result


# Conservative validation: pose is supporting evidence, not a body-visibility gate.
# A separate, genuinely independent hand/non-hand model is still required to
# confirm isolated hands without accepting MediaPipe's occasional false hands.
def validate_hands_with_pose(candidate_hands, pose_result, frame_shape, handedness=None):
    height, width = frame_shape[:2]
    poses = pose_result.pose_landmarks if pose_result is not None else []
    findings = []

    def xy(lm):
        return np.array((lm.x * width, lm.y * height), dtype=np.float32)

    def reliable(lm):
        v = getattr(lm, 'visibility', None)
        p = getattr(lm, 'presence', None)
        return (v is None or v >= 0.50) and (p is None or p >= 0.45)

    for idx, hand in enumerate(candidate_hands):
        if len(hand) != 21:
            findings.append((hand, 'REJECTED', 'incomplete hand landmarks'))
            continue
        wrist_xy = xy(hand[0])
        palm_size = max(float(np.linalg.norm(xy(hand[5]) - xy(hand[17]))), 6.0)
        best = None
        nearest_foot = None
        for pose in poses:
            for wi, ei in ((15, 13), (16, 14)):
                if wi >= len(pose) or not reliable(pose[wi]):
                    continue
                # A reliable pose wrist is useful even if its elbow is hidden.
                elbow_size = 0.0
                if ei < len(pose) and reliable(pose[ei]):
                    elbow_size = float(np.linalg.norm(xy(pose[wi]) - xy(pose[ei])))
                tolerance = max(22.0, 1.10 * palm_size, 0.40 * elbow_size)
                distance = float(np.linalg.norm(wrist_xy - xy(pose[wi])))
                if best is None or distance / tolerance < best[0]:
                    best = (distance / tolerance, distance, tolerance)
            # Body/hand overlap is ambiguous, not proof of a fake hand.
            for ji in (25, 26, 27, 28, 29, 30, 31, 32):
                if ji < len(pose) and reliable(pose[ji]):
                    d = float(np.linalg.norm(xy(hand[9]) - xy(pose[ji])))
                    if nearest_foot is None or d < nearest_foot:
                        nearest_foot = d
        if best and best[0] <= 1.0:
            status, reason = 'VALID', f'pose wrist aligned d={best[1]:.0f}/{best[2]:.0f}px'
        elif nearest_foot is not None and nearest_foot < max(12., 0.8*palm_size):
            status, reason = 'UNCERTAIN', 'near leg/foot; independent verification needed'
        elif best:
            status, reason = 'UNCERTAIN', f'pose wrist mismatch {best[1]:.0f}/{best[2]:.0f}px'
        else:
            status, reason = 'UNCERTAIN', 'pose unavailable; hand verifier needed'
        findings.append((hand, status, reason))
    return findings


# Eyecept-level continuity is separate from MediaPipe VIDEO tracking.
# A predicted box is NEVER promoted to a confirmed hand or fed to ROI alerts.
HAND_TRACK_MAX_GAP_S = 0.30
HAND_TRACK_CONFIRM_HITS = 2


def update_visual_hand_tracks(tracks, hand_findings, now, frame, show_labels=True):
    h, w = frame.shape[:2]
    taken = set()
    for hand, status, _ in hand_findings:
        xs = np.array([lm.x*w for lm in hand], dtype=float)
        ys = np.array([lm.y*h for lm in hand], dtype=float)
        center = np.array([float((xs.min()+xs.max())*.5),
                           float((ys.min()+ys.max())*.5)])
        bbox = (int(max(0, xs.min())), int(max(0, ys.min())),
                int(min(w-1, xs.max())), int(min(h-1, ys.max())))
        span = max(20., bbox[2]-bbox[0], bbox[3]-bbox[1])
        best_id, best_dist = None, float('inf')
        for tid, tr in tracks.items():
            if tid in taken or now-tr['last'] > HAND_TRACK_MAX_GAP_S:
                continue
            delta = now - tr['last']
            predicted = tr['center'] + tr['velocity'] * delta
            dist = float(np.linalg.norm(center-predicted))
            # Size-scaled gating, with a modest floor for distant hands.
            gate = max(30., min(95., 2.0 * max(span, tr['span'])))
            if dist < gate and dist < best_dist:
                best_id, best_dist = tid, dist
        if best_id is None:
            best_id = max(tracks, default=0) + 1
            tracks[best_id] = dict(center=center, velocity=np.zeros(2),
                                   span=span, bbox=bbox, last=now, hits=1,
                                   status=status)
        else:
            tr = tracks[best_id]
            dt = max(.001, now-tr['last'])
            instant_v = (center-tr['center'])/dt
            tr['velocity'] = .65*tr['velocity'] + .35*np.clip(instant_v, -500, 500)
            tr.update(center=center, span=span, bbox=bbox, last=now,
                      hits=tr['hits']+1, status=status)
        taken.add(best_id)

    predicted = []
    for tid, tr in list(tracks.items()):
        age = now-tr['last']
        if age > HAND_TRACK_MAX_GAP_S:
            del tracks[tid]
            continue
        if tid in taken or tr['hits'] < HAND_TRACK_CONFIRM_HITS:
            continue
        # Outline only. Do not fake 21 MediaPipe landmarks or retain green status.
        move = tr['velocity'] * age
        x1,y1,x2,y2 = tr['bbox']
        dx,dy = map(int, move)
        x1,x2 = sorted((int(np.clip(x1+dx,0,w-1)),int(np.clip(x2+dx,0,w-1))))
        y1,y2 = sorted((int(np.clip(y1+dy,0,h-1)),int(np.clip(y2+dy,0,h-1))))
        if x2 <= x1 or y2 <= y1:
            continue
        color = (0,95,190)  # Dark orange (OpenCV BGR) = predicted hand only.
        for x in range(x1, x2, 10):
            cv2.line(frame,(x,y1),(min(x+6,x2),y1),color,1)
            cv2.line(frame,(x,y2),(min(x+6,x2),y2),color,1)
        for y in range(y1, y2, 10):
            cv2.line(frame,(x1,y),(x1,min(y+6,y2)),color,1)
            cv2.line(frame,(x2,y),(x2,min(y+6,y2)),color,1)
        predicted.append({'track_id': int(tid), 'age': round(float(age), 2),
                          'box': [x1, y1, x2, y2]})
        if show_labels:
            cv2.putText(frame, f'HAND PREDICTED {age:.2f}s',
                        (max(0,x1-5),max(12,y1-6)), cv2.FONT_HERSHEY_SIMPLEX,
                        .34,color,1)
    return predicted


def draw_hand_landmarks(frame, hand_landmarks, status='VALID', reason='', show_label=True,
                        color_override=None):

    h, w = frame.shape[:2]

    points = []
    color = {'VALID': (0, 255, 0), 'UNCERTAIN': (0, 220, 255),
             'REJECTED': (0, 0, 255)}.get(status, (0, 220, 255))
    if color_override is not None:   # colour from the person association record
        color = color_override

    for landmark in hand_landmarks:

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        points.append((x, y))

        cv2.circle(
            frame,
            (x, y),
            3,
            color,
            -1
        )

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
    ]

    for start, end in connections:

        cv2.line(
            frame,
            points[start],
            points[end],
            color,
            2
        )

    if points and show_label:
        ax, ay = points[0]
        label = 'HAND ' + status
        tx = max(0, min(w - 150, ax - 28))
        ty = max(25, min(h - 16, ay - 24))
        cv2.putText(frame, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
        # Short readable reason; full reason in terminal.
        cv2.putText(frame, reason[:35], (tx, ty + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, .30, color, 1)


def record_clip(source, clip_filename):

    cap = cv2.VideoCapture(source)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    video_writer = cv2.VideoWriter(
        clip_filename,
        fourcc,
        20.0,
        (480, 270)
    )

    start = time.time()

    while time.time() - start < 10:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(
            frame,
            (480, 270)
        )

        video_writer.write(frame)

    video_writer.release()

    cap.release()


# =========================
# SIMPLE GLOBAL PERSON IDs
# =========================

person_gallery = {}
next_person_id = 1

gallery_lock = threading.RLock()

REID_THRESHOLD = 0.55
MAX_EMBEDDINGS_PER_PERSON = 20

# Gallery admission rules.
# Matching can succeed at REID_THRESHOLD,
# but learning a new gallery embedding requires stronger evidence.
GALLERY_UPDATE_MIN_SIMILARITY = 0.70
GALLERY_UPDATE_MIN_MARGIN = 0.10
GALLERY_DUPLICATE_SIMILARITY = 0.95

# Mode-specific policies are selected per stream, never through process-wide mode flags.
import identity_policy
from experiment_identity import OverlapLossGuard, occupied, FAST_CONFIRM, fast_confirmation_eligible

REID_MODES = ('legacy', 'experiment_d', 'managed')

def _identity_session_mode(session):
    return 'legacy' if session is None else session.get('mode', 'legacy')

# Live cameras in the same mode share a gallery, preserving cross-camera ReID.
# Experimental galleries cannot read or write the legacy gallery or each other.
_live_reid_sessions = {}
_live_reid_sessions_lock = threading.RLock()

def get_live_reid_session(mode):
    if mode == 'legacy':
        return None
    if mode not in REID_MODES:
        raise ValueError(f'Unsupported ReID mode: {mode}')
    with _live_reid_sessions_lock:
        if mode not in _live_reid_sessions:
            _live_reid_sessions[mode] = {'gallery': {}, 'next_id': 1,
                                         'lock': threading.RLock(), 'mode': mode}
        return _live_reid_sessions[mode]


#REID_DEBUG = True
REID_DEBUG = False

REID_DEBUG_DIR = "debug_reid"


# ============================================================
# TEMPORARY IDENTITY DIAGNOSTICS
# Background writer so camera processing never waits for disk
# ============================================================

simulation_identity_log = ContextVar('simulation_identity_log', default=None)
IDENTITY_DIAGNOSTICS = True

IDENTITY_DIAG_DIR = os.path.join(
    os.path.dirname(__file__),
    "debug_identity"
)

IDENTITY_DIAG_FILE = os.path.join(
    IDENTITY_DIAG_DIR,
    "identity_debug.jsonl"
)

# Camera threads only place events here.
# Disk writing happens in a separate daemon thread.
IDENTITY_DIAG_QUEUE = queue.Queue(maxsize=1000)

identity_diag_dropped = 0


def identity_diag_writer():

    os.makedirs(
        IDENTITY_DIAG_DIR,
        exist_ok=True
    )

    with open(
        IDENTITY_DIAG_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        pending_writes = 0
        last_flush = time.monotonic()

        while True:

            try:
                line = IDENTITY_DIAG_QUEUE.get(
                    timeout=0.5
                )

            except queue.Empty:

                if pending_writes > 0:
                    f.flush()
                    pending_writes = 0
                    last_flush = time.monotonic()

                continue

            f.write(line + "\n")

            pending_writes += 1

            if (
                pending_writes >= 20
                or time.monotonic() - last_flush >= 1.0
            ):

                f.flush()

                pending_writes = 0
                last_flush = time.monotonic()

            IDENTITY_DIAG_QUEUE.task_done()


def identity_diag(event, **data):

    global identity_diag_dropped

    local_log = simulation_identity_log.get()
    if local_log is not None:
        local_log(event, data)
        return
    if not IDENTITY_DIAGNOSTICS:
        return

    record = {
        "time": time.time(),
        "event": event,
        **data
    }

    line = json.dumps(
        record,
        ensure_ascii=False
    )

    try:

        IDENTITY_DIAG_QUEUE.put_nowait(
            line
        )

    except queue.Full:

        # Debugging must NEVER slow or block the camera.
        # If the logger cannot keep up, drop the debug event.
        identity_diag_dropped += 1


if IDENTITY_DIAGNOSTICS:

    threading.Thread(
        target=identity_diag_writer,
        daemon=True,
        name="identity-diagnostic-writer"
    ).start()




def get_person_embedding(
    person_crop,
    camera_id=None,
    track_id=None
):

    if (
        person_crop is None
        or person_crop.size == 0
    ):
        return None

    try:

        crop_rgb = cv2.cvtColor(
            person_crop,
            cv2.COLOR_BGR2RGB
        )

        lock_wait_start = time.perf_counter()

        with reid_lock:

            lock_wait_ms = (
                time.perf_counter()
                - lock_wait_start
            ) * 1000

            inference_start = time.perf_counter()

            features = reid_extractor(
                [crop_rgb]
            )

            inference_ms = (
                time.perf_counter()
                - inference_start
            ) * 1000

        embedding = features[0]

        embedding = F.normalize(
            embedding,
            p=2,
            dim=0
        )

        if REID_DEBUG:

            print(
                f"[REID TIMING] "
                f"Camera {camera_id} | "
                f"Track {track_id} | "
                f"Lock wait: {lock_wait_ms:.1f} ms | "
                f"OSNet: {inference_ms:.1f} ms"
            )

        return embedding.cpu()

    except backends.AcceleratorFailure:
        raise

    except Exception as e:

        print(
            "[REID] Embedding error:",
            e
        )

        return None


def get_aggregated_person_embedding(
    person_crops,
    camera_id=None,
    track_id=None
):

    if not person_crops:
        return None

    try:

        crops_rgb = [
            cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2RGB
            )
            for crop in person_crops
            if crop is not None and crop.size > 0
        ]

        if not crops_rgb:
            return None

        lock_wait_start = time.perf_counter()

        with reid_lock:

            lock_wait_ms = (
                time.perf_counter()
                - lock_wait_start
            ) * 1000

            inference_start = time.perf_counter()

            features = reid_extractor(
                crops_rgb
            )

            inference_ms = (
                time.perf_counter()
                - inference_start
            ) * 1000

        # Normalize each crop's embedding
        features = F.normalize(
            features,
            p=2,
            dim=1
        )

        # Average the 3 embeddings
        aggregated_embedding = features.mean(
            dim=0
        )

        # Normalize the final combined embedding
        aggregated_embedding = F.normalize(
            aggregated_embedding,
            p=2,
            dim=0
        )

        if REID_DEBUG:

            print(
                f"[REID BATCH TIMING] "
                f"Camera {camera_id} | "
                f"Track {track_id} | "
                f"Crops: {len(crops_rgb)} | "
                f"Lock wait: {lock_wait_ms:.1f} ms | "
                f"OSNet batch: {inference_ms:.1f} ms"
            )

        return aggregated_embedding.cpu()

    except backends.AcceleratorFailure:
        raise

    except Exception as e:

        print(
            "[REID] Batch embedding error:",
            e
        )

        return None


def find_best_gallery_match(
    embedding, identity_session=None
):

    if embedding is None:
        return None, -1.0

    best_person_id = None
    best_similarity = -1.0

    session_gallery = person_gallery if identity_session is None else identity_session['gallery']
    session_lock = gallery_lock if identity_session is None else identity_session['lock']
    with session_lock:

        for person_id, saved_embeddings in session_gallery.items():

            similarities = []

            for saved_embedding in saved_embeddings:

                similarity = F.cosine_similarity(
                    embedding.unsqueeze(0),
                    saved_embedding.unsqueeze(0)
                ).item()

                similarities.append(similarity)

            if not similarities:
                continue

            person_similarity = max(
                similarities
            )

            if person_similarity > best_similarity:

                best_similarity = person_similarity
                best_person_id = person_id

    return (
        best_person_id,
        best_similarity
    )


def _get_global_person_id(
    embedding,
    camera_id=None,
    track_id=None,
    identity_session=None
):

    global next_person_id
    person_gallery = globals()['person_gallery'] if identity_session is None else identity_session['gallery']
    gallery_lock = globals()['gallery_lock'] if identity_session is None else identity_session['lock']

    if embedding is None:
        return None

    best_person_id = None
    best_similarity = -1.0

    person_scores = {}

    gallery_wait_start = time.perf_counter()

    with gallery_lock:

        gallery_wait_ms = (
            time.perf_counter()
            - gallery_wait_start
        ) * 1000

        compare_start = time.perf_counter()

        # Compare against every known person
        for person_id, saved_embeddings in person_gallery.items():

            similarities = []

            for saved_embedding in saved_embeddings:

                similarity = F.cosine_similarity(
                    embedding.unsqueeze(0),
                    saved_embedding.unsqueeze(0)
                ).item()

                similarities.append(similarity)

            if not similarities:
                continue

            # Best previous view for this person
            person_similarity = max(
                similarities
            )

            person_scores[
                person_id
            ] = person_similarity

            if person_similarity > best_similarity:

                best_similarity = person_similarity
                best_person_id = person_id

        compare_ms = (
            time.perf_counter()
            - compare_start
        ) * 1000




        if REID_DEBUG:

            if person_scores:

                score_text = " | ".join(
                    f"Person {person_id}: "
                    f"{score:.3f}"
                    for person_id, score
                    in sorted(person_scores.items())
                )

            else:

                score_text = "Gallery empty"

            print(
                f"[REID DETAILS] "
                f"Camera {camera_id} | "
                f"Track {track_id} | "
                f"{score_text}"
            )

            print(
                f"[REID GALLERY TIMING] "
                f"Camera {camera_id} | "
                f"Track {track_id} | "
                f"Lock wait: {gallery_wait_ms:.1f} ms | "
                f"Compare: {compare_ms:.1f} ms"
            )


        sorted_scores = sorted(
            person_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        second_best_person_id = None
        second_best_similarity = -1.0

        if len(sorted_scores) >= 2:

            second_best_person_id = sorted_scores[1][0]
            second_best_similarity = sorted_scores[1][1]

        margin = (
            best_similarity - second_best_similarity
            if second_best_similarity >= 0
            else None
        )

        identity_diag(
            "REID_DECISION_DATA",
            camera_id=camera_id,
            track_id=track_id,

            all_scores={
                str(person_id): score
                for person_id, score
                in person_scores.items()
            },

            best_person_id=best_person_id,
            best_similarity=best_similarity,

            second_best_person_id=second_best_person_id,
            second_best_similarity=second_best_similarity,

            margin=margin,

            threshold=REID_THRESHOLD,

            current_code_decision=(
                "MATCH"
                if (
                    best_person_id is not None
                    and best_similarity >= REID_THRESHOLD
                )
                else "NEW"
            ),

            gallery_sizes={
                str(person_id): len(embeddings)
                for person_id, embeddings
                in person_gallery.items()
            }
        )
    


    # Existing person
    if (
        best_person_id is not None
        and best_similarity >= REID_THRESHOLD
    ):
        
        # ---------------------------------------------------------
        # SAFE + DIVERSE GALLERY UPDATE
        # Matching a person does NOT automatically mean
        # this embedding is trustworthy enough to learn from.
        # ---------------------------------------------------------

        strong_enough = (
            best_similarity >= GALLERY_UPDATE_MIN_SIMILARITY
        )

        margin_good = (
            margin is None
            or margin >= GALLERY_UPDATE_MIN_MARGIN
        )

        if _identity_session_mode(identity_session) == 'managed':
            identity_session.setdefault('behaviour_matches', {})[camera_id, track_id] = (
                best_person_id if strong_enough and margin_good else None)

        not_duplicate = (
            best_similarity < GALLERY_DUPLICATE_SIMILARITY
        )

        if (
            strong_enough
            and margin_good
            and not_duplicate
            and _identity_session_mode(identity_session) != 'experiment_d'
        ):

            identity_diag(
                "GALLERY_ADD_MATCH",
                camera_id=camera_id,
                track_id=track_id,
                person_id=best_person_id,
                similarity=best_similarity,
                second_best_person_id=second_best_person_id,
                second_best_similarity=second_best_similarity,
                margin=margin,
                gallery_size_before=len(
                    person_gallery[best_person_id]
                )
            )

            person_gallery[
                best_person_id
            ].append(embedding)

            person_gallery[
                best_person_id
            ] = (
                identity_policy.trim_gallery(person_gallery[best_person_id], MAX_EMBEDDINGS_PER_PERSON)
                if _identity_session_mode(identity_session) == 'managed' else
                person_gallery[best_person_id][-MAX_EMBEDDINGS_PER_PERSON:]
            )

        else:

            skip_reasons = []

            if not strong_enough:
                skip_reasons.append("similarity_not_strong_enough")

            if not margin_good:
                skip_reasons.append("best_vs_second_best_too_close")

            if not not_duplicate:
                skip_reasons.append("near_duplicate")

            identity_diag(
                "GALLERY_SKIP_UPDATE",
                camera_id=camera_id,
                track_id=track_id,
                person_id=best_person_id,
                similarity=best_similarity,
                second_best_person_id=second_best_person_id,
                second_best_similarity=second_best_similarity,
                margin=margin,
                reasons=skip_reasons,
                gallery_size=len(
                    person_gallery[best_person_id]
                )
            )

        if REID_DEBUG:

            print(
                f"[REID DECISION] "
                f"Camera {camera_id} | "
                f"Track {track_id} | "
                f"MATCH Person {best_person_id} | "
                f"Score {best_similarity:.3f} | "
                f"Threshold {REID_THRESHOLD:.3f}"
            )

        return (
            best_person_id,
            best_similarity
        )



    #New person
    if identity_session is None:
        person_id = next_person_id
        next_person_id += 1
    else:
        person_id = identity_session['next_id']
        identity_session['next_id'] += 1
        if _identity_session_mode(identity_session) == 'managed':
            identity_session.setdefault('behaviour_matches', {})[camera_id, track_id] = person_id


    identity_diag(
        "GALLERY_CREATE_PERSON",
        camera_id=camera_id,
        track_id=track_id,
        new_person_id=person_id
    )

    person_gallery[
        person_id
    ] = [embedding]

    if REID_DEBUG:

        print(
            f"[REID DECISION] "
            f"Camera {camera_id} | "
            f"Track {track_id} | "
            f"NEW Person {person_id} | "
            f"Best previous Person "
            f"{best_person_id} | "
            f"Best score {best_similarity:.3f} | "
            f"Threshold {REID_THRESHOLD:.3f}"
        )

    return (
        person_id,
        1.0
    )


def find_two_gallery_matches(embedding, identity_session=None):
    gallery = person_gallery if identity_session is None else identity_session['gallery']
    lock = gallery_lock if identity_session is None else identity_session['lock']
    with lock:
        scores = [(person_id, max(F.cosine_similarity(embedding.unsqueeze(0),
                    saved.unsqueeze(0)).item() for saved in saved_embeddings))
                  for person_id, saved_embeddings in gallery.items() if saved_embeddings]
        return sorted(scores, key=lambda item: item[1], reverse=True)[:2]


_UNCONSTRAINED_CANDIDATE = object()

def record_watch_view(session, camera_id, track_id, uid, embedding, *, new_assignment=False):
    """Confirm transfer with separate samples against immutable enrollment views, before gallery learning."""
    if _identity_session_mode(session) != 'managed' or uid is None or track_id is None:
        return
    with session['lock']:
        proofs = session.setdefault('watch_proofs', {})
        key = (camera_id, track_id)
        previous_uid, streak = proofs.get(key, (None, 0))
        if new_assignment or previous_uid != uid:
            streak = 0
        scores = {person: F.cosine_similarity(embedding.view(1,-1), views[0].view(1,-1)).item()
                  for person, views in session['gallery'].items() if views}
        (best, score), (runner, second) = identity_policy.rank(scores)
        # A single-person gallery has no runner-up. Require a near-duplicate enrollment view there.
        minimum = GALLERY_DUPLICATE_SIMILARITY if runner is None else WATCH_MATCH_SIMILARITY
        supported = best == uid and score >= minimum and score-second >= GALLERY_UPDATE_MIN_MARGIN
        streak = min(WATCH_CONFIRMATIONS, streak+1) if supported else 0
        proofs[key] = (uid, streak)
        identity_diag('WATCH_TRANSFER_EVIDENCE', camera_id=camera_id, track_id=track_id, person_id=uid,
                      origin_score=round(score,4), origin_winner=best, margin=round(score-second,4), streak=streak)


def get_global_person_id(embedding, camera_id=None, track_id=None, identity_session=None,
                         expected_candidate=_UNCONSTRAINED_CANDIDATE,
                         minimum_score=None, minimum_margin=None):
    # Research variant: confirm the same gallery candidate under the same lock
    # as the match/update; other cameras may have changed the candidate.
    lock = gallery_lock if identity_session is None else identity_session['lock']
    with lock:
        if expected_candidate is not _UNCONSTRAINED_CANDIDATE:
            now_id, now_score = find_best_gallery_match(embedding, identity_session=identity_session)
            now_id = now_id if now_score >= REID_THRESHOLD else None
            if now_id != expected_candidate:
                identity_diag("EXPERIMENT_CANDIDATE_CHANGED", camera_id=camera_id,
                              track_id=track_id, expected=expected_candidate, actual=now_id)
                return None
        if minimum_score is not None or minimum_margin is not None:
            ranked = find_two_gallery_matches(embedding, identity_session)
            if (len(ranked) < 2 or ranked[0][0] != expected_candidate
                    or ranked[0][1] < minimum_score
                    or ranked[0][1] - ranked[1][1] < minimum_margin):
                identity_diag("EXPERIMENT_FAST_RECHECK_FAILED", camera_id=camera_id,
                              track_id=track_id, expected=expected_candidate)
                return None
        result = _get_global_person_id(embedding, camera_id, track_id, identity_session)
        if result:
            record_watch_view(identity_session, camera_id, track_id, result[0], embedding, new_assignment=True)
        return result


def gallery_person_scores(embedding, identity_session=None):
    """Best cosine similarity of one embedding against every stored person."""
    gallery = person_gallery if identity_session is None else identity_session['gallery']
    lock = gallery_lock if identity_session is None else identity_session['lock']
    with lock:
        return {person_id: max(F.cosine_similarity(embedding.unsqueeze(0), saved.unsqueeze(0)).item()
                               for saved in saved_embeddings)
                for person_id, saved_embeddings in gallery.items() if saved_embeddings}


def gallery_learn_view(embedding, person_id, identity_session=None):
    """Add one verified view to a person's gallery; its first view is never dropped."""
    gallery = person_gallery if identity_session is None else identity_session['gallery']
    lock = gallery_lock if identity_session is None else identity_session['lock']
    with lock:
        if person_id in gallery:
            gallery[person_id] = identity_policy.trim_gallery(
                gallery[person_id] + [embedding], MAX_EMBEDDINGS_PER_PERSON)


def gallery_create_person(embedding, camera_id=None, track_id=None, identity_session=None):
    """Start a new identity from this view even though an existing one scores close."""
    global next_person_id
    lock = gallery_lock if identity_session is None else identity_session['lock']
    with lock:
        if identity_session is None:
            person_id = next_person_id
            next_person_id += 1
            person_gallery[person_id] = [embedding]
        else:
            person_id = identity_session['next_id']
            identity_session['next_id'] += 1
            identity_session['gallery'][person_id] = [embedding]
            if _identity_session_mode(identity_session) == 'managed':
                identity_session.setdefault('behaviour_matches', {})[camera_id, track_id] = person_id
    identity_diag("GALLERY_CREATE_PERSON", camera_id=camera_id, track_id=track_id,
                  new_person_id=person_id, reason="distinct_from_verified_holder")
    record_watch_view(identity_session, camera_id, track_id, person_id, embedding, new_assignment=True)
    return person_id


def calculate_box_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    intersection = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def suppress_duplicate_hand_boxes(hand_boxes, min_confidence=0.10,
                                  contained_overlap=0.75):
    """Keep confident hand candidates and collapse near-duplicate boxes."""
    kept = []
    for box, confidence in sorted(hand_boxes, key=lambda item: item[1], reverse=True):
        if confidence < min_confidence:
            continue
        x1, y1, x2, y2 = box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        duplicate = False
        for kept_box, _ in kept:
            kx1, ky1, kx2, ky2 = kept_box
            intersection = (max(0, min(x2, kx2) - max(x1, kx1)) *
                            max(0, min(y2, ky2) - max(y1, ky1)))
            kept_area = max(0, kx2 - kx1) * max(0, ky2 - ky1)
            smaller_area = min(area, kept_area)
            if smaller_area and intersection / smaller_area >= contained_overlap:
                duplicate = True
                break
        if not duplicate:
            kept.append((box, confidence))
    return kept



def classify_reid_crop_state(
    reid_crop_good,
    area_ratio,
    box_height,
    frame_h
):

    if not reid_crop_good:
        return "BAD"

    height_ratio = (
        box_height / frame_h
        if frame_h > 0
        else 0.0
    )

    # Only skip Pose when the crop is very obviously usable.
    # Smaller/farther crops are AMBIGUOUS, not automatically BAD.
    if (
        area_ratio >= 0.10
        and height_ratio >= 0.50
    ):
        return "CLEAR"

    return "AMBIGUOUS"


def pose_allows_reid_crop(
    worker_pose,
    person_crop
):

    if (
        worker_pose is None
        or person_crop is None
        or person_crop.size == 0
    ):
        return False, {}

    rgb = cv2.cvtColor(
        person_crop,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = worker_pose.detect(
        mp_image
    )

    if not result.pose_landmarks:
        return False, {
            "pose_found": False
        }

    landmarks = result.pose_landmarks[0]

    VISIBILITY_THRESHOLD = 0.55
    PRESENCE_THRESHOLD = 0.50

    def visible(index):

        landmark = landmarks[index]

        visibility = (
            landmark.visibility
            if landmark.visibility is not None
            else 1.0
        )

        presence = (
            landmark.presence
            if landmark.presence is not None
            else 1.0
        )

        return (
            visibility >= VISIBILITY_THRESHOLD
            and presence >= PRESENCE_THRESHOLD
        )

    nose = visible(0)

    left_shoulder = visible(11)
    right_shoulder = visible(12)

    left_hip = visible(23)
    right_hip = visible(24)

    left_knee = visible(25)
    right_knee = visible(26)

    shoulder_visible = (
        left_shoulder
        or right_shoulder
    )

    hip_visible = (
        left_hip
        or right_hip
    )

    extra_visible = (
        nose
        or (
            left_shoulder
            and right_shoulder
        )
        or left_knee
        or right_knee
    )

    allowed = (
        shoulder_visible
        and hip_visible
        and extra_visible
    )

    details = {
        "pose_found": True,
        "nose": bool(nose),
        "left_shoulder": bool(left_shoulder),
        "right_shoulder": bool(right_shoulder),
        "left_hip": bool(left_hip),
        "right_hip": bool(right_hip),
        "left_knee": bool(left_knee),
        "right_knee": bool(right_knee),
        "allowed": bool(allowed)
    }

    return allowed, details




def generate_frames(source, camera_id=1, *, frame_source=None, result_callback=None,
                    debug_config_override=None):
    # Until the processing loop owns resources, unwind any partially completed
    # initialization if model creation, source opening, or writer setup fails.
    with ExitStack() as setup_cleanup, ExitStack() as capture_cleanup:
        yield from _generate_frames(source, camera_id, frame_source=frame_source,
                                    result_callback=result_callback,
                                    debug_config_override=debug_config_override,
                                    setup_cleanup=setup_cleanup, capture_cleanup=capture_cleanup)


def _generate_frames(source, camera_id=1, *, frame_source=None, result_callback=None,
                     debug_config_override=None, setup_cleanup, capture_cleanup):

   
    global sms_sent

    debug_config = (dict(debug_config_override) if debug_config_override is not None
                    else get_hand_debug_mode(camera_id))
    if profile.production():
        profile.validate_selection(debug_config.get('model'), debug_config.get('reid_mode'))
        if (debug_config.get('person_pipeline_mode', profile.PERSON) != profile.PERSON or
                float(debug_config.get('person_confidence', profile.PERSON_CONF)) != profile.PERSON_CONF):
            raise ValueError('Production requires corrected YOLOv8n at confidence 0.25')
    hand_model_choice = debug_config['model']
    if hand_model_choice not in HAND_MODES:
        raise ValueError(f'Unsupported hand model: {hand_model_choice}')
    reid_mode = debug_config.get('reid_mode', 'legacy')
    if reid_mode not in REID_MODES:
        raise ValueError(f'Unsupported ReID mode: {reid_mode}')
    departure_rule = DepartureRule.from_settings(debug_config)
    replay_mode = bool(debug_config['video'])
    monitoring_replay = replay_mode and debug_config.get('monitoring_replay_alerts') is True
    state = get_camera_state(camera_id, replay=replay_mode,
                             session_id=debug_config.get('session_id'))
    with camera_states_lock:
        if 'stream_id' not in debug_config:
            state["stream_id"] += 1
        local_stream = debug_config.get('stream_id', state["stream_id"])
        if local_stream != state["stream_id"]:
            return

    # Estimated hand locations (orange H~ outlines) are display-only and OFF unless selected.
    estimated_hands_enabled = bool(debug_config.get('estimated_hands', False))
    # Website debug options: per-person internal information on the cards, and head-direction arrows.
    person_debug_enabled = bool(debug_config.get('person_debug', False))
    head_arrows_enabled = bool(debug_config.get('head_arrows', False))
    hand_mode_settings = hand_mode_config(hand_model_choice)
    # These are the verified run-05 settings, scoped to this stream.
    IDENTITY_MANAGED = reid_mode == 'managed'
    IDENTITY_LOOSE_MATCH = True
    IDENTITY_POSE_FALLBACK = reid_mode == 'experiment_d'
    IDENTITY_VERIFY_STRIKES = 2
    IDENTITY_GAP_FRAMES = 5
    IDENTITY_VERIFY_GAP = 5
    live_capture = None
    if not replay_mode and frame_source is None:
        live_capture = LiveCapture(source, camera_id, debug_config.get('report_live_health', lambda status: None))
        threading.Thread(target=alert_video_warm_up, name='alert-evidence-warm-up', daemon=True).start()

        def close_live_capture():
            live_capture.close()
            with camera_states_lock:
                if live_captures.get(camera_id) is live_capture:
                    live_captures.pop(camera_id)

        with camera_states_lock:
            if local_stream != state["stream_id"]:
                return
            live_capture.start()
            live_captures[camera_id] = live_capture
            capture_cleanup.callback(close_live_capture)
        while local_stream == state["stream_id"]:
            frame_packet, ended = live_capture.wait_next(0)
            if frame_packet is not None:
                break
            if ended:
                return
        else:
            return

    if replay_mode:
        source = debug_config['video']
    print(f'[HAND A/B] camera={camera_id} model={hand_model_choice} source={"MP4 REPLAY" if replay_mode else "LIVE"}', flush=True)
    ab_log_dir = debug_config.get('simulation_output') if replay_mode else None
    ab_log_dir = ab_log_dir or os.path.join(os.path.dirname(__file__), 'debug_reports')
    os.makedirs(ab_log_dir, exist_ok=True)
    run_token = f'{int(time.time())}_{os.urandom(4).hex()}'
    ab_csv_path = os.path.join(ab_log_dir,
        f'hand_ab_cam{camera_id}_{hand_model_choice}_{run_token}.csv')
    ab_csv = open(ab_csv_path, 'w', newline='', encoding='utf-8')
    setup_cleanup.callback(ab_csv.close)
    ab_writer = csv.writer(ab_csv)
    ab_writer.writerow(['frame','video_time_seconds','model','detections',
                        'valid','uncertain','rejected','hand_pipeline_ms',
                        'roi_hand_present','source','session_id','source_frame',
                        'source_timestamp_seconds','timestamp_origin','dropped_before'])
    print(f'[HAND A/B CSV] {ab_csv_path}', flush=True)
    hand_last_ms=0.0
    hand_last_detection_count=0
    hand_last_valid=hand_last_uncertain=hand_last_rejected=0
    hand_ab_stats = {'frames':0, 'detections':0, 'zero_frames':0, 'valid':0,
                     'uncertain':0, 'rejected':0, 'predict_ms':0.0,
                     'model_calls':0, 'roi_frames':0, 'predicted_frames':0}
    # Passive YOLO inspection: does not modify inference, ROI rules, or alerts.
    yolo_diag_path = os.path.join(ab_log_dir, f'hand_boxes_cam{camera_id}_{run_token}.csv')
    yolo_diag_file = open(yolo_diag_path, 'w', newline='', encoding='utf-8')
    setup_cleanup.callback(yolo_diag_file.close)
    yolo_diag_writer = csv.writer(yolo_diag_file)
    yolo_diag_writer.writerow(['frame', 'video_sec', 'box_index', 'confidence',
        'x1', 'y1', 'x2', 'y2', 'box_area', 'roi_overlap_fraction',
        'max_iou_other_detection', 'detections_in_frame',
        'retained_conf_035', 'retained_conf_045', 'notes'])
    verifier_csv = None
    verifier_writer = None
    verifier_csv_path = None
    if hand_model_choice in ('yolo_observe', 'yolo_verified', 'yolo_binary_observe', 'yolo_hagrid_observe'):
        verifier_csv_path = os.path.join(ab_log_dir, f'hand_verifier_cam{camera_id}_{hand_model_choice}_{run_token}.csv')
        verifier_csv = open(verifier_csv_path, 'w', newline='', encoding='utf-8')
        setup_cleanup.callback(verifier_csv.close)
        verifier_writer = csv.writer(verifier_csv)
        verifier_writer.writerow(['frame', 'video_sec', 'mode', 'box_index', 'x1', 'y1', 'x2', 'y2',
                                  'yolo_conf', 'label', 'p_hand', 'p_arm', 'p_not_hand',
                                  'would_reject', 'applied_reject', 'fail_open'])
    # Independent second-detector diagnostic. Never changes YOLO boxes or alerts.
    hagrid_csv = None
    hagrid_writer = None
    hagrid_model = None
    if hand_model_choice == 'yolo_hagrid_observe':
        hagrid_path = os.path.join(ab_log_dir, f'hagrid_verifier_cam{camera_id}_{run_token}.csv')
        hagrid_csv = open(hagrid_path, 'w', newline='', encoding='utf-8')
        setup_cleanup.callback(hagrid_csv.close)
        hagrid_writer = csv.writer(hagrid_csv)
        hagrid_writer.writerow(['frame', 'video_sec', 'box_index', 'yolo_conf',
            'yolo_x1', 'yolo_y1', 'yolo_x2', 'yolo_y2', 'hagrid_status',
            'hagrid_conf', 'hagrid_x1', 'hagrid_y1', 'hagrid_x2', 'hagrid_y2',
            'hagrid_detections_frame', 'hagrid_inference_ms', 'error'])
        from hagrid_verifier import load_hagrid_model
        hagrid_model = load_hagrid_model(HAGRID_YOLOV10_WEIGHTS)
    hand_yolo_model = None
    if hand_model_choice in ('yolo', 'yolo_observe', 'yolo_verified', 'yolo_binary_observe', 'yolo_hagrid_observe'):
        if not os.path.isfile(HAND_YOLO_WEIGHTS):
            print(f'[HAND A/B ERROR] Missing hand YOLO checkpoint: {HAND_YOLO_WEIGHTS}', flush=True)
            raise FileNotFoundError('Please download a HAND-TRAINED detection .pt and place it at '+HAND_YOLO_WEIGHTS)
        hand_yolo_model = YOLO(HAND_YOLO_WEIGHTS, task='detect')
        print(f'[HAND A/B] YOLO classes: {hand_yolo_model.names}', flush=True)
        if not any('hand' in str(v).lower() for v in hand_yolo_model.names.values()):
            raise ValueError('The selected .pt has no hand class: '+str(hand_yolo_model.names))
    elif hand_model_choice == 'yolo11_pose':
        if not os.path.isfile(HAND_YOLO11_POSE_WEIGHTS):
            raise FileNotFoundError('Missing hand-pose weights: '+HAND_YOLO11_POSE_WEIGHTS)
        hand_yolo_model = YOLO(HAND_YOLO11_POSE_WEIGHTS, task='pose')
        print(f'[HAND A/B] YOLO11 hand-pose classes: {hand_yolo_model.names}; kpt_shape: '
              f'{getattr(hand_yolo_model.model, "kpt_shape", "unknown")}', flush=True)
    elif hand_model_choice in SINGLE_PASS_MODES:
        if not os.path.isfile(HAND_YOLO_WEIGHTS):
            raise FileNotFoundError('Missing hand YOLO checkpoint: ' + HAND_YOLO_WEIGHTS)
        hand_yolo_model = YOLO(HAND_YOLO_WEIGHTS, task='detect')
        if not any('hand' in str(v).lower() for v in hand_yolo_model.names.values()):
            raise ValueError('The selected .pt has no hand class: '+str(hand_yolo_model.names))
    # The added detectors use an NVIDIA GPU when one is available; existing modes keep their settings.
    pinto_hands = None
    hand_torch_device = 'cpu'
    if hand_model_choice in SINGLE_PASS_MODES and preferred_device() == 'cuda' and torch.cuda.is_available():
        hand_torch_device = 'cuda:0'
    if hand_model_choice in PINTO_MODES:
        pinto_hands = load_pinto()   # raises if the model cannot load; no fallback detector
        # Shared by all streams; freed after the last stream using it ends (see release_pinto).
        setup_cleanup.callback(release_pinto, pinto_hands)
        hand_backend = pinto_hands.backend()
    elif hand_model_choice in ('mediapipe', 'mediapipe_only'):
        hand_backend = 'MediaPipe CPU'
        backends.record(backends.Selection('mediapipe_hands', hand_backend, 'cpu', backends.execution_mode(),
                                           'MediaPipe has no CUDA backend in Eyecept', False,
                                           'Experimental option: no CUDA backend, runs on the CPU in every mode'),
                        camera=camera_id)
    else:
        hand_backend = f'PyTorch {hand_torch_device}'
        backends.record(backends.Selection('hand_yolo', hand_backend, hand_torch_device, backends.execution_mode(),
                                           'experimental hand option keeps its existing device', False,
                                           '' if hand_torch_device.startswith('cuda') else
                                           'Experimental option: runs on the CPU in every mode'),
                        camera=camera_id)
    hand_mode_settings['backend'] = hand_backend
    print(f'[HAND MODEL] camera={camera_id} {hand_mode_settings["label"]} backend={hand_backend} '
          f'estimated_hands={"ON" if estimated_hands_enabled else "OFF"}', flush=True)
    # =========================
    # YOLO + BYTETRACK MODEL
    # =========================

    # A model instance owns its persistent ByteTrack state. Never share it
    # between generators, replay and live, or simultaneous viewers.
    pipeline_mode = debug_config.get('person_pipeline_mode', os.getenv('EYECEPT_PIPELINE_MODE', 'pytorch_corrected')).lower()
    if pipeline_mode not in ('legacy', 'openvino_corrected', 'pytorch_corrected'):
        raise ValueError(f'Unsupported EYECEPT_PIPELINE_MODE: {pipeline_mode}')
    corrected_geometry = pipeline_mode != 'legacy'
    try:
        person_confidence = float(debug_config.get('person_confidence', os.getenv('EYECEPT_PERSON_CONFIDENCE', '0.25')))
    except ValueError as exc:
        raise ValueError('EYECEPT_PERSON_CONFIDENCE must be a number between 0 and 1') from exc
    if not math.isfinite(person_confidence) or not 0 < person_confidence <= 1:
        raise ValueError('EYECEPT_PERSON_CONFIDENCE must be a number greater than 0 and at most 1')
    if pipeline_mode == 'pytorch_corrected':
        # LOCAL keeps the existing choice; AUTO / NVIDIA_REQUIRED use execution_backends.
        person_selection = backends.select('person_yolov8n', runtime='torch', local_backend='PyTorch',
                                           local_device='cuda:0' if torch.cuda.is_available() else 'cpu')
        camera_yolo_model = YOLO(os.path.join(os.path.dirname(__file__), 'yolov8n.pt'))
        person_device = person_selection.device
        person_imgsz = 640
    else:
        if backends.execution_mode() == 'NVIDIA_REQUIRED':
            raise backends.AcceleratorUnavailable(
                f'Person pipeline mode {pipeline_mode} runs YOLOv8n through OpenVINO and has no CUDA backend; '
                'NVIDIA_REQUIRED needs EYECEPT_PIPELINE_MODE=pytorch_corrected. The pipeline was not started.')
        person_selection = backends.select('person_yolov8n', runtime=None, local_backend='OpenVINO (Ultralytics)',
                                           local_device='intel:gpu')
        camera_yolo_model = YOLO('yolov8n_openvino_model/')
        person_device, person_imgsz = 'intel:gpu', 320
    backends.record(person_selection, camera=camera_id)
    person_backend_verified = not person_selection.cuda
    print(f'[PERSON PIPELINE] mode={pipeline_mode} device={person_device} imgsz={person_imgsz} '
          f'confidence={person_confidence}', flush=True)
    person_tracker_state = {'confidence': person_confidence}
    # Live track maps are per stream; live cameras deliberately share their
    # cross-camera identity gallery. Replay never reads or writes that gallery.
    identity_session = ({'gallery': {}, 'next_id': 1, 'lock': threading.RLock(), 'mode': reid_mode}
                        if replay_mode else get_live_reid_session(reid_mode))
    if replay_mode and IDENTITY_MANAGED and debug_config.get('simulation_gallery') is not None:
        identity_session = debug_config['simulation_gallery']
    managed_gallery = identity_session if IDENTITY_MANAGED else None
    allow_uncertain = debug_config.get('uncertain_head_attention',
        os.getenv('EYECEPT_UNCERTAIN_HEAD_ATTENTION', '1').lower() in ('1', 'yes', 'on', 'true'))
    # F4: compact behavioural event log for this stream (state transitions only), beside the run's CSV logs.
    behaviour_events = BehaviourEvents(os.path.join(ab_log_dir, f'behaviour_events_cam{camera_id}_{run_token}.jsonl'),
                                       int(camera_id))
    ledger = ThreatLedger(0.5 if replay_mode else LIVE_MAX_GAP_SECONDS, managed_gallery, departure_rule=departure_rule)
    ledger.events = behaviour_events
    if not replay_mode:
        # Only durable, confirmed identity state crosses a live worker restart.
        with camera_states_lock:
            key = (reid_mode, state['roi_version'])
            cached = state.get('attention_ledger')
            if cached is not None and cached[0] == key:
                ledger = cached[1]
                ledger.events = behaviour_events
                ledger.disconnect(departure_rule=departure_rule)
            state['attention_ledger'] = (key, ledger)

    # Maps ByteTrack local ID -> Eyecept ReID person ID
    track_identity_map = {}
    experiment_overlap_guard = OverlapLossGuard() if reid_mode == 'experiment_d' else None

    # ============================================================
    # MULTI-FRAME REID
    # ============================================================

    REID_SAMPLES_NEEDED = 3
    REID_SAMPLE_GAP = 5
    REID_CONFIRMATIONS_NEEDED = 2


    # track_id -> list of good person crops waiting for one batched OSNet call
    track_reid_crops = {}

    # track_id -> frame number of most recent ReID sample
    track_reid_last_sample_frame = {}

    # track_id -> tentative existing-person match waiting for confirmation
    track_reid_pending = {}


    # Tracks waiting until enough of the body is visible for ReID
    track_reid_waiting_clear = set()

    # EXPERIMENT (managed identities); all unused in legacy mode.
    track_identity_suspect = {}     # track_id -> why its Person ID is being re-checked
    track_verify_last = {}          # track_id -> frame of its last verification view
    track_verify_strikes = {}       # track_id -> consecutive contradicting views
    track_verify_healthy = {}       # track_id -> frame of its last agreeing view
    track_identity_challenge = {}   # track_id -> (person_id, holder_track_id, frame)
    track_loose_crops = {}          # track_id -> crops that passed only the cheap rules
    track_pose_rejections = {}      # track_id -> (consecutive pose rejections, frame)

    def mark_identity_suspect(track_id, reason):
        track_identity_suspect[track_id] = reason
        with managed_gallery['lock']:
            managed_gallery.get('behaviour_matches', {}).pop((camera_id, track_id), None)

    # Pose is lazy-loaded.
    # If no ambiguous crop ever appears, Pose never loads or runs.
    worker_pose = None


    frame_counter = 0
    roi_debug_by_track = {}  # independent attention state for each local YOLO track
    roi_debug_last_seen = {}  # cleanup for disappeared tracks
    roi_last_result = None
    
    # ROI HEAD ATTENTION TEST
    head_roi_start = None
    head_roi_duration = 0.0
    roi_facing = False

    # =========================
    # HEAD POSE CALIBRATION
    # =========================

    HEAD_CALIBRATION_FRAMES = 30

    # Thresholds in degrees
    HEAD_YAW_THRESHOLD = 9


    HEAD_UP_THRESHOLD = 9
    HEAD_DOWN_THRESHOLD = 18
    mediapipe_attention = MediapipeAttention(HEAD_CALIBRATION_FRAMES, HEAD_YAW_THRESHOLD,
                                             HEAD_UP_THRESHOLD, HEAD_DOWN_THRESHOLD)

    track_first_seen = {}
    track_last_seen = {}

    previous_active_tracks = set()

    previous_person_conflicts = set()

   

    ''' OLD CODE
    worker_hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
    )
    '''

    #=======================
    #NEW CODE FOR ABOVE 
    #=======================

    hand_model_path = os.path.join(
    os.path.dirname(__file__),
    "hand_landmarker.task"
    )

    pose_model_path = os.path.join(
    os.path.dirname(__file__),
    "pose_landmarker_lite.task"
)

    worker_hands = hand_pose_validator = recovery_hands = None
    if hand_model_choice in ('mediapipe', 'mediapipe_only'):
        hand_options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=hand_model_path
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        worker_hands = HandLandmarker.create_from_options(
            hand_options
        )
        setup_cleanup.callback(worker_hands.close)

        # Dedicated current-frame pose validator; independent of the ReID pose worker.
        if hand_model_choice == 'mediapipe':
            hand_pose_options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=pose_model_path),
                running_mode=VisionRunningMode.IMAGE,
                num_poses=2,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5
            )
            hand_pose_validator = PoseLandmarker.create_from_options(hand_pose_options)
            setup_cleanup.callback(hand_pose_validator.close)
            recovery_options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=hand_model_path),
                running_mode=VisionRunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.7,
                min_hand_presence_confidence=0.7,
            )
            recovery_hands = HandLandmarker.create_from_options(recovery_options)
            setup_cleanup.callback(recovery_hands.close)


    face_model_path = os.path.join(
    os.path.dirname(__file__),
    "face_landmarker.task"
    )

    face_options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=face_model_path
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Initialize only the selected head model; existing MediaPipe mode is unchanged.
    worker_face_mesh = None
    directmhp_model = None
    directmhp_worker = None
    # Temporary guided diagnostic: actual pose labels are USER-DEFINED, not inferred.
    # Allow 10 seconds to prepare and 10 seconds to transition; measure each pose for 10 seconds.
    head_test_phases = [
        ("READY - stand in frame", 10, False),
        ("FRONT - look at camera", 10, True),
        ("MOVE - turn LEFT", 10, False),
        ("LEFT - hold ~90 degrees", 10, True),
        ("MOVE - turn RIGHT", 10, False),
        ("RIGHT - hold ~90 degrees", 10, True),
    ]
    head_test_started = None
    head_test_phase_idx = 0
    head_test_stats = {}
    head_test_finished = False
    head_debug_last_results = None
    dropout_test = None
    if HEAD_MODEL == "directmhp":
       from head_dropout_test import HeadDropoutTest
       dropout_test = HeadDropoutTest(camera_id, os.path.dirname(__file__), run_token)
       setup_cleanup.callback(dropout_test.finish)

    head_debug_last_summary = "No completed head inference yet"
    if HEAD_MODEL == "mediapipe":
        worker_face_mesh = FaceLandmarker.create_from_options(
            face_options
        )
        setup_cleanup.callback(worker_face_mesh.close)
        backends.record(backends.Selection('mediapipe_head', 'MediaPipe CPU', 'cpu', backends.execution_mode(),
                                           'MediaPipe has no CUDA backend in Eyecept', False,
                                           'HEAD_MODEL=mediapipe: no CUDA backend, runs on the CPU in every mode'),
                        camera=camera_id)
    else:
        from head_models.directmhp_head import DirectMHPHead, SynchronousHeadWorker
        directmhp_model = DirectMHPHead(imgsz=640, camera=camera_id)
        # Released after the worker stops (callbacks run in reverse order).
        setup_cleanup.callback(getattr(directmhp_model, 'close', lambda: None))
        # Process each accepted frame in order in both source modes. The live
        # capture mailbox remains responsive and reports any dropped frames.
        directmhp_worker = SynchronousHeadWorker(directmhp_model)
        setup_cleanup.callback(directmhp_worker.stop)
        print(f"[HEAD] camera {camera_id}: DirectMHP-S ({getattr(directmhp_model, 'backend', 'OpenVINO GPU')}, "
              f"per frame)")
   

    # The module loads and shares its classifier weights internally.
    hand_verifier = None
    if hand_model_choice in ("mediapipe", "mediapipe_only") and os.path.isfile(HAND_VERIFIER_PATH):
        try:
            from hand_verifier import verifier_info
            info = verifier_info()
            names = {str(n).lower().strip().replace('-', '_') for n in info['classes'].values()}
            if not {'hand', 'arm', 'not_hand'}.issubset(names):
                print('[HAND VERIFY] expected classes hand/arm/not_hand; verifier disabled')
                hand_verifier = None
            else:
                hand_verifier = 'hand_verifier.py'
                print(f"[HAND VERIFY] independent crop classifier loaded: {info['path']}")
        except Exception as exc:
            print('[HAND VERIFY] load failed:', exc)
            hand_verifier = None
    else:
        print(f'[HAND VERIFY] no classifier weights at {HAND_VERIFIER_PATH}; isolated hands remain UNCERTAIN')
    verifier_capture_state = [float('-inf')]
    verifier_decision_state = {'entries': {}, 'next_id': 0}

    hand_debug_previous = {}
    visual_hand_tracks = {}
    # Final Monitoring interface: compact identity labels only; the detailed per-person card is not drawn
    # (its values are still computed and sent in the frame metadata).
    person_layout = PersonLayout(cards=False)
    # The Monitoring page shows the identity legend in a strip below the video (live and MP4), so the copy of a
    # frame streamed to the page leaves the legend out. The frame itself keeps it: saved annotated MP4s, evidence
    # clips and snapshots are drawn from it. No inference runs twice; only the legend's pixels are restored.
    live_legend_patch = None
    departure_evidence = DepartureEvidence()
    # Person-level association + per-person behaviour (head attention, hand ROI, threat, alerts).
    association_overlay = AssociationOverlay()
    person_behaviour = PersonBehaviour(roi_debug_update, HAND_MEDIUM_TIME_LIMIT, HAND_HIGH_TIME_LIMIT,
                                       HAND_LOST_GRACE, ledger=ledger)
    if not replay_mode:
        key = (reid_mode, state['roi_version'])
        previous = state.get('intrusion_state')
        if previous and previous[0] == key:
            person_behaviour.resume_hands(previous[1], previous[2])
        state['intrusion_state'] = (key, person_behaviour.hands, person_behaviour.contacts)
    unattributed_hands = UnattributedHandTracker()
    stream_first_timestamp = None
    hand_interaction_start = None
    hand_last_seen = None
    hand_lost_since = None
    hand_alerted_levels = set()
    roi_state = "OUTSIDE"
    roi_timer = 0.0
    roi_last_update = None
    roi_exit_streak = 0
    roi_interaction_number = 0
    roi_inside_streak = 0
    roi_timer_status = "STOPPED"
    best_hand_frame = None
    best_hand_overlap = 0.0
    roi_log_path = os.path.join(ab_log_dir, f"roi_events_cam{camera_id}_{run_token}.csv")
    roi_log_file = open(roi_log_path, "w", newline="", encoding="utf-8")
    setup_cleanup.callback(roi_log_file.close)
    roi_log = csv.writer(roi_log_file)
    roi_log.writerow(["frame", "video_sec", "model", "hand_boxes", "roi", "max_hand_overlap", "inside", "duration_sec", "since_last_hit_sec", "state", "decision", "hand_inference_ms", "frame_total_ms", "snapshot", "clip", "interaction_id", "timer_status", "exit_streak", "hand_seen", "confirmed_state", "source_mode", "session_id"])
    roi_decision = ""
    roi_snapshot = ""
    roi_clip = ""
    roi_duration = 0.0
    roi_overlap = 0.0
    frame_start_perf = 0.0
    frame_buffer = deque(maxlen=90)  # most recent processed frames; no second VideoCapture
    active_evidence = []
    last_roi_event = None  # (video time, decision, overlap, inside, snapshot)


    # =========================
    # PERFORMANCE TEST
    # =========================

    perf_start_time = time.time()
    perf_frame_count = 0

    total_read_time = 0
    total_yolo_time = 0
    total_reid_time = 0
    total_hand_time = 0
    total_encode_time = 0

    current_fps = 0


    # =========================
    # =========================




    cap = frame_source
    if cap is None and replay_mode:
        cap = PresentationVideoCapture(source)
    if cap is not None:
        setup_cleanup.callback(cap.release)
    # MP4 replay analyses the frames a live camera worker would have analysed (LiveEquivalentPacer):
    # the newest frame available when the previous one finished, in order, with source timestamps.
    # Injected frame sources (paired replay, tests) choose their frames themselves and declare
    # live-equivalent spacing with debug_config['live_equivalent_frames'].
    live_pacer = (LiveEquivalentPacer(debug_config.get('live_equivalent_fixed_seconds'))
                  if replay_mode and frame_source is None else None)
    live_equivalent_replay = live_pacer is not None or bool(debug_config.get('live_equivalent_frames'))
    frame_selection = 'live' if not replay_mode else 'live_equivalent' if live_equivalent_replay else 'every_frame'
    skipped_source_frames = 0
    processing_started = None

    os.makedirs("snapshots", exist_ok=True)
    os.makedirs("clips", exist_ok=True)

    local_version = state["roi_version"]

    # Save exactly the annotated frames displayed by Eyecept during MP4 debug.
    # Keep the original source frame rate in the saved file, regardless of
    # how long model inference takes. Never record live camera sessions here.
    annotated_writer = None
    annotated_path = None
    annotated_metadata_file = None
    annotated_frame_count = 0
    annotated_writer_attempted = False
    if replay_mode:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not (source_fps and math.isfinite(source_fps) and 1 <= source_fps <= 240):
            source_fps = 30.0
            print('[HAND VIDEO] Invalid input FPS; using fallback 30 FPS', flush=True)
    if replay_mode and debug_config.get('save_processed_mp4', True):
        output_dir = os.path.join(ab_log_dir, 'annotated_videos')
        # <source>__<hand model>__<ReID mode>__EstimatedHandsON|OFF__RunNN.mp4 / .jsonl
        # (the source part is shortened only if the full path would exceed Windows' limit)
        recording_name = recording_stem(
            debug_config.get('original_filename') or os.path.basename(str(source)),
            hand_model_choice, reid_mode, estimated_hands_enabled,
            budget=max(60, 255 - len(os.path.join(output_dir, 'metadata', 'new')) - 1 - len('__Run00.jsonl')),
            extra_tokens=(('PersonDebugON',) if person_debug_enabled else ())
                         + (('HeadArrowsON',) if head_arrows_enabled else ()))
        annotated_path, annotated_metadata_path = reserve_pair(output_dir, recording_name)
        recording_callback = debug_config.get('recording_callback')
        if recording_callback:
            recording_callback(annotated_path, annotated_metadata_path)

    if replay_mode and live_equivalent_replay:
        # Analysed frames are spaced exactly as in live mode, so live's gap tolerance applies unchanged.
        ledger.max_gap = round(LIVE_MAX_GAP_SECONDS * 1_000_000)
    elif replay_mode:
        # A low-rate MP4 can legitimately have more than half a second between adjacent PTS.
        ledger.max_gap = round(max(.5, min(2.5, 1.75/source_fps)) * 1_000_000)
    video_clock = VideoTimestampClock(source_fps) if replay_mode else None
    mp_clock = MediaPipeTimestampClock()
    last_capture_sequence = 0

    def associate_frame(head_items, legacy_matches=None):
        """Person association for this frame's finished model results. Reads only; nothing it returns
        is fed back into detection, tracking or ReID."""
        hand_index = ({i: n for n, i in enumerate(i for i, (hand, _, _) in enumerate(hand_findings) if hand)}
                      if hand_model_choice in ('mediapipe', 'mediapipe_only') else {})
        tracked = tracking_results[0].boxes
        untracked = [] if tracked is None or tracked.id is not None else tracked.xyxy.cpu().tolist()
        inputs = AssociationOverlay.inputs_from_pipeline(
            (w, h), people_visual, untracked, head_items, hand_findings, hand_boxes,
            (pose_result.pose_landmarks if hand_model_choice == 'mediapipe' and pose_result else None),
            hand_model_choice in ('mediapipe', 'mediapipe_only'))
        legacy = None
        if legacy_matches is not None:
            legacy = [next((tid for tid, hd in legacy_matches.items() if hd is head), None) for head in head_items]
        with (managed_gallery['lock'] if managed_gallery is not None else nullcontext()):
            if managed_gallery is not None:
                palette = managed_gallery.setdefault('identity_colors', {})
                association_overlay.uid_colors.update(palette)
            try:
                associated = association_overlay.process(source_frame.timestamp, inputs, legacy)
            except Exception as exc:
                # No confirmed owners on an association failure. Hand decisions still run.
                print(f'[PERSON ASSOCIATION ERROR] camera={camera_id} frame={frame_counter}: {exc}', flush=True)
                associated = AssociationOverlay.fallback(inputs, exc)
            else:
                if managed_gallery is not None:
                    palette.update(association_overlay.uid_colors)
            if managed_gallery is not None:
                matches = managed_gallery.get('behaviour_matches', {})
                watch_proofs = managed_gallery.get('watch_proofs', {}) if 'error' not in associated else {}
                for person in associated['persons']:
                    uid, track = person['person_id'], person['track_id']
                    if uid is not None and track in track_identity_suspect:
                        person['under_review'] = True
                    person['watch_transfer_verified'] = (uid is not None and
                        watch_proofs.get((camera_id, track)) == (uid, WATCH_CONFIRMATIONS))
                    person['behaviour_match_verified'] = uid is not None and matches.get((camera_id, track)) == uid
        return associated, inputs, hand_index

    # Advisory behavioural learning collector (None when off, and for replay unless a log file was requested).
    behaviour_layer = (behaviour_learning.open_stream(camera_id, replay=replay_mode)
                       if behaviour_learning is not None else None)
    setup_cleanup.pop_all()  # The loop's finally block owns resources from here.
    try:
        while True:

            if local_stream != state["stream_id"]:
                break

            #success, frame = cap.read()

            # ============================================================
            # PERFORMANCE TEST - CAMERA READ TIME - DELETE LATER
            # ============================================================

            frame_start_perf = time.perf_counter()
            read_start = time.perf_counter()

            if live_capture is not None:
                packet, ended = live_capture.wait_next(last_capture_sequence)
                if local_stream != state["stream_id"] or (packet is None and ended):
                    break
                if packet is None:
                    continue
                source_index, captured, source_time, read_time = packet
                frame = captured.copy()
                dropped_before = max(0, source_index - last_capture_sequence - 1)
                last_capture_sequence = source_index
                success = True
            elif live_pacer is not None:
                # Decode forward to the newest frame available when the worker became free.
                success, frame, skipped_source_frames = cap.read_newest(live_pacer.superseded)
                read_time = time.perf_counter() - read_start
            else:
                success, frame = cap.read()
                read_time = time.perf_counter() - read_start
            total_read_time += read_time
            # Live-equivalent pacing counts this frame's analysis time, not decoding of skipped
            # frames (a live camera decodes in its own capture thread) or time spent paused at yield.
            processing_started = time.perf_counter()

            # ============================================================
            # END PERFORMANCE TEST - CAMERA READ TIME - DELETE LATER
            # ============================================================

        

            if not success:
                print(f'[CAMERA READ ERROR] camera={camera_id} '
                      f'source_type={"USB" if isinstance(source, int) else "MP4/IP"} '
                      f'frame={frame_counter} opened={cap.isOpened()}', flush=True)
                break
            frame_counter += 1

            if frame_source is not None:
                injected = frame_source.current_frame
                source_index, source_time = injected.index, injected.timestamp
                timestamp_origin = injected.timestamp_origin
                dropped_before = injected.dropped_before
            elif replay_mode:
                # The decoder's own source index: with live-equivalent selection it differs from
                # the processed-frame count, and timestamp estimation needs the real index.
                source_index = cap.source_index if live_pacer is not None else frame_counter
                source_time, timestamp_origin = video_clock.resolve(
                    source_index, cap.get(cv2.CAP_PROP_POS_MSEC))
                dropped_before = skipped_source_frames if live_pacer is not None else 0
            else:
                timestamp_origin = 'capture_monotonic'
            behaviour_events.at(source_time, source_index, frame_counter)
            source_frame = SourceFrame(frame, source_index, source_time, run_token,
                                       timestamp_origin, dropped_before)
            if stream_first_timestamp is None:
                stream_first_timestamp = source_frame.timestamp
            if timestamp_origin == 'estimated_fps':
                print(f'[SOURCE TIMESTAMP ESTIMATED] camera={camera_id} frame={source_index}', flush=True)
            # Live-equivalent MP4 replay skips frames by design; it reports totals in [PERFORMANCE].
            if dropped_before and not live_equivalent_replay:
                print(f'[SOURCE FRAME DROP] camera={camera_id} count={dropped_before} frame={source_index}', flush=True)

            # A/B replay: initialize per-frame values even when there is no ROI.
            # ROI-only logic may update current_hand_inside later in this frame.
            current_hand_inside = False
            hand_seen = False  # Must exist even for live streams without an ROI.
            roi_since_last = None
            roi_decision = ""
            roi_snapshot = ""
            roi_clip = ""
            roi_overlap = 0.0
            roi_duration = 0.0
            hand_boxes = []
            hand_findings = []
            people_visual = []
            hand_visual = []
            hand_pose_points = []
            box_track_findings = []
            hand_raw_detections = []     # every box the detector returned, with its pass
            hand_rejections = []         # (box, conf, reason) removed before acceptance
            hand_box_evidence = {}       # (box, conf) -> verifier / second-detector evidence
            hand_inference_ms = None
            predictions = []
            matched_heads = {}
            head_track_id = None
            head_diagnostic = None
            unassociated_head = None
            external_people = []
            hand_last_ms = 0.0
            person_association = None
            association_inputs = None
            association_hand_index = {}
            subjects_by_track, suspended_subjects = {}, set()
            roi_person_triggers = []
            roi_alert_events = []
            attention_evidence = {}
            attention_changes = []
            persons_state = []
            roi_risk = None

    

        

       

      

            # Preserve source pixels for the corrected model paths.
            original_camera_frame = frame
            # Give DirectMHP the original camera pixels, before the website resize.
            # The OpenVINO model still receives its usual 640x640 letterboxed input.
            directmhp_input = frame.copy() if directmhp_model is not None else None

            frame = frame.copy() if corrected_geometry else cv2.resize(frame, (480, 270))
            # Keep model input clean: annotations can look like body parts to AI.
            inference_frame = frame.copy()





            if local_version != state["roi_version"]:

                person_behaviour.reset()
                departure_evidence = DepartureEvidence()
                if not replay_mode:
                    key = (reid_mode, state['roi_version'])
                    state['attention_ledger'] = (key, ledger)
                    state['intrusion_state'] = (key, person_behaviour.hands, person_behaviour.contacts)
                association_overlay.notices.clear()
                unattributed_hands.reset()
                hand_interaction_start = None
                hand_last_seen = None
                hand_lost_since = None
                hand_alerted_levels.clear()
                roi_state = "OUTSIDE"
                roi_timer = 0.0
                roi_last_update = None
                roi_exit_streak = 0
                roi_inside_streak = 0
                roi_timer_status = "STOPPED"

                head_roi_start = None
                head_roi_duration = 0.0

                roi_debug_by_track.clear()
                roi_debug_last_seen.clear()
                roi_last_result = None
                local_version = state["roi_version"]

            h, w = frame.shape[:2]

            head_pose = None
            face_landmarks = None

            current_roi = state["roi"] 

            if current_roi:

                x1, y1, x2, y2 = current_roi
                if corrected_geometry:
                    # ROI storage remains in the historical 480x270 editor space.
                    x1, x2 = round(x1 * w / 480), round(x2 * w / 480)
                    y1, y2 = round(y1 * h / 270), round(y2 * h / 270)

                x1 = max(0, min(x1, w))
                x2 = max(0, min(x2, w))

                y1 = max(0, min(y1, h))
                y2 = max(0, min(y2, h))



                current_roi = (
                    x1,
                    y1,
                    x2,
                    y2
            )

            # Detection is independent of ROI for both source types.
            run_ai = True
            if not run_ai:
                # No stale predictions or interaction timers should survive a no-ROI live period.
                visual_hand_tracks.clear()
                hand_interaction_start = None
                hand_last_seen = None
                hand_lost_since = None
                hand_alerted_levels.clear()
                head_roi_start = None
                head_roi_duration = 0.0
                roi_debug_by_track.clear()
                roi_debug_last_seen.clear()
                roi_last_result = None
                hand_boxes = []
                hand_findings = []
                detected_hands = []
                current_hand_inside = False
                hand_seen = False
                roi_state = "OUTSIDE"
                roi_timer = 0.0
                roi_timer_status = "STOPPED"
                roi_last_update = None
                roi_exit_streak = roi_inside_streak = 0
                hand_last_ms = 0.0
            else:
                # ============================================================
                # YOLO + BYTETRACK
                # ============================================================

                yolo_start = time.perf_counter()

           

                person_input = original_camera_frame if corrected_geometry else inference_frame
                if corrected_geometry:
                    with backends.guard(person_selection, camera_id):
                        tracking_results = track_people(camera_yolo_model, person_input,
                                                        person_tracker_state, person_imgsz, person_device)
                    if not person_backend_verified:
                        person_backend_verified = backends.verify_ultralytics(person_selection, camera_yolo_model,
                                                                              camera_id)
                else:
                    tracking_results = track_people(camera_yolo_model, inference_frame,
                                                    person_tracker_state)

                yolo_time = time.perf_counter() - yolo_start
                total_yolo_time += yolo_time


                # ============================================================
                # PROCESS TRACKED PEOPLE
                # ============================================================

                result = tracking_results[0]
                attention_tracks = []  # reuse the CPU-side YOLO boxes already read below

                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                ):

                    boxes = (
                        result.boxes.xyxy
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    track_ids = (
                        result.boxes.id
                        .int()
                        .cpu()
                        .tolist()
                    )

                    confidences = (
                        result.boxes.conf
                        .cpu()
                        .tolist()
                    )


                    current_active_tracks = set(track_ids)

                    if experiment_overlap_guard is not None:
                        # Reassess only after sustained overlap of two mapped tracks
                        # followed by a two-frame loss of one member.
                        for affected in experiment_overlap_guard.update(
                                frame_counter, boxes, track_ids, track_identity_map):
                            track_identity_map.pop(affected, None)
                            track_reid_crops.pop(affected, None)
                            track_reid_pending.pop(affected, None)
                            track_reid_last_sample_frame.pop(affected, None)
                            identity_diag("EXPERIMENT_OVERLAP_REASSESS", camera_id=camera_id,
                                          frame=frame_counter, track_id=int(affected))

                    if current_active_tracks != previous_active_tracks:

                        identity_diag(
                            "TRACK_SET_CHANGED",
                            camera_id=camera_id,
                            frame=frame_counter,
                            previous_tracks=sorted(previous_active_tracks),
                            current_tracks=sorted(current_active_tracks)
                        )

                    previous_active_tracks = current_active_tracks.copy()


                    for box, track_id, conf in zip(
                        boxes,
                        track_ids,
                        confidences
                    ):

                        px1, py1, px2, py2 = box
                        attention_tracks.append((int(track_id), px1, py1, px2, py2))

                        # Keep coordinates inside frame
                        px1 = max(0, px1)
                        py1 = max(0, py1)

                        px2 = min(
                            frame.shape[1],
                            px2
                        )

                        py2 = min(
                            frame.shape[0],
                            py2
                        )


                        # -------------------------
                        # metadata
                        # -------------------------

                        box_width = max(0, px2 - px1)
                        box_height = max(0, py2 - py1)

                        frame_h, frame_w = frame.shape[:2]

                        box_area = box_width * box_height
                        frame_area = frame_w * frame_h

                        area_ratio = (
                            box_area / frame_area
                            if frame_area > 0
                            else 0
                        )

                        left_margin = px1 / frame_w
                        right_margin = (frame_w - px2) / frame_w

                        top_margin = py1 / frame_h
                        bottom_margin = (frame_h - py2) / frame_h


                        # -------------------------
                        # overlap with other people
                        # -------------------------

                        max_other_iou = 0.0

                        for other_box, other_track_id in zip(
                            boxes,
                            track_ids
                        ):

                            if other_track_id == track_id:
                                continue

                            ox1, oy1, ox2, oy2 = other_box

                            other_iou = calculate_box_iou(
                                (px1, py1, px2, py2),
                                (ox1, oy1, ox2, oy2)
                            )

                            max_other_iou = max(
                                max_other_iou,
                                other_iou
                            )


                        # ============================================================
                        # REID CROP QUALITY
                        # ============================================================

                        reid_crop_good = (
                            conf >= 0.65
                            and area_ratio >= 0.03
                            and left_margin >= 0.01
                            and right_margin >= 0.01
                            and top_margin >= 0.01
                            and bottom_margin >= 0.0
                            and max_other_iou <= 0.30
                        )


                        # =====================================================
                        # ADD NEW / REAPPEARING TRACK DIAGNOSTIC RIGHT HERE
                        # =====================================================

                        previous_seen = track_last_seen.get(
                            track_id
                        )

                        if track_id not in track_first_seen:

                            track_first_seen[track_id] = frame_counter

               

                            identity_diag(
                                "TRACK_FIRST_SEEN",
                                camera_id=int(camera_id),
                                frame=int(frame_counter),
                                track_id=int(track_id),
                                confidence=float(conf),

                                bbox=[
                                    int(px1),
                                    int(py1),
                                    int(px2),
                                    int(py2)
                                ],

                                area_ratio=float(area_ratio),
                                max_other_iou=float(max_other_iou),

                                margins={
                                    "left": float(left_margin),
                                    "right": float(right_margin),
                                    "top": float(top_margin),
                                    "bottom": float(bottom_margin)
                                }
                            )

                        elif (
                            previous_seen is not None
                            and frame_counter - previous_seen > 1
                        ):

                            identity_diag(
                                "TRACK_REAPPEARED",
                                camera_id=camera_id,
                                frame=frame_counter,
                                track_id=track_id,
                                gap_frames=(
                                    frame_counter
                                    - previous_seen
                                    - 1
                                )
                            )

                        track_last_seen[track_id] = frame_counter


                        # ============================================================
                        # EXPERIMENT (managed): KEEP CHECKING AN ASSIGNED IDENTITY
                        # ============================================================

                        if IDENTITY_MANAGED and track_id in track_identity_map:

                            mapped_person_id = track_identity_map[track_id][0]
                            track_loose_crops.pop(track_id, None)

                            reappeared = (
                                previous_seen is not None
                                and frame_counter - previous_seen > IDENTITY_GAP_FRAMES
                            )

                            # A merged box or a break in tracking means this track
                            # may now be following somebody else.
                            if ((max_other_iou > 0.30 or reappeared)
                                    and track_id not in track_identity_suspect):
                                mark_identity_suspect(track_id,
                                    'overlap' if max_other_iou > 0.30 else 'reappeared')
                                identity_diag("IDENTITY_SUSPECT", camera_id=camera_id,
                                              frame=frame_counter, track_id=int(track_id),
                                              person_id=mapped_person_id,
                                              reason=track_identity_suspect[track_id])

                            verify_gap = (
                                REID_SAMPLE_GAP
                                if (track_id in track_identity_suspect
                                    or track_verify_strikes.get(track_id, 0) > 0)
                                else max(REID_SAMPLE_GAP, IDENTITY_VERIFY_GAP))

                            if (reid_crop_good
                                    and frame_counter - track_verify_last.get(track_id, -verify_gap)
                                    >= verify_gap):
                                track_verify_last[track_id] = frame_counter
                                reid_start = time.perf_counter()
                                verify_embedding = get_person_embedding(
                                    inference_frame[py1:py2, px1:px2],
                                    camera_id=camera_id, track_id=track_id)
                                if verify_embedding is not None:
                                    verdict, own_score, other_person_id, other_score = (
                                        identity_policy.judge_verification(
                                            gallery_person_scores(verify_embedding, identity_session),
                                            mapped_person_id, REID_THRESHOLD, GALLERY_UPDATE_MIN_MARGIN))
                                    record_watch_view(identity_session, camera_id, track_id, mapped_person_id, verify_embedding)
                                    if verdict == 'healthy':
                                        if own_score >= GALLERY_UPDATE_MIN_SIMILARITY and own_score - other_score >= GALLERY_UPDATE_MIN_MARGIN:
                                            with identity_session['lock']:
                                                identity_session.setdefault('behaviour_matches', {})[camera_id, track_id] = mapped_person_id
                                        track_verify_strikes[track_id] = 0
                                        track_verify_healthy[track_id] = frame_counter
                                        if track_id in track_identity_suspect:
                                            identity_diag("IDENTITY_RECONFIRMED", camera_id=camera_id,
                                                          frame=frame_counter, track_id=int(track_id),
                                                          person_id=mapped_person_id,
                                                          reason=track_identity_suspect.pop(track_id),
                                                          own=float(own_score), other=float(other_score))
                                        elif identity_policy.may_learn(
                                                own_score, other_score, GALLERY_UPDATE_MIN_SIMILARITY,
                                                GALLERY_UPDATE_MIN_MARGIN, GALLERY_DUPLICATE_SIMILARITY):
                                            # Only an unquestioned, clearly matching view teaches the gallery.
                                            gallery_learn_view(verify_embedding, mapped_person_id, identity_session)
                                    elif verdict == 'strike':
                                        track_verify_strikes[track_id] = track_verify_strikes.get(track_id, 0) + 1
                                        if track_verify_strikes[track_id] >= IDENTITY_VERIFY_STRIKES:
                                            identity_diag("IDENTITY_DEMOTED", camera_id=camera_id,
                                                          frame=frame_counter, track_id=int(track_id),
                                                          person_id=mapped_person_id, own=float(own_score),
                                                          other_person_id=other_person_id, other=float(other_score))
                                            track_identity_map.pop(track_id, None)
                                            track_identity_suspect.pop(track_id, None)
                                            track_verify_strikes.pop(track_id, None)
                                            track_verify_healthy.pop(track_id, None)
                                            track_reid_crops[track_id] = []
                                            track_reid_pending.pop(track_id, None)
                                            track_reid_last_sample_frame.pop(track_id, None)
                                    else:
                                        track_verify_strikes[track_id] = 0
                                total_reid_time += time.perf_counter() - reid_start


                        # ============================================================
                        # NEW / UNIDENTIFIED TRACK -> COLLECT REID EVIDENCE
                        # ============================================================

                        if track_id not in track_identity_map:

                            if track_id not in track_reid_crops:
                                track_reid_crops[track_id] = []

                            last_sample_frame = track_reid_last_sample_frame.get(
                                track_id,
                                -REID_SAMPLE_GAP
                            )

                            enough_gap = (
                                frame_counter - last_sample_frame
                                >= REID_SAMPLE_GAP
                            )

                            # --------------------------------------------------------
                            # Collect good crops only.
                            # OSNet does NOT run yet.
                            # dhdhdhdhdh delete comment bc old 
                            # --------------------------------------------------------

                            if enough_gap:

                                crop_state = classify_reid_crop_state(
                                    reid_crop_good=reid_crop_good,
                                    area_ratio=area_ratio,
                                    box_height=box_height,
                                    frame_h=frame_h
                                )

                                # ====================================
                                # BAD
                                # Cheap rules already reject it.
                                # NO Pose.
                                # NO OSNet.
                                # ====================================

                                if crop_state == "BAD":

                                    track_reid_waiting_clear.add(
                                        track_id
                                    )

                                else:

                                    person_crop = inference_frame[py1:py2, px1:px2]

                                    if (
                                        person_crop is not None
                                        and person_crop.size > 0
                                    ):

                                        crop_allowed = False

                                        # EXPERIMENT (managed): remember every crop that passed
                                        # the cheap rules. Such crops can re-attach an existing
                                        # identity on a strong match; they never create a person.
                                        if IDENTITY_MANAGED and IDENTITY_LOOSE_MATCH:
                                            track_loose_crops.setdefault(track_id, []).append(
                                                person_crop.copy())

                                        # ====================================
                                        # CLEAR
                                        # Obviously usable.
                                        # NO Pose.
                                        # ====================================

                                        if crop_state == "CLEAR":

                                            crop_allowed = True

                                        # ====================================
                                        # AMBIGUOUS
                                        # Only HERE do we ask Pose.
                                        # ====================================

                                        else:

                                            # Important:
                                            # don't run Pose again next frame.
                                            # Wait for the normal 5-frame gap.
                                            track_reid_last_sample_frame[
                                                track_id
                                            ] = frame_counter

                                            # Lazy-load Pose only if needed.
                                            if worker_pose is None:

                                                worker_pose = (
                                                    PoseLandmarker
                                                    .create_from_model_path(
                                                        pose_model_path
                                                    )
                                                )

                                            (
                                                crop_allowed,
                                                pose_details
                                            ) = pose_allows_reid_crop(
                                                worker_pose,
                                                person_crop
                                            )

                                            if IDENTITY_POSE_FALLBACK:
                                                # Experiment D's pose fallback, ported unchanged so the
                                                # two approaches can be compared like for like.
                                                previous_count, previous_frame = track_pose_rejections.get(
                                                    track_id, (0, frame_counter))
                                                if frame_counter - previous_frame > 15:
                                                    previous_count = 0
                                                rejection_count = 0 if crop_allowed else previous_count + 1
                                                track_pose_rejections[track_id] = (rejection_count, frame_counter)
                                                if (not crop_allowed and rejection_count >= 10
                                                        and area_ratio >= 0.05
                                                        and box_height / frame_h >= 0.35
                                                        and box_width >= 40):
                                                    crop_allowed = True
                                                    identity_diag("EXPERIMENT_POSE_FALLBACK",
                                                                  camera_id=camera_id, frame=frame_counter,
                                                                  track_id=int(track_id),
                                                                  rejection_count=rejection_count,
                                                                  area_ratio=float(area_ratio))

                                            identity_diag(
                                                "REID_POSE_GATE",
                                                camera_id=camera_id,
                                                track_id=track_id,
                                                frame=frame_counter,
                                                crop_state=crop_state,
                                                area_ratio=float(area_ratio),
                                                allowed=bool(crop_allowed),
                                                pose_details=pose_details
                                            )

                                        # ====================================
                                        # Crop accepted for ReID
                                        # ====================================

                                        if crop_allowed:

                                            track_reid_crops[
                                                track_id
                                            ].append(
                                                person_crop.copy()
                                            )

                                            track_reid_last_sample_frame[
                                                track_id
                                            ] = frame_counter

                                            track_reid_waiting_clear.discard(
                                                track_id
                                            )

                                        # ====================================
                                        # Crop rejected
                                        # wait until clearer view
                                        # ====================================

                                        else:

                                            track_reid_waiting_clear.add(
                                                track_id
                                            )

                            # --------------------------------------------------------
                            # Once we have enough crops:
                            # ONE batched OSNet call -> average embeddings
                            # --------------------------------------------------------

                            pending_for_fast = track_reid_pending.get(track_id)
                            fast_batch = (reid_mode == 'experiment_d' and FAST_CONFIRM and pending_for_fast is not None
                                          and pending_for_fast.get("first_similarity", -1.0) >= 0.70
                                          and not pending_for_fast.get("fast_attempted", False)
                                          and len(track_reid_crops[track_id]) == 2)
                            if (len(track_reid_crops[track_id]) >= REID_SAMPLES_NEEDED
                                    or fast_batch):
                                if fast_batch:
                                    # If extraction fails, do not repeatedly infer the
                                    # same two crops; retain them for a normal third.
                                    pending_for_fast["fast_attempted"] = True
                                reid_start = time.perf_counter()

                                aggregated_embedding = (
                                    get_aggregated_person_embedding(
                                        track_reid_crops[track_id],
                                        camera_id=camera_id,
                                        track_id=track_id
                                    )
                                )



                                if aggregated_embedding is not None:

                                    candidate_person_id, candidate_similarity = (
                                        find_best_gallery_match(
                                            aggregated_embedding, identity_session=identity_session
                                        )
                                    )

                                    if reid_mode == 'experiment_d':
                                        blocked = (candidate_similarity >= REID_THRESHOLD and
                                                   occupied(candidate_person_id, track_id,
                                                            current_active_tracks, track_identity_map))
                                        if fast_batch:
                                            # A two-crop batch is never used to create an ID.
                                            ranked = find_two_gallery_matches(aggregated_embedding, identity_session)
                                            if (not blocked and len(ranked) >= 2
                                                    and fast_confirmation_eligible(
                                                        pending_for_fast["first_similarity"],
                                                        pending_for_fast["person_id"],
                                                        ranked[0][0], ranked[0][1], ranked[1][1])):
                                                fast_result = get_global_person_id(
                                                    aggregated_embedding, camera_id=camera_id,
                                                    track_id=track_id, identity_session=identity_session,
                                                    expected_candidate=pending_for_fast["person_id"],
                                                    minimum_score=0.70, minimum_margin=0.10)
                                                if fast_result is not None:
                                                    track_identity_map[track_id] = fast_result
                                                    track_reid_pending.pop(track_id, None)
                                                    identity_diag("EXPERIMENT_FAST_CONFIRM", camera_id=camera_id,
                                                                  frame=frame_counter, track_id=int(track_id),
                                                                  person_id=fast_result[0],
                                                                  similarity=float(fast_result[1]))
                                        elif blocked:
                                            # Keep the candidate unresolved; a blocked match
                                            # is not evidence that a new person exists.
                                            track_reid_pending.pop(track_id, None)
                                            identity_diag("EXPERIMENT_OCCUPIED", camera_id=camera_id,
                                                          frame=frame_counter, track_id=int(track_id),
                                                          candidate_person_id=candidate_person_id)
                                        elif (
                                            candidate_person_id is None
                                            or candidate_similarity < REID_THRESHOLD
                                        ):

                                            reid_result = get_global_person_id(
                                                aggregated_embedding,
                                                camera_id=camera_id,
                                                track_id=track_id,
                                                identity_session=identity_session,
                                                expected_candidate=None
                                            )

                                            if reid_result is not None:

                                                person_id, similarity = reid_result

                                                track_identity_map[
                                                    track_id
                                                ] = (
                                                    person_id,
                                                    similarity
                                                )

                                                track_reid_pending.pop(
                                                    track_id,
                                                    None
                                                )

                                                identity_diag(
                                                    "REID_NEW_CONFIRMED",
                                                    camera_id=camera_id,
                                                    track_id=track_id,
                                                    person_id=person_id,
                                                    similarity=float(similarity)
                                                )

                                        # ------------------------------------------------
                                        # EXISTING PERSON CANDIDATE:
                                        # first agreement -> UNCERTAIN
                                        # second agreement -> MATCH
                                        # ------------------------------------------------

                                        else:

                                            pending = track_reid_pending.get(
                                                track_id
                                            )

                                            if (
                                                pending is None
                                                or pending["person_id"]
                                                != candidate_person_id
                                            ):

                                                track_reid_pending[
                                                    track_id
                                                ] = {
                                                    "person_id": candidate_person_id,
                                                    "confirmations": 1,
                                                    "first_similarity": candidate_similarity
                                                }

                                                identity_diag(
                                                    "REID_UNCERTAIN",
                                                    camera_id=camera_id,
                                                    track_id=track_id,
                                                    candidate_person_id=candidate_person_id,
                                                    similarity=float(candidate_similarity),
                                                    confirmations=1,
                                                    confirmations_needed=REID_CONFIRMATIONS_NEEDED
                                                )

                                            else:

                                                pending[
                                                    "confirmations"
                                                ] += 1

                                                identity_diag(
                                                    "REID_CONFIRMATION",
                                                    camera_id=camera_id,
                                                    track_id=track_id,
                                                    candidate_person_id=candidate_person_id,
                                                    similarity=float(candidate_similarity),
                                                    confirmations=pending["confirmations"],
                                                    confirmations_needed=REID_CONFIRMATIONS_NEEDED
                                                )

                                                if (
                                                    pending["confirmations"]
                                                    >= REID_CONFIRMATIONS_NEEDED
                                                ):

                                                    reid_result = get_global_person_id(
                                                        aggregated_embedding,
                                                        camera_id=camera_id,
                                                        track_id=track_id,
                                                        identity_session=identity_session,
                                                        expected_candidate=candidate_person_id
                                                    )

                                                    if reid_result is not None:

                                                        person_id, similarity = reid_result

                                                        track_identity_map[
                                                            track_id
                                                        ] = (
                                                            person_id,
                                                            similarity
                                                        )

                                                        track_reid_pending.pop(
                                                            track_id,
                                                            None
                                                        )

                                                        print(
                                                            f"[TRACK + CONFIRMED REID] "
                                                            f"Camera {camera_id} | "
                                                            f"Track {track_id} -> "
                                                            f"Person {person_id} | "
                                                            f"Similarity {similarity:.3f}"
                                                        )

                                    else:
                                        # EXPERIMENT (managed): does a track visible right now
                                        # already hold the candidate, and is the match strong
                                        # enough to stand on a single batch?
                                        identity_holder = None
                                        strong_match = False
                                        if (IDENTITY_MANAGED and candidate_person_id is not None
                                                and candidate_similarity >= REID_THRESHOLD):
                                            identity_holder = next(
                                                (other_track for other_track in current_active_tracks
                                                 if other_track != track_id
                                                 and track_identity_map.get(other_track, (None,))[0]
                                                 == candidate_person_id), None)
                                            strong_match = identity_policy.is_strong_match(
                                                gallery_person_scores(aggregated_embedding, identity_session),
                                                candidate_person_id, GALLERY_UPDATE_MIN_SIMILARITY,
                                                GALLERY_UPDATE_MIN_MARGIN)

                                        if identity_holder is not None:

                                            earlier = track_identity_challenge.get(track_id)
                                            holder_proved_itself = (
                                                earlier is not None
                                                and earlier[0] == candidate_person_id
                                                and earlier[1] == identity_holder
                                                and identity_holder not in track_identity_suspect
                                                and track_verify_healthy.get(identity_holder, -1) > earlier[2])

                                            if holder_proved_itself:
                                                # The holder re-proved itself after being challenged, so
                                                # this separately visible body is a different person who
                                                # merely looks similar. Give it its own identity.
                                                person_id = gallery_create_person(
                                                    aggregated_embedding, camera_id=camera_id,
                                                    track_id=track_id, identity_session=identity_session)
                                                track_identity_map[track_id] = (person_id, 1.0)
                                                track_reid_pending.pop(track_id, None)
                                                track_identity_challenge.pop(track_id, None)
                                                identity_diag("IDENTITY_SPLIT_NEW", camera_id=camera_id,
                                                              frame=frame_counter, track_id=int(track_id),
                                                              person_id=person_id,
                                                              resembles_person_id=candidate_person_id,
                                                              similarity=float(candidate_similarity))
                                            else:
                                                # Never hand out a duplicate and never invent a person
                                                # just because the match was blocked: the holder must
                                                # prove itself on its next clean view.
                                                if identity_holder not in track_identity_suspect:
                                                    mark_identity_suspect(identity_holder, 'challenged')
                                                if earlier is None or earlier[:2] != (candidate_person_id, identity_holder):
                                                    track_identity_challenge[track_id] = (
                                                        candidate_person_id, identity_holder, frame_counter)
                                                track_reid_pending.pop(track_id, None)
                                                identity_diag("IDENTITY_CHALLENGE", camera_id=camera_id,
                                                              frame=frame_counter, track_id=int(track_id),
                                                              holder_track_id=int(identity_holder),
                                                              person_id=candidate_person_id,
                                                              similarity=float(candidate_similarity))

                                        # ------------------------------------------------
                                        # NEW:
                                        # no existing person passed the threshold
                                        # ------------------------------------------------

                                        elif (
                                            candidate_person_id is None
                                            or candidate_similarity < REID_THRESHOLD
                                        ):

                                            reid_result = get_global_person_id(
                                                aggregated_embedding,
                                                camera_id=camera_id,
                                                track_id=track_id,
                                                identity_session=identity_session
                                            )

                                            if reid_result is not None:

                                                person_id, similarity = reid_result

                                                track_identity_map[
                                                    track_id
                                                ] = (
                                                    person_id,
                                                    similarity
                                                )

                                                track_reid_pending.pop(
                                                    track_id,
                                                    None
                                                )

                                                identity_diag(
                                                    "REID_NEW_CONFIRMED",
                                                    camera_id=camera_id,
                                                    track_id=track_id,
                                                    person_id=person_id,
                                                    similarity=float(similarity)
                                                )

                                        # ------------------------------------------------
                                        # EXISTING PERSON CANDIDATE:
                                        # first agreement -> UNCERTAIN
                                        # second agreement -> MATCH
                                        # ------------------------------------------------

                                        else:

                                            pending = track_reid_pending.get(
                                                track_id
                                            )

                                            if (
                                                pending is None
                                                or pending["person_id"]
                                                != candidate_person_id
                                            ):

                                                track_reid_pending[
                                                    track_id
                                                ] = {
                                                    "person_id": candidate_person_id,
                                                    "confirmations": 1,
                                                    "first_similarity": candidate_similarity
                                                }

                                                identity_diag(
                                                    "REID_UNCERTAIN",
                                                    camera_id=camera_id,
                                                    track_id=track_id,
                                                    candidate_person_id=candidate_person_id,
                                                    similarity=float(candidate_similarity),
                                                    confirmations=1,
                                                    confirmations_needed=REID_CONFIRMATIONS_NEEDED
                                                )

                                                if strong_match:
                                                    # EXPERIMENT (managed): a strong, unambiguous match to
                                                    # an identity nobody visible holds needs no second batch.
                                                    reid_result = get_global_person_id(
                                                        aggregated_embedding, camera_id=camera_id,
                                                        track_id=track_id, identity_session=identity_session)
                                                    if reid_result is not None:
                                                        track_identity_map[track_id] = reid_result
                                                        track_reid_pending.pop(track_id, None)
                                                        identity_diag("IDENTITY_FAST_MATCH", camera_id=camera_id,
                                                                      frame=frame_counter, track_id=int(track_id),
                                                                      person_id=reid_result[0],
                                                                      similarity=float(reid_result[1]))

                                            else:

                                                pending[
                                                    "confirmations"
                                                ] += 1

                                                identity_diag(
                                                    "REID_CONFIRMATION",
                                                    camera_id=camera_id,
                                                    track_id=track_id,
                                                    candidate_person_id=candidate_person_id,
                                                    similarity=float(candidate_similarity),
                                                    confirmations=pending["confirmations"],
                                                    confirmations_needed=REID_CONFIRMATIONS_NEEDED
                                                )

                                                if (
                                                    pending["confirmations"]
                                                    >= REID_CONFIRMATIONS_NEEDED
                                                ):

                                                    reid_result = get_global_person_id(
                                                        aggregated_embedding,
                                                        camera_id=camera_id,
                                                        track_id=track_id,
                                                        identity_session=identity_session
                                                    )

                                                    if reid_result is not None:

                                                        person_id, similarity = reid_result

                                                        track_identity_map[
                                                            track_id
                                                        ] = (
                                                            person_id,
                                                            similarity
                                                        )

                                                        track_reid_pending.pop(
                                                            track_id,
                                                            None
                                                        )

                                                        print(
                                                            f"[TRACK + CONFIRMED REID] "
                                                            f"Camera {camera_id} | "
                                                            f"Track {track_id} -> "
                                                            f"Person {person_id} | "
                                                            f"Similarity {similarity:.3f}"
                                                        )

                                total_reid_time += (
                                    time.perf_counter()
                                    - reid_start
                                )

                                # D retains a rejected two-crop batch for the third crop.
                                if not fast_batch or track_id in track_identity_map:
                                    track_reid_crops[track_id] = []
                                    track_reid_last_sample_frame.pop(track_id, None)

                            # --------------------------------------------------------
                            # EXPERIMENT (managed): re-attach an existing identity from
                            # crops that passed only the cheap rules - but solely on a
                            # strong, unambiguous match to an identity nobody visible
                            # holds. This path never creates a person.
                            # --------------------------------------------------------

                            if (IDENTITY_MANAGED and IDENTITY_LOOSE_MATCH
                                    and track_id not in track_identity_map
                                    and len(track_loose_crops.get(track_id, ())) >= REID_SAMPLES_NEEDED):

                                reid_start = time.perf_counter()
                                loose_embedding = get_aggregated_person_embedding(
                                    track_loose_crops.pop(track_id)[-REID_SAMPLES_NEEDED:],
                                    camera_id=camera_id, track_id=track_id)

                                if loose_embedding is not None:
                                    loose_scores = gallery_person_scores(loose_embedding, identity_session)
                                    (loose_person_id, loose_similarity), _ = identity_policy.rank(loose_scores)
                                    if identity_policy.is_strong_match(
                                            loose_scores, loose_person_id,
                                            GALLERY_UPDATE_MIN_SIMILARITY, GALLERY_UPDATE_MIN_MARGIN):
                                        loose_holder = next(
                                            (other_track for other_track in current_active_tracks
                                             if other_track != track_id
                                             and track_identity_map.get(other_track, (None,))[0]
                                             == loose_person_id), None)
                                        if loose_holder is not None:
                                            if loose_holder not in track_identity_suspect:
                                                mark_identity_suspect(loose_holder, 'challenged')
                                            identity_diag("IDENTITY_CHALLENGE", camera_id=camera_id,
                                                          frame=frame_counter, track_id=int(track_id),
                                                          holder_track_id=int(loose_holder),
                                                          person_id=loose_person_id,
                                                          similarity=float(loose_similarity), evidence="loose")
                                        else:
                                            reid_result = get_global_person_id(
                                                loose_embedding, camera_id=camera_id,
                                                track_id=track_id, identity_session=identity_session)
                                            if reid_result is not None:
                                                track_identity_map[track_id] = reid_result
                                                track_reid_pending.pop(track_id, None)
                                                track_reid_crops[track_id] = []
                                                track_reid_last_sample_frame.pop(track_id, None)
                                                identity_diag("IDENTITY_LOOSE_MATCH", camera_id=camera_id,
                                                              frame=frame_counter, track_id=int(track_id),
                                                              person_id=reid_result[0],
                                                              similarity=float(reid_result[1]))

                                total_reid_time += time.perf_counter() - reid_start




                        # ==========================================
                        # EXISTING TRACK -> REUSE REID RESULT
                        # ==========================================

                        person_id, similarity = (
                            track_identity_map.get(
                                track_id,
                                (None, None)
                            )
                        )


                        # ==========================================
                        # LABEL
                        # ==========================================

                        identity_under_review = (
                            IDENTITY_MANAGED and person_id is not None
                            and track_id in track_identity_suspect)

                        if identity_under_review:

                            # EXPERIMENT (managed): the Person ID is a hypothesis
                            # until the next clean view agrees with it.
                            label = (
                                f"Track {track_id} "
                                f"| Uncertain Person {person_id} "
                                f"| Re-checking"
                            )

                        elif person_id is not None:

                            label = (
                                f"Person {person_id} "
                                f"| Track {track_id} "
                                f"| YOLO {conf:.2f}"
                            )




                        else:

                            pending = track_reid_pending.get(
                                track_id
                            )

                            if pending is not None:

                                label = (
                                    f"Track {track_id} "
                                    f"| Uncertain Person {pending['person_id']} "
                                    f"| Confirming "
                                    f"{pending['confirmations']}/"
                                    f"{REID_CONFIRMATIONS_NEEDED}"
                                )


                            else:

                                sample_count = len(
                                    track_reid_crops.get(
                                        track_id,
                                        []
                                    )
                                )

                                if (
                                    track_id
                                    in track_reid_waiting_clear
                                    and sample_count == 0
                                ):

                                    label = (
                                        f"Track {track_id} "
                                        f"| Waiting for clear view"
                                    )

                                else:

                                    label = (
                                        f"Track {track_id} "
                                        f"| Identifying "
                                        f"{sample_count}/{REID_SAMPLES_NEEDED}"
                                    )

                  

                        # Structured identity for the renderer only. It mirrors
                        # the label built above and feeds nothing back into ReID.
                        pending_identity = track_reid_pending.get(track_id)
                        if identity_under_review:
                            visual_state, visual_person_id = 'tentative', person_id
                        elif person_id is not None:
                            visual_state, visual_person_id = 'confirmed', person_id
                        elif pending_identity is not None:
                            visual_state, visual_person_id = 'tentative', pending_identity['person_id']
                        else:
                            visual_state, visual_person_id = 'searching', None

                        people_visual.append(PersonAnnotation(
                            int(track_id), (int(px1), int(py1), int(px2), int(py2)),
                            label, float(conf),
                            person_id=visual_person_id, identity_state=visual_state))

                    # =====================================================
                    # SAME-CAMERA PERSON-ID CONFLICT DIAGNOSTIC
                    # OUTSIDE the person loop
                    # =====================================================

                    person_to_tracks = {}

                    for active_track_id in current_active_tracks:

                        mapped = track_identity_map.get(
                            active_track_id
                        )

                        if not mapped:
                            continue

                        person_id = mapped[0]

                        if person_id is None:
                            continue

                        person_to_tracks.setdefault(
                            person_id,
                            []
                        ).append(active_track_id)


                    current_person_conflicts = set()

                    for person_id, person_tracks in person_to_tracks.items():

                        if len(person_tracks) > 1:

                            conflict_key = (
                                person_id,
                                tuple(sorted(person_tracks))
                            )

                            current_person_conflicts.add(
                                conflict_key
                            )

                            # Only save when this conflict FIRST appears
                            if conflict_key not in previous_person_conflicts:

                                identity_diag(
                                    "SAME_CAMERA_PERSON_CONFLICT",
                                    camera_id=camera_id,
                                    frame=frame_counter,
                                    person_id=person_id,
                                    track_ids=sorted(person_tracks)
                                )

                    previous_person_conflicts = current_person_conflicts
      
                ''' OLD CODE
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                hand_results = worker_hands.process(
                    rgb
                )

                detected_hands = (
                    hand_results.multi_hand_landmarks
                    if hand_results.multi_hand_landmarks
                    else []
                )
                '''

                #=======================
                #NEW CODE FOR ABOVE 
                #=======================
                timestamp_ms = mp_clock.resolve(source_frame.timestamp)
                if hand_model_choice in ('mediapipe', 'mediapipe_only'):
                    hand_start = time.perf_counter()

                    # Corrected mode uses the source frame; legacy retains 640x360.
                    hand_input = (original_camera_frame if corrected_geometry else
                                  cv2.resize(original_camera_frame, (640, 360)))
                    hand_rgb = cv2.cvtColor(hand_input, cv2.COLOR_BGR2RGB)
                    hand_mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=hand_rgb)
                    hand_results = worker_hands.detect_for_video(hand_mp_image, timestamp_ms)
                    candidate_hands = hand_results.hand_landmarks or []

                    # Current-frame pose: never compare current hand points with older wrists.
                    pose_result = hand_pose_validator.detect(hand_mp_image) if hand_pose_validator else None

                    # Recovery pass: only near reliable pose wrists that have no nearby
                    # full-frame hand candidate.  Crop from full-resolution hand input.
                    # This can recover partly obscured/distant hands but is not a verifier.
                    recovered_count = 0
                    src_h, src_w = hand_input.shape[:2]
                    if pose_result and pose_result.pose_landmarks:
                        for pose_landmarks in pose_result.pose_landmarks:
                            for wrist_id, elbow_id in ((15, 13), (16, 14)):
                                if len(pose_landmarks) <= wrist_id:
                                    continue
                                wrist = pose_landmarks[wrist_id]
                                elbow = pose_landmarks[elbow_id]
                                if min(getattr(wrist, 'visibility', 1.0),
                                       getattr(elbow, 'visibility', 1.0)) < 0.55:
                                    continue
                                wx, wy = wrist.x * src_w, wrist.y * src_h
                                if not (0 <= wx < src_w and 0 <= wy < src_h):
                                    continue
                                arm_size = float(np.hypot((wrist.x - elbow.x) * src_w,
                                                          (wrist.y - elbow.y) * src_h))
                                # Skip a wrist already represented by a full-frame result.
                                existing = [float(np.hypot((h[0].x - wrist.x) * src_w,
                                                           (h[0].y - wrist.y) * src_h))
                                            for h in candidate_hands]
                                if existing and min(existing) < max(32.0, 0.55 * arm_size):
                                    continue
                                half = int(np.clip(1.7 * arm_size, 55, 160))
                                x1, y1 = max(0, int(wx) - half), max(0, int(wy) - half)
                                x2, y2 = min(src_w, int(wx) + half), min(src_h, int(wy) + half)
                                if x2 - x1 < 48 or y2 - y1 < 48:
                                    continue
                                crop_rgb = np.ascontiguousarray(hand_rgb[y1:y2, x1:x2])
                                crop_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                                crop_result = recovery_hands.detect(crop_image)
                                if not crop_result.hand_landmarks:
                                    continue
                                for crop_hand in crop_result.hand_landmarks:
                                    transformed = copy.deepcopy(crop_hand)
                                    for landmark in transformed:
                                        landmark.x = (x1 + landmark.x * (x2 - x1)) / src_w
                                        landmark.y = (y1 + landmark.y * (y2 - y1)) / src_h
                                    dist = float(np.hypot((transformed[0].x - wrist.x) * src_w,
                                                          (transformed[0].y - wrist.y) * src_h))
                                    if dist > max(42.0, 0.8 * arm_size):
                                        continue
                                    # Prevent duplicates from overlapping wrist crops.
                                    if any(np.hypot((h[0].x - transformed[0].x) * src_w,
                                                    (h[0].y - transformed[0].y) * src_h) < 30
                                           for h in candidate_hands):
                                        continue
                                    candidate_hands.append(transformed)
                                    recovered_count += 1
                                    break

                    # Missing body information is uncertainty, not proof of a fake hand.
                    # Only pose-aligned hands can become VALID in this version.
                    if hand_model_choice == 'mediapipe_only':
                        # A/B baseline: NO body pose, NO pose-guided wrist recovery.
                        # VALID here means MediaPipe accepted a candidate, NOT that it
                        # has been independently verified as a genuine hand.
                        hand_findings = [(h, 'VALID', 'MediaPipe candidate (unverified)')
                                         for h in candidate_hands]
                    else:
                        hand_findings = validate_hands_with_pose(
                            candidate_hands, pose_result, frame.shape, hand_results.handedness
                        )
                    # Optional independently trained image verifier.
                    # Crops come from the original-resolution hand input, not preview annotations.
                    if hand_model_choice == 'mediapipe':
                        hand_findings = combine_hand_verification(
                            hand_findings, hand_input, hand_verifier,
                            source_frame.timestamp, verifier_capture_state, camera_id,
                            verifier_decision_state
                        )
                    detected_hands = [hand for hand, status, _ in hand_findings
                                      if status == 'VALID']
                    total_hand_time += time.perf_counter() - hand_start
                    hand_last_ms = (time.perf_counter()-hand_start)*1000

                    for hand_idx, (hand, status, reason) in enumerate(hand_findings):
                        if recovered_count and hand_idx >= len(hand_findings) - recovered_count:
                            reason = 'wrist-crop recovery; ' + reason
                        hand_visual.append({'status': status, 'reason': reason})
                        # Log status/reason changes only; visual overlay stays live.
                        key = (status, reason)
                        if hand_debug_previous.get(hand_idx) != key:
                            print(f'[HAND DEBUG] camera={camera_id} candidate={hand_idx+1} '
                                  f'status={status} reason={reason}')
                        hand_debug_previous[hand_idx] = key
                    for disappeared in set(hand_debug_previous) - set(range(len(hand_findings))):
                        hand_debug_previous.pop(disappeared, None)
                    # Persist only a visual predicted outline across brief model dropouts.
                    # Predicted boxes are not added to detected_hands or hand ROI logic.

                    hand_ab_stats['frames'] += 1
                    hand_ab_stats['detections'] += len(hand_findings)
                    hand_ab_stats['zero_frames'] += int(not hand_findings)
                    hand_ab_stats['valid'] += sum(x[1]=='VALID' for x in hand_findings)
                    hand_ab_stats['uncertain'] += sum(x[1]=='UNCERTAIN' for x in hand_findings)
                    hand_ab_stats['rejected'] += sum(x[1]=='REJECTED' for x in hand_findings)
                    hand_ab_stats['model_calls'] += 1
                    hand_ab_stats['predict_ms'] += (time.perf_counter()-hand_start)*1000
                else:
                    hand_start = time.perf_counter()
                    # One hand-trained detector/pose model; no MediaPipe Hands/Pose inference.
                    # Original camera frame: Ultralytics letterboxes it, preserving aspect ratio.
                    hand_img = original_camera_frame
                    src_h, src_w = hand_img.shape[:2]
                    hand_predict_start = time.perf_counter()
                    if hand_model_choice in PINTO_MODES:
                        result = None
                        pinto_detections = pinto_hands.detect(hand_img)
                    else:
                        # Single-pass mode records boxes from 0.10 so its rejections are visible.
                        result = hand_yolo_model.predict(
                            hand_img, imgsz=640, conf=0.10 if hand_model_choice in SINGLE_PASS_MODES else 0.15,
                            iou=0.45, verbose=False, device=hand_torch_device)[0]
                    hand_inference_ms = (time.perf_counter() - hand_predict_start) * 1000
                    hand_ab_stats['model_calls'] += 1
                    hand_boxes = []  # boxes mapped into the current processing frame
                    if hand_model_choice in PINTO_MODES:
                        for det in pinto_detections:
                            x1,y1,x2,y2 = det['box']
                            conf = det['conf']
                            box=(max(0,int(x1*w/src_w)), max(0,int(y1*h/src_h)),
                                 min(w-1,int(x2*w/src_w)), min(h-1,int(y2*h/src_h)))
                            hand_boxes.append((box,conf))
                            hand_raw_detections.append({'box': list(box), 'box_source': list(det['box']),
                                'conf': round(conf, 4), 'pass': 'PINTO 640x480',
                                'model_class': det['model_class'], 'side': det.get('side')})
                    elif result.boxes is not None:
                        for det in result.boxes:
                            cls = int(det.cls[0].item())
                            if 'hand' not in str(hand_yolo_model.names.get(cls, '')).lower():
                                continue
                            x1,y1,x2,y2 = (float(v) for v in det.xyxy[0].tolist())
                            conf = float(det.conf[0].item())
                            box=(max(0,int(x1*w/src_w)), max(0,int(y1*h/src_h)),
                                 min(w-1,int(x2*w/src_w)), min(h-1,int(y2*h/src_h)))
                            hand_boxes.append((box,conf))
                            hand_raw_detections.append({'box': list(box),
                                'box_source': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                'conf': round(conf, 4), 'pass': 'imgsz 640'})
                    # Retry with a larger inference scale only when the normal pass
                    # finds no hand proposal; this recovers smaller distant hands.
                    # The PINTO and single-pass modes never retry.
                    if not hand_boxes and hand_model_choice not in PINTO_MODES + SINGLE_PASS_MODES:
                        retry = hand_yolo_model.predict(
                            hand_img, imgsz=896, conf=0.10, iou=0.45,
                            verbose=False, device='cpu')[0]
                        if retry.boxes is not None:
                            for det in retry.boxes:
                                cls = int(det.cls[0].item())
                                if 'hand' not in str(hand_yolo_model.names.get(cls, '')).lower():
                                    continue
                                x1,y1,x2,y2 = (float(v) for v in det.xyxy[0].tolist())
                                conf = float(det.conf[0].item())
                                box=(max(0,int(x1*w/src_w)), max(0,int(y1*h/src_h)),
                                     min(w-1,int(x2*w/src_w)), min(h-1,int(y2*h/src_h)))
                                hand_boxes.append((box,conf))
                                hand_raw_detections.append({'box': list(box),
                                    'box_source': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                    'conf': round(conf, 4), 'pass': 'retry imgsz 896'})
                    # Diagnostic only: report the raw POST-NMS detections as shown in green.
                    # 'retained_conf_*' is a counterfactual filter on this SAME output,
                    # NOT a second YOLO run; NMS iou=0.45 remains unchanged.
                    diag_roi = current_roi
                    diag_time = source_frame.timestamp if replay_mode else ''
                    for diag_idx, (diag_box, diag_conf) in enumerate(hand_boxes, 1):
                        bx1, by1, bx2, by2 = diag_box
                        box_area = max(0, bx2-bx1) * max(0, by2-by1)
                        if diag_roi is not None and box_area > 0:
                            rx1, ry1, rx2, ry2 = diag_roi
                            ix = max(0, min(bx2,rx2)-max(bx1,rx1))
                            iy = max(0, min(by2,ry2)-max(by1,ry1))
                            box_roi_overlap = ix*iy/box_area
                        else:
                            box_roi_overlap = ''
                        max_pair_iou = max((calculate_box_iou(diag_box, other_box)
                                            for other_idx,(other_box,_) in enumerate(hand_boxes)
                                            if other_idx != diag_idx-1), default=0.0)
                        yolo_diag_writer.writerow([frame_counter, diag_time, diag_idx,
                            round(diag_conf,4), bx1,by1,bx2,by2,box_area,
                            round(box_roi_overlap,4) if box_roi_overlap != '' else '',
                            round(max_pair_iou,4),len(hand_boxes),
                            int(diag_conf>=0.35),int(diag_conf>=0.45),'POST_NMS'])
                    if len(hand_boxes)>2:
                        print(f'[YOLO EXTRA BOXES] cam={camera_id} frame={frame_counter} '
                              f'time={diag_time} count={len(hand_boxes)} '
                              f'conf={[round(c,2) for _,c in hand_boxes]}',flush=True)
                    if frame_counter % 30 == 0:
                        yolo_diag_file.flush()
                    # Keep raw detector diagnostics above; only accepted boxes are
                    # drawn and used for ROI interaction from this point onward.
                    raw_hand_box_count = len(hand_boxes)
                    if hand_model_choice in PINTO_MODES + SINGLE_PASS_MODES:
                        accept_threshold = hand_mode_settings['confidence_threshold']
                        hand_rejections.extend((box, conf, f'confidence below {accept_threshold:.2f}')
                                               for box, conf in hand_boxes if conf < accept_threshold)
                        hand_boxes = [(box, conf) for box, conf in hand_boxes if conf >= accept_threshold]
                    before_duplicates = list(hand_boxes)
                    hand_boxes = suppress_duplicate_hand_boxes(hand_boxes)
                    hand_rejections.extend(
                        (box, conf, 'confidence below 0.10' if conf < 0.10 else 'mostly inside a stronger box')
                        for box, conf in before_duplicates if (box, conf) not in hand_boxes)
                    # Independent verifier: observe mode never filters; active mode rejects
                    # only confident not_hand. The original raw YOLO CSV above remains intact.
                    if hand_model_choice in ('yolo_observe', 'yolo_verified', 'yolo_binary_observe', 'yolo_hagrid_observe'):
                        raw_hand_boxes = list(hand_boxes)
                        verifier_failed = False
                        try:
                            from hand_verifier import process_yolo_detections
                            hand_boxes, verifier_results = process_yolo_detections(
                                hand_img, raw_hand_boxes, hand_model_choice,
                                coordinate_size=(w, h))
                        except Exception as exc:
                            verifier_failed = True
                            hand_boxes = raw_hand_boxes  # Fail open.
                            verifier_results = [dict(label='error', p_hand=0.0,
                                p_arm=0.0, p_not_hand=0.0, would_reject=False)
                                for _ in raw_hand_boxes]
                            print(f'[HAND VERIFIER ERROR] cam={camera_id} frame={frame_counter}: {exc}', flush=True)
                        for idx, ((box, conf), verdict) in enumerate(zip(raw_hand_boxes, verifier_results), 1):
                            should_reject = bool(verdict.get('would_reject', False))
                            applied = (hand_model_choice == 'yolo_verified' and should_reject
                                       and not verifier_failed)
                            hand_box_evidence[(box, conf)] = {'verifier': {
                                'label': verdict.get('label', 'unverified'),
                                'p_hand': round(float(verdict.get('p_hand', 0)), 4),
                                'p_arm': round(float(verdict.get('p_arm', 0)), 4),
                                'p_not_hand': round(float(verdict.get('p_not_hand', 0)), 4),
                                'would_reject': should_reject, 'applied': applied, 'failed': verifier_failed}}
                            if (box, conf) not in hand_boxes:
                                hand_rejections.append((box, conf, f'verifier rejected ({verdict.get("label", "?")})'))
                            verifier_writer.writerow([frame_counter, diag_time, hand_model_choice, idx,
                                *box, round(conf, 4), verdict.get('label', 'unverified'),
                                round(verdict.get('p_hand', 0), 4),
                                round(verdict.get('p_arm', 0), 4),
                                round(verdict.get('p_not_hand', 0), 4),
                                int(should_reject), int(applied), int(verifier_failed)])
                        if frame_counter % 30 == 0:
                            verifier_csv.flush()
                            print(f'[HAND VERIFIER] cam={camera_id} mode={hand_model_choice} '
                                  f'raw={len(raw_hand_boxes)} accepted={len(hand_boxes)}', flush=True)



                     
                        # Diagnostic experiment: compare verifier-only crop padding.
                        if replay_mode and hand_model_choice == "yolo_observe" and hand_boxes:
                            video_sec = source_frame.timestamp

                            target_times = (8.03, 10.50, 18.09)

                            if any(abs(video_sec - target) <= 0.025 for target in target_times):
                                from hand_verifier import compare_crop_padding

                                crop_boxes = [
                                    (
                                        int(round(box[0] * src_w / w)),
                                        int(round(box[1] * src_h / h)),
                                        int(round(box[2] * src_w / w)),
                                        int(round(box[3] * src_h / h)),
                                    )
                                    for box, confidence in hand_boxes
                                ]

                                compare_crop_padding(
                                    frame=hand_img,
                                    boxes=crop_boxes,
                                    output_dir=os.path.join(
                                        os.path.dirname(__file__),
                                        "debug_reports",
                                        "verifier_crop_comparison"
                                    ),
                                    frame_number=frame_counter,
                                )
       
                    # HaGRIDv2 only supplies a second detector's evidence on this frame.
                    # There is intentionally no suppression, acceptance gate, or change to ROI logic.
                    if hand_model_choice == 'yolo_hagrid_observe':
                        from hagrid_verifier import verify_hagrid_candidates
                        try:
                            hagrid_evidence, hagrid_ms, hagrid_count = verify_hagrid_candidates(
                                hagrid_model, hand_img, hand_boxes,
                                preview_size=(w, h))
                            hagrid_error = ''
                        except Exception as exc:
                            hagrid_evidence = [dict(status='ERROR', conf='', box=None)
                                               for _ in hand_boxes]
                            hagrid_ms, hagrid_count = 0.0, 0
                            hagrid_error = str(exc)
                            print(f'[HAGRID OBSERVE ERROR] cam={camera_id} frame={frame_counter}: {exc}', flush=True)
                        for h_idx, ((ybox, yconf), match) in enumerate(zip(hand_boxes, hagrid_evidence), 1):
                            hbox = match['box']
                            hand_box_evidence.setdefault((ybox, yconf), {})['hagrid'] = {
                                'status': match['status'], 'conf': match['conf'] if match['conf'] != '' else None,
                                'box': list(hbox) if hbox else None}
                            hagrid_writer.writerow([frame_counter, diag_time, h_idx,
                                round(yconf, 4), *ybox, match['status'],
                                match['conf'], *(hbox if hbox else ('', '', '', '')),
                                hagrid_count, round(hagrid_ms, 2), hagrid_error])
                        if frame_counter % 30 == 0:
                            hagrid_csv.flush()

                    # Use the existing continuity tracker for a predicted outline only.
                    # The 21 points below are NOT keypoints; they represent the rectangle
                    # exclusively for track visualization, never for finger or ROI inference.
                    from types import SimpleNamespace
                    for box,confidence in hand_boxes:
                        x1,y1,x2,y2=box
                        pseudo=[SimpleNamespace(x=x1/w,y=y1/h),
                                SimpleNamespace(x=x2/w,y=y2/h)]
                        box_track_findings.append((pseudo,'VALID','YOLO bbox'))
                        hand_visual.append({'status': 'VALID', 'reason':
                            f'{"PINTO" if hand_model_choice in PINTO_MODES else "YOLO"} hand {confidence:.2f}'})
                    if hand_model_choice == 'yolo11_pose' and result.keypoints is not None:
                        # YOLO pose outputs keypoints in source-frame pixel coordinates.
                        # Visualization does not imply independent hand validation.
                        xy_data = result.keypoints.xy
                        if xy_data is not None:
                            for keypoint_set in xy_data:
                                coords = keypoint_set.cpu().numpy()
                                for px, py in coords:
                                    if px <= 0 or py <= 0:
                                        continue
                                    hand_pose_points.append((int(px * w / src_w),
                                                             int(py * h / src_h)))
                    detected_hands=[] # YOLO branch uses hand_boxes for its own ROI decision.
                    hand_elapsed=(time.perf_counter()-hand_start)*1000
                    total_hand_time += hand_elapsed/1000
                    hand_last_ms = hand_elapsed
                    hand_ab_stats['predict_ms'] += hand_elapsed
                    if frame_counter % 30 == 0:
                        print(f'[HAND YOLO SPEED] cam={camera_id} inference_ms='
                              f'{hand_inference_ms:.1f} pipeline_ms={hand_elapsed:.1f} '
                              f'raw_boxes={raw_hand_box_count} '
                              f'accepted_boxes={len(hand_boxes)} backend={hand_backend}', flush=True)
                    hand_ab_stats['frames'] += 1
                    hand_ab_stats['detections'] += len(hand_boxes)
                    hand_ab_stats['zero_frames'] += int(not hand_boxes)
                    hand_ab_stats['valid'] += len(hand_boxes)
                if directmhp_model is None:
                    # =========================
                    # MEDIAPIPE HEAD POSE
                    # =========================


                    face_rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
                    face_mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=face_rgb)
                    face_results = worker_face_mesh.detect_for_video(
                        face_mp_image,
                        timestamp_ms
                    )


                    if face_results.face_landmarks:

                        face_landmarks = face_results.face_landmarks[0]

                        head_pose = calculate_head_pose(
                            face_landmarks,
                            frame
                        )

                else:
                    # DirectMHP stays diagnostic-only: no ROI timer / alerts changed.
                    # The model's predicted yaw is NOT used as ground-truth direction.
                    directmhp_worker.submit(directmhp_input, source_frame.timestamp)
                    if head_test_started is None:
                        head_test_started = source_frame.timestamp

                    now_test = source_frame.timestamp
                    elapsed_test = now_test - head_test_started
                    elapsed_remaining = elapsed_test
                    active_phase = None
                    phase_seconds_left = 0.0
                    phase_offset = 0.0
                    for idx, (phase_name, phase_duration, measure) in enumerate(head_test_phases):
                        if elapsed_remaining < phase_duration:
                            active_phase = (idx, phase_name, measure)
                            phase_seconds_left = phase_duration - elapsed_remaining
                            break
                        elapsed_remaining -= phase_duration
                        phase_offset += phase_duration
                    if active_phase is None:
                        active_phase = (len(head_test_phases), "TEST FINISHED", False)

                    # Display the result of the latest completed async inference.
                    pose_overlay_head = None
                    preview_heads = []
                    new_pose_result = False
                    latest_head = directmhp_worker.latest(source_frame.timestamp, max_age_s=0.5)
                    if latest_head is not None:
                        mhp_results, mhp_elapsed = latest_head
                        if mhp_results is not head_debug_last_results:
                            new_pose_result = True
                            head_debug_last_results = mhp_results
                            if dropout_test is not None and not dropout_test.completed:
                                dropout_test.observe(mhp_results,
                                    [tid for tid, *_ in attention_tracks])
                            if active_phase[2]:
                                label = active_phase[1]
                                stats = head_test_stats.setdefault(
                                    label, {'processed': 0, 'boxes': 0, 'confs': [], 'yaws': []}
                                )
                                stats['processed'] += 1
                                if mhp_results:
                                    stats['boxes'] += 1
                                    best = max(mhp_results, key=lambda head: head['confidence'])
                                    stats['confs'].append(best['confidence'])
                                    stats['yaws'].append(best['yaw'])
                            if mhp_results:
                                best = max(mhp_results, key=lambda head: head['confidence'])
                                head_debug_last_summary = (
                                    f"Heads:{len(mhp_results)}  Conf:{best['confidence']:.2f} "
                                    f"Pred yaw:{best['yaw']:+.0f}deg"
                                )
                            else:
                                head_debug_last_summary = "Heads:0 (no box; yaw unavailable)"

                        # Convert native-camera coordinates to the website preview.
                        input_h, input_w = directmhp_input.shape[:2]
                        preview_h, preview_w = frame.shape[:2]
                        sx, sy = preview_w / input_w, preview_h / input_h
                        preview_heads = [
                            {**head, 'box': (
                                head['box'][0] * sx, head['box'][1] * sy,
                                head['box'][2] * sx, head['box'][3] * sy,
                            )}
                            for head in mhp_results
                        ]
                        if preview_heads:
                            # Use scaled WEBSITE-preview coordinates for the arrow.
                            pose_overlay_head = max(
                                preview_heads, key=lambda hd: hd['confidence']
                            )
                        head_status = f"DirectMHP GPU: {mhp_elapsed:.0f}ms"
                    else:
                        head_status = "DirectMHP GPU: waiting / stale"

                    phase_name = active_phase[1]
                    if active_phase[2]:
                        stats = head_test_stats.get(phase_name, {})
                        boxes = stats.get('boxes', 0)
                        processed = stats.get('processed', 0)
                        pct = 100 * boxes / processed if processed else 0
                        phase_line = f"{phase_name}  {phase_seconds_left:.0f}s left"
                        stats_line = f"Box present: {boxes}/{processed} ({pct:.0f}%)"
                    elif active_phase[0] < len(head_test_phases):
                        phase_line = f"{phase_name}  {phase_seconds_left:.0f}s left"
                        stats_line = "Position yourself; not counting yet"
                    else:
                        phase_line = "TEST COMPLETE - see terminal results"
                        stats_line = "Restart camera to repeat"

                    # High-contrast guidance. LEFT/RIGHT refer to the USER's own turn,
                    # not the left/right sides of the monitor. Preparation isn't counted.
                    if active_phase[0] == 0:
                        instruction = "GET READY"
                        detail = "Face camera when countdown ends"
                    elif active_phase[0] == 1:
                        instruction = "FRONT - FACE CAMERA"
                        detail = "HOLD STILL - COUNTING"
                    elif active_phase[0] == 2:
                        instruction = "GET READY - YOUR LEFT"
                        detail = "Turn HEAD to YOUR LEFT ~90 deg"
                    elif active_phase[0] == 3:
                        instruction = "YOUR LEFT - HOLD"
                        detail = "HOLD STILL - COUNTING"
                    elif active_phase[0] == 4:
                        instruction = "GET READY - YOUR RIGHT"
                        detail = "Turn HEAD to YOUR RIGHT ~90 deg"
                    elif active_phase[0] == 5:
                        instruction = "YOUR RIGHT - HOLD"
                        detail = "HOLD STILL - COUNTING"
                    else:
                        instruction = "TEST COMPLETE"
                        detail = "See terminal: HEAD GUIDED TEST"


                    '''

                    # Keep the overlay in a compact panel at top-left of 480x270
                    # frame; opaque backing makes it legible against any scene.
                    pane_w = min(frame.shape[1], 465)
                    cv2.rectangle(frame, (0, 0), (pane_w, 104), (18, 18, 18), -1)
                    cv2.putText(frame, instruction, (8, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2)
                    countdown = (f"{int(np.ceil(phase_seconds_left))}s LEFT"
                                 if active_phase[0] < len(head_test_phases) else "DONE")
                    cv2.putText(frame, countdown, (8, 49),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 240, 255), 2)
                    cv2.putText(frame, detail, (8, 68),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1)
                    cv2.putText(frame, stats_line, (8, 85),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 140), 1)
                    cv2.putText(frame, head_debug_last_summary, (8, 101),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (225, 225, 225), 1)
                    # Keep inference timing below the panel.
                    cv2.putText(frame, head_status, (5, frame.shape[0] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 0), 1)
                    '''
                    # Production's former head->track rule (head centre in the upper 75% of the
                    # smallest containing box) is kept ONLY as a comparison field
                    # (legacy_card_track_id); it no longer drives cards or timers.
                    matched_heads = {}
                    for hd in sorted(preview_heads, key=lambda h: h['confidence'], reverse=True):
                        ax, ay, bx, by = hd['box']
                        hx, hy = (ax + bx) * .5, (ay + by) * .5
                        candidates = [(max(1, x2-x1)*max(1, y2-y1), tid)
                                      for tid,x1,y1,x2,y2 in attention_tracks
                                      if x1 <= hx <= x2 and y1 <= hy <= y2
                                      and hy <= y1 + .75*(y2-y1)]
                        if candidates:
                            _, tid = min(candidates)
                            if tid not in matched_heads:
                                matched_heads[tid] = hd

                    # Person-level association: heads, hands and bodies (person_association.py).
                    person_association, association_inputs, association_hand_index = associate_frame(
                        preview_heads, matched_heads)
                    subjects_by_track, suspended_subjects = person_behaviour.resolve(
                        person_association['persons'], source_frame.timestamp)
                    head_choices = attention_heads(zip(person_association['heads'], preview_heads),
                                                   subjects_by_track, allow_uncertain)
                    head_of_track = {tid: item[0] for tid, item in head_choices.items()}
                    owned_heads = {subjects_by_track[tid]: hd for tid, hd in head_of_track.items()}
                    person_behaviour.update_heads(source_frame.timestamp, new_pose_result, current_roi,
                                                  set(subjects_by_track.values()), owned_heads,
                                                  suspended_subjects)
                    if new_pose_result and current_roi:
                        for tid, (_, uncertain) in head_choices.items():
                            subject = subjects_by_track[tid]
                            evidence = person_behaviour.head[subject]
                            error = evidence.get('angles')
                            if evidence.get('mode') == 'ATTENDING' and error is not None and error <= ATTENTION_EXIT_DEG:
                                attention_evidence[subject] = uncertain
                    roi_debug_by_track = {subject: dict(s) for subject, s in person_behaviour.head.items()}
                    for person in people_visual:
                        subject = subjects_by_track.get(person.track_id)
                        head_state = person_behaviour.head_summary(subject) or {}
                        if person_debug_enabled:
                            # F2: the current (continuous) head interval restarts on look-away by design; it is a
                            # debugging value. Operators see cumulative attention (added after the ledger update).
                            person.details.append(
                                f'Head ROI interval (debug): {head_state.get("mode", "NO ROI")} '
                                f'{head_state.get("total", 0.):.1f}s')
                        hd = head_of_track.get(person.track_id)
                        if hd is not None:
                            person.details.extend([
                                'Head: ' + directmhp_direction_label(hd['yaw'], hd['pitch']),
                                f'Yaw {hd["yaw"]:+.0f} | Pitch {hd["pitch"]:+.0f}',
                                f'Roll {hd["roll"]:+.0f} | Head conf {hd["confidence"]:.2f}',
                            ])
                        else:
                            person.details.append('Head: unavailable')

                    # Keep guided diagnostic information in the statistics panel.
                    if dropout_test is not None:
                        first, second = dropout_test.status()
                        head_diagnostic = [first, second, head_status, head_debug_last_summary]
                        if dropout_test.phase()[0] == len(dropout_test.schedule):
                            dropout_test.finish()

                # MediaPipe face orientation is calibrated and timed only after
                # its face has a confirmed body owner below. The legacy ROI
                # geometry and duration thresholds remain unchanged.
                roi_facing = False
                head_roi_duration = 0.0
                head_roi_level = 'NONE'

                # All model inference has completed. Assemble one annotation per
                # person without changing any model results or identity decisions.
                protected = []
                for person in people_visual:
                    px1, py1, px2, py2 = person.box
                    protected.append((px1, py1, px2, py1 + max(12, int((py2-py1)*.32))))
                if face_landmarks:
                    xs = [point.x * w for point in face_landmarks]
                    ys = [point.y * h for point in face_landmarks]
                    face_box = (int(min(xs))-5, int(min(ys))-5, int(max(xs))+5, int(max(ys))+5)
                    protected.append(face_box)
                if directmhp_model is not None:
                    for head in preview_heads:
                        x1, y1, x2, y2 = head['box']
                        protected.append((int(x1)-5, int(y1)-5, int(x2)+5, int(y2)+5))
                    unmatched = [(hd, ah) for hd, ah in zip(preview_heads, person_association['heads'])
                                 if ah['ownership_state'] != 'confirmed']
                    if unmatched:
                        unassociated_head = [f'Head without confirmed owner ({ah["ownership_state"]}): '
                                             f'{directmhp_direction_label(hd["yaw"], hd["pitch"])} | '
                                             f'Yaw {hd["yaw"]:+.0f} | Pitch {hd["pitch"]:+.0f} | '
                                             f'Roll {hd["roll"]:+.0f} | Conf {hd["confidence"]:.2f}' for hd, ah in unmatched]
                if hand_model_choice in ('mediapipe', 'mediapipe_only'):
                    for hand, _, _ in hand_findings:
                        xs = [point.x*w for point in hand]
                        ys = [point.y*h for point in hand]
                        if xs and ys:
                            protected.append((int(min(xs))-9, int(min(ys))-16,
                                              int(max(xs))+9, int(max(ys))+9))
                else:
                    protected.extend((x1-9, y1-16, x2+9, y2+9) for (x1, y1, x2, y2), _ in hand_boxes)
                if person_association is None:
                    # MediaPipe face head mode: associate here, with the face box as the head.
                    person_association, association_inputs, association_hand_index = associate_frame(
                        [{'box': list(face_box)}] if face_landmarks else [])
                    subjects_by_track, suspended_subjects = person_behaviour.resolve(
                        person_association['persons'], source_frame.timestamp)
                    # The single MediaPipe face is calibrated and timed only for
                    # its confirmed association; a face switch cannot transfer
                    # calibration or elapsed attention to a different person.
                    face_owner = None
                    assoc_face = next(iter(person_association['heads']), None)
                    if assoc_face:
                        face_owner = eligible_head_track(assoc_face, subjects_by_track, allow_uncertain)
                        if face_owner is not None:
                            assoc_face['attention_candidate_track_id'] = face_owner
                            assoc_face['attention_association'] = assoc_face['ownership_state']
                    face_subject = subjects_by_track.get(face_owner)
                    classified = mediapipe_attention.classify(face_subject, head_pose)
                    if classified is not None:
                        head_pose.update(classified)
                        assoc_face['display_direction'] = viewer_direction(head_pose['direction'])
                        # No invented orientation arrow during calibration.
                        assoc_face['display_vector'] = viewer_vector(head_pose['direction']) or (0.0, 0.0)
                        for key in ('yaw', 'pitch', 'roll'):
                            if key in head_pose:
                                assoc_face[key] = head_pose[key]
                    calibrated = classified is not None and head_pose['direction'] != 'Calibrating...'
                    if calibrated and current_roi is not None:
                        roi_facing = head_looks_toward_roi(head_pose, face_landmarks, frame, current_roi)
                    observed = face_subject if calibrated else None
                    mediapipe_attention.advance(person_behaviour, source_frame.timestamp,
                                                subjects_by_track.values(), observed, roi_facing,
                                                current_roi, suspended_subjects)
                    if observed is not None and current_roi and roi_facing:
                        attention_evidence[observed] = assoc_face['ownership_state'] == 'uncertain'
                    if observed is not None:
                        head_track_id = face_owner
                        state_for_face = person_behaviour.head_summary(observed) or {}
                        head_roi_duration = state_for_face.get('total', 0.0)
                        if current_roi is not None:
                            head_roi_level = 'FACING' if roi_facing else 'NONE'
                    if face_subject is not None and head_pose is not None:
                        owner = next((p for p in people_visual if p.track_id == face_owner), None)
                        if owner is not None:
                            owner.details.extend([f'Head: {viewer_direction(head_pose["direction"])}',
                                                  f'Yaw {head_pose["yaw"]:+.1f} | Pitch {head_pose["pitch"]:+.1f}'])
                            if 'yaw_diff' in head_pose:
                                owner.details.append(f'Yaw diff {head_pose["yaw_diff"]:+.1f} | Pitch diff {head_pose["pitch_diff"]:+.1f}')
                            if current_roi is not None and calibrated:
                                owner.details.append(f'Head ROI: {"YES" if roi_facing else "NO"} {head_roi_duration:.1f}s {head_roi_level}')
                    elif head_pose is not None:
                        unassociated_head = ['Head: no confirmed owner']
                    roi_debug_by_track = {subject: dict(s) for subject, s in person_behaviour.head.items()}
                visible = visible_edges(person_association['persons'], subjects_by_track, w, h)
                if managed_gallery is not None:
                    ledger.remote_verified = {subjects_by_track.get(p['track_id']) for p in person_association['persons']
                                              if p.get('watch_transfer_verified')}
                empty_scene, confirmed_exits = departure_evidence.observe(
                    inference_frame, person_association['persons'], heads=person_association['heads'],
                    by_track=subjects_by_track, visible=visible)
                attention_changes = ledger.observe(source_frame.timestamp, visible, attention_evidence,
                    empty=empty_scene, confirmed_exits=confirmed_exits, suspended=suspended_subjects)
                # Body colours come from the association: identity colour, orange or grey.
                try:
                    person_layout.colors.update(AssociationOverlay.body_colors(person_association))
                    AssociationOverlay.draw_untracked(frame, person_association)
                except Exception as exc:
                    # Visualization must never suppress ROI or alert decisions.
                    print(f'[VISUALIZATION ERROR] camera={camera_id} frame={frame_counter}: {exc}', flush=True)
                # Per-person hand ROI: the same state machine, run for each person on that person's own
                # hands. Separate ownerless observations never share an aggregate interaction timer.
                # Evaluated before drawing so the cards show this frame's state; evidence images are
                # written after drawing, from the annotated frame, as before.
                hands_by_subject = {}
                roi_hand_candidates = []
                if current_roi is not None:
                    if hand_model_choice in BOX_HAND_MODES:
                        roi_hand_candidates = [(n, box) for n, (box, _) in enumerate(hand_boxes)]
                    else:
                        roi_hand_candidates = [(association_hand_index[i], hand)
                                               for i, (hand, status, _) in enumerate(hand_findings)
                                               if status == 'VALID' and i in association_hand_index]
                unowned = []
                for n, _ in roi_hand_candidates:
                    assoc_hand = person_association['hands'][n]
                    if roi_subject_for_hand(assoc_hand, subjects_by_track) == UNATTRIBUTED:
                        unowned.append({'index': n, 'box': assoc_hand['box'],
                                        'candidates': assoc_hand.get('candidates') or []})
                # Observation IDs of unowned hands are diagnostics only (frame metadata). They break
                # apart during contact and occlusion, so they never key an ROI timer or an alert.
                unowned_observations = unattributed_hands.update(unowned, source_frame.index,
                                                                  source_frame.timestamp)
                if current_roi is not None:
                    for n, roi_hand in roi_hand_candidates:
                        assoc_hand = person_association['hands'][n]
                        # Confirmed owner -> that person's own machine; no confirmed owner -> the ONE
                        # shared UNATTRIBUTED machine (the former aggregate, for unowned hands only).
                        subject = roi_subject_for_hand(assoc_hand, subjects_by_track)
                        if subject == UNATTRIBUTED:
                            assoc_hand['unattributed_observation'] = unowned_observations.get(n)
                        if hand_model_choice in BOX_HAND_MODES:
                            hand_overlap = hand_box_roi_overlap(roi_hand, current_roi)
                            hand_inside = hand_overlap >= 0.15
                        else:
                            hand_inside = hand_inside_roi(roi_hand, frame, current_roi)
                            hand_overlap = 1.0 if hand_inside else 0.0
                        assoc_hand['inside_roi'] = bool(hand_inside)
                        hands_by_subject.setdefault(subject, []).append((hand_inside, hand_overlap, assoc_hand['box']))
                roi_person_triggers = person_behaviour.update_hands(
                    source_frame.timestamp, current_roi, hands_by_subject, suspended_subjects)
                for subject, level in attention_changes:
                    if level == 2:
                        roi_person_triggers.append((subject, 'Medium', 2, None))
                persons_state = build_persons_state(person_association, subjects_by_track, person_behaviour)
                if behaviour_layer is not None:
                    # Read-only numeric observation of this frame (never raises, never changes a decision).
                    behaviour_layer.observe(source_frame.timestamp, inference_frame, current_roi, person_association,
                                            subjects_by_track, hands_by_subject, persons_state)
                for p in persons_state:
                    if p['label']:
                        p['threat'] = {1: 'Low', 2: 'Medium', 3: 'High'}.get(p['threat_level'])
                for subject, _, level, _ in roi_person_triggers:
                    reason = 'Hand entered protected ROI' if level == 3 else f'{NOTIFY_US/1e6:g}s cumulative ROI attention'
                    association_overlay.notify(source_frame.timestamp, level, PersonBehaviour.label(subject), reason)
                for person in people_visual:
                    subject = subjects_by_track.get(person.track_id)
                    # The display card and compact tag use the same provisional identity as the legend.
                    # Association and Managed ReID metadata have already been recorded independently.
                    if (subject and subject.startswith('T') and person.person_id is not None
                            and person.identity_state == 'confirmed'):
                        person.identity = f'Uncertain Person {person.person_id} | Track {person.track_id} | Behavioral ID unverified'
                        person.identity_state = 'tentative'
                    if current_roi is not None and subject:
                        # F2: cumulative attention is the primary value. A provisional body shows only its own
                        # provisional time; the candidate person's confirmed total is labelled as kept, not as this
                        # body's history. Display only: no level decision reads these lines.
                        record = ledger.summary(subject)
                        if subject.startswith('P'):
                            attention_line = (f"Attention {record['attention_seconds']:.1f}s | "
                                              f"{record['occurrences']} occ")
                        else:
                            attention_line = f"Provisional {record['attention_seconds']:.1f}s"
                            if person.person_id is not None and f'P{person.person_id}' in ledger.records:
                                kept = ledger.summary(f'P{person.person_id}')
                                attention_line += f" | P{person.person_id} kept {kept['attention_seconds']:.1f}s"
                        person.details.insert(0, attention_line)
                    hand_state = person_behaviour.hand_summary(subject) if subject else None
                    if current_roi is not None and hand_state and hand_state['state'] != 'OUTSIDE':
                        person.details.append(f"Hand ROI: {hand_state['state'].replace('_', ' ')} "
                                              f"{hand_state['timer']:.1f}s"
                                              + (f" | {hand_state['threat']}" if hand_state['threat'] else ''))
                    if person_debug_enabled:
                        assoc_person = next((p for p in person_association['persons']
                                             if p['track_id'] == person.track_id), {})
                        assoc_head = next((x for x in person_association['heads'] if x['owner_track_id'] ==
                                           person.track_id and x['ownership_state'] == 'confirmed'), None)
                        own_hands = [x for x in person_association['hands'] if x['owner_track_id'] ==
                                     person.track_id and x['ownership_state'] == 'confirmed']
                        person.details.append(
                            f"DEBUG UID {assoc_person.get('person_id') if assoc_person.get('person_id') is not None else '-'}"
                            f" | identity {assoc_person.get('identity_state', '?')}"
                            + (' (re-checking)' if assoc_person.get('under_review') else ''))
                        person.details.append(
                            f"Owner: head {'confirmed' if assoc_head else 'none'} | hands {len(own_hands)} confirmed")
                        if current_roi is not None:
                            person.details.append(
                                f"Threat: {(hand_state or {}).get('threat') or '-'} | hand interactions "
                                f"{(hand_state or {}).get('interactions', 0)}")
                if current_roi is not None:
                    cv2.rectangle(frame, current_roi[:2], current_roi[2:], (0, 220, 0), 1)
                # Draw the Watch outline beneath the person box and its information card.
                try:
                    association_overlay.draw_watch(frame, person_association, subjects_by_track, ledger)
                except Exception as exc:
                    print(f'[VISUALIZATION ERROR] camera={camera_id} frame={frame_counter}: {exc}', flush=True)
                try:
                    external_people, visual_placements = person_layout.draw(frame, people_visual, protected, current_roi)
                except Exception as exc:
                    # Visualization must never suppress ROI or alert decisions.
                    print(f'[VISUALIZATION ERROR] camera={camera_id} frame={frame_counter}: {exc}', flush=True)
                    external_people, visual_placements = external_fallback(people_visual, (w, h))
                if hand_model_choice in ('mediapipe', 'mediapipe_only'):
                    for hand_index, (hand, status, reason) in enumerate(hand_findings, 1):
                        draw_hand_landmarks(frame, hand, status, reason, show_label=False,
                                            color_override=(tuple(person_association['hands'][
                                                association_hand_index[hand_index-1]]['color_bgr'])
                                                if hand_index-1 in association_hand_index else None))
                        if hand:
                            hand_visual[hand_index-1]['box'] = [
                                int(min(point.x for point in hand)*w), int(min(point.y for point in hand)*h),
                                int(max(point.x for point in hand)*w), int(max(point.y for point in hand)*h)]
                    predictions = (update_visual_hand_tracks(visual_hand_tracks, hand_findings,
                                                            source_frame.timestamp, frame, show_labels=False)
                                   if estimated_hands_enabled else [])
                else:
                    for hand_index, (box, confidence) in enumerate(hand_boxes, 1):
                        x1, y1, x2, y2 = box
                        hand_visual[hand_index-1]['box'] = list(box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2),   # association colour
                                      tuple(person_association['hands'][hand_index-1]['color_bgr']), 2)
                    for point in hand_pose_points:
                        cv2.circle(frame, point, 2, (220,160,30), -1)
                    predictions = (update_visual_hand_tracks(visual_hand_tracks, box_track_findings,
                                                            source_frame.timestamp, frame, show_labels=False)
                                   if estimated_hands_enabled else [])
                for index, item in enumerate(hand_visual, 1):
                    item['id'] = f'H{index}'
                    item['estimated'] = False
                    if item.get('box'):
                        # Owner from the person association (replaces the former box-only helper).
                        item.update(hand_association_fields(
                            person_association,
                            association_hand_index.get(index - 1)
                            if hand_model_choice in ('mediapipe', 'mediapipe_only') else index - 1,
                            subjects_by_track))
                for item in predictions:
                    # "H~n" (not "Pn"): a predicted hand outline must not read as a Person ID.
                    # Estimated outlines are display-only: never used for ROI, timers, risk or alerts.
                    hand_visual.append({'id': f'H~{item["track_id"]}', 'status': 'PREDICTED', 'estimated': True,
                                        'reason': f'Visual outline, age {item["age"]:.2f}s', 'box': item['box']})
                label_regions = [item['rect'] for item in visual_placements if item['rect']]
                label_regions.extend(item['anchor_rect'] for item in visual_placements if item.get('anchor_rect'))
                try:
                    draw_hand_markers(frame, hand_visual, protected, label_regions, current_roi)
                except Exception as exc:
                    print(f'[HAND MARKER ERROR] camera={camera_id} frame={frame_counter}: {exc}', flush=True)
                    for item in hand_visual:
                        item['marker_visible'] = False
                # Head outlines (association colour), optional direction arrows, compact legend.
                try:
                    AssociationOverlay.draw_heads(frame, person_association)
                    if head_arrows_enabled:
                        AssociationOverlay.draw_head_arrows(frame, person_association)
                    live_legend_patch = None
                    before_legend = frame.copy()
                    person_association['legend'] = association_overlay.draw_legend(
                        frame, source_frame.timestamp,
                        [p.box for p in people_visual] + list(protected) + label_regions
                        + [item['marker_rect'] for item in hand_visual if item.get('marker_rect')], current_roi,
                        ledger=ledger, replay=replay_mode, persons=persons_state)
                    if True:   # live and MP4: strip rows for the page, legend left out of the streamed copy
                        person_association['legend_strip'] = [
                            {'label': label, 'color_bgr': [int(v) for v in color]}
                            for label, color in AssociationOverlay.legend_entries(persons_state, detailed=True)]
                        rect = person_association['legend'].get('rect')
                        if person_association['legend'].get('visible') and rect:
                            x1, y1, x2, y2 = rect
                            live_legend_patch = (y1, y2, x1, x2, before_legend[y1:y2, x1:x2].copy())
                    before_legend = None
                except Exception as exc:
                    # Visualization must never suppress ROI or alert decisions.
                    print(f'[VISUALIZATION ERROR] camera={camera_id} frame={frame_counter}: {exc}', flush=True)
                for roi_machine in person_behaviour.hands.values():
                    if roi_machine.best_improved:
                        roi_machine.best_frame = frame.copy()   # annotated evidence frame, as before
                # ROI state machine: one aggregate hand interaction (multi-hand association deferred).
                # A detected outside-hand confirms an exit after three consecutive frames.
                # Missing hands pause time; they are NOT interpreted as a confirmed exit.
                roi_decision = ""
                roi_snapshot = ""
                roi_clip = ""
                roi_overlap = 0.0
                roi_duration = roi_timer
                roi_since_last = None
                hand_seen = False
                if current_roi is not None:
                    if hand_model_choice in BOX_HAND_MODES:
                        def hand_overlap_ratio(box, roi):
                            x1, y1, x2, y2 = box
                            rx1, ry1, rx2, ry2 = roi
                            overlap = max(0, min(x2, rx2) - max(x1, rx1)) * max(0, min(y2, ry2) - max(y1, ry1))
                            return overlap / max(1, (x2-x1) * (y2-y1))
                        roi_overlap = max((hand_overlap_ratio(box, current_roi) for box, _ in hand_boxes), default=0.0)
                        hand_seen = bool(hand_boxes)
                        current_hand_inside = hand_seen and roi_overlap >= 0.15
                    else:
                        hand_seen = bool(detected_hands)
                        current_hand_inside = any(hand_inside_roi(hand, frame, current_roi) for hand in detected_hands)
                        # MediaPipe ROI criterion is landmark-based, not a measured overlap.
                        roi_overlap = 1.0 if current_hand_inside else 0.0
                    hand_ab_stats['roi_frames'] += int(current_hand_inside)
                    now = source_frame.timestamp
                    dt = max(0.0, now - roi_last_update) if roi_last_update is not None else 0.0
                    roi_last_update = now
                    if hand_last_seen is not None:
                        roi_since_last = max(0.0, now - hand_last_seen)

                    if current_hand_inside:
                        roi_inside_streak += 1
                        roi_exit_streak = 0
                        if roi_state == 'OUTSIDE':
                            roi_interaction_number += 1
                            roi_timer = 0.0
                            hand_alerted_levels.clear()
                            best_hand_frame = None
                            best_hand_overlap = 0.0
                            hand_interaction_start = now
                            roi_decision = f'NEW_INTERACTION_{roi_interaction_number}'
                        elif roi_state in ('UNCERTAIN', 'EXIT_CANDIDATE'):
                            roi_decision = 'RESUMED_INSIDE'
                        else:
                            # Add only observed inside-to-inside time; never count a gap.
                            roi_timer += min(dt, 0.5)
                        roi_state = 'INSIDE_CONFIRMED'
                        roi_timer_status = 'RUNNING'
                        hand_last_seen = now
                        hand_lost_since = None
                        if roi_overlap >= best_hand_overlap:
                            best_hand_overlap = roi_overlap
                            best_hand_frame = frame.copy()
                    elif roi_state != 'OUTSIDE':
                        roi_inside_streak = 0
                        if hand_seen:
                            roi_exit_streak += 1
                            roi_state = 'EXIT_CANDIDATE'
                            roi_timer_status = 'PAUSED'
                            roi_decision = f'EXIT_CANDIDATE_{roi_exit_streak}/3'
                            if roi_exit_streak >= 3:
                                roi_decision = 'EXIT_CONFIRMED'
                                roi_state = 'OUTSIDE'
                                roi_timer_status = 'STOPPED'
                                roi_timer = 0.0
                                hand_interaction_start = hand_last_seen = hand_lost_since = None
                                hand_alerted_levels.clear()
                                best_hand_frame = None
                                best_hand_overlap = 0.0
                                roi_exit_streak = 0
                        else:
                            roi_exit_streak = 0
                            if hand_lost_since is None:
                                hand_lost_since = now
                            roi_state = 'UNCERTAIN'
                            roi_timer_status = 'PAUSED'
                            roi_decision = 'HAND_MISSING_TIMER_PAUSED'
                            # A prolonged absence ends the session, never generates an alert.
                            if now - hand_lost_since >= HAND_LOST_GRACE:
                                roi_decision = 'MISSING_TIMEOUT_RESET'
                                roi_state = 'OUTSIDE'
                                roi_timer = 0.0
                                roi_timer_status = 'STOPPED'
                                hand_interaction_start = hand_last_seen = hand_lost_since = None
                                hand_alerted_levels.clear()
                                best_hand_frame = None
                                best_hand_overlap = 0.0
                    else:
                        roi_inside_streak = 0
                        roi_timer_status = 'STOPPED'

                    roi_duration = roi_timer
                    # Threat levels, evidence and alerts are evaluated PER PERSON (person_behaviour.py,
                    # below). This combined "any hand" state is kept for the existing panel fields and logs.
                else:
                    if roi_state != 'OUTSIDE':
                        roi_decision = 'ROI_REMOVED_RESET'
                    roi_state = 'OUTSIDE'
                    roi_timer = 0.0
                    roi_timer_status = 'STOPPED'
                    roi_last_update = None
                    roi_exit_streak = roi_inside_streak = 0
                    hand_interaction_start = hand_last_seen = hand_lost_since = None
                    hand_alerted_levels.clear()
                    best_hand_frame = None
                    best_hand_overlap = 0.0

                # Attention and intrusion events share the existing snapshot, clip and operator-alert sink.
                for subject, threat_level, level, roi_machine in roi_person_triggers:
                    subject_label = PersonBehaviour.label(subject)
                    evidence = roi_machine.best_frame if roi_machine and roi_machine.best_frame is not None else frame
                    stamp = f'{camera_id}_{run_token}_{frame_counter}_{level}_{subject}'
                    if replay_mode and not monitoring_replay:
                        evidence_dir = os.path.join(ab_log_dir, 'replay_evidence')
                        os.makedirs(evidence_dir, exist_ok=True)
                        snapshot_file = os.path.join(evidence_dir, f'roi_{stamp}.jpg')
                        clip_file = os.path.join(evidence_dir, f'roi_{stamp}.mp4')
                    else:
                        snapshot_file = f'snapshots/roi_{stamp}.jpg'
                        clip_file = f'clips/roi_{stamp}.mp4'
                    # Same JPEG encoder as cv2.imwrite; encrypted before it reaches disk when encryption is on.
                    media_crypto.write_image(snapshot_file, evidence)
                    roi_snapshot = snapshot_file
                    roi_clip = clip_file
                    # Live-equivalent replay buffers analysed frames spaced like live ones; use live's clip rate.
                    fps_out = source_fps if replay_mode and not live_equivalent_replay else 15.0
                    if replay_mode and not monitoring_replay:
                        writer = SealedVideoWriter(clip_file, cv2.VideoWriter_fourcc(*'mp4v'), fps_out, (w, h))
                    else:
                        writer = AlertClipWriter(clip_file, fps_out, (w, h))
                    if writer.isOpened():
                        active_evidence.append({'writer': writer, 'remaining': int(fps_out*5), 'path': clip_file})
                    else:
                        writer.release()
                        writer = None
                        roi_clip = ''
                    duration = roi_machine.timer if roi_machine else ledger.summary(subject)['attention_seconds']
                    interaction = roi_machine.interaction_number if roi_machine else None
                    alert_reason = (f'{subject_label} - Level 3 Alarm: hand entered protected ROI'
                                    if level == 3 else
                                    f'{subject_label} - Level 2 Notify: {duration:.1f}s cumulative ROI attention after Watch')
                    if monitoring_replay:
                        alert_reason += f' [MP4 replay at {source_frame.timestamp:.2f} s]'
                    alert_id = publish_hand_alert(replay_mode, monitoring_replay=monitoring_replay,
                        level=level, threat_level=threat_level,
                        snapshot_path=snapshot_file, clip_path=roi_clip, reason=alert_reason,
                        camera_id=camera_id)
                    if writer is not None:
                        # PBI-14: the pre-event frames are encoded only after the alert is stored and queued, because
                        # encoding them takes 0.2-1.4 s (480x360-1080p). They still come first in the clip, before
                        # this frame's own write below, and the clip is finished 5 s later as before.
                        for buffered in frame_buffer:
                            writer.write(buffered)
                    if behaviour_layer is not None:
                        # The alert (and SMS) above is already complete. This only queues the advisory
                        # behavioural record for the background worker; it never blocks or alters the alert.
                        behaviour_layer.on_alert(alert_id, level, subject, source_frame.timestamp, roi_machine)
                    roi_alert_events.append({'subject': subject, 'label': subject_label, 'threat_level': threat_level,
                                             'level': level, 'interaction': interaction,
                                             'duration': round(duration, 3), 'reason': alert_reason,
                                             'snapshot': snapshot_file, 'clip': roi_clip,
                                             'alert_id': alert_id, 'published': alert_id is not None})
                person_tokens = [f'{subject}:{decision}' for subject, decision in person_behaviour.frame_decisions]
                if person_tokens:
                    roi_decision = ';'.join(([roi_decision] if roi_decision else []) + person_tokens)
                roi_risk = person_behaviour.risk()
                visible_level = max((p['threat_level'] for p in persons_state), default=0)
                if roi_risk != 'High':
                    roi_risk = {1: 'Low', 2: 'Medium', 3: 'High'}.get(visible_level, roi_risk)
                unattributed_hands_roi = [
                    {'subject': subject,
                     'label': 'Unattributed hands' if subject == UNATTRIBUTED else PersonBehaviour.label(subject),
                     'state': machine.summary()}
                    for subject, machine in person_behaviour.hands.items()
                    if subject == UNATTRIBUTED or subject.startswith(UNATTRIBUTED_HAND_PREFIX)]

                '''
                _, buffer = cv2.imencode(
                    '.jpg',
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 60]
                )
                '''





           




            def hand_entry(box, conf, association_fields):
                entry = {'box': list(box), 'conf': None if conf is None else round(float(conf), 4)}
                entry.update(hand_box_evidence.get((box, conf), {}))
                entry.update(association_fields)
                return entry
            if hand_model_choice in BOX_HAND_MODES:
                hand_detection_record = {
                    'raw': hand_raw_detections,
                    'accepted': [hand_entry(box, conf, hand_association_fields(person_association, n, subjects_by_track))
                                 for n, (box, conf) in enumerate(hand_boxes)],
                    'rejected': [dict(box=list(box), conf=round(float(conf), 4), reason=reason)
                                 for box, conf, reason in hand_rejections]}
            else:
                actual = [item for item in hand_visual if not item.get('estimated') and item.get('box')]
                hand_detection_record = {
                    'raw': [{'box': item['box'], 'conf': None, 'status': item['status']} for item in actual],
                    'accepted': [dict(hand_entry(tuple(item['box']), None,
                                                 {k: item.get(k) for k in ('associated_track_id', 'associated_person_id',
                                                  'associated_identity_state', 'association_candidates',
                                                  'association_state', 'association_display', 'subject')}),
                                      reason=item.get('reason'))
                                 for item in actual if item['status'] == 'VALID'],
                    'rejected': [{'box': item['box'], 'conf': None, 'status': item['status'],
                                  'reason': item.get('reason')} for item in actual if item['status'] != 'VALID']}
            hand_detection_record.update(
                inference_ms=None if hand_inference_ms is None else round(hand_inference_ms, 1),
                hand_step_ms=round(hand_last_ms, 1),
                estimated=[{'id': item['id'], 'box': item['box'], 'reason': item['reason']}
                           for item in hand_visual if item.get('estimated')])
            if result_callback is not None:
                tracked = tracking_results[0].boxes
                person_boxes = [] if tracked is None else tracked.xyxy.cpu().tolist()
                person_ids = [] if tracked is None or tracked.id is None else tracked.id.int().cpu().tolist()
                if hand_model_choice in ('mediapipe', 'mediapipe_only'):
                    observed_hands = [[[float(p.x), float(p.y), float(p.z)] for p in hand]
                                      for hand in (hand_results.hand_landmarks or [])]
                    accepted_hands = [status for _, status, _ in hand_findings]
                else:
                    observed_hands = [(list(box), float(conf)) for box, conf in hand_boxes]
                    accepted_hands = ['VALID'] * len(hand_boxes)
                result_callback({'frame': source_frame.index, 'timestamp': source_frame.timestamp, 'reid_mode': reid_mode,
                                 'dropped_before': source_frame.dropped_before,
                                 'persons': person_boxes, 'track_ids': person_ids,
                                 'identities': dict(track_identity_map), 'hands': observed_hands,
                                 'hand_statuses': accepted_hands, 'head_pose': head_pose,
                                 'direct_heads': copy.deepcopy(preview_heads) if directmhp_model is not None else None,
                                 'head_attention': copy.deepcopy(roi_debug_by_track),
                                 'roi': current_roi, 'hand_inside': current_hand_inside,
                                 'roi_state': roi_state, 'roi_duration': roi_duration,
                                 'roi_decision': roi_decision, 'head_roi_level': head_roi_level,
                                 'hand_model': hand_model_choice, 'estimated_hands': estimated_hands_enabled,
                                 'hand_detection': hand_detection_record,
                                 'person_association': person_association, 'association_inputs': association_inputs,
                                 'persons_state': persons_state, 'roi_alerts': roi_alert_events,
                                 'unattributed_hands_roi': unattributed_hands_roi})

            # ============================================================
            # PERFORMANCE TEST - ENCODE TIME - DELETE LATER
            # ============================================================

            # Metadata travels in the same multipart item as this JPEG, so the
            # side panel cannot display statistics from a different frame.
            if '_TRIGGER' in roi_decision:
                last_roi_event = (source_frame.timestamp, roi_decision, roi_overlap,
                                  bool(current_hand_inside), roi_snapshot)
            elif last_roi_event is not None and source_frame.timestamp - last_roi_event[0] > 1.5:
                last_roi_event = None
            metadata = {
                'camera_id': int(camera_id), 'session_id': source_frame.session_id,
                'replay_session_id': debug_config.get('session_id') if replay_mode else None,
                'source': 'mp4' if replay_mode else 'live',
                'frame': int(source_frame.index), 'processed_frame': int(frame_counter),
                'timestamp': float(source_frame.timestamp),
                'elapsed': float(source_frame.timestamp - stream_first_timestamp),
                'timestamp_origin': source_frame.timestamp_origin,
                'frame_selection': frame_selection,
                'dropped_before': int(source_frame.dropped_before),
                'roi_configured': current_roi is not None,
                'roi': list(current_roi) if current_roi is not None else None,
                'roi_state': roi_state, 'roi_overlap': float(roi_overlap),
                'overlap_kind': 'landmark' if hand_model_choice in ('mediapipe', 'mediapipe_only') else 'box',
                'roi_duration': float(roi_duration), 'timer_status': roi_timer_status,
                'interaction_count': int(roi_interaction_number),
                'risk': roi_risk,   # highest current per-person threat level
                'decision': roi_decision, 'last_event': last_roi_event[1] if last_roi_event else None,
                'hand_model': hand_model_choice, 'reid_mode': reid_mode, 'hands': hand_visual,
                **departure_rule.settings(),
                'hand_detector': hand_mode_settings, 'estimated_hands_enabled': estimated_hands_enabled,
                'hand_detection': hand_detection_record,
                'source_name': (debug_config.get('original_filename') or os.path.basename(str(source))
                                if replay_mode else f'camera{camera_id}_live'),
                'recording_file': os.path.basename(annotated_path) if annotated_path else None,
                'person_pipeline_mode': pipeline_mode,
                'person_model_input': [int(person_input.shape[1]), int(person_input.shape[0])],
                'person_inference_size': person_imgsz, 'person_device': person_device,
                'person_confidence': person_confidence,
                'person_count': len(people_visual), 'external_people': external_people,
                'people': [placement_metadata(item) for item in visual_placements],
                'head_diagnostic': head_diagnostic, 'unassociated_head': unassociated_head,
                'person_association': person_association, 'persons_state': persons_state,
                'unattributed_hand_roi': person_behaviour.hand_summary(UNATTRIBUTED),
                'unattributed_hands_roi': unattributed_hands_roi,
                'roi_alerts': roi_alert_events,
                'attention_transitions': attention_changes,
                'person_debug_enabled': person_debug_enabled, 'head_arrows_enabled': head_arrows_enabled,
                'head_attention': {'facing': bool(roi_facing), 'duration': float(head_roi_duration),
                                   'level': head_roi_level, 'track_id': head_track_id}
                                  if directmhp_model is None and head_pose is not None
                                  and head_pose['direction'] != 'Calibrating...' and current_roi is not None else None,
            }
            metadata = normalize_metadata(metadata)
            if debug_config.get('batch_metadata'):
                metadata['batch'] = debug_config['batch_metadata']
            if annotated_path is not None and not annotated_writer_attempted:
                annotated_writer_attempted = True
                try:
                    annotated_writer = PresentationWriter(annotated_path, float(source_fps), (w, h))
                except Exception as exc:
                    print(f'[HAND VIDEO ERROR] Could not create writer: {exc}', flush=True)
                if annotated_writer is None or not annotated_writer.isOpened():
                    if annotated_writer is not None:
                        annotated_writer.release()
                    annotated_writer = None
                    remove_empty(annotated_path)
                    remove_empty(annotated_metadata_path)
                    annotated_path = None
                else:
                    try:
                        annotated_metadata_file = open(annotated_metadata_path, 'w', encoding='utf-8')
                    except OSError as exc:
                        print(f'[FRAME METADATA ERROR] camera={camera_id}: {exc}', flush=True)
                        remove_empty(annotated_metadata_path)
            if annotated_writer is not None:
                annotated_writer.write(frame, source_frame.timestamp)
                annotated_frame_count += 1
                if annotated_metadata_file is not None:
                    try:
                        annotated_metadata_file.write(json.dumps(metadata, ensure_ascii=True, allow_nan=False) + '\n')
                    except OSError as exc:
                        print(f'[FRAME METADATA ERROR] camera={camera_id}: {exc}', flush=True)
                        annotated_metadata_file.close()
                        annotated_metadata_file = None

            encode_start = time.perf_counter()

            streamed = frame
            if live_legend_patch is not None:
                # The Monitoring page shows this frame's legend below the video: stream a copy without it.
                y1, y2, x1, x2, pixels = live_legend_patch
                streamed = frame.copy()
                streamed[y1:y2, x1:x2] = pixels
                live_legend_patch = None
            _, buffer = cv2.imencode(
                '.jpg',
                streamed,
                [cv2.IMWRITE_JPEG_QUALITY, 60]
            )

            encode_time = time.perf_counter() - encode_start
            total_encode_time += encode_time

            # ============================================================
            # END PERFORMANCE TEST - ENCODE TIME - DELETE LATER
            # ============================================================


            # One row per processed frame, including non-event frames.
            video_sec = source_frame.timestamp if replay_mode else ''
            roi_log.writerow([frame_counter,video_sec,hand_model_choice,len(hand_boxes),
                repr(current_roi),round(roi_overlap,4),int(current_hand_inside),
                round(roi_duration,3),'' if roi_since_last is None else round(roi_since_last,3),
                roi_state,
                roi_decision,round(hand_last_ms,2),round((time.perf_counter()-frame_start_perf)*1000,2),
                roi_snapshot,roi_clip,roi_interaction_number,roi_timer_status,roi_exit_streak,int(hand_seen),roi_state,
                'mp4' if replay_mode else 'live', source_frame.session_id])
            # Append displayed frame to existing clips and retain pre-event frames.
            for evidence_item in active_evidence[:]:
                evidence_item['writer'].write(frame)
                evidence_item['remaining'] -= 1
                if evidence_item['remaining'] <= 0:
                    evidence_item['writer'].release()
                    active_evidence.remove(evidence_item)
            frame_buffer.append(frame.copy())
            if frame_counter % 30 == 0:
                roi_log_file.flush()

            # Log hand inference even without an ROI.
            if hand_model_choice in BOX_HAND_MODES:
                detected_count=len(hand_boxes)
                green_count=detected_count
                yellow_count=red_count=0
            else:
                detected_count=len(hand_findings)
                green_count=sum(z[1]=='VALID' for z in hand_findings)
                yellow_count=sum(z[1]=='UNCERTAIN' for z in hand_findings)
                red_count=sum(z[1]=='REJECTED' for z in hand_findings)
            current_hand_ms=hand_last_ms
            video_time_sec = source_frame.timestamp if replay_mode else ''
            ab_writer.writerow([frame_counter, video_time_sec,hand_model_choice,
                                detected_count,green_count,yellow_count,red_count,
                                round(current_hand_ms,2),int(current_hand_inside),
                                'mp4' if replay_mode else 'live', source_frame.session_id,
                                source_frame.index, source_frame.timestamp,
                                source_frame.timestamp_origin, source_frame.dropped_before])
            # Log every 30 processed frames, not only changes in status.
            if frame_counter % 30 == 0:
                ab_csv.flush()

        # ============================================================
            # PERFORMANCE TEST - CALCULATE + PRINT RESULTS - DELETE LATER
            # ============================================================

            perf_frame_count += 1

            elapsed = time.time() - perf_start_time

            if elapsed >= 1.0:

                current_fps = perf_frame_count / elapsed

                avg_read_ms = (
                    total_read_time / perf_frame_count
                ) * 1000

                avg_yolo_ms = (
                    total_yolo_time / perf_frame_count
                ) * 1000

                avg_reid_ms = (
                    total_reid_time / perf_frame_count
                ) * 1000

                avg_hand_ms = (
                    total_hand_time / perf_frame_count
                ) * 1000

                avg_encode_ms = (
                    total_encode_time / perf_frame_count
                ) * 1000

                camera_type_name = (
                    "USB"
                    if isinstance(source, int)
                    else "IP"
                )

                ab=hand_ab_stats
                print(f'[HAND A/B] camera={camera_id} model={hand_model_choice} '
                      f'frames={ab["frames"]} candidates={ab["detections"]} '
                      f'zero_frame={ab["zero_frames"]} '
                      f'green={ab["valid"]} yellow={ab["uncertain"]} red={ab["rejected"]} '
                      f'ROI_frames={ab["roi_frames"]} '
                      f'hand_ms_avg={ab["predict_ms"]/max(1,ab["model_calls"]):.1f} '
                      f'pipeline_FPS={current_fps:.2f} '
                      'NOTE=counts are NOT precision/recall',flush=True)
                print(
                    f"[PERFORMANCE] "
                    f"{camera_type_name} | "
                    f"FPS: {current_fps:.2f} | "
                    f"Read: {avg_read_ms:.1f} ms | "
                    f"YOLO+Track: {avg_yolo_ms:.1f} ms | "
                    f"ReID: {avg_reid_ms:.1f} ms | "
                    f"Hand: {avg_hand_ms:.1f} ms | "
                    f"Encode: {avg_encode_ms:.1f} ms"
                )
                if live_pacer is not None:
                    print(f'[LIVE-EQUIVALENT REPLAY] camera={camera_id} source_time={source_frame.timestamp:.2f}s '
                          f'analysed={live_pacer.analysed} skipped={live_pacer.skipped} '
                          f'(source frames decoded={cap.decoded})', flush=True)

                perf_start_time = time.time()
                perf_frame_count = 0

                total_read_time = 0
                total_yolo_time = 0
                total_reid_time = 0
                total_hand_time = 0
                total_encode_time = 0

            # ============================================================
            # END PERFORMANCE TEST - CALCULATE + PRINT RESULTS - DELETE LATER
            # ============================================================

            if live_pacer is not None:
                # The worker is busy until this frame's analysis ends; the next frame is chosen from then.
                live_pacer.finished(source_frame.timestamp, time.perf_counter() - processing_started,
                                    source_frame.dropped_before)

            if replay_mode and debug_config.get('simulation_output'):
                yield frame, metadata
                continue
            frame = buffer.tobytes()

       

            yield pack_frame(frame, metadata)

    finally:
        behaviour_events.close()
        if annotated_path is not None and not annotated_writer_attempted:
            remove_empty(annotated_path)
            remove_empty(annotated_metadata_path)
        for evidence_item in active_evidence:
            evidence_item['writer'].release()
        if hagrid_csv is not None:
            hagrid_csv.flush()
            hagrid_csv.close()
            print(f'[HAGRID OBSERVE SAVED] {hagrid_path}', flush=True)
        if verifier_csv is not None:
            verifier_csv.flush()
            verifier_csv.close()
            print(f'[HAND VERIFIER SAVED] {verifier_csv_path}', flush=True)
        yolo_diag_file.flush()
        yolo_diag_file.close()
        print(f'[YOLO BOX DIAGNOSTICS SAVED] {yolo_diag_path}', flush=True)
        roi_log_file.flush()
        roi_log_file.close()
        print(f'[ROI TEST CSV SAVED] {roi_log_path}', flush=True)
        if annotated_writer is not None:
            annotated_writer.release()
            print(f'[HAND VIDEO SAVED] {annotated_path} | frames={annotated_frame_count}', flush=True)
        if annotated_metadata_file is not None:
            annotated_metadata_file.close()
        if cap is not None:
            cap.release()
        ab_csv.flush()
        ab_csv.close()
        print(f'[HAND A/B SAVED] {ab_csv_path}', flush=True)
        # Generator close/disconnect raises at yield; cleanup must be in finally.
        if dropout_test is not None:
            dropout_test.finish()
        if directmhp_worker is not None:
            directmhp_worker.stop()
        if worker_hands is not None: worker_hands.close()
        if recovery_hands is not None: recovery_hands.close()
        if hand_pose_validator is not None: hand_pose_validator.close()
        if worker_face_mesh is not None: worker_face_mesh.close()
        if worker_pose is not None: worker_pose.close()
        if behaviour_layer is not None: behaviour_layer.close()
        if pinto_hands is not None: release_pinto(pinto_hands)
        print(f'[HAND A/B FINAL] camera={camera_id} model={hand_model_choice} '
              f'stats={json.dumps(hand_ab_stats)}',flush=True)


def normalize_saudi_number(phone: str):

    phone = phone.strip()

    if phone.startswith("+966"):
        return phone

    if phone.startswith("0"):
        return "+966" + phone[1:]

    if phone.startswith("966"):
        return "+" + phone

    return phone
