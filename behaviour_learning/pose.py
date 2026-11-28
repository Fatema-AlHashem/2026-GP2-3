"""Optional body-pose worker for the behavioural feature layer (wrists, shoulders, body orientation).

Model: RTMPose-m (COCO 17 keypoints, 256x192, public Apache-2.0 weights, the model used in Stage 4B.3 / 4B.4), run
with ONNX Runtime on the CPU with 2 threads. It is GATED so it cannot slow the detection loop:
  * runs on its own thread; a frame is skipped whenever the previous one is still being processed
  * at most POSE_MAX_HZ times per second and POSE_MAX_PERSONS persons per frame
  * only for persons close to the protected region (within one body height) or already at Watch level or above
Results are attached to the exact observation they were computed for. If the model file or ONNX Runtime is missing,
or anything fails, the worker switches itself off and the layer continues with hand / body-box features only.
Switch off:  EYECEPT_BEHAVIOUR_POSE=0
"""
import os
import threading

import cv2
import numpy as np

from . import config
from .features import dist_to_box

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'rtmpose_m_body7_256x192.onnx')
INPUT_W, INPUT_H = 192, 256
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def _third(a, b):
    d = a - b
    return b + np.array([-d[1], d[0]], np.float32)


def _crop(image, box):
    """Top-down affine crop, as rtmlib / MMPose (padding 1.25, fixed aspect ratio)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], np.float32)
    bw, bh = (x2 - x1) * 1.25, (y2 - y1) * 1.25
    aspect = INPUT_W / float(INPUT_H)
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    scale = np.array([bw, bh], np.float32)
    src = np.zeros((3, 2), np.float32)
    dst = np.zeros((3, 2), np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, bw * -0.5], np.float32)
    src[2] = _third(src[0], src[1])
    dst[0] = [INPUT_W * 0.5, INPUT_H * 0.5]
    dst[1] = dst[0] + np.array([0.0, INPUT_W * -0.5], np.float32)
    dst[2] = _third(dst[0], dst[1])
    warped = cv2.warpAffine(image, cv2.getAffineTransform(src, dst), (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR)
    return warped, center, scale


class PoseEngine:
    """One ONNX session and one thread for the whole process."""
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        import onnxruntime as ort
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError('pose model file is missing')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(MODEL_PATH, sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.job = None
        self.busy = False
        self.failed = False
        self.wake = threading.Condition()
        self.thread = threading.Thread(target=self._run, name='behaviour-pose', daemon=True)
        self.thread.start()

    def estimate(self, image, boxes):
        """Keypoints (n,17,2) in image pixels and scores (n,17) for person boxes [x1,y1,x2,y2]."""
        crops, centers, scales = [], [], []
        for box in boxes:
            warped, center, scale = _crop(image, box)
            crops.append(((warped.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
            centers.append(center)
            scales.append(scale)
        simcc_x, simcc_y = self.session.run(None, {self.input_name: np.stack(crops).astype(np.float32)})
        locs = np.stack([simcc_x.argmax(axis=2), simcc_y.argmax(axis=2)], axis=-1).astype(np.float32)
        scores = 0.5 * (simcc_x.max(axis=2) + simcc_y.max(axis=2))     # same confidence as the experiments (rtmlib)
        locs[scores <= 0.0] = -1
        keypoints = locs / 2.0                                   # SimCC split ratio
        size = np.array([INPUT_W, INPUT_H], np.float32)
        out = np.stack([keypoints[i] / size * scales[i] + centers[i] - scales[i] / 2.0 for i in range(len(boxes))])
        return out, scores

    def submit(self, obs, image, items):
        """items: [(subject, box)]. Returns False (and does nothing) while the previous frame is in progress."""
        if self.failed:
            return False
        with self.wake:
            if self.busy or self.job is not None:
                return False
            self.job = (obs, image, items)
            self.wake.notify()
        return True

    def _run(self):
        while True:
            with self.wake:
                while self.job is None:
                    self.wake.wait()
                obs, image, items = self.job
                self.job, self.busy = None, True
            try:
                keypoints, scores = self.estimate(image, [box for _, box in items])
                for (subject, _), kp, sc in zip(items, keypoints, scores):
                    obs.poses[subject] = (kp, sc)
            except Exception as exc:
                self.failed = True
                print(f'[BEHAVIOUR] body pose switched off ({type(exc).__name__}: {exc})', flush=True)
            finally:
                with self.wake:
                    self.busy = False


class PoseWorker:
    """Per-stream handle: decides when and for whom pose is worth computing."""

    def __init__(self, engine):
        self.engine = engine
        self.last_t = None

    @classmethod
    def create(cls):
        return cls(PoseEngine.get())

    def maybe_submit(self, obs, image):
        t = obs.t
        if self.last_t is not None and 0 <= t - self.last_t < 1.0 / config.POSE_MAX_HZ:
            return False
        candidates = []
        for subject, person in obs.persons.items():
            box = person.get('box')
            if not box or box[3] - box[1] < 40 or box[2] - box[0] < 12:
                continue
            height = box[3] - box[1]
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            near = max(obs.roi[0] - box[2], 0.0, box[0] - obs.roi[2], obs.roi[1] - box[3], 0.0, box[1] - obs.roi[3])
            watched = bool(person.get('watched')) or (person.get('threat_level') or 0) >= 1
            if near <= height or watched:
                candidates.append((dist_to_box((cx, cy), obs.roi), subject, box))
        if not candidates:
            return False
        candidates.sort(key=lambda c: c[0])
        items = [(subject, box) for _, subject, box in candidates[:config.POSE_MAX_PERSONS]]
        if self.engine.submit(obs, image, items):
            self.last_t = t
            return True
        return False

    def close(self):
        pass                                             # the shared engine keeps running for other streams
