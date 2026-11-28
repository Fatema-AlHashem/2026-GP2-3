"""Eyecept DirectMHP-S head-orientation model with a selectable execution backend.

Backends (chosen per execution mode by execution_backends.select):
  * OpenVINO  - the existing converted IR in converted_models/directmhp_s_openvino (Intel GPU, or
                CPU when EYECEPT_DIRECTMHP_DEVICE=CPU). Used in LOCAL mode exactly as before.
  * PyTorch CUDA - the ORIGINAL trained checkpoint head_models/weights/agora_s_1280_e300_t40_lw010_best.pt
                run by the upstream DirectMHP code on an NVIDIA GPU (AUTO / NVIDIA_REQUIRED). No
                conversion. The checkpoint is a pickled model, so it is unpickled only after its
                SHA-256 matches the trusted digest below; torch.load's global default is unchanged.
Both backends receive the same letterboxed 640x640 input and share one post-processing path
(upstream NMS on CPU, the same confidence/IoU and the same yaw/pitch/roll decoding).
"""
from pathlib import Path
import hashlib
import io
import os
import sys
import threading
import time
import cv2
import numpy as np
import torch
import execution_backends as backends
import operating_profile as profile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'third_party' / 'DirectMHP'
IR_PATH = ROOT / 'converted_models' / 'directmhp_s_openvino' / 'model.xml'
CACHE_PATH = ROOT / 'converted_models' / 'directmhp_s_openvino' / 'cache'
TRUSTED_CHECKPOINT = ROOT / 'head_models' / 'weights' / 'agora_s_1280_e300_t40_lw010_best.pt'
# The only checkpoint the PyTorch backend will unpickle (the file the OpenVINO IR was exported from).
TRUSTED_CHECKPOINT_SHA256 = '90d5f0ad7acc303c1fe2a74910b9476ce893345998d14daa52d039bb9caaf075'


def _openvino_device(strict):
    """The existing OpenVINO device: EYECEPT_DIRECTMHP_DEVICE (GPU or CPU), default GPU.

    In LOCAL mode (strict) the setting is used as is and an unavailable device is an error, as before.
    In AUTO mode without CUDA an unset setting means Intel GPU when present, otherwise the CPU path.
    """
    explicit = os.getenv('EYECEPT_DIRECTMHP_DEVICE', '').strip().upper()
    if explicit not in ('', 'GPU', 'CPU'):
        raise RuntimeError(f'EYECEPT_DIRECTMHP_DEVICE must be GPU or CPU (got {explicit})')
    if explicit or strict:
        return explicit or 'GPU'
    import openvino as ov
    return 'GPU' if 'GPU' in ov.Core().available_devices else 'CPU'


def select_backend(camera=None):
    mode = backends.execution_mode()
    device = _openvino_device(strict=mode == 'LOCAL') if mode != 'NVIDIA_REQUIRED' else 'GPU'
    return backends.select('directmhp', runtime='torch', local_backend=f'OpenVINO {device}', local_device=device,
                           cuda_backend='PyTorch CUDA (original checkpoint)')


def load_trusted_checkpoint(path=TRUSTED_CHECKPOINT, expected=TRUSTED_CHECKPOINT_SHA256):
    """Unpickle the verified DirectMHP checkpoint, fused and in eval mode, exactly as upstream attempt_load."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise RuntimeError(f'DirectMHP checkpoint {path} has SHA-256 {digest}, not the trusted {expected}; '
                           'refusing to unpickle it')
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from models.yolo import Detect, Model
    from models.common import Conv
    import torch.nn as nn
    # weights_only=False is limited to these verified bytes (the checkpoint pickles the upstream model class).
    checkpoint = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
    model = checkpoint['ema' if checkpoint.get('ema') else 'model'].float().fuse().eval()
    del checkpoint
    for m in model.modules():  # upstream compatibility updates (models/experimental.py attempt_load)
        if type(m) in [nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU, Detect, Model]:
            m.inplace = True
        elif type(m) is Conv:
            m._non_persistent_buffers_set = set()
    return model


class _OpenVINORunner:
    def __init__(self, imgsz, device):
        import openvino as ov
        if not IR_PATH.is_file():
            raise FileNotFoundError(f'OpenVINO model missing: {IR_PATH}')
        cache = Path(os.getenv('EYECEPT_HEAD_CACHE', str(CACHE_PATH)))
        cache.mkdir(parents=True, exist_ok=True)
        core = ov.Core()
        if device not in core.available_devices:
            raise RuntimeError(f'OpenVINO {device} not available for DirectMHP (available: {core.available_devices}); '
                               'set EYECEPT_DIRECTMHP_DEVICE, or restart with HEAD_MODEL=mediapipe')
        core.set_property({'CACHE_DIR': str(cache)})
        print(f'[HEAD] Loading DirectMHP-S OpenVINO {device} (cache enabled)...', flush=True)
        model = core.read_model(str(IR_PATH))
        model.reshape({model.input(0): [1, 3, imgsz, imgsz]})
        options = {'PERFORMANCE_HINT': 'LATENCY'}
        if device == 'CPU':
            options['INFERENCE_PRECISION_HINT'] = 'f32'
        self.compiled = core.compile_model(model, device, options)
        print(f'[HEAD] DirectMHP-S OpenVINO {device} ready.', flush=True)

    def __call__(self, data):
        return next(iter(self.compiled([data]).values()))

    def close(self):
        self.compiled = None


class _TorchRunner:
    def __init__(self, selection, camera=None):
        backends.configure_torch()
        print(f'[HEAD] Loading DirectMHP-S original checkpoint on {selection.device} (PyTorch)...', flush=True)
        self.selection, self.camera = selection, camera
        self.device = torch.device(selection.device)
        self.model = load_trusted_checkpoint().to(self.device)
        backends.verify_torch_module(selection, self.model, camera)
        self._verified = False

    def __call__(self, data):
        with torch.inference_mode():
            out = self.model(torch.from_numpy(data).to(self.device))[0]
        if not self._verified:
            name = torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else str(self.device)
            backends.verify_torch_output(self.selection, out, self.camera, name)
            self._verified = True
        return out.float().cpu().numpy()

    def close(self):
        self.model = None
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


class DirectMHPHead:
    def __init__(self, conf=None, imgsz=640, camera=None):
        # Default remains the original 0.70. Test overrides via DIRECTMHP_CONF.
        conf = float(os.getenv("DIRECTMHP_CONF", str(profile.HEAD_CONF) if profile.production() else "0.70")) if conf is None else float(conf)
        if profile.production() and conf != profile.HEAD_CONF:
            raise ValueError("Production DirectMHP confidence must be 0.40")
        if not 0.0 < conf <= 1.0:
            raise ValueError("DIRECTMHP_CONF must be greater than 0 and at most 1")
        if str(UPSTREAM) not in sys.path:
            sys.path.insert(0, str(UPSTREAM))
        from utils.general import non_max_suppression, scale_coords
        from utils.augmentations import letterbox
        from utils.plots import plot_3axis_Zaxis
        self.nms = non_max_suppression
        self.scale_coords = scale_coords
        self.letterbox = letterbox
        self.plot_axes = plot_3axis_Zaxis
        self.conf = conf
        print(f"[HEAD] DirectMHP confidence threshold: {self.conf:.2f}", flush=True)
        self.imgsz = imgsz
        self.camera = camera
        self.selection = select_backend(camera)
        self.device = self.selection.device
        self.backend = self.selection.backend
        if self.selection.cuda:
            try:
                self._runner = _TorchRunner(self.selection, camera)
                # Warm-up on a blank input proves the model executes on the GPU before any frame is used.
                self._runner(np.zeros((1, 3, imgsz, imgsz), dtype=np.float32))
            except backends.AcceleratorUnavailable:
                raise
            except Exception as exc:
                message = f'DirectMHP could not run on {self.selection.device}: {type(exc).__name__}: {exc}'
                backends.record_failure('directmhp', camera, message)
                raise backends.AcceleratorUnavailable(message) from exc
            self.compiled = None
        else:
            self._runner = _OpenVINORunner(imgsz, self.selection.device)
            self.compiled = self._runner.compiled
        backends.record(self.selection, camera=camera,
                        verified=True if self.selection.cuda else None,
                        evidence='warm-up inference ran on the GPU' if self.selection.cuda else '')

    def preprocess(self, frame):
        # auto=False guarantees 640x640 input; preserves aspect with padding.
        img = self.letterbox(frame, self.imgsz, stride=32, auto=False)[0]
        img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))
        return img[None].astype(np.float32) / 255.0

    def predict(self, frame):
        data = self.preprocess(frame)
        with backends.guard(self.selection, self.camera):
            prediction = self._runner(data)
        if prediction.shape[-1] != 9:
            raise RuntimeError(f'Unexpected DirectMHP output: {prediction.shape}')
        # Upstream NMS requires torch; NMS + drawing are CPU work, identical for every backend.
        detections = self.nms(torch.from_numpy(prediction.copy()), self.conf, 0.45, num_angles=3)[0]
        if detections is None or not len(detections):
            return []
        boxes = self.scale_coords(data.shape[2:], detections[:, :4].clone(), frame.shape[:2]).cpu().numpy()
        output = []
        for box, row in zip(boxes, detections.cpu().numpy()):
            pitch, yaw, roll = row[6:9]
            output.append({
                'box': tuple(map(float, box)),
                'confidence': float(row[4]),
                'pitch': float((pitch - 0.5) * 180),
                'yaw': float((yaw - 0.5) * 360),
                'roll': float((roll - 0.5) * 180),
            })
        return output

    def close(self):
        """Release the model (and, on CUDA, its cached GPU memory) when the camera's pipeline ends."""
        runner, self._runner = getattr(self, '_runner', None), None
        self.compiled = None
        if runner is not None:
            runner.close()

    def draw(self, frame, results):
        for head in results:
            x1, y1, x2, y2 = map(int, head['box'])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            self.plot_axes(frame, head['yaw'], head['pitch'], head['roll'],
                           tdx=cx, tdy=cy, size=max(x2 - x1, y2 - y1) * 0.8, thickness=1)
            cv2.putText(frame, f"Y:{head['yaw']:.0f} P:{head['pitch']:.0f}",
                        (x1, max(12, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .3, (255,255,0), 1)

class LatestFrameHeadWorker:
    """One worker per stream, bounded memory, latest-frame-only, no camera blocking."""
    def __init__(self, model):
        self.model = model
        self._cond = threading.Condition()
        self._pending = None
        self._latest = None
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True, name='directmhp-gpu-worker')
        self._thread.start()

    def submit(self, frame, timestamp=None):
        with self._cond:
            if self._stopped:
                return
            self._pending = (time.monotonic() if timestamp is None else timestamp, frame.copy())
            self._cond.notify()

    def latest(self, timestamp=None, max_age_s=0.5):
        with self._cond:
            result = self._latest
        now = time.monotonic() if timestamp is None else timestamp
        if result is None or now - result[0] > max_age_s:
            return None
        return result[1], result[2]  # results, inference elapsed ms

    def _run(self):
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                captured_at, frame = self._pending
                self._pending = None
            try:
                started = time.perf_counter()
                heads = self.model.predict(frame)
                elapsed_ms = (time.perf_counter() - started) * 1000
                with self._cond:
                    # Timestamp prediction at original capture time to detect staleness.
                    self._latest = (captured_at, heads, elapsed_ms)
            except Exception as exc:
                print(f'[DirectMHP worker] {type(exc).__name__}: {exc}', flush=True)
                with self._cond:
                    self._latest = None

    def stop(self):
        with self._cond:
            self._stopped = True
            self._pending = None
            self._cond.notify()
        self._thread.join(timeout=1.0)


class SynchronousHeadWorker:
    """Deterministic opt-in worker: one result for each submitted source frame."""
    def __init__(self, model):
        self.model = model
        self._latest = None

    def submit(self, frame, timestamp=None):
        timestamp = time.monotonic() if timestamp is None else timestamp
        started = time.perf_counter()
        heads = self.model.predict(frame)
        self._latest = (timestamp, heads, (time.perf_counter() - started) * 1000)

    def latest(self, timestamp=None, max_age_s=0.5):
        now = time.monotonic() if timestamp is None else timestamp
        if self._latest is None or now - self._latest[0] > max_age_s:
            return None
        return self._latest[1], self._latest[2]

    def stop(self):
        self._latest = None
