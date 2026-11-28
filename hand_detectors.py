"""Hand-model registry, recording names, and the box hand detectors added on 2026-11-17.

Every option of the "Hand model" dropdown is described here once: its label,
the token used in saved recording names, and the settings recorded in each
frame's metadata. The two new detector families live here too:

* PINTO0309 YOLOv9-E Wholebody28 (ONNX; Hand / Hand_Left / Hand_Right classes)
* the existing Eyecept YOLOv8n hand detector run once, without the retry pass

Both run on the CPU, and on an NVIDIA GPU when one is available (PINTO's placement
follows EYECEPT_EXECUTION_MODE; see execution_backends.py).
Nothing here falls back to a different detector: if the selected model cannot
be loaded, an error is raised.
"""
import os
import threading

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(HERE, 'hand_models', 'weights')
HAND_YOLO_WEIGHTS = os.path.join(WEIGHTS_DIR, 'hand_yolo.pt')
PINTO_WB28_WEIGHTS = os.path.join(WEIGHTS_DIR, 'yolov9_e_wholebody28_post_0100_1x3x480x640.onnx')
PINTO_WB28_SOURCE = ('https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/464_YOLOv9-Wholebody28/'
                     'resources_e_withpost.tar.gz (PINTO0309/PINTO_model_zoo, 464_YOLOv9-Wholebody28, GPLv3)')

# Production YOLOv8n settings shared by every 'yolo*' mode that already existed.
_YOLO_PRODUCTION = {'detector': 'Eyecept YOLOv8n hand detector', 'weights': 'hand_models/weights/hand_yolo.pt',
                    'confidence_threshold': 0.15, 'imgsz': 640,
                    'retry': 'when the first pass finds nothing: imgsz 896, confidence 0.10',
                    'duplicate_rule': 'drop a box below 0.10 or >= 75% inside a stronger box'}

HAND_MODES = {
    'mediapipe': {
        'label': 'MediaPipe Hands + Pose', 'token': 'MediaPipe_HandsPose', 'kind': 'landmarks',
        'config': {'detector': 'MediaPipe HandLandmarker + PoseLandmarker validation',
                   'confidence_threshold': 0.5, 'verifier': '3-class crop verifier when hand_models/weights/model.pt exists'}},
    'mediapipe_only': {
        'label': 'MediaPipe Hands Only', 'token': 'MediaPipe_HandsOnly', 'kind': 'landmarks',
        'config': {'detector': 'MediaPipe HandLandmarker', 'confidence_threshold': 0.5, 'verifier': None}},
    'yolo': {
        'label': 'YOLOv8n Hand Detector', 'token': 'YOLOv8n_Conf015_Retry010', 'kind': 'box',
        'config': dict(_YOLO_PRODUCTION, verifier=None)},
    'yolo_observe': {
        'label': 'YOLOv8n + Verifier (Observe Only)', 'token': 'YOLOv8n_Verifier3Class_ObserveOnly', 'kind': 'box',
        'config': dict(_YOLO_PRODUCTION, verifier='3-class crop verifier, observe only (never filters)')},
    'yolo_verified': {
        'label': 'YOLOv8n + Verifier (Active Filtering)', 'token': 'YOLOv8n_Verifier3Class_ActiveFiltering', 'kind': 'box',
        'config': dict(_YOLO_PRODUCTION, verifier='3-class crop verifier, rejects confident not_hand')},
    'yolo_binary_observe': {
        'label': 'YOLOv8n + Binary Verifier V2 (Observe Only)', 'token': 'YOLOv8n_BinaryVerifierV2_ObserveOnly', 'kind': 'box',
        'config': dict(_YOLO_PRODUCTION, verifier='binary verifier V2, observe only (never filters)')},
    'yolo_hagrid_observe': {
        'label': 'YOLOv8n + HaGRIDv2 YOLOv10n (Observe Only)', 'token': 'YOLOv8n_HaGRIDv2_YOLOv10n_ObserveOnly', 'kind': 'box',
        'config': dict(_YOLO_PRODUCTION, verifier='HaGRIDv2 YOLOv10n second detector, observe only (never filters)')},
    'yolo11_pose': {
        'label': 'YOLO11n Hand-Pose (21 keypoints)', 'token': 'YOLO11n_HandPose_Conf015_Retry010', 'kind': 'box',
        'config': dict(_YOLO_PRODUCTION, detector='YOLO11n hand-pose (21 keypoints)',
                       weights='hand_models/weights/hand_yolo11_pose.pt', verifier=None)},
    'pinto_wb28_conf025': {
        'label': 'PINTO YOLOv9-E Wholebody28 — Confidence 0.25', 'token': 'PINTO_YOLOv9E_Wholebody28_Conf025', 'kind': 'box',
        'config': {'detector': 'PINTO YOLOv9-E Wholebody28 (Hand classes 23-25)',
                   'weights': 'hand_models/weights/' + os.path.basename(PINTO_WB28_WEIGHTS),
                   'confidence_threshold': 0.25, 'model_input': '640x480 (frame padded to 4:3, aspect kept)',
                   'retry': None, 'duplicate_rule': 'Hand/Hand_Left/Hand_Right merged (IoU >= 0.6); '
                   'drop a box >= 75% inside a stronger box', 'verifier': None}},
    'pinto_wb28_conf035': {
        'label': 'PINTO YOLOv9-E Wholebody28 — Confidence 0.35', 'token': 'PINTO_YOLOv9E_Wholebody28_Conf035', 'kind': 'box',
        'config': None},   # filled below from the 0.25 entry
    'yolo_single_conf025': {
        'label': 'YOLOv8n Hand Detector — Single Pass 0.25 (No Retry)', 'token': 'YOLOv8n_SinglePass_Conf025', 'kind': 'box',
        'config': {'detector': 'Eyecept YOLOv8n hand detector', 'weights': 'hand_models/weights/hand_yolo.pt',
                   'confidence_threshold': 0.25, 'imgsz': 640, 'retry': None,
                   'duplicate_rule': 'drop a box >= 75% inside a stronger box', 'verifier': None}},
}
HAND_MODES['pinto_wb28_conf035']['config'] = dict(HAND_MODES['pinto_wb28_conf025']['config'], confidence_threshold=0.35)

PINTO_MODES = ('pinto_wb28_conf025', 'pinto_wb28_conf035')
SINGLE_PASS_MODES = ('yolo_single_conf025',)
BOX_HAND_MODES = tuple(k for k, v in HAND_MODES.items() if v['kind'] == 'box')
REID_TOKENS = {'legacy': 'LegacyReID', 'experiment_d': 'ExperimentDReID', 'managed': 'ManagedReID'}


def hand_mode_config(mode):
    """Settings recorded in every frame's metadata for the selected hand model."""
    entry = HAND_MODES[mode]
    return dict(entry['config'], mode=mode, label=entry['label'])


def recording_stem(source_name, hand_mode, reid_mode, estimated_hands, budget=None, extra_tokens=()):
    """Descriptive name shared by an annotated MP4 and its JSONL (run number added on reservation).

    source__HandModel__ReIDMode__EstimatedHandsON|OFF[__PersonDebugON][__HeadArrowsON]
    The source part is shortened when ``budget`` (maximum characters for the
    whole stem) would otherwise be exceeded; the configuration part never is.
    ``extra_tokens`` name optional display settings; without them the name is unchanged.
    """
    from recording_storage import safe_stem
    source = safe_stem(source_name)
    tail = '__'.join(('', HAND_MODES[hand_mode]['token'], REID_TOKENS.get(reid_mode, reid_mode + 'ReID'),
                      'EstimatedHandsON' if estimated_hands else 'EstimatedHandsOFF', *extra_tokens))
    if budget is not None:
        source = source[:max(16, budget - len(tail))].rstrip(' ._') or 'recording'
    return source + tail


def preferred_device():
    """'cuda' when an NVIDIA GPU is usable, else 'cpu'. EYECEPT_HAND_DEVICE=cpu forces the CPU."""
    if os.getenv('EYECEPT_HAND_DEVICE', '').lower() == 'cpu':
        return 'cpu'
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda'
    except Exception:
        pass
    try:
        import onnxruntime as ort
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            return 'cuda'
    except Exception:
        pass
    return 'cpu'


def pinto_selection():
    """PINTO's backend under EYECEPT_EXECUTION_MODE (see execution_backends); LOCAL keeps preferred_device()."""
    import execution_backends as backends
    local = preferred_device()
    override = 'EYECEPT_HAND_DEVICE=cpu' if os.getenv('EYECEPT_HAND_DEVICE', '').lower() == 'cpu' else None
    return backends.select('pinto', runtime='onnxruntime',
                           local_backend='onnxruntime ' + ('CUDAExecutionProvider' if local == 'cuda'
                                                           else 'CPUExecutionProvider'),
                           local_device='cuda:0' if local == 'cuda' else 'cpu', override_reason=override)


def _iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# onnxruntime's CUDA execution provider keeps per-thread state for every thread that calls run(). When such a
# thread exits while other threads still use the session (a camera stream ending while others continue), the
# teardown can corrupt the CUDA context: cudaErrorIllegalAddress, then abort. Reproduced with PINTO alone on an
# RTX A6000 with onnxruntime-gpu 1.31. Every CUDA run therefore goes through one long-lived thread. onnxruntime
# already executes the runs of a session largely one at a time, so the cost is small (saturated 4-thread stress
# test: 36 instead of 45 runs/s; real multi-camera replay is limited by Python, not by PINTO). CPU sessions (the
# laptop) are still called directly from the camera thread, exactly as before.
_cuda_runner = None
_cuda_runner_lock = threading.Lock()


def _run_on_cuda_thread(fn, *args):
    global _cuda_runner
    with _cuda_runner_lock:
        if _cuda_runner is None:
            from concurrent.futures import ThreadPoolExecutor
            _cuda_runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='eyecept-pinto-cuda')
    return _cuda_runner.submit(fn, *args).result()


class PintoWholebodyHands:
    """PINTO0309 YOLOv9-E Wholebody28 with built-in resize, BGR->RGB, scaling and NMS.

    The model's own score floor is 0.25, so nothing below 0.25 can be reported.
    Frames are padded (bottom/right, grey) to the model's 4:3 shape so the
    internal resize never stretches people; boxes are mapped back exactly.
    """
    MODEL_W, MODEL_H = 640, 480
    HAND_CLASSES = {23: 'hand', 24: 'hand_left', 25: 'hand_right'}

    def __init__(self, path, device='cpu', selection=None):
        import execution_backends as backends
        if device == 'cuda':
            import torch  # noqa: F401  loads the CUDA/cuDNN libraries the GPU provider shares with PyTorch
        import onnxruntime as ort
        if not os.path.isfile(path):
            raise FileNotFoundError('Missing PINTO Wholebody28 model: ' + path)
        self.selection = selection
        self.on_cuda = device == 'cuda'
        # Placement is verified (one blank frame, node-level profile) whenever a mode other than LOCAL
        # chose CUDA; LOCAL keeps the existing behaviour.
        verify = device == 'cuda' and selection is not None and selection.mode != 'LOCAL'
        available = ort.get_available_providers()
        providers = ['CPUExecutionProvider']
        if device == 'cuda':
            if 'CUDAExecutionProvider' not in available:
                raise RuntimeError('CUDA was requested for PINTO but onnxruntime has no CUDAExecutionProvider '
                                   '(install onnxruntime-gpu, or set EYECEPT_HAND_DEVICE=cpu)')
            cuda_options = {'device_id': selection.device.split(':')[1] if selection is not None else '0',
                            'use_tf32': '1' if backends.tf32_allowed() else '0'}
            providers = [('CUDAExecutionProvider', cuda_options), 'CPUExecutionProvider']
        options = ort.SessionOptions()
        # Release CPU threads after each frame instead of busy-waiting, so the
        # person detector, ReID and head model running alongside are not starved.
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        profile_dir = None
        if verify:
            import tempfile
            profile_dir = tempfile.mkdtemp(prefix='eyecept-pinto-placement-')
            options.enable_profiling = True
            options.profile_file_prefix = os.path.join(profile_dir, 'pinto')
        try:
            self.session = ort.InferenceSession(path, sess_options=options, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.providers = self.session.get_providers()
            self.path = path
            if device == 'cuda' and self.providers[0] != 'CUDAExecutionProvider':
                message = f'PINTO could not initialize the CUDA execution provider (session providers: {self.providers})'
                if selection is not None:
                    backends.record_failure('pinto', None, message)
                raise backends.AcceleratorUnavailable(message) if verify else RuntimeError(message)
            if verify:
                try:
                    # One blank frame of the model's shape proves where each ONNX node really runs.
                    self._run({self.input_name: np.zeros((1, 3, self.MODEL_H, self.MODEL_W), np.float32)})
                    placement = backends.ort_node_placement(self.session.end_profiling())
                except Exception as exc:
                    message = f'PINTO warm-up on CUDA failed: {type(exc).__name__}: {exc}'
                    backends.record_failure('pinto', None, message)
                    raise backends.AcceleratorUnavailable(message) from exc
                backends.record(selection)
                backends.assess_ort_placement(selection, placement)
                self.placement = placement
            elif selection is not None:
                backends.record(selection)
        finally:
            if profile_dir is not None:
                import shutil
                shutil.rmtree(profile_dir, ignore_errors=True)

    def backend(self):
        return 'onnxruntime ' + self.providers[0]

    def _run(self, feeds):
        """session.run; on CUDA always from the one long-lived runner thread (see _run_on_cuda_thread)."""
        if getattr(self, 'on_cuda', False):
            return _run_on_cuda_thread(self.session.run, None, feeds)
        return self.session.run(None, feeds)

    def detect(self, frame):
        """All Hand boxes (merged across Hand/Hand_Left/Hand_Right), in ``frame`` pixels."""
        height, width = frame.shape[:2]
        target = self.MODEL_W / self.MODEL_H
        padded_w, padded_h = width, height
        if width / height > target + 1e-3:
            padded_h = int(round(width / target))
        elif width / height < target - 1e-3:
            padded_w = int(round(height * target))
        image = frame
        if (padded_w, padded_h) != (width, height):
            image = cv2.copyMakeBorder(frame, 0, padded_h - height, 0, padded_w - width,
                                       cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        if getattr(self, 'selection', None) is not None and self.selection.cuda:
            import execution_backends as backends
            with backends.guard(self.selection):
                rows = self._run({self.input_name: tensor})[0]
        else:
            rows = self._run({self.input_name: tensor})[0]
        sx, sy = padded_w / self.MODEL_W, padded_h / self.MODEL_H
        hands = []
        for _, cls, score, x1, y1, x2, y2 in rows:
            cls = int(cls)
            if cls not in self.HAND_CLASSES:
                continue
            box = [min(float(width), round(float(max(0.0, x1) * sx), 1)),
                   min(float(height), round(float(max(0.0, y1) * sy), 1)),
                   min(float(width), round(float(min(self.MODEL_W, x2) * sx), 1)),
                   min(float(height), round(float(min(self.MODEL_H, y2) * sy), 1))]
            if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                continue
            hands.append({'box': box, 'conf': round(float(score), 4), 'model_class': self.HAND_CLASSES[cls]})
        # Hand, Hand_Left and Hand_Right describe the same hand; keep the strongest box.
        merged = []
        for det in sorted(hands, key=lambda d: -d['conf']):
            twin = next((m for m in merged if _iou(det['box'], m['box']) >= 0.6), None)
            if twin is None:
                merged.append(det)
            elif det['model_class'] != 'hand' and 'side' not in twin:
                twin['side'] = det['model_class'].split('_')[1]
        for det in merged:
            if det['model_class'] != 'hand':
                det.setdefault('side', det['model_class'].split('_')[1])
        return merged


_cache = {}
_cache_lock = threading.Lock()
# Streams currently holding each shared session, and pending idle releases. A loaded PINTO session
# holds about 1.2 GB after its first inference; it is freed once no stream has used it for a while.
_users = {}
_idle_timers = {}
try:
    PINTO_IDLE_RELEASE_SECONDS = max(0.0, float(os.getenv('EYECEPT_PINTO_IDLE_RELEASE_SECONDS', '60')))
except ValueError:
    PINTO_IDLE_RELEASE_SECONDS = 60.0


def _schedule_idle_release_locked(key):
    timer = _idle_timers.pop(key, None)
    if timer is not None:
        timer.cancel()
    if _users.get(key, 0) or key not in _cache:
        return
    timer = threading.Timer(PINTO_IDLE_RELEASE_SECONDS, _release_if_idle, args=(key,))
    timer.daemon = True
    timer.name = 'eyecept-pinto-idle-release'
    _idle_timers[key] = timer
    timer.start()


def _release_if_idle(key):
    with _cache_lock:
        if _users.get(key, 0) == 0 and _idle_timers.get(key) is threading.current_thread():
            _idle_timers.pop(key, None)
            _cache.pop(key, None)   # the session is freed with its last reference


def load_pinto(device=None):
    """Shared, thread-safe session (inference on one session is thread-safe in onnxruntime).

    Each call counts one user; call ``release_pinto`` with the returned model when that stream
    ends. Streams share one session, so concurrent cameras never duplicate the model.
    """
    selection = None
    if device is None:
        selection = pinto_selection()
        device = 'cuda' if selection.cuda else 'cpu'
    key = ('pinto', device)
    with _cache_lock:
        if key not in _cache:
            _cache[key] = PintoWholebodyHands(PINTO_WB28_WEIGHTS, device, selection)
        timer = _idle_timers.pop(key, None)
        if timer is not None:
            timer.cancel()
        _users[key] = _users.get(key, 0) + 1
        return _cache[key]


def release_pinto(model):
    """A stream no longer needs ``model``. Unknown objects (test doubles) are ignored."""
    with _cache_lock:
        key = next((k for k, cached in _cache.items() if cached is model), None)
        if key is None or not _users.get(key):
            return
        _users[key] -= 1
        if not _users[key]:
            _users.pop(key)
            _schedule_idle_release_locked(key)


def check_mode_available(mode):
    """Raise if the selected hand model cannot run; used before a stream starts."""
    if mode in PINTO_MODES:
        # Loading proves the model works; the idle grace keeps it for the stream that follows.
        release_pinto(load_pinto())
    elif mode in SINGLE_PASS_MODES and not os.path.isfile(HAND_YOLO_WEIGHTS):
        raise FileNotFoundError('Missing hand_models/weights/hand_yolo.pt')


def associate_hand(box, people):
    """Person a hand box belongs to, by geometry only.

    The hand's centre must lie inside a person box enlarged by 10 % on each
    side; when several qualify, the smallest (nearest-looking) box wins and the
    number of candidates is recorded so an ambiguous case is visible.
    ``people`` are visualization annotations with track_id, box, person_id and
    identity_state. A Person ID is only reported when it is confirmed.
    """
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    candidates = []
    for person in people:
        x1, y1, x2, y2 = person.box
        mx, my = (x2 - x1) * 0.10, (y2 - y1) * 0.10
        if x1 - mx <= cx <= x2 + mx and y1 - my <= cy <= y2 + my:
            candidates.append(((x2 - x1) * (y2 - y1), person))
    if not candidates:
        return {'associated_track_id': None, 'associated_person_id': None, 'association_candidates': 0}
    _, person = min(candidates, key=lambda item: item[0])
    state = getattr(person, 'identity_state', None)
    return {'associated_track_id': int(person.track_id),
            'associated_person_id': getattr(person, 'person_id', None) if state == 'confirmed' else None,
            'associated_identity_state': state,
            'association_candidates': len(candidates)}
