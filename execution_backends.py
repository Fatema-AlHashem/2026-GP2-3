"""Central execution-mode and backend selection for Eyecept's inference models.

One setting chooses how every selected model is placed:

    EYECEPT_EXECUTION_MODE=LOCAL            (default) the existing laptop behaviour, unchanged.
    EYECEPT_EXECUTION_MODE=AUTO             per model: NVIDIA CUDA when available and supported by that
                                            model, otherwise the model's existing local backend
                                            (Intel OpenVINO where it already exists, otherwise CPU).
    EYECEPT_EXECUTION_MODE=NVIDIA_REQUIRED  the final configuration's major models (YOLOv8n person detector,
                                            DirectMHP, PINTO, OSNet) must run on CUDA. A model that cannot
                                            initialize or execute on CUDA stops its pipeline with the cause;
                                            nothing silently falls back to CPU.

Other settings (all optional):
    EYECEPT_CUDA_DEVICE   CUDA device index inside the visible devices (default 0). On a multi-GPU host,
                          CUDA_VISIBLE_DEVICES is the usual way to choose the GPU.
    EYECEPT_CUDA_TF32     1 allows TensorFloat-32 maths on Ampere or newer GPUs; default 0 keeps FP32 for
                          parity with the validated CPU/OpenVINO results.

Only model *placement* is decided here. Weights, thresholds, pre/post-processing and every security
decision stay in their own modules and do not depend on the backend. Selections, verification results
and failures are recorded so that the startup diagnostics, logs and the website can report them.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import contextlib
import json
import os
import threading
import time

MODES = ('LOCAL', 'AUTO', 'NVIDIA_REQUIRED')
# Major inference models of the selected final configuration; NVIDIA_REQUIRED never runs them on CPU.
REQUIRED_MODELS = ('person_yolov8n', 'directmhp', 'pinto', 'osnet')
LABELS = {
    'person_yolov8n': 'YOLOv8n person detector',
    'directmhp': 'DirectMHP head orientation',
    'pinto': 'PINTO YOLOv9-E WholeBody28 hands',
    'osnet': 'OSNet ReID embeddings',
    'hand_yolo': 'Experimental YOLO hand detector',
    'mediapipe_hands': 'Experimental MediaPipe hands',
    'mediapipe_head': 'Experimental MediaPipe head',
}
# ONNX operators that carry the model's real compute. Any of these on CPU under a CUDA session is an
# unexpected fallback; shape/index/NMS bookkeeping on CPU is expected and only reported.
HEAVY_ONNX_OPS = frozenset({'Conv', 'ConvTranspose', 'FusedConv', 'MatMul', 'FusedMatMul', 'Gemm', 'FusedGemm',
                            'MaxPool', 'AveragePool', 'GlobalAveragePool', 'Resize', 'Einsum', 'Attention',
                            'BatchNormalization', 'InstanceNormalization', 'LayerNormalization', 'Upsample'})


class AcceleratorUnavailable(RuntimeError):
    """A required GPU backend cannot be initialized; the affected pipeline must not start."""


class AcceleratorFailure(RuntimeError):
    """GPU inference failed while a pipeline was running; the affected pipeline must stop."""


@dataclass(frozen=True)
class Selection:
    model: str
    backend: str          # e.g. 'PyTorch CUDA', 'onnxruntime CUDAExecutionProvider', 'OpenVINO GPU', 'PyTorch CPU'
    device: str           # e.g. 'cuda:0', 'cpu', 'GPU', 'CPU', 'intel:gpu'
    mode: str
    reason: str
    required: bool = False
    limitation: str = ''

    @property
    def cuda(self):
        return self.device.startswith('cuda')


@dataclass
class _Record:
    model: str
    label: str
    backend: str
    device: str
    mode: str
    reason: str
    required: bool
    limitation: str = ''
    camera: object = None
    verified: object = None     # None = not checked yet, True = GPU execution observed, False = check failed
    evidence: str = ''
    failure: str = ''
    updated: float = field(default_factory=time.time)


_registry = {}
_registry_lock = threading.Lock()
_torch_configured = False


def execution_mode():
    raw = os.getenv('EYECEPT_EXECUTION_MODE', '').strip().upper().replace('-', '_')
    if not raw:
        # Compatibility with the earlier staged setting.
        return 'NVIDIA_REQUIRED' if os.getenv('EYECEPT_REQUIRE_CUDA', '0') == '1' else 'LOCAL'
    if raw not in MODES:
        raise ValueError(f'EYECEPT_EXECUTION_MODE must be one of {", ".join(MODES)} (got {raw!r})')
    return raw


def cuda_device():
    raw = os.getenv('EYECEPT_CUDA_DEVICE', '0').strip()
    if not raw.isdigit():
        raise ValueError('EYECEPT_CUDA_DEVICE must be a non-negative integer index')
    return f'cuda:{int(raw)}'


def tf32_allowed():
    return os.getenv('EYECEPT_CUDA_TF32', '0') == '1'


def torch_cuda_state():
    """(usable, reason) for PyTorch CUDA on the configured device."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover - torch is a hard dependency
        return False, f'PyTorch import failed: {exc}'
    if torch.version.cuda is None:
        return False, f'PyTorch {torch.__version__} is a CPU-only build'
    try:
        if not torch.cuda.is_available():
            return False, 'torch.cuda.is_available() is False (no NVIDIA GPU, driver too old or not visible)'
        index = int(cuda_device().split(':')[1])
        count = torch.cuda.device_count()
        if index >= count:
            return False, f'EYECEPT_CUDA_DEVICE={index} but only {count} CUDA device(s) are visible'
    except Exception as exc:
        return False, f'CUDA initialization failed: {type(exc).__name__}: {exc}'
    return True, f'PyTorch {torch.__version__} CUDA {torch.version.cuda} on {cuda_device()}'


def ort_cuda_state():
    """(usable, reason) for the ONNX Runtime CUDA execution provider."""
    try:
        import onnxruntime as ort
    except Exception as exc:
        return False, f'onnxruntime import failed: {exc}'
    available = ort.get_available_providers()
    if 'CUDAExecutionProvider' not in available:
        return False, f'onnxruntime {ort.__version__} has no CUDAExecutionProvider (available: {available})'
    torch_ok, torch_reason = torch_cuda_state()
    if not torch_ok:
        return False, f'CUDAExecutionProvider is listed but no usable CUDA device: {torch_reason}'
    return True, f'onnxruntime {ort.__version__} CUDAExecutionProvider on {cuda_device()}'


def _cuda_state(runtime):
    if runtime == 'torch':
        return torch_cuda_state()
    if runtime == 'onnxruntime':
        return ort_cuda_state()
    return False, 'this model has no CUDA backend in Eyecept'


def select(model, *, runtime, local_backend, local_device, cuda_backend=None, override_reason=None):
    """Choose one model's backend under the current mode.

    runtime        'torch', 'onnxruntime' or None (the model has no CUDA backend).
    local_*        the backend the existing code uses today (kept unchanged in LOCAL mode).
    override_reason  an explicit operator setting that pins the local backend (e.g. EYECEPT_HAND_DEVICE=cpu).
    """
    mode = execution_mode()
    required = mode == 'NVIDIA_REQUIRED' and model in REQUIRED_MODELS
    no_cuda_limit = '' if runtime else 'No CUDA backend: runs on the CPU/local backend in every mode.'
    if mode == 'LOCAL':
        return Selection(model, local_backend, local_device, mode, 'LOCAL mode keeps the existing backend',
                         False, no_cuda_limit)
    if override_reason and not required:
        return Selection(model, local_backend, local_device, mode, f'{override_reason}; existing backend kept',
                         False, no_cuda_limit)
    ok, why = _cuda_state(runtime)
    if override_reason:
        ok, why = False, f'{override_reason} conflicts with NVIDIA_REQUIRED'
    if ok:
        backend = cuda_backend or ('PyTorch CUDA' if runtime == 'torch' else 'onnxruntime CUDAExecutionProvider')
        return Selection(model, backend, cuda_device(), mode, why, required)
    if required:
        message = (f'{LABELS.get(model, model)}: NVIDIA_REQUIRED but CUDA cannot be used — {why}. '
                   'The pipeline was not started; no CPU fallback is used.')
        record_failure(model, None, message)
        raise AcceleratorUnavailable(message)
    if runtime is None:
        return Selection(model, local_backend, local_device, mode, why, False, no_cuda_limit)
    return Selection(model, local_backend, local_device, mode, f'CUDA not used ({why}); existing local backend kept',
                     False)


def record(selection, *, camera=None, verified=None, evidence=''):
    """Register (and log) the backend actually in use for one model, per camera when relevant."""
    rec = _Record(selection.model, LABELS.get(selection.model, selection.model), selection.backend,
                  selection.device, selection.mode, selection.reason, selection.required, selection.limitation,
                  camera, verified, evidence)
    with _registry_lock:
        _registry[(selection.model, camera)] = rec
        stale = _registry.get((selection.model, None))
        if camera is not None and stale is not None and stale.backend == 'unknown':
            _registry.pop((selection.model, None))  # a failure-only entry, superseded by this successful start
    extra = f' limitation="{selection.limitation}"' if selection.limitation else ''
    print(f'[BACKEND] model={selection.model} camera={camera} mode={selection.mode} backend="{selection.backend}" '
          f'device={selection.device} required={selection.required} verified={verified} '
          f'reason="{selection.reason}"{extra}' + (f' evidence="{evidence}"' if evidence else ''), flush=True)
    return rec


def mark_verified(selection, camera=None, *, ok=True, evidence=''):
    with _registry_lock:
        rec = _registry.get((selection.model, camera))
        if rec is None:
            rec = _Record(selection.model, LABELS.get(selection.model, selection.model), selection.backend,
                          selection.device, selection.mode, selection.reason, selection.required,
                          selection.limitation, camera)
            _registry[(selection.model, camera)] = rec
        rec.verified, rec.evidence, rec.updated = ok, evidence, time.time()
    print(f'[BACKEND VERIFY] model={selection.model} camera={camera} device={selection.device} ok={ok} '
          f'evidence="{evidence}"', flush=True)


def record_failure(model, camera, message):
    with _registry_lock:
        rec = _registry.get((model, camera))
        if rec is None:
            rec = _Record(model, LABELS.get(model, model), 'unknown', 'unknown', execution_mode(), '', False,
                          camera=camera)
            _registry[(model, camera)] = rec
        rec.failure, rec.updated = message, time.time()
    print(f'[BACKEND FAILURE] model={model} camera={camera}: {message}', flush=True)


def snapshot():
    """Every recorded selection, for diagnostics and the website (JSON-safe)."""
    with _registry_lock:
        rows = [asdict(r) for r in _registry.values()]
    for row in rows:
        row['camera'] = None if row['camera'] is None else str(row['camera'])
    return sorted(rows, key=lambda r: (r['model'], r['camera'] or ''))


def forget_camera(camera):
    with _registry_lock:
        for key in [k for k in _registry if k[1] == camera]:
            _registry.pop(key, None)


def camera_failure(camera):
    """The most recent GPU failure affecting a camera's pipeline: its own models or a shared one (PINTO, OSNet)."""
    with _registry_lock:
        failures = [r for r in _registry.values() if r.camera in (camera, None) and r.failure]
    return max(failures, key=lambda r: r.updated).failure if failures else ''


@contextlib.contextmanager
def guard(selection, camera=None):
    """Turn an exception raised by CUDA inference into a reported AcceleratorFailure.

    CPU and OpenVINO inference errors pass through unchanged, so existing behaviour is untouched.
    """
    try:
        yield
    except AcceleratorFailure:
        raise
    except Exception as exc:
        if not selection.cuda:
            raise
        message = (f'{LABELS.get(selection.model, selection.model)} failed on {selection.device} '
                   f'({selection.backend}): {type(exc).__name__}: {exc}')
        record_failure(selection.model, camera, message)
        raise AcceleratorFailure(message + ' — the affected pipeline was stopped; no CPU fallback is used.') from exc


def configure_torch():
    """Apply the TF32 policy once when CUDA is in use (no effect on CPU-only builds)."""
    global _torch_configured
    if _torch_configured:
        return
    _torch_configured = True
    try:
        import torch
    except Exception:
        return
    if torch.version.cuda is None:
        return
    allowed = tf32_allowed()
    torch.backends.cuda.matmul.allow_tf32 = allowed
    torch.backends.cudnn.allow_tf32 = allowed


def verify_torch_module(selection, module, camera=None):
    """Check that a loaded PyTorch module's weights really live on the selected CUDA device."""
    if not selection.cuda:
        return True
    devices = {p.device.type for p in module.parameters()} | {b.device.type for b in module.buffers()}
    if devices != {'cuda'}:
        message = f'weights are on {sorted(devices)} instead of {selection.device}'
        mark_verified(selection, camera, ok=False, evidence=message)
        if selection.required:
            raise AcceleratorUnavailable(f'{LABELS.get(selection.model, selection.model)}: {message}')
        return False
    return True


def verify_torch_output(selection, tensor, camera=None, extra=''):
    """Record GPU execution evidence from an inference output tensor."""
    if not selection.cuda:
        return True
    ok = getattr(getattr(tensor, 'device', None), 'type', None) == 'cuda'
    evidence = f'inference output on {getattr(tensor, "device", "unknown")}' + (f'; {extra}' if extra else '')
    mark_verified(selection, camera, ok=ok, evidence=evidence)
    if not ok and selection.required:
        raise AcceleratorFailure(f'{LABELS.get(selection.model, selection.model)}: {evidence}')
    return ok


def _network_weight_devices(network):
    """Device types holding an Ultralytics network's weights.

    Ultralytics 8.4 keeps the PyTorch model in AutoBackend.backend, which is not an nn.Module, so
    AutoBackend.parameters() is empty; the wrapped model (AutoBackend.model, or its backend's model) is
    inspected instead. An empty result means no weights were found, which never counts as CUDA.
    """
    backend = getattr(network, 'backend', None)
    for candidate in (network, getattr(network, 'model', None), getattr(backend, 'model', None)):
        try:
            devices = sorted({p.device.type for p in candidate.parameters()})
        except Exception:
            continue
        if devices:
            return devices
    return []


def verify_ultralytics(selection, yolo, camera=None):
    """After the first real inference: the Ultralytics predictor and its weights must be on the CUDA device.

    Returns True once checked (the caller stops checking); raises when NVIDIA_REQUIRED is not met.
    """
    if not selection.cuda:
        return True
    predictor = getattr(yolo, 'predictor', None)
    weights = _network_weight_devices(getattr(predictor, 'model', None))
    predictor_device = str(getattr(predictor, 'device', 'unknown'))
    ok = weights == ['cuda'] and predictor_device.startswith('cuda')
    evidence = f'first frame inferred with predictor device {predictor_device}, weights on {weights or "unknown"}'
    mark_verified(selection, camera, ok=ok, evidence=evidence)
    if not ok and selection.required:
        message = f'{LABELS.get(selection.model, selection.model)}: {evidence}'
        record_failure(selection.model, camera, message)
        raise AcceleratorFailure(message + ' — the affected pipeline was stopped; no CPU fallback is used.')
    return True


def ort_node_placement(profile_path):
    """Summarize which execution provider ran each ONNX node, from an onnxruntime profile file."""
    with open(profile_path, encoding='utf-8') as f:
        events = json.load(f)
    per_provider = Counter()
    per_provider_us = Counter()
    heavy_on_cpu = Counter()
    other_on_cpu = Counter()
    for event in events:
        if event.get('cat') != 'Node' or not str(event.get('name', '')).endswith('_kernel_time'):
            continue
        args = event.get('args', {})
        provider = args.get('provider', 'unknown')
        op = args.get('op_name', 'unknown')
        per_provider[provider] += 1
        per_provider_us[provider] += int(event.get('dur', 0))
        if provider == 'CPUExecutionProvider':
            (heavy_on_cpu if op in HEAVY_ONNX_OPS else other_on_cpu)[op] += 1
    return {'nodes_per_provider': dict(per_provider), 'kernel_us_per_provider': dict(per_provider_us),
            'heavy_ops_on_cpu': dict(heavy_on_cpu), 'other_ops_on_cpu': dict(other_on_cpu)}


def assess_ort_placement(selection, placement, camera=None):
    """Decide whether a CUDA session really runs the model on the GPU; raise if required and it does not."""
    nodes = placement['nodes_per_provider']
    cuda_nodes = nodes.get('CUDAExecutionProvider', 0)
    cpu_nodes = nodes.get('CPUExecutionProvider', 0)
    heavy = placement['heavy_ops_on_cpu']
    times = placement.get('kernel_us_per_provider', {})
    cpu_share = times.get('CPUExecutionProvider', 0) / max(1, sum(times.values()))
    # Compute operators on the CPU, or a CPU majority of nodes, mean the model is not really on the GPU.
    ok = cuda_nodes > 0 and not heavy and cpu_nodes <= cuda_nodes
    evidence = (f'{cuda_nodes} node(s) ran on CUDAExecutionProvider, {cpu_nodes} on CPU, '
                f'{cpu_share:.1%} of kernel time on CPU '
                f'(expected small CPU ops: {placement["other_ops_on_cpu"] or "none"}; '
                f'compute ops on CPU: {heavy or "none"})')
    mark_verified(selection, camera, ok=ok, evidence=evidence)
    if not ok and selection.required:
        raise AcceleratorUnavailable(f'{LABELS.get(selection.model, selection.model)}: CUDA session does not run '
                                     f'the model on the GPU — {evidence}')
    return ok, evidence


def system_report():
    """Startup diagnostics: GPU, driver, memory and library versions (no model is loaded here)."""
    import platform
    report = {'execution_mode': execution_mode(), 'cuda_device_setting': os.getenv('EYECEPT_CUDA_DEVICE', '0'),
              'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'), 'tf32_allowed': tf32_allowed(),
              'platform': platform.platform(), 'python': platform.python_version()}
    try:
        import psutil
        vm = psutil.virtual_memory()
        report['system_ram_gb'] = {'total': round(vm.total / 2**30, 2), 'available': round(vm.available / 2**30, 2)}
    except Exception as exc:
        report['system_ram_gb'] = f'unavailable: {exc}'
    try:
        import torch
        report['torch'] = {'version': torch.__version__, 'cuda_build': torch.version.cuda,
                           'cudnn': torch.backends.cudnn.version() if torch.version.cuda else None}
        ok, why = torch_cuda_state()
        report['torch']['cuda_usable'], report['torch']['reason'] = ok, why
        if ok:
            index = int(cuda_device().split(':')[1])
            props = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            report['gpu'] = {'name': props.name, 'compute_capability': f'{props.major}.{props.minor}',
                             'memory_total_gb': round(total / 2**30, 2), 'memory_free_gb': round(free / 2**30, 2),
                             'arch_list': torch.cuda.get_arch_list()}
            cap = props.major * 10 + props.minor
            archs = torch.cuda.get_arch_list()
            sm = [int(a[3:]) for a in archs if a.startswith('sm_') and a[3:].isdigit()]
            ptx = [int(a[8:]) for a in archs if a.startswith('compute_') and a[8:].isdigit()]
            report['gpu']['architecture_supported_by_torch_build'] = cap in sm or any(p <= cap for p in ptx)
    except Exception as exc:
        report['torch'] = f'unavailable: {exc}'
    try:
        import onnxruntime as ort
        report['onnxruntime'] = {'version': ort.__version__, 'providers': ort.get_available_providers()}
    except Exception as exc:
        report['onnxruntime'] = f'unavailable: {exc}'
    try:
        import openvino as ov
        report['openvino'] = {'version': ov.__version__, 'devices': ov.Core().available_devices}
    except Exception as exc:
        report['openvino'] = f'unavailable: {exc}'
    report['nvidia_driver'] = nvidia_driver()
    return report


def nvidia_driver():
    """Driver version and GPUs from nvidia-smi, when present (the deployment needs driver >= 580 for CUDA 13)."""
    import shutil
    import subprocess
    exe = shutil.which('nvidia-smi')
    if not exe:
        return {'available': False, 'reason': 'nvidia-smi not found'}
    try:
        out = subprocess.run([exe, '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except Exception as exc:
        return {'available': False, 'reason': f'nvidia-smi failed: {exc}'}
    gpus = [dict(zip(('name', 'driver_version', 'memory_total'), [x.strip() for x in line.split(',')]))
            for line in out.strip().splitlines() if line.strip()]
    driver = gpus[0]['driver_version'] if gpus else ''
    try:
        major = int(driver.split('.')[0])
    except ValueError:
        major = None
    return {'available': True, 'gpus': gpus, 'driver_major': major,
            'meets_cuda13_minimum_580': None if major is None else major >= 580}
