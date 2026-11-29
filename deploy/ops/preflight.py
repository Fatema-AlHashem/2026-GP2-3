"""Probe the staged application and verify each selected model on its backend, without starting a camera.

Runs before the web worker starts (eyecept.service ExecStartPre / ops/start.sh). Every model of the final
configuration is loaded through the same code path the camera workers use and executes one artificial
image. With EYECEPT_EXECUTION_MODE=NVIDIA_REQUIRED the start is refused unless YOLOv8n, DirectMHP, PINTO
and OSNet each show GPU execution evidence; nothing silently runs on the CPU. The JSON report on stdout
(journal) lists the GPU, driver, memory, library versions and the backend actually used by every model.
"""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
APP = BASE / "app"
sys.path.insert(0, str(APP))


def main():
    os.chdir(APP)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import operating_profile as profile
    profile.validate_environment()
    if not profile.production():
        raise RuntimeError("Use the production profile")
    if os.getenv("EYECEPT_SMS_ENABLED", "0").lower() in ("1", "true", "yes", "on"):
        # Level 3 SMS: the Android SMS Gateway must be configured and reachable privately (HTTPS, or a Tailscale
        # address, whose traffic WireGuard encrypts). Nothing is sent here.
        from model.query import sms_gateway_settings
        sms_gateway_settings()
    elif os.getenv("EYECEPT_SMS_ENABLED", "0").lower() not in ("0", "false", "no", "off", ""):
        raise RuntimeError("EYECEPT_SMS_ENABLED must be 0 or 1")
    # Media encryption at rest: production refuses to start without a working media keyring, so evidence is
    # never written unencrypted. The keyring arrives as the systemd credential eyecept-media-keys.
    import media_crypto
    if media_crypto.policy() != "required":
        raise RuntimeError("Production requires EYECEPT_MEDIA_ENCRYPTION=required (or unset)")
    try:
        keyring = media_crypto.get_keyring(required=True)
        media_crypto.self_test(keyring)
    except media_crypto.MediaCryptoError as exc:
        raise RuntimeError(f"Media encryption key unavailable ({exc}). Install the keyring with "
                           "ops/media_keys.py server-install; see EYECEPT_ENCRYPTION_REPORT.md, Recovery") from None
    encryption = {"policy": "required", "active_key": keyring.active, "fingerprint": keyring.fingerprint(keyring.active),
                  "keys": len(keyring.keys), "source": keyring.source.split(":")[0]}
    # Validate the same origin and secret constraints as the web worker.
    from flask import Flask
    from website.browser_security import configure_sessions, protect_browser
    test_app = Flask(__name__)
    configure_sessions(test_app, "production", os.environ.get("EYECEPT_SECRET_KEY"))
    protect_browser(test_app, True, os.environ.get("EYECEPT_PUBLIC_ORIGIN"))
    assets = json.loads((BASE / "model-assets.json").read_text(encoding="utf-8"))
    for name, expected in assets.items():
        with (APP / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected["sha256"]:
                raise RuntimeError(f"Model/asset digest mismatch: {name}")
    from model import db
    if not Path(db.DB_PATH).is_file():
        raise RuntimeError("Initialize or restore the persistent database first")
    with closing(sqlite3.connect(Path(db.DB_PATH).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM users WHERE role='Admin' LIMIT 1").fetchone():
            raise RuntimeError("Initialize the administrator first")
    for directory in ["snapshots","clips","debug_reports","debug_uploads","debug_identity","head_dropout_tests"]:
        with tempfile.TemporaryFile(dir=APP / directory):
            pass
    from live_camera import live_source
    for source in filter(None, os.getenv("EYECEPT_ALLOWED_CAMERA_URLS", "").split(",")):
        live_source(source.strip(), "ip")  # policy check only

    import execution_backends as backends
    mode = backends.execution_mode()
    system = backends.system_report()
    if mode == "NVIDIA_REQUIRED" and system["nvidia_driver"].get("meets_cuda13_minimum_580") is False:
        raise RuntimeError(f"NVIDIA driver {system['nvidia_driver']['gpus'][0]['driver_version']} is older than 580, "
                           "which the pinned CUDA 13.0 PyTorch / onnxruntime-gpu builds need")
    import av
    import numpy as np
    import torch
    import mediapipe as mp
    from ultralytics import YOLO
    from hand_detectors import load_pinto, release_pinto
    from head_models.directmhp_head import DirectMHPHead
    import onnxruntime as ort
    backends.configure_torch()
    image = np.zeros((360, 480, 3), dtype=np.uint8)
    # PINTO: the shared session; outside LOCAL mode a CUDA session's node placement is verified.
    pinto = load_pinto()
    pinto.detect(image)
    hands = pinto.backend()
    release_pinto(pinto)
    # YOLOv8n person detector, on the device the camera worker selects.
    person_sel = backends.select("person_yolov8n", runtime="torch", local_backend="PyTorch",
                                 local_device="cuda:0" if torch.cuda.is_available() else "cpu")
    backends.record(person_sel, camera="preflight")
    person = YOLO(str(APP / "yolov8n.pt"))
    person.predict(image, imgsz=640, conf=profile.PERSON_CONF, classes=[0], device=person_sel.device, half=False,
                   verbose=False)
    backends.verify_ultralytics(person_sel, person, "preflight")
    # DirectMHP: original checkpoint on CUDA, or the OpenVINO IR (warm-up proves GPU execution on CUDA).
    head = DirectMHPHead(camera="preflight")
    head.predict(image)
    head_backend = head.backend
    head.close()
    # OSNet loads (and on CUDA verifies itself) during the worker's own camera-module import.
    import camera
    camera.reid_extractor([np.zeros((256, 128, 3), dtype=np.uint8)])
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_path=str(APP / "pose_landmarker_lite.task")))
    with mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose:
        pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
    ort.InferenceSession(str(APP / "behaviour_learning/models/rtmpose_m_body7_256x192.onnx"),
                         providers=["CPUExecutionProvider"])
    av.Codec("libx264", "w")
    models = backends.snapshot()
    unverified = [r for r in models if r["model"] in backends.REQUIRED_MODELS
                  and not (r["device"].startswith("cuda") and r["verified"] is True)]
    if mode == "NVIDIA_REQUIRED" and unverified:
        raise RuntimeError("NVIDIA_REQUIRED: no GPU execution evidence for "
                           + ", ".join(f"{r['model']} ({r['backend']} on {r['device']}: {r['evidence'] or r['failure']})"
                                       for r in unverified))
    vram = None
    if torch.cuda.is_available() and torch.version.cuda:
        index = int(backends.cuda_device().split(":")[1])
        free, total = torch.cuda.mem_get_info(index)
        vram = {"allocated_mb": round(torch.cuda.memory_allocated(index) / 2**20, 1),
                "reserved_mb": round(torch.cuda.memory_reserved(index) / 2**20, 1),
                "device_used_mb": round((total - free) / 2**20, 1), "device_total_mb": round(total / 2**20, 1)}
    print(json.dumps({"status": "preflight passed", "execution_mode": mode, "system": system,
                      "models": [{k: r[k] for k in ("model", "backend", "device", "required", "verified", "evidence",
                                                      "reason", "limitation")} for r in models],
                      "head": head_backend, "hands": hands, "vram_after_warmup": vram,
                      "pose": "loaded (CPU)", "behaviour_pose": "RTMPose on CPU (advisory layer)",
                      "encoder": "libx264", "media_encryption": encryption, "cameras_started": 0}, default=str))


if __name__ == "__main__":
    main()
