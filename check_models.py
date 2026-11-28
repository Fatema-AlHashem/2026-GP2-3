"""Check that every model file Eyecept needs is present (run: python check_models.py)."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    "yolov8n.pt",
    "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
    "head_models/weights/agora_s_1280_e300_t40_lw010_best.pt",
    "hand_models/weights/yolov9_e_wholebody28_post_0100_1x3x480x640.onnx",
    "hand_landmarker.task",
    "pose_landmarker_lite.task",
    "face_landmarker.task",
    "behaviour_learning/models/rtmpose_m_body7_256x192.onnx",
    "converted_models/directmhp_s_openvino/model.xml",
    "converted_models/directmhp_s_openvino/model.bin",
]
SHA256 = {"hand_models/weights/yolov9_e_wholebody28_post_0100_1x3x480x640.onnx":
          "4f226c70b015caac7eb523d3076333dec9a07943c3229fadaa09fc35b5111651"}

bad = 0
for name in REQUIRED:
    path = ROOT / name
    if not path.is_file() or path.stat().st_size == 0:
        print(f"MISSING  {name}")
        bad += 1
        continue
    expected = SHA256.get(name)
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        print(f"CORRUPT  {name} (checksum differs - download it again)")
        bad += 1
        continue
    print(f"ok       {name}")
print("\nAll model files present." if not bad else f"\n{bad} problem(s). See README.md, section 'Model files'.")
sys.exit(1 if bad else 0)
