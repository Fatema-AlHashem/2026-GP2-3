"""Create the root-only service environment once. Never overwrite a signing key.

Every machine-, provider- and GPU-specific value is a setting here; nothing in the application code
changes when the deployment moves to another NVIDIA host. Example (paid NVIDIA instance):

  EYECEPT_HOME=/srv/eyecept venv/bin/python ops/configure.py --origin https://eyecept.example.org \
      --camera http://10.77.0.21:8080/video
"""
import argparse
import ipaddress
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
MODES = ("NVIDIA_REQUIRED", "AUTO", "LOCAL")


def main():
    home = Path(os.environ.get("EYECEPT_HOME", "/srv/eyecept"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", required=True, help="Exact https:// hostname, optionally with port")
    parser.add_argument("--camera", action="append", default=[], help="Approved numeric VPN camera stream URL (repeatable)")
    parser.add_argument("--execution-mode", choices=MODES, default="NVIDIA_REQUIRED",
                        help="NVIDIA_REQUIRED (default for paid GPU hosting) never runs the main models on CPU")
    parser.add_argument("--cuda-device", type=int, default=0, help="CUDA device index among the visible GPUs")
    parser.add_argument("--openvino-head-device", choices=("CPU", "GPU"), default="CPU",
                        help="DirectMHP OpenVINO device, used only when CUDA is not used (AUTO/LOCAL)")
    parser.add_argument("--lock-final-configuration", action="store_true",
                        help="Accept only PINTO 0.25 + Managed ReID (hides the experimental options)")
    parser.add_argument("--bind", default="unix:/run/eyecept/http.sock",
                        help="Gunicorn bind address behind the TLS proxy, e.g. 127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=home / "config" / "eyecept.env")
    args = parser.parse_args()
    origin = urlsplit(args.origin)
    if (origin.scheme != "https" or not origin.hostname or origin.path or origin.query or origin.fragment
            or origin.username is not None or origin.password is not None or not origin.hostname.isascii()):
        parser.error("Supply an exact HTTPS origin without a path or credentials")
    _ = origin.port  # validate an optional port
    if args.cuda_device < 0:
        parser.error("--cuda-device must be 0 or greater")
    # Permit only literal characters that have the same meaning in an EnvironmentFile and a shell.
    for value in [args.origin, args.bind, str(home), *args.camera]:
        if any(c.isspace() or c in "\\'\"$`;,\x00" for c in value):
            parser.error("Unsupported environment file character in the origin, bind, home or camera URL")
    from live_camera import private_camera_address
    for url in args.camera:
        spec = urlsplit(url)
        # Private LAN addresses, or Tailscale's 100.64.0.0/10 tailnet addresses (stable across Wi-Fi networks).
        if not spec.hostname or not private_camera_address(ipaddress.ip_address(spec.hostname)):
            parser.error("Use an assigned private venue/VPN or Tailscale address")
    os.environ.update(EYECEPT_ENV="production", EYECEPT_ALLOWED_CAMERA_URLS=",".join(args.camera))
    from live_camera import live_source
    for url in args.camera:
        if live_source(url, "ip") != url:
            parser.error("Supply the complete approved camera stream URL")
    settings = dict(EYECEPT_ENV="production", EYECEPT_PUBLIC_ORIGIN=args.origin,
                    EYECEPT_SECRET_KEY=secrets.token_urlsafe(48), EYECEPT_ALLOWED_CAMERA_URLS=",".join(args.camera),
                    EYECEPT_DATABASE_PATH=str(home / "state" / "eyecept.db"),
                    EYECEPT_HEAD_CACHE=str(home / "cache" / "openvino"),
                    # Final configuration (defaults; the experimental options stay selectable unless locked).
                    HEAD_MODEL="directmhp", DIRECTMHP_CONF="0.40", EYECEPT_PIPELINE_MODE="pytorch_corrected",
                    EYECEPT_PERSON_CONFIDENCE="0.25", EYECEPT_DEFAULT_HAND_MODEL="pinto_wb28_conf025",
                    EYECEPT_DEFAULT_REID_MODE="managed",
                    EYECEPT_LOCK_FINAL_CONFIGURATION="1" if args.lock_final_configuration else "0",
                    # Model placement (see app/execution_backends.py).
                    EYECEPT_EXECUTION_MODE=args.execution_mode, EYECEPT_CUDA_DEVICE=str(args.cuda_device),
                    EYECEPT_CUDA_TF32="0", EYECEPT_DIRECTMHP_DEVICE=args.openvino_head_device,
                    EYECEPT_BIND=args.bind, EYECEPT_SMS_ENABLED="0")
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        for k, v in settings.items():
            print(f"{k}={v}", file=out)
    print(f"Environment created at {args.output}. Preserve the signing key across restarts.")


if __name__ == "__main__":
    main()
