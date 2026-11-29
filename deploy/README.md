# Eyecept — NVIDIA GPU deployment package (provider-independent)

This package runs the existing Eyecept application on a rented Linux NVIDIA GPU host. Nothing in the
application is tied to a hosting company, a GPU model, an IP address or a machine path: those are settings.

**Status:** verified on a real NVIDIA GPU on 2026-11-26 (RTX A6000, Ubuntu 24.04, driver 580.178.04, CUDA 13.0):
all four models run on CUDA with execution evidence, model and pipeline parity against the laptop reference pass,
and the live-equivalent replay ran with 1, 2 and 4 cameras. Two GPU-only defects found there are fixed in this
package (Ultralytics 8.4 weight-device check; onnxruntime CUDA runs kept on one long-lived thread, because a
camera thread ending while others run corrupted the CUDA context). Still run `bench/gpu_check.py` first on every
new instance (section 7).

The package is built from the integrated project of 2026-11-25:
- **behaviour fixes:** F1 history preservation with a pending pool; F2 display; F3 two-frame departure
  default, with time and frame options; F4 behaviour event log `debug_reports/behaviour_events_cam*.jsonl`;
  F7 individual departures;
- live-equivalent MP4 replay and the camera-lifecycle fixes;
- the NVIDIA execution modes.

F5 (asynchronous OSNet) and F6 (Re-ID timing) are deliberately not included; they wait for the GPU
measurements.

## 1. Final configuration (defaults)

| Component | Model / setting | NVIDIA backend | CPU work that stays on the CPU (intentional) |
|---|---|---|---|
| Person detector | YOLOv8n `yolov8n.pt`, imgsz 640, conf 0.25, corrected PyTorch pipeline | PyTorch CUDA (Ultralytics) | letterbox, NMS bookkeeping, result conversion |
| Tracking | BoT-SORT (`botsort_eyecept.yaml`) | — (CPU by design) | Kalman filter and association |
| ReID | Managed ReID with OSNet x1.0 (MSMT17 weights) | PyTorch CUDA for OSNet embeddings | crop resize/normalize (PIL), similarity, every Managed ReID decision |
| Head orientation | DirectMHP-S, **original checkpoint** `agora_s_1280_e300_t40_lw010_best.pt`, conf 0.40 | PyTorch CUDA (no conversion) | letterbox, upstream NMS, angle decoding |
| Hands | PINTO YOLOv9-E WholeBody28 ONNX, conf 0.25 | onnxruntime `CUDAExecutionProvider` | padding to 4:3, box mapping, hand merge; small ONNX bookkeeping ops (listed by the GPU check) |
| Pose (advisory behaviour layer) | RTMPose ONNX | CPU (unchanged) | — |

Weights, thresholds, pre/post-processing, tracking, ownership association, identity management, attention,
occurrences, threat levels and alerts are identical in every mode. Experimental dropdown options remain
available; the final configuration is preselected. `EYECEPT_LOCK_FINAL_CONFIGURATION=1` hides the others.

## 2. Execution modes (one setting, per-model decisions)

`EYECEPT_EXECUTION_MODE` (decided in `app/execution_backends.py`; each model module only asks it):

* `NVIDIA_REQUIRED` — default written by `ops/configure.py` for paid GPU hosting. YOLOv8n, DirectMHP, PINTO and
  OSNet must run on CUDA and must show **execution evidence** (weights and outputs on the GPU; PINTO's ONNX node
  placement from a profiled warm-up run). If a model cannot initialize or execute on CUDA, its pipeline does not
  start (or stops) with the cause shown in the journal, in `/api/execution_backends` and on the Monitoring page
  ("AI PIPELINE STOPPED"). Nothing falls back to the CPU. Experimental options without a CUDA backend
  (MediaPipe) still run, on the CPU, and are reported with that limitation.
* `AUTO` — per model: CUDA when available and supported by that model; otherwise the model's existing local
  backend (DirectMHP: OpenVINO GPU if present, else OpenVINO CPU; others: CPU). Every decision and its reason is
  reported.
* `LOCAL` — the laptop's existing behaviour, unchanged (DirectMHP OpenVINO Intel GPU; PINTO, OSNet, YOLO on CPU).

Other placement settings: `EYECEPT_CUDA_DEVICE` (index among visible GPUs, default 0; or choose the GPU with
`CUDA_VISIBLE_DEVICES`), `EYECEPT_CUDA_TF32` (default 0 = FP32 maths, matching the validated results),
`EYECEPT_DIRECTMHP_DEVICE` (OpenVINO device when CUDA is not used), `EYECEPT_HAND_DEVICE=cpu` (forces PINTO onto
the CPU; refused under `NVIDIA_REQUIRED`).

## 3. Requirements

* Linux x86-64 with Python 3.12 (`python3.12`, `python3.12-venv`), root access, outbound HTTPS to pypi.org and
  download.pytorch.org during installation.
* GL runtime libraries, even on a headless server: MediaPipe loads `libEGL.so.1` at start
  (Ubuntu: `apt-get install libegl1 libgles2 libgl1`). Without them the pose step fails.
* The `ffmpeg` program with libx264 (Ubuntu: `apt-get install ffmpeg`): live alert clips are written as browser-playable
  H.264 through it. Without it, clips fall back to an encoder browsers cannot play, and clip preparation reports an error.
* NVIDIA GPU with compute capability 7.5 or newer (Turing and later) and **driver 580 or newer**. The pinned
  wheels bring their own CUDA 13.0 runtime and cuDNN 9; no CUDA toolkit is installed on the host.
  `bench/gpu_check.py` reports whether the PyTorch build contains kernels for the GPU found.
* Pinned software (`deps/linux-cp312.lock`, hash-checked): torch 2.10.0+cu130, torchvision 0.25.0+cu130,
  onnxruntime-gpu 1.31.0 (CUDA 13.0 / cuDNN 9 build, compatible with PyTorch's CUDA 13 libraries; never install
  the CPU `onnxruntime` package beside it), nvidia-cudnn-cu13 9.15, ultralytics 8.4.47, pi-torchreid 1.4.0,
  openvino 2026.4.1 (OpenVINO fallback only), setuptools 80.9 (keeps `pkg_resources`, used by upstream DirectMHP).
* Disk on the persistent volume: about 0.4 GB application and weights, several GB for the virtual environment
  with the CUDA libraries, the same again for the download cache, plus recordings and evidence. Not yet measured
  on Linux; leave generous headroom (30 GB or more).
* GPU memory, system RAM and CPU needs are **not yet measured**: the first benchmark records them (section 8).

## 4. Layout and persistence

Everything lives under `EYECEPT_HOME` (default `/srv/eyecept`):

| Path | Contents | Keep between sessions |
|---|---|---|
| `app/` | application code and model weights (hash-checked) | yes |
| `venv/` | Python 3.12 virtual environment with the CUDA wheels | yes (avoids reinstalling) |
| `cache/pip` | downloaded wheels (a rebuilt venv does not download again) | yes |
| `cache/openvino`, `cache/yolo`, `cache/mpl` | model/compiler caches | yes |
| `config/eyecept.env` | private settings incl. the signing key (root-only, 0600) | yes |
| `state/eyecept.db` | database (accounts, cameras, alerts) | yes |
| `app/snapshots`, `app/clips`, `app/debug_reports`, `app/debug_uploads`, … | evidence, recordings, reports | yes |
| `/etc/systemd/system/eyecept.service` | unit (VMs only), regenerated by `ops/install.sh` | re-created |

**Put `EYECEPT_HOME` on storage that survives stopping the GPU instance.** On VM-style hosts the boot disk
normally persists while the instance is stopped (storage is usually still billed); on container-style hosts
only an attached persistent/network volume does — set `EYECEPT_HOME` to a directory on that volume.
*Stopping* the instance pauses GPU billing and keeps the volume; *deleting/terminating* the instance or the
volume deletes the installation and the data. Check your provider's rules before relying on either.
This is deployment persistence only; monitoring identities, attention and threat state are not preserved
across process restarts (each process starts with empty AI state, as before).

If the container image changes between sessions and `venv/` no longer starts, rerun `ops/install.sh`: it
rebuilds the environment from `cache/pip` without downloading again and keeps `config/` and `state/`.

## 5. Install

```bash
sha256sum -c eyecept-linux-x86_64.tar.gz.sha256          # beside the archive, before extracting
tar -xzf eyecept-linux-x86_64.tar.gz && cd eyecept-stage
sudo EYECEPT_HOME=/srv/eyecept bash ops/install.sh       # VM with systemd
sudo EYECEPT_HOME=/path/on/persistent/volume bash ops/install.sh --no-systemd   # host without systemd
```

## 6. Configure, initialize, start

```bash
H=/srv/eyecept    # your EYECEPT_HOME
sudo EYECEPT_HOME=$H $H/venv/bin/python $H/ops/configure.py --origin https://<your-host-name> \
     [--camera http://<private-vpn-ip>:<port>/<path>] [--execution-mode NVIDIA_REQUIRED|AUTO|LOCAL] \
     [--cuda-device 0] [--bind unix:/run/eyecept/http.sock] [--lock-final-configuration]
sudo -u eyecept EYECEPT_DATABASE_PATH=$H/state/eyecept.db $H/venv/bin/python $H/ops/bootstrap.py   # first time only (or restore a backup)
sudo systemctl enable --now eyecept       # VM with systemd
sudo $H/ops/start.sh                      # host without systemd (foreground; use tmux/screen or the host's start command)
```

`ops/preflight.py` runs before every start: it checks asset hashes, the database, writable folders and loads
every final-configuration model on its selected backend. In `NVIDIA_REQUIRED` it refuses to start unless all
four major models show GPU execution, and it prints a JSON report (GPU, driver, VRAM, RAM, PyTorch/CUDA/cuDNN,
onnxruntime providers, per-model backend and evidence) to the journal (`journalctl -u eyecept`).

Network: by default gunicorn listens on a private Unix socket behind the TLS reverse proxy
(`ops/nginx.conf.example`). `--bind 127.0.0.1:8000` suits a host whose own TLS proxy or an SSH/WireGuard tunnel
connects locally. Never expose the application port without TLS. Venue cameras are reached over the VPN
(`ops/wireguard-*.conf.example`); only private camera addresses are accepted.

## 7. GPU verification (first thing on a new instance)

```bash
$H/venv/bin/python $H/bench/gpu_check.py --output ~/gpu_check.json
```

While the site runs, a signed-in administrator or operator can open `https://<host>/api/execution_backends`
(add `?system=1` for the GPU/driver/library report) to see the backend each loaded model actually uses.

`gpu_check.py` loads each model through the application's own code, verifies GPU execution, lists PINTO's ONNX
operators by provider (compute operators on the CPU = failure; small bookkeeping operators are listed as
expected), and repeats load → infer → release three times to show whether CUDA memory returns to its
baseline. Exit code 0 = all required models verified and no retained memory.

## 8. First benchmark (record, do not assume)

Uploading footage or person embeddings to a cloud host needs separate approval. The packaged references contain
no images and no embeddings:
- `reference-laptop-models.json` keeps only detections, head angles and pairwise ReID similarities;
- `reference-laptop-frames.json` keeps per-frame pipeline observations.

With approved, identical copies of the authorized public clips (`model_parity` verifies each clip's SHA-256):

```bash
cd $H/app
# model-level parity vs the laptop reference (detections, head angles, ReID threshold decisions, per-model ms)
../venv/bin/python ../bench/model_parity.py compare ../bench/reference-laptop-models.json --output ~/parity.json CLIPS...
# pipeline-level parity (same frames, every frame): ownership, identity states, ROI states, alert levels
../venv/bin/python ../bench/frames.py CLIP_A CLIP_B --frames 32 --output ~/frames_gpu.json
../venv/bin/python ../bench/compare.py ../bench/reference-laptop-frames.json ~/frames_gpu.json
# live-equivalent MP4 throughput, single and multi-camera, with CPU/RAM/GPU/VRAM sampling
../venv/bin/python ../bench/replay_benchmark.py --output ~/one.json CLIP
../venv/bin/python ../bench/replay_benchmark.py --cameras 2 --output ~/two.json CLIP_A CLIP_B
../venv/bin/python ../bench/replay_benchmark.py --cameras 4 --output ~/four.json CLIPS...
```

Record per-model latency (`parity.json` timing, `gpu_check.json`), processing throughput and analysis FPS,
lag behind real time (end-to-end for MP4), CPU and GPU utilization, RAM and VRAM (`replay_benchmark`), for one
and several cameras. Live-camera latency needs a camera session, which needs separate approval.

## 9. Moving to another NVIDIA host or GPU

Application code does not change. Settings that may change:

| Item | Where |
|---|---|
| Install location / persistent volume | `EYECEPT_HOME` at install time |
| GPU choice on multi-GPU hosts | `CUDA_VISIBLE_DEVICES` or `EYECEPT_CUDA_DEVICE` in `config/eyecept.env` |
| NVIDIA driver | host image: driver ≥ 580 (else pick another image or a CUDA 12 lock, which needs a new lock file) |
| Server address / hostname / TLS certificate | `EYECEPT_PUBLIC_ORIGIN`, reverse proxy configuration |
| Application listening address | `EYECEPT_BIND` (`--bind`), `EYECEPT_FORWARDED_ALLOW_IPS` |
| Camera addresses (VPN) | `EYECEPT_ALLOWED_CAMERA_URLS` (`--camera`), WireGuard peers |
| Execution mode | `EYECEPT_EXECUTION_MODE` |

Move data with `ops/archive.py create > backup.tar.enc` on the old host (encrypted with the media keyring) and
`ops/archive.py restore NEWDIR < backup.tar.enc` on the new one, after installing the same keyring there
(`ops/media_keys.py server-install`). The keyring is never inside the archive.

## 9a. Media encryption at rest (required in production)

Evidence snapshots and clips, annotated recordings, uploaded replay videos, replay evidence, clip-conversion caches,
side-by-side results and database backups are stored encrypted (AES-256-GCM, pyca/cryptography; format and design
in `app/media_crypto.py` and `EYECEPT_ENCRYPTION_REPORT.md`). Authorized users see the original media through the
existing pages; decryption happens in memory on each authorized request.

The keyring is a systemd credential, never a file in the data, backup or Git tree:

```bash
# on a team laptop (Windows, DPAPI-protected escrow copy), then seal it on the server:
py -3.12 -I ops/media_keys.py generate --out D:/Eyecept_Keys/hosted-media-keys.dpapi
py -3.12 -I ops/media_keys.py push --keyring D:/Eyecept_Keys/hosted-media-keys.dpapi --ssh "ssh ubuntu@<host>"
# on the server (preflight refuses to start without it):
sudo /srv/eyecept/venv/bin/python /srv/eyecept/ops/media_keys.py server-status
```

`eyecept.service` loads it with `LoadCredentialEncrypted=eyecept-media-keys` from `/etc/credstore.encrypted`
(sealed with the systemd host key). `push --volatile` keeps it only in `/run/credstore.encrypted` (RAM): a stolen disk
image then holds no usable key, but the key must be pushed again after each reboot or restore. Existing unencrypted
media: `ops/encrypt_existing.py` (dry-run, encrypted backup, resumable migration, verification). Database backups:
`ops/secure_backup.py`. Print the recovery sheet once (`media_keys.py recovery-sheet`) and keep it in a password manager.

## 10. Adding another GPU vendor later (not implemented)

Backend choice is made only in `app/execution_backends.py` (`select`, the `*_state()` availability checks and
the verification helpers). A new vendor needs: an availability check there, a backend name in `select`, and per
model a runner — PyTorch models (YOLOv8n, OSNet, DirectMHP) through PyTorch's device for that vendor; PINTO
through the matching onnxruntime execution provider; plus a dependency lock for that platform. Detection,
association, ReID, attention, alerts and the website stay unchanged.

## 11. Troubleshooting

* `NVIDIA_REQUIRED but CUDA cannot be used — PyTorch … is a CPU-only build`: the CPU lock or wheel was installed.
* `… torch.cuda.is_available() is False`: driver missing/too old (< 580) or the GPU is not passed to the container.
* `PINTO could not initialize the CUDA execution provider`: onnxruntime-gpu could not load the CUDA 13/cuDNN 9
  libraries; check that only `onnxruntime-gpu` is installed and the driver is ≥ 580.
* `CUDA session does not run the model on the GPU — compute ops on CPU: …`: an operator fell back to the CPU;
  do not benchmark; report the listed operators.
* `AI PIPELINE STOPPED` on the Monitoring page: a GPU failure during processing; see the journal for the cause.
