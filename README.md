# Eyecept

**Eyecept** is a web-based, AI-assisted video-surveillance system (graduation project). It analyses live cameras or uploaded MP4 videos, tracks and re-identifies each person, estimates head direction and hand activity, and raises graded alerts that security staff review in a browser.

| | |
|---|---|
| **GitHub repository** | <https://github.com/lanaabdullah1/2025-GP1-3> |
| **Hosted website** | <https://eyecept-gpu.tail042796.ts.net> |
| **Examiner credentials** | In the separate private submission file given to the university (not on GitHub) |

There are **two ways to evaluate Eyecept**. Examiners only need the first.

1. **Hosted website** (Section 2): nothing to install. Runs on an NVIDIA GPU server.
2. **Local installation** (Section 5): runs on your own Windows computer (slower, CPU).

---

## 1. Features and roles

- Person detection (YOLOv8n) with BoT-SORT tracking and Managed Re-ID (OSNet), so one person keeps one identity across occlusion and re-entry.
- Head orientation (DirectMHP-S) and hand detection (PINTO YOLOv9-E Wholebody28 ONNX, confidence 0.25) with head- and hand-to-person association.
- Behaviour layer: Cumulative Attention Duration (CAD), Distinct Appearance Episodes (DAE), verified departures and three threat levels (see 1.1), alerts with snapshot and H.264 clip, Security Analysis page.
- **Final Monitoring page:** one card per camera, each with its own live stream and its own MP4 analysis, so live cameras and uploaded videos are processed independently; compact identity strip under each video.
- **MP4 analysis:** upload a file, the region of interest (ROI) is applied automatically, progress is shown, the annotated MP4 can be saved and downloaded.
- **Camera sources:** IP cameras (host names, credentials and stream paths are detected when you register the camera), USB cameras and **browser USB webcams** (the browser of the person using the site streams its webcam to the server).
- Password-reset e-mails through a configurable transport: SMTP or an HTTPS e-mail API (Resend, Brevo, Mailjet, SMTP2GO, MailerSend, ...), with automatic fall-back between providers; optional Level 3 SMS through the Android SMS Gateway, sent in the background so cameras never wait (one message per officer and alert, retries, delivery state read back and shown to the operator as a short notice with the camera name).
- Evidence (snapshots, clips, uploads, backups) can be encrypted at rest with AES-256-GCM (`EYECEPT_MEDIA_ENCRYPTION`: required on the hosted server, automatic when a key exists locally).

### 1.1 Threat levels

| Level | Condition | Result |
|---|---|---|
| **Level 1 (Watch)** | Confirmed person with CAD ≥ 50 s **and** DAE ≥ 3 in that camera | Highlighted on the Monitoring page; no alert record, no SMS; Watch is shared with other cameras after identity verification |
| **Level 2 (Notify)** | Person under Watch with CAD ≥ 91 s in that camera | Medium alert with snapshot and clip; no SMS |
| **Level 3 (Alarm)** | A hand box at least 15 % inside the protected ROI (independent of Levels 1–2) | High alert with snapshot and clip; SMS to Field Security Officers for live cameras when SMS is enabled |

- **CAD** adds the time in which the head faces the ROI (entry ≤ 25°, kept while ≤ 35°; calibrated on the evaluation recordings, configurable with `EYECEPT_ATTENTION_ENTRY_DEG` / `EYECEPT_ATTENTION_EXIT_DEG`).
- **DAE** counts separate appearances of a confirmed person, independently of head direction and CAD. Another appearance needs a verified departure (two fresh frames plus scene evidence) and a return.
- A visit made before the identity was confirmed counts only with identity evidence.
- An MP4 analysed on the Monitoring page raises the same alerts, labelled `[MP4 replay at … s]`. It never sends a real SMS; with `EYECEPT_MP4_SMS_DEMO=1` the operator sees a simulated SMS notice instead.

| Role | Can do |
|---|---|
| **Admin** | Creates and manages Security Operator / Security Field users; manages cameras |
| **Security Operator** | Monitoring page (start/pause cameras, MP4 upload), alerts and analysis |
| **Security Field** | Field alerts page |

---

## 2. Hosted website (examiner testing)

**URL: <https://eyecept-gpu.tail042796.ts.net>**

- The server **must remain active for the whole examiner testing period**: `<TESTING_PERIOD_FROM> – <TESTING_PERIOD_TO>`. If the site does not load, contact `<TEAM_CONTACT>`.
- Use **Chrome or Edge**. Sign in with the credentials from the private submission file: pick a role on the first page, then enter e-mail and password.
- Do not install anything and do not use the local steps in Section 5 for the hosted site.

### 2.1 Test an uploaded MP4 (easiest, no hardware)
1. Sign in as **Security Operator** → **Monitoring**.
2. On a camera card press **MP4** and choose a short `.mp4` showing people (`samples/` in the repository, or the link in the private file).
3. Wait for processing; the tracked people, identities, head/hand overlays and alerts appear. Open **Alerts** to review the results.

### 2.2 Test a USB / laptop webcam (from the examiner's own computer)
1. Sign in as Operator/Admin → **Cameras → Add camera**, **Camera Type: USB Camera**.
2. Allow camera access when Chrome asks; choose the listed webcam, name it and save.
3. Go to **Monitoring** and press **Start** on it. Keep that tab open and in the foreground while testing.

### 2.3 Test an IP camera
1. **Cameras → Add camera**, **Camera Type: IP Camera**.
2. Enter the stream address, e.g. `http://<camera-address>:8080/video` or `rtsp://user:pass@<camera-address>:554/stream`. A short `host:port` address is accepted and common stream paths are tried. Credentials are hidden after saving.
3. **Monitoring → Start**.
4. The camera must be reachable **from the hosted server** (a public address). A camera on a home network (192.168.x.x) is not reachable from the hosted site; use the local installation on the same network for that.

---

## 3. Test accounts

Real credentials are not published here.

| Role | E-mail | Password |
|---|---|---|
| Admin | `<ADMIN_EMAIL>` | see private file |
| Security Operator | `<OPERATOR_EMAIL>` | see private file |
| Security Field | `<FIELD_EMAIL>` | see private file |

---

## 4. Local installation requirements

- Windows 10/11, **Python 3.12** (64-bit), about 5 GB free disk, 8 GB RAM (16 GB recommended). An NVIDIA GPU is optional.
- Internet access for the first install (about 3 GB of Python packages). A modern browser.
- **Git** to clone the repository.

### Model files
All model files are in the repository **except one**: the hand-detection model `yolov9_e_wholebody28_post_0100_1x3x480x640.onnx` (219 MB) is above GitHub's 100 MB file limit and is published as a **Release asset**.

1. Download it from `<RELEASE_ASSET_URL>` (repository → *Releases* → latest).
2. Save it as `hand_models/weights/yolov9_e_wholebody28_post_0100_1x3x480x640.onnx`.
3. Run `python check_models.py`; it must end with *All model files present* (it also verifies the file's checksum).

## 5. Run Eyecept locally (Windows)

> This starts a **separate local copy** at `http://127.0.0.1:5000`. It has its own database and accounts, unrelated to the hosted site.

```powershell
git clone https://github.com/lanaabdullah1/2025-GP1-3 eyecept
cd eyecept
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# (download the hand model, see "Model files" above)
python check_models.py
```

### Create the first Admin account (first run only)
A fresh database has no accounts. On the first start Eyecept creates the Admin from two environment variables; without them it stops with *"Set EYECEPT_BOOTSTRAP_EMAIL…"*.

- **E-mail format:** Eyecept only accepts addresses of the form `name.eyecept@gmail.com` (the part before `@` must end in `.eyecept`; domains gmail, outlook, hotmail or yahoo, `.com`/`.net`).
- **Password:** 8+ characters with a lower-case letter, an upper-case letter, a digit and one of `!@#$%^&*`.

```powershell
$env:EYECEPT_BOOTSTRAP_EMAIL = "examiner.eyecept@gmail.com"
$env:EYECEPT_BOOTSTRAP_PASSWORD = "ChooseA#Strong1Password"
python main.py
```

Open <http://127.0.0.1:5000>, choose **Admin** and sign in. The variables are only needed for this first start (ignored once an Admin exists).

### Start Eyecept afterwards
Double-click **`run_project.bat`** (or run `python main.py`). The launcher is portable: it uses `.venv` in the project folder if present, otherwise the Python 3.12 launcher (`py -3.12`), otherwise `python`; then it starts the server and opens the browser.

### Create the other users and a camera
- As Admin: **Users → Add user** to create a *Security Operator* and a *Security Field* user (Field users also need a phone number). E-mails must follow the `name.eyecept@gmail.com` format.
- **Cameras → Add camera** (IP Camera or USB Camera; for USB give the device index, `0` is the default webcam).
- Sign in as the Operator → **Monitoring**, then test an MP4 / webcam / IP camera as in Sections 2.1–2.3. Locally, an IP camera on your own Wi-Fi works directly. A sample video is provided in `samples/` (see below).

### Optional configuration
Create a file named `.env` in the project folder (never commit it). All settings are optional.

```
EMAIL_PROVIDERS=resend               # order of transports to try: resend, brevo, mailjet, smtp2go, mailersend, smtp, ...
RESEND_API_KEY=<key>                 # or BREVO_API_KEY / MAILJET_API_KEY + MAILJET_SECRET_KEY / ... (one per provider)
EMAIL_FROM=<verified sender address> # the sender verified with the provider
EMAIL_USER=<SMTP login>              # only for EMAIL_PROVIDERS=smtp
EMAIL_PASS=<SMTP password>
EMAIL_SMTP_HOST=<SMTP host>          # default smtp.gmail.com
EMAIL_SMTP_PORT=587,465              # fall-back ports
EYECEPT_SMS_ENABLED=1                # Level 3 SMS (default off)
EYECEPT_MP4_SMS_DEMO=1               # simulated SMS notice for Monitoring MP4 Level 3 alerts (no SMS is sent)
SMSGATE_URL=...  SMSGATE_USERNAME=...  SMSGATE_PASSWORD=...   # Android SMS Gateway: local server, Tailscale address or cloud API
EYECEPT_FIELD_INITIAL_PASSWORD=<initial password for Field users>
```
Without e-mail settings the system still works; only password-reset codes and e-mail alerts are unavailable.

### Sample video
`samples/<SAMPLE_FILE_NAME>.mp4` - `<SAMPLE_SOURCE_AND_LICENCE>`. Use it with the **MP4** button on the Monitoring page.

---

## 6. Linux GPU server (how the hosted site is deployed)

Not needed for examination. The `deploy/` folder holds the provider-independent NVIDIA deployment scripts and pinned Linux dependencies; the application source is the repository root itself. See `deploy/README.md` (install with `deploy/ops/install.sh`, create the first Admin with `deploy/ops/bootstrap.py`). The service runs under systemd with gunicorn and checks at start-up that the models run on the GPU.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| "Set EYECEPT_BOOTSTRAP_EMAIL…" on first start | Set the two bootstrap variables (Section 5) |
| `ModuleNotFoundError` | Activate `.venv` and rerun `pip install -r requirements.txt` |
| `check_models.py` reports MISSING | Download the hand model (Section 4); other files come with the repository |
| "Email must contain .eyecept" | Use an address like `name.eyecept@gmail.com` |
| Local analysis is slow | Normal on CPU; use a short video or the hosted site |
| Webcam shows nothing | Allow camera permission; keep the tab open; use HTTPS (hosted) or `127.0.0.1` (local) |
| IP camera does not start | Check the address, user, password and path in VLC/browser first |
| Hosted site unreachable | Server may be stopped; contact `<TEAM_CONTACT>` |

## 8. Project layout

```
main.py                  entry point (Flask, http://127.0.0.1:5000)
website/                 routes and HTML templates     model/   database and queries
camera.py, live_camera.py, browser_camera.py           analysis pipeline and camera sources
head_models/ hand_models/ converted_models/            AI models and weights (check_models.py verifies them)
samples/                 sample MP4 for testing
behaviour_learning/      behaviour and alert logic     deploy/   Linux GPU deployment scripts
DOC/, AUTHORS            project reports and team (from the earlier sprints)
```

Team: `<TEAM_MEMBERS>` · `<UNIVERSITY / DEPARTMENT / YEAR>`. Third-party models (Ultralytics YOLO, OSNet/torchreid, DirectMHP, PINTO WholeBody, MediaPipe) keep their own licences.

## Monitoring MP4 recordings

Uploading a video and drawing its protected area starts replay processing. Eyecept saves the displayed annotations to an H.264 MP4 using the source frame timestamps. A JSON Lines file stores one measurement record per processed frame. Stopping a replay finalizes the frames processed so far. The source upload stays separate. Each replay receives a unique run number.

- Annotated video: `debug_reports/annotated_videos/videos/new/` under the application directory.
- Per-frame measurements: `debug_reports/annotated_videos/metadata/new/`, with the same filename stem and a `.jsonl` extension.

On Windows edit `SAVE_PROCESSED_MP4` in `run_project.bat`. On Linux set `SAVE_PROCESSED_MP4=1` (enabled, the default) or `SAVE_PROCESSED_MP4=0` in the service environment. On a hosted installation set it in the service's environment file and restart the service when it is idle. This setting applies only to individual Monitoring MP4 uploads.

## Evaluation

The evaluation is reported in Chapter 5 of the project report. It covers person, hand and head detection; tracking and Managed Re-ID; association; end-to-end alert levels on recorded IP and USB videos; departure robustness; Level 1/2 activation; ROI representativeness; SMS and e-mail; evidence and security; user acceptance; and the non-functional requirements.

On the hosted NVIDIA RTX A6000 server:
- alerts appeared within 3 s of the Level 3 decision in 6 of 6 live trials (0.19–1.30 s);
- mean AI inference was 54–86 ms per frame with two live cameras;
- the dashboard was available 99.27 % of an 8-hour period.

The final release passed the project's automated test suite (630 passed, 34 skipped; the suite is part of the project submission files, not of this repository).
