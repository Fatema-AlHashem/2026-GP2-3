# Eyecept

*Graduation project - Group 3 · Information Technology Department, College of Computer and Information Sciences, King Saud University*

**Eyecept** is a web-based, AI-assisted video-surveillance system for museums and exhibitions. It watches live cameras or recorded videos, follows each person with a stable identity, estimates where they are looking and where their hands are, and raises graded alerts when someone shows suspicious behaviour around a protected display.

| | |
|---|---|
| **GitHub repository** | <https://github.com/lanaabdullah1/2025-GP1-3> |
| **Hosted website** | <https://eyecept-gpu.tail042796.ts.net> |
| **Test credentials** | Provided in the separate private submission file (not published on GitHub) |
| **Team** | Shahad Alotaibi, Lana AlHumaidan, Fatema AlHashem, Joud Aljamaan · Supervisor: Dr. Ameera Almasoud |

**How to evaluate:** use the **hosted website** (Section 4). Nothing needs to be installed. A **local installation** (Section 6) is provided as an alternative.

---

## 1. Main features

- **Person detection and tracking** with a stable identity (Person ID) for each person, kept through occlusion and when the person leaves and returns.
- **Head direction** and **hand detection**, each linked to the correct person.
- **Protected region (ROI):** the operator draws a rectangle around the protected display on each camera.
- **Three threat levels** (Section 3) with alert pop-ups, a saved snapshot and video clip, and optional SMS for Level 3.
- **Monitoring page:** one card per camera, each with its own live stream and its own MP4 analysis.
- **Camera sources:** IP cameras, USB cameras and, on the hosted website, the webcam of the administrator's computer.
- **Alerts** review with feedback, and a **Security Analysis** page with statistics by period and camera.
- **Accounts:** role-based access, password reset by e-mail code, and encryption of stored evidence.

## 2. Roles and permissions

| Role | Permissions |
|---|---|
| **Admin** | Adds, edits and deletes users and cameras; opens Security Analysis. |
| **Security Operator** | Monitoring (start/pause cameras, draw the ROI, analyse MP4 files), Alerts and Security Analysis. |
| **Security Field** | Field security officer: receives an SMS for Level 3 alarms. Does not sign in to the website. |

All signed-in users can update their profile and change their password.

## 3. Threat levels

| Level | Condition | Result |
|---|---|---|
| **Level 1 - Watch** | A confirmed person has at least **50 s** of attention toward the ROI **and** at least **3 occurrences** on that camera | Gold border around the person; no alert record and no SMS |
| **Level 2 - Notify** | A person on Watch reaches at least **91 s** of attention on that camera | Medium alert with pop-up, snapshot and clip; no SMS |
| **Level 3 - Alarm** | A detected hand is at least **15 %** inside the protected ROI (independent of Levels 1 and 2) | High alert with pop-up, snapshot and clip; SMS to Security Field users for live cameras when SMS is enabled |

- **Attention** is the total time the person's head is directed toward the ROI.
- An **occurrence** is a separate appearance of the confirmed person: the person must leave the camera view and come back.
- Level 3 raises one alarm per hand entry; a later entry raises a new alarm.
- MP4 analysis raises the same alerts, but never sends a real SMS.

---

## 4. Testing on the hosted website (recommended)

**URL: <https://eyecept-gpu.tail042796.ts.net>**

- Use **Google Chrome or Microsoft Edge** on a computer.
- The server is kept running during the examination period: **[TO COMPLETE: testing period, from - to]**. If the site does not load, contact **[TO COMPLETE: team contact]**.
- On the first page choose **Admin** or **Security Operator**, then sign in with the credentials from the private submission file.

### 4.1 Test with an MP4 video (easiest, no camera needed)
1. Sign in as **Security Operator** and open **Monitoring**.
2. On any camera card select **MP4** and choose an `.mp4` file showing people (for example the sample video, Section 7).
3. When the first frame appears, drag a rectangle over the protected display to draw the ROI. A small bar at the top of the video shows its position in pixels: drag again or select **Redraw** to adjust it, then select **Start**.
4. Watch the identities, head and hand overlays and the alert pop-ups. Select **Download MP4** to save the annotated result, and **Back to Live** to return to the camera.
5. Open **Alerts** to review the saved alerts with their snapshot and clip.

### 4.2 Test with a USB or built-in webcam
1. Sign in as **Admin** on the computer that has the webcam, open **Add Camera**, enter a name and set **Camera Type** to **USB Camera**.
2. Allow camera access when the browser asks, choose the webcam in the **Source** list and select **Add Camera**.
3. Log out and sign in as **Security Operator** in the **same browser**. Open **Monitoring**, press **Play** on the camera's card and drag the ROI over the live picture.
4. Keep the Eyecept page open and the computer awake while testing.

### 4.3 Test with an IP camera
1. Sign in as **Admin**, open **Add Camera**, enter a name and set **Camera Type** to **IP Camera**.
2. Enter the stream address in **Source**, for example `http://<camera-address>:8080/video` or `rtsp://<user>:<password>@<camera-address>:554/stream`. A short `address:port` is also accepted; common stream paths are tried automatically.
3. Sign in as **Security Operator**, open **Monitoring**, press **Play** and draw the ROI.

The camera must be reachable **from the hosted server**: a public address, or a Tailscale address on the Eyecept network (ask the team for an invitation). A camera on a home network address (for example `192.168.x.x`) cannot be reached by the hosted server; test it with a local installation on the same network instead.

## 5. Test accounts

The real credentials are given in the **private submission file** and are not published here.

| Role | E-mail | Password |
|---|---|---|
| Admin | **[TO COMPLETE: in private file]** | In private file |
| Security Operator | **[TO COMPLETE: in private file]** | In private file |

Security Field users do not sign in; they only receive Level 3 SMS messages.

---

## 6. Local installation (alternative)

The local copy runs at `http://127.0.0.1:5000` with its own database and accounts, separate from the hosted website. Analysis is slower on a computer without an NVIDIA GPU.

### 6.1 Requirements
- Windows 10 or 11, **Python 3.12 (64-bit)**, **Git**, Chrome or Edge.
- About 5 GB of free disk space and 8 GB RAM (16 GB recommended). An NVIDIA GPU is optional.
- Internet access for the first installation (about 3 GB of Python packages, listed in `requirements.txt`).

### 6.2 Install
```powershell
git clone -b final-submission https://github.com/lanaabdullah1/2025-GP1-3 eyecept
cd eyecept
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 6.3 Download the hand-detection model
All model files are included in the repository except one, which is larger than GitHub's 100 MB file limit:

1. Download `yolov9_e_wholebody28_post_0100_1x3x480x640.onnx` (219 MB) from the repository's Release **[hand-model-v1](https://github.com/lanaabdullah1/2025-GP1-3/releases/tag/hand-model-v1)** (direct link: <https://github.com/lanaabdullah1/2025-GP1-3/releases/download/hand-model-v1/yolov9_e_wholebody28_post_0100_1x3x480x640.onnx>).
2. Save it as `hand_models/weights/yolov9_e_wholebody28_post_0100_1x3x480x640.onnx` (create the folders if needed).
3. Run `python check_models.py`. It must end with **All model files present.** (it also checks the file's checksum).

### 6.4 Create the first Admin account (first time only)
A new installation has no accounts. Create the Admin once:

```powershell
$env:EYECEPT_BOOTSTRAP_EMAIL = "examiner.eyecept@gmail.com"
$env:EYECEPT_BOOTSTRAP_PASSWORD = "ChooseA#Strong1Password"
python -m model.models
```

It prints `DB Ready`. Choose your own values:
- **E-mail:** must have the form `name.eyecept@gmail.com` (the part before `@` ends in `.eyecept`; domain gmail, outlook, hotmail or yahoo, ending in `.com` or `.net`).
- **Password:** 8 or more characters with an upper-case letter, a lower-case letter, a digit and one of `!@#$%^&*`.

### 6.5 Run Eyecept
Double-click **`run_project.bat`** (or run `python main.py`), then open <http://127.0.0.1:5000>. Choose **Admin** and sign in.

### 6.6 Set up users and a camera
1. As Admin, open **Add User** and create a **Security Operator** (and, if you want SMS, a **Security Field** user with a phone number).
2. Open **Add Camera**: an **IP Camera** with its stream address, or a **USB Camera** with its device index (`0` is the default webcam).
3. Sign in as the Security Operator, open **Monitoring** and test an MP4, webcam or IP camera as in Section 4. Locally, an IP camera on the same Wi-Fi network works directly.

### 6.7 Configuration
No configuration is needed to run and test Eyecept. Optional settings go in a file named `.env` in the project folder (never commit it):

```
EMAIL_PROVIDERS=smtp            # or an e-mail API: resend, brevo, mailjet, ...
EMAIL_USER=<SMTP login>
EMAIL_PASS=<SMTP password>
EMAIL_SMTP_HOST=<SMTP host>     # default smtp.gmail.com
EYECEPT_SMS_ENABLED=1           # Level 3 SMS (off by default)
SMSGATE_URL=<Android SMS Gateway URL>
SMSGATE_USERNAME=<user>
SMSGATE_PASSWORD=<password>
```

Without e-mail settings everything works except password-reset codes. Without SMS settings Level 3 alarms are still shown and saved, but no SMS is sent. `run_project.bat` always starts with SMS off; to use SMS, start Eyecept with `python main.py`.

## 7. Sample testing video

**[TO COMPLETE: sample video file name, download location and source/licence]**. Use it with the **MP4** button on the Monitoring page (Section 4.1).

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| Hosted website does not load | The server may be stopped; contact the team (Section 4). |
| Wrong e-mail or password | Choose the correct role on the first page and check the credentials in the private file. |
| Webcam does not start or shows Offline | Allow camera permission, use Chrome or Edge, keep the Eyecept page open and the computer awake. |
| IP camera shows Offline | Check the address, user name, password and path (for example in VLC); for the hosted site the camera must be reachable from the server (Section 4.3). |
| MP4 processing does not start | Draw the ROI on the first frame, select **Start**, and wait for the upload to finish; use an H.264 `.mp4` file. |
| `ModuleNotFoundError` (local) | Activate `.venv` and run `pip install -r requirements.txt` again. |
| `check_models.py` reports MISSING (local) | Download the hand-detection model (Section 6.3). |
| No account to sign in with (local) | Create the first Admin (Section 6.4). |
| "Email must contain .eyecept" | Use an address such as `name.eyecept@gmail.com`. |
| Local analysis is slow | Normal without an NVIDIA GPU; use a short video or the hosted website. |

---

Third-party models (Ultralytics YOLO, OSNet/torchreid, DirectMHP, PINTO WholeBody, MediaPipe) keep their own licences.
