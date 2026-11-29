# Eyecept: encryption at rest for surveillance media, backups and keys

Date: 2026-11-29. Release **v18** (package `e366ce35…`, installed manifest `44af4777…`, 245 files).

## 0. Status at a glance

| item | implemented | tested | deployed (hosted) | notes |
|---|---|---|---|---|
| Alert snapshots encrypted when written | yes | yes (unit, Linux, hosted runtime) | yes | same JPEG encoder as before; decrypts byte-identical |
| Alert clips encrypted when written | yes | yes | yes | on Linux the clip's plaintext stays in RAM (memfd) until it is encrypted |
| Clip conversion cache (`clips/.browser-clips`) | yes | yes | yes | derivatives are stored encrypted |
| Annotated recordings ("Download MP4"), uploaded replay videos, replay evidence, batch outputs, side-by-side results | yes | yes | yes | uploads are encrypted while they arrive |
| Authorized viewing (decrypt on request, byte ranges, no caching) | yes | yes (all three roles) | yes | verified through the installed code on the server; **not** in a browser on the hosted site (needs your login, see 13.4) |
| Unauthorized / tampered / unencrypted / wrong-key / no-key handling | yes | yes | yes | 403 / 422 / 409 / 503 with safe messages |
| Key management (systemd credential, DPAPI escrow, recovery sheet, rotation) | yes | yes | yes | rotation and re-wrap tested locally and on Linux, not run on the hosted server |
| Encrypted database backups and archive | yes | yes | yes | 33 encrypted backups on the server, 0 plaintext copies left |
| Migration of existing media | yes | yes | yes | laptop 1,671 files; server 20 + 385 + 13 files; all verified |
| Restart, reboot and key-loss recovery | — | yes (hosted) | — | reboot: automatic; key-loss drill: 37 s outage, restored from escrow |
| Recovery sheet in a password manager | prepared | — | — | **your step** (section 14.1) |
| Protection of the live SQLite database file | no | — | — | limitation (section 15) |

## 1. What already existed (review of earlier Claude and Codex work)

- `reports/Encryption-at-rest-recommendation-2026-11-26.md` (Claude): an inventory and a recommendation (LUKS2 vault plus `age`
  backups; key option "K3" pushed from a team device). **Nothing was implemented**; it awaited decisions. You later
  said you wanted automatic unlock without typing a passphrase.
- Codex, 2026-11-24 (`reports/Application-security-fixes-2026-11-24.md`): a one-off **Windows DPAPI-encrypted copy of the
  laptop database** as a rollback point. No application encryption.
- No earlier work on AES-256-GCM, snapshot/clip encryption or reversible face anonymization exists in the project,
  in the Claude sessions or in the Codex sessions (face anonymization appears only as a literature reference in the
  report). Nothing was duplicated.
- Existing protections kept: scrypt password hashes, hashed session tokens, keyed recovery codes, login and role
  checks on every evidence route (2026-11-26 route audit), service sandbox (`UMask=0077`, `ProtectSystem=strict`),
  TLS and WireGuard in transit.

## 2. Original risks (before v18)

| data | where | exposure before |
|---|---|---|
| alert snapshots (faces) | `app/snapshots/*.jpg` | plain JPEG; any copy of the folder, disk or backup showed them |
| alert clips | `app/clips/*.mp4` | plain MP4 |
| clip conversion cache | `app/clips/.browser-clips/` | plain MP4 derivatives |
| uploaded replay videos | `app/debug_uploads/`, batch `uploads/`, side-by-side temp folders | plain MP4 |
| annotated recordings, replay evidence, batch outputs | `app/debug_reports/…` | plain MP4/JPEG |
| evaluation outputs on the server | `cache/eval/**/replay_evidence` (385 files) | plain |
| database backups (users, phone numbers, alerts, audit) | `/srv/eyecept/backups/*.db` (31 copies) | plain SQLite |
| two early code tarballs that accidentally contained media | `/srv/eyecept/backups/code_v16_*192337Z`, `*192412Z` | plain |
| temporary plaintext | clip staging files beside the evidence; conversion staging | plain, on disk |
| Re-ID embeddings | memory only | not persisted (re-checked: no `np.save`, `pickle`, `torch.save` of embeddings) |

## 3. Threat model

Protected by v18:
1. **Copies of stored files**: someone obtains the media folders, a database backup, a migration backup, an archive,
   a copied laptop folder, or files pushed to GitHub by mistake. They get ciphertext only; the key is never in those
   places.
2. **Tampering and substitution**: a modified, truncated, extended, reordered, renamed or swapped evidence file
   fails authentication and is refused; an unencrypted file placed where encrypted evidence is expected is refused.
3. **Unauthenticated web access and URL guessing**: unchanged access control (login + role + record check); media
   folders are never served statically. Encryption adds nothing here, and nothing is claimed.
4. **Caches**: decrypted responses carry `Cache-Control: private, no-store` and `Pragma: no-cache`.

Not protected (stated plainly):
- **A compromised running server** (root, or code running as the `eyecept` service): the service must hold the key
  to show evidence, so such an attacker can decrypt. Access control, patching and least privilege remain the defence.
- **A complete image of the server disk** in the default mode: the sealed key and the systemd host key are both on
  that disk (Hyperstack offers no TPM, no KMS and does not document disk encryption). The optional volatile mode
  (section 8.3) closes this at the cost of pushing the key after every reboot.
- **The live database file** (`state/eyecept.db`): names, e-mails, phone numbers, alert metadata and the audit log
  stay unencrypted on disk (protected by 0700 permissions); its backups are encrypted.
- A user who is authorized to view evidence can still save what they are shown.

## 4. Approaches investigated

| approach | protects | cost / risk | decision |
|---|---|---|---|
| Full-image encryption (snapshots) | the whole frame, faces included | tiny files, ~0–2 ms | **chosen** |
| Full-video encryption (clips, recordings, uploads) | whole videos | needs byte-range decryption for seeking | **chosen**, segmented format (section 7) |
| AES-256-GCM authenticated encryption | confidentiality + integrity | standard, hardware-accelerated | **chosen** (pyca/cryptography) |
| Reversible face anonymization + encryption | faces only in the visible copy | needs a face detector on every saved frame; a missed face leaks; reconstruction must be pixel-exact; adds no protection for at-rest copies beyond full encryption | **rejected**: full-file encryption is strictly stronger for stolen copies, and operators must see faces anyway |
| Encrypted file storage (LUKS vault) | everything on the volume, including the live DB | with automatic unlock the key sits on the same disk, so a disk image is not protected either; needs a data move and changes boot | **not now**; app-level covers media and backups and also protects copies taken from a running system |
| Whole-database encryption (SQLCipher) | live DB | new native dependency; every `sqlite3.connect` across app, T2, tools and tests changes; breaks DB Browser use | **rejected** for this release |
| Field-level DB encryption (phone numbers, camera credentials) | those columns in a stolen DB | blind index for uniqueness; touches user management and the SMS recipient path you asked not to change | **not done**; documented as the next step |
| Encrypted backups | DB copies, archives, migration backups | small | **chosen** |
| External key management (cloud KMS / Tang) | key outside the VM | new paid account or an always-on device; a cloned VM can still ask for the key | **not needed now**; volatile mode gives the same "no key on disk" property for free |

## 5. Selected architecture and why

**Application-level AES-256-GCM encryption of every stored media file and every backup, envelope keys, keyring
held as a sealed systemd credential on the server and as a DPAPI file on the laptop.**

- It protects exactly what the requirement names, *copies* of files, database backups and backups in general,
  without changing what an authorized operator sees: decryption happens in memory on each authorized request.
- It does not touch detection, tracking, Re-ID, association, ROI, alert rules, SMS or the pages: only the points
  where bytes are written to or read from disk changed.
- Restarts, reboots and hibernation restores stay fully automatic, as you asked.
- It also gives evidence integrity (tamper detection), which disk encryption does not.

## 6. Data protected

| data | how | plaintext ever on disk? (hosted / laptop) |
|---|---|---|
| alert snapshots | `media_crypto.write_image` (same encoder as `cv2.imwrite`) | no / no |
| alert clips | FFmpeg → ScratchFile → encrypted on release | no (RAM memfd) / briefly in `%TEMP%` while recording |
| clip conversion cache | converted into a ScratchFile, then encrypted | no / briefly in `%TEMP%` |
| uploaded replay MP4s (single, batch, side-by-side) | encrypted as they stream in | no / no |
| replay input decoding | PyAV reads a decrypting file object | no copy |
| upload probe (OpenCV) | decrypted view in RAM | no / briefly in `%TEMP%` |
| annotated recordings, side-by-side result | assembled in a ScratchFile, encrypted on release | no / briefly in `%TEMP%` |
| replay evidence (snapshots, clips) | `write_image`, `SealedVideoWriter` (/dev/shm on Linux) | no / briefly in `%TEMP%` |
| batch ZIP download | built in a ScratchFile | no / `%TEMP%` during the download |
| DB backups | `ops/secure_backup.py` (SQLite backup into memory → encrypted) | no / no |
| whole-host archive | `ops/archive.py` (encrypted by default) | no |
| migration backups | `ops/encrypt_existing.py backup` | no |
| not encrypted (by design) | metadata JSONL/CSV, identity logs (track numbers only), T2 metric plots, the 7 public evaluation clips | — |

## 7. Algorithm and library

- **pyca/cryptography 50.0.2** (OpenSSL 4.0.3), `AESGCM`; pinned with SHA-256 hashes in `deploy/deps/linux-cp312.lock`
  and in `requirements.txt`. No custom cipher.
- **Envelope**: a fresh random 256-bit file key per file, wrapped with AES-256-GCM under the active master key.
  The wrap's associated data binds the header and the **file name**, so a file renamed onto, or copied over, other
  evidence fails authentication.
- **Payload**: the STREAM online-AEAD construction (Hoang, Reyhanitabar, Rogaway, Vizár, CRYPTO 2015; the construction
  used by age and by Tink's streaming AEAD): 64 KiB segments, nonce = 7-byte random prefix ‖ 4-byte segment counter
  ‖ last-segment flag. Each segment is authenticated before any of its bytes is released; seeking decrypts only the
  needed segments; truncation, extension and reordering fail.
- **Format** `EYECENC1`: 96-byte header (magic, key id, wrapped file key, nonce prefix, segment size), then segments.
  Overhead: 96 bytes + 16 bytes per 64 KiB (0.02 %). File names and extensions are unchanged, so every database
  reference stays valid; image viewers and players see unreadable data (`file` reports `data`).

## 8. Key management

### 8.1 Where keys live
| copy | location | protection |
|---|---|---|
| hosted, in use | `/etc/credstore.encrypted/eyecept-media-keys` | sealed by `systemd-creds` (AES-256-GCM, host key `/var/lib/systemd/credential.secret`, root-only); systemd decrypts it into a private RAM mount readable only by the service (`LoadCredentialEncrypted=eyecept-media-keys`) |
| hosted escrow | laptop `D:\Eyecept_Keys\hosted-media-keys.dpapi` | Windows DPAPI (this Windows account only); folder ACL owner + SYSTEM |
| laptop, in use | `%LOCALAPPDATA%\Eyecept\keys\media-keys.dpapi` | DPAPI; separate keyring from the hosted one |
| recovery | recovery sheet (text with checksum) | **you**: password manager, two people (section 14.1) |

Never: in the code, in Git, in `.env`, in the database, in media or database backups, in archives, in the package.
Hosted key `k20261129cc4808` (fingerprint `4402c27c035c8354`); laptop key `k20261129b7fa44` (fingerprint
`21a10c0dd0447f0e`). Fingerprints are HMAC values that reveal nothing about the keys.

### 8.2 Behaviour
- Production refuses to start without a working keyring (preflight self-test). The message is: *"Media encryption key
  unavailable (…). Install the keyring with ops/media_keys.py server-install; see EYECEPT_ENCRYPTION_REPORT.md,
  Recovery"*. Evidence is therefore never written unencrypted.
- If a key went missing at runtime, alerts and SMS still happen, the evidence file is not written (no plaintext
  fallback), and viewing returns HTTP 503 *"This evidence is encrypted and the decryption key is not available on the
  server. Contact your administrator."*
- The T2 diagnostic service gets the same credential (drop-in `eyecept-t2.service.d/media-keys.conf`).

### 8.3 Modes
- **Default (deployed): persistent sealed credential**: fully automatic after restarts, reboots and restores.
- **Volatile (optional, stronger)**: `media_keys.py push --volatile` stores it only in `/run/credstore.encrypted` (RAM)
  and deletes the disk copy. A stolen disk image then holds no usable key; after each reboot or restore someone must
  run the push command once before the site starts.

### 8.4 Rotation
`rotate` (new active key, old keys kept) → `push` → restart → `rewrap` (re-wraps the 48-byte file key in each header,
written as a new file and swapped atomically; media is not re-encrypted) → `retire` (refuses while any file still
uses the key) → `push` → restart.

## 9. Authorized decryption workflow

Browser → `/alerts/<id>/snapshot` or `/alerts/<id>/clip/media` → existing login, role and record checks
(`find_evidence`, Field users cannot see false positives) → `website/protected_media.send_media` opens the file;
for an encrypted file it authenticates every segment first (files up to 32 MB, which covers every alert clip), then
streams decrypted bytes with HTTP Range support (206), `Cache-Control: private, no-store`, `Pragma: no-cache`,
`nosniff` → the page shows the original image or video. Failures: 422 (integrity, written to the audit log as
`evidence_integrity_failure`), 409 (unencrypted file under the `required` policy), 503 (no key or wrong key). Nothing
decrypted is written to disk on the server.

## 10. Migration of existing data

Procedure (`ops/encrypt_existing.py`): inventory → dry run (nothing written) → **encrypted backup** of every file
with a SHA-256 manifest, re-read and compared with the originals → per file: encrypt to a temporary file (fsync) →
decrypt and compare → journal "pending" → atomic replace under the same name (timestamps and owner kept) → decrypt
and compare again → journal "done". Resumable (tested by interrupting after 2 files); files modified in the last
minutes are skipped.

| where | files | size | backup verified | encrypted | verified after | DB references |
|---|---|---|---|---|---|---|
| laptop: snapshots, clips, recordings, uploads, debug reports, Re-ID debug | 1,671 | 14.82 GB | 1,671 / 1,671 | 1,671 in 168 s | 1,671 / 1,671 | 556 snapshot and 556 clip references all resolve and authenticate |
| server: uploads, debug reports | 20 | 102 MB | 20 / 20 | 20 | 20 / 20 | hosted DB has no alert records yet |
| server: evaluation outputs (`cache/eval`) | 385 | 554 MB | 385 / 385 | 385 | 385 / 385 | — |
| server: derived evaluation inputs | 13 | 29 MB | 13 / 13 | 13 | 13 / 13 | — |

Also: 2 unencrypted laptop conversion caches were removed (regenerated encrypted on demand); 31 plaintext database
backups on the server were encrypted, a restore drill passed, the escrow copy decrypted one of them on the laptop
(in memory, identical SHA-256), and only then the 31 plaintext copies were removed (0 left, 33 encrypted); two early
code tarballs that contained media were encrypted and their plaintext removed. Originals remain recoverable from the
encrypted backups (section 14).

## 11. Security tests

Automated (`tests/test_media_encryption.py`, 22 tests): round trips at every segment boundary; random access;
tampering, truncation, extension, segment swap, rename and wrong key; policy defaults and missing key (no plaintext
written); DPAPI keyring files and recovery-sheet checksum; rotation, re-wrap and retire; snapshot not openable by
OpenCV and decrypting to the exact `cv2.imwrite` bytes; encrypted H.264 alert clip with no staging leftovers; legacy
clip conversion cached encrypted; uploads encrypted on arrival and decoded frame-identical; over-size upload leaves
nothing; routes for all three roles (original bytes, ranges, downloads, no-store, path tricks); tampered → 422 +
audit, no key / wrong key → 503, unencrypted substitute → 409; encrypted DB backup of a live WAL database through the
CLI; migration backup, interruption, resume, verify, restore; other folders; encrypted archive round trip.

| run | result |
|---|---|
| full suite, project copy (Windows) | **576 passed, 34 skipped, 0 failed** (baseline before v18: 554 passed) |
| full suite, deploy-stage copy (Windows) | **576 passed, 34 skipped, 0 failed** |
| encryption + related suites on the server (Linux, memfd paths) | 108 passed (earlier subset), final encryption file 22 / 22 |
| hosted runtime check (installed code, real sealed key, real media folders, synthetic data, RAM copy of the DB), before and after the reboot | all three roles: original snapshot and clip, 206 ranges, downloads, no-store; files `EYECENC1`, `file` = data, OpenCV/ffprobe cannot open them, no JPEG/`ftyp` markers in the ciphertext, mode 0600, no staging files, no `/dev/shm` leftovers; tampered 422 (+3 audit events), unencrypted 409, traversal 404, wrong key 503, no key 503, real key again 200 |
| migrated hosted files through the installed code | encrypted upload decodes to 60/60 frames identical to the original; probe identical; 3 annotated recordings downloaded byte-identical (SHA-256), ranges OK, anonymous 403 |
| public probes without a session (through the public Funnel address) | evidence routes 403 JSON, raw folder paths 404, traversal 400; no media bytes returned |
| laptop authorized viewing of the real migrated evidence (real routes, DB copy) | 556 / 556 snapshots byte-identical to the originals; 40 / 40 sampled clips playable (H.264) with correct ranges; conversion cache encrypted |
| keys in Git | working tree and new commit scanned: no keyring, no `.dpapi`, no credential, no `.env`; `.gitignore` extended |

## 12. Performance

Synthetic 1280×720 frames, medians (`bench_encryption.py`). The synthetic clip is deliberately large (30 MB for 10 s).

| measurement | server (A6000 VM) plain → encrypted | laptop (Core Ultra 7) plain → encrypted |
|---|---|---|
| AES-256-GCM STREAM encrypt / decrypt | 967–1,925 / 489–593 MB/s | 191–269 / 518–520 MB/s |
| snapshot write (383 KB JPEG) | 4.96 → 4.61 ms (no measurable cost) | 5.9 → 8.2 ms (+2.3) |
| alert clip finalization (camera thread, once per alert) | 414 → 454 ms (+40; the 414 ms FFmpeg finalization existed before) | 574 → 599 ms (+25) |
| first view of a clip (probe) | 77 → 115 ms | 128 → 221 ms |
| HTTP: snapshot | 0.52 → 0.74 ms | 1.29 → 1.50 ms |
| HTTP: whole 30 MB clip | 11.7 → 32.8 ms | 62 → 88 ms |
| HTTP: 1 MB seek inside the clip (includes authenticating the whole clip first) | 0.8 → 13.6 ms | 1.8 → 21.3 ms |
| real hosted path (640×360 test card, 3 s clip) | snapshot 12.3 ms, clip finalization 32 ms | — |
| **monitoring pipeline, GPU, live-equivalent replay** (`bench/replay_benchmark.py`, public CAVIAR clip) | 16.8 → 17.9 analysed fps; pipeline 15.4 → 16.5 fps; CPU 106.6 % → 106.6 %; RSS 2,345 → 2,346 MB; GPU 45 → 48 % (differences are run-to-run noise) | — |

Encryption is not on the per-frame path (frames still go straight to FFmpeg); it runs once per alert and once per
evidence request.

## 13. Hosted deployment verification

1. Coordination: the server ran v17.4 (manifest `b8261f2d…`); the staged copy and member list matched the laptop's
   v17.4 list exactly (`5562d324…`), so no newer change was overwritten. The SMS self-test timer only reuses
   `publish_hand_alert` (unchanged) and stores no evidence.
2. Rollback checkpoint (2026-11-29 05:07 UTC): encrypted DB backups `eyecept_before_v18_20261129T050743Z.db.enc` and
   `eyecept-t2_t2_before_v18_…db.enc` (integrity verified), config and unit copies in
   `/etc/eyecept/before_v18_20261129T050743Z/`, code tarball `code_v17_4_before_v18_20261129T050743Z.tar.gz`. Laptop
   checkpoint `backups\encryption_checkpoint_20261129_073720\` (original files, v17.4 package, `ROLLBACK.txt`).
3. Key installed before the code (sealed credential verified by unsealing).
4. Installed v18; both services active; every installed file matches `SHA256SUMS`; `cryptography 50.0.2` in the venv;
   preflight reports `media_encryption: required, key k20261129cc4808, source systemd-credential` for both services.
5. Isolated synthetic tests, then migration of existing hosted media (section 10).
6. **Reboot of the VM** (06:19 UTC): everything started by itself, key loaded, checks passed again.
7. **Key-loss drill**: key removed → service refused to start with the message above (site 502) → restored from the
   laptop escrow with the documented command → running again after 37 s, restored keyring identical.
8. Not done: a visual check in a browser signed in to the hosted site (the in-app browser had no session and I do not
   type production passwords). See section 14.6 for the optional check.

## 14. Backup and recovery procedure

Commands run from the project folder on the laptop (`py -3.12 -I deploy_stage\ops\…`) or on the server
(`sudo /srv/eyecept/venv/bin/python -I /srv/eyecept/ops/…`). SSH: `ssh -i <key> -o HostKeyAlias=<alias> ubuntu@<server>`.

### 14.1 Your one step: store the recovery sheets
```powershell
py -3.12 -I deploy_stage\ops\media_keys.py recovery-sheet --keyring D:\Eyecept_Keys\hosted-media-keys.dpapi
```
```powershell
py -3.12 -I deploy_stage\ops\media_keys.py recovery-sheet --keyring $env:LOCALAPPDATA\Eyecept\keys\media-keys.dpapi
```
Copy each printed block into a password manager entry (and give a second team member access). Never e-mail, chat,
commit or back it up with the data. Without the sheet, losing both the server and this Windows account means the
encrypted data is unrecoverable.

### 14.2 Restart, reboot, hibernation restore
Automatic (tested). Volatile mode only: run `push --volatile` once after the VM is up.

### 14.3 Key missing on the server (new VM, credstore lost)
```powershell
py -3.12 -I deploy_stage\ops\media_keys.py push --keyring D:\Eyecept_Keys\hosted-media-keys.dpapi --ssh "ssh -i <key> ubuntu@<server>"
```
then on the server `sudo systemctl reset-failed eyecept && sudo systemctl start eyecept` (tested, 37 s).

### 14.4 Laptop lost
Rebuild the escrow from the recovery sheet (paste it, then Ctrl+Z, Enter):
```powershell
py -3.12 -I deploy_stage\ops\media_keys.py restore-sheet --out D:\Eyecept_Keys\hosted-media-keys.dpapi
```
Or copy it from the server: `media_keys.py pull --out <file>.dpapi --ssh "…"`.

### 14.5 Restore data
- Database: `secure_backup.py db-restore /srv/eyecept/backups/<name>.db.enc --output <new file>` (never overwrites; integrity-checked).
- Media from a migration backup: `encrypt_existing.py restore-backup --backup <file>.tar.enc --target <new folder>`
  (the result is **plaintext**: restore into RAM or a protected folder and delete afterwards).
- Move to a new host: `archive.py create > backup.tar.enc` on the old host; install the keyring on the new host
  (14.3); `archive.py restore <new folder> < backup.tar.enc`.
- Roll back to v17.4: restore the code tarball and `/etc/eyecept/before_v18_*`, and first restore the plaintext media
  from `pre_encryption_media_20261129T051748Z.tar.enc` (v17.4 cannot read encrypted files).

### 14.6 Optional visual check on the hosted site
If you want to see it in your own browser, I can add one labelled TEST alert (synthetic image, Level 2, no SMS) and
remove it afterwards; you open it on the Alerts page as usual.

### 14.7 Older plaintext copies (not changed by me; how to secure them)
| copy | contents | recommendation |
|---|---|---|
| `D:\Eyecept_Recovery_Backup_2026-11-16\` | full project copy incl. snapshots, clips, database | encrypt as a 7-Zip AES-256 archive (password in the password manager) or enable Windows Device Encryption; delete the folder only after the archive tests OK |
| project `backups\*` checkpoints and `*.zip` (e.g. test videos) | code, some media and database copies | same |
| `D:\Eyecept_Experiments\*` | experiment outputs, database copies, clips | same, or delete what is no longer needed |
| this laptop's drives | Windows reports no BitLocker protection on C: or D: | turn on Device Encryption / BitLocker (protects the live local database too) |
| older history of the GitHub repository (pre-existing, found 2026-11-28) | configuration and database files from before the cleanup | remove them from the history and rotate any credential that was ever committed; the `final-submission` branch does not contain them |
| `/etc/eyecept/before_*` on the server | configuration copies with service secrets (root-only) | keep root-only; remove old ones when no longer needed |

## 15. Remaining limitations

1. The live database file is not encrypted (section 3). Next step if required: field-level encryption of phone
   numbers and camera credentials with a keyed index (changes user management and the SMS recipient query).
2. Default mode keeps the sealed key and host key on the server disk; a full disk image can be decrypted. Volatile
   mode or an external key service removes this; Hyperstack has no TPM or KMS.
3. A compromised running server can read evidence (keys are in its memory).
4. On Windows there is no in-memory file: during clip encoding, conversion, probing and recording, plaintext exists
   briefly in `%TEMP%` and is deleted right after.
5. Metadata (JSONL/CSV, identity logs, audit log) is not encrypted.
6. The opt-in hand-verifier crop capture (`HAND_VERIFIER_CAPTURE`, off by default, a labelling tool that cannot write in
   production) still writes plain crops.
7. Rotation was not exercised on the hosted server; the recovery sheet is not stored yet (14.1).
8. Deleting files is not prevented (integrity covers modification, not availability).
9. The hosted visual browser check was not performed (13.8).
10. The temporary database copies of the laptop viewing check were left by a Windows file lock and removed by hand
    afterwards; future checks should close all connections first.

## 16. Files

App (project root and `deploy_stage/app`): `media_crypto.py` (new), `website/protected_media.py` (new), `alert_video.py`,
`camera.py` (snapshot and replay clip writers only), `pipeline_runtime.py`, `media_upload.py`, `batch_processing.py`,
`paired_routes.py`, `paired_replay.py`, `website/routes.py`.
Deployment (`deploy_stage/`): `ops/media_keys.py`, `ops/encrypt_existing.py`, `ops/secure_backup.py` (new),
`ops/archive.py`, `ops/preflight.py`, `ops/eyecept.service`, `ops/install.sh`, `deps/linux-cp312.lock`,
`deps/requirements.in`, `package.py`, `app-files.txt`, `README.md` (section 9a). Tests: `tests/conftest.py`,
`tests/test_media_encryption.py`, `tests/test_t2_diagnostic.py` (one assertion updated).
Evidence and scripts: `D:\Eyecept_Experiments\encryption_2026-11-29\` (benchmarks, hosted check scripts and outputs,
migration journals and results, `deploy_v18.sh`, `sync_repo_v18.py`). Server: `/srv/eyecept/backups/` (encrypted
backups and journals), `/home/ubuntu/eyecept-scripts/run_hosted_check.sh`, `run_migration.sh`.

## 17. GitHub

Repository branch `final-submission`. Implementation commit: **`f9484707dd7f100c7cfeba6d406bf90ba00940bd`**
(pushed 2026-11-29; parent `f8c1043`). This line was added in the follow-up commit that records the hash. The
`main` branch was not changed.
