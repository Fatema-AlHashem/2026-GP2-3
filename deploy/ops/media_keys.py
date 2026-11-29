"""Eyecept media keyring management. Keys are never printed to a terminal unless you ask for the recovery sheet.

Where keys live (never next to the data, never in a backup, never in Git):
  hosted server  /etc/credstore.encrypted/eyecept-media-keys, sealed by systemd-creds with the host key; systemd
                 decrypts it into non-swappable memory for the eyecept services only (LoadCredentialEncrypted=).
                 --volatile keeps it only in /run (RAM): a stolen disk image then holds no usable key, but the key
                 must be pushed again after every reboot or restore.
  laptop         a DPAPI-protected file (*.dpapi) that only the signed-in Windows account can open; the local
                 app uses %LOCALAPPDATA%\\Eyecept\\keys\\media-keys.dpapi.
  recovery       the recovery sheet (printed once, kept in a password manager by two people).

Laptop / any host
  generate --out FILE                 new keyring (FILE.dpapi = DPAPI on Windows; otherwise owner-only JSON)
  status --keyring FILE               key ids and public fingerprints (no secrets)
  self-test [--keyring FILE]          encrypt/decrypt round trip
  recovery-sheet --keyring FILE       print the recovery text (for a password manager or paper)
  restore-sheet --out FILE            rebuild a keyring from the recovery text read on stdin
  rotate --keyring FILE --out NEW     add a new active key; old keys stay for decryption
  retire KEYID --keyring FILE --out NEW --scan DIR...   remove a key that no file uses any more
  scan DIR...                         key ids in use, unencrypted media files
  rewrap DIR... [--keyring FILE]      re-wrap file keys under the active key (atomic per file, no re-encryption)
  push --keyring FILE --ssh "ssh ... user@host" [--remote-script PATH] [--volatile]
  pull --out FILE --ssh "ssh ... user@host" [--remote-script PATH]
Server (root)
  server-install [--volatile] < keyring.json      seal and install the keyring (verified by unsealing)
  server-export > pipe                            the keyring as JSON on stdout (refuses a terminal)
  server-status                                   where the sealed keyring is, its key ids and fingerprints
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

_BASE = Path(__file__).resolve().parents[1]
# Deployed layout: <EYECEPT_HOME>/app/media_crypto.py; a source checkout keeps the app beside ops/.
sys.path.insert(0, str(_BASE / 'app' if (_BASE / 'app' / 'media_crypto.py').is_file() else _BASE))
import media_crypto as mc  # noqa: E402

SHEET_PREFIX = 'EYECEPT-MEDIA-KEYRING-V1'
MEDIA_SUFFIXES = {'.jpg', '.jpeg', '.png', '.mp4', '.m4v', '.mov', '.avi', '.mkv', '.enc'}
DEFAULT_REMOTE_SCRIPT = '/srv/eyecept/ops/media_keys.py'
REMOTE_PYTHON = '/srv/eyecept/venv/bin/python'


def out(obj):
    print(json.dumps(obj, indent=2, default=str))


def keyring_from(path):
    if path:
        return mc.read_keyring_file(path)
    ring = mc.load_keyring()
    if ring is None:
        raise SystemExit('No keyring: pass --keyring FILE')
    return ring


def sheet_text(ring):
    data = ring.dumps()
    body = base64.b64encode(data).decode('ascii')
    check = hashlib.sha256(data).hexdigest()[:8]
    text = f'{SHEET_PREFIX}:{body}:{check}'
    return '\n'.join(text[i:i + 64] for i in range(0, len(text), 64))


def parse_sheet(text):
    joined = ''.join(text.split())
    try:
        prefix, body, check = joined.split(':')
        if prefix != SHEET_PREFIX:
            raise ValueError
        data = base64.b64decode(body, validate=True)
    except ValueError:
        raise SystemExit('This is not an Eyecept recovery sheet (check for missing characters)') from None
    if hashlib.sha256(data).hexdigest()[:8] != check:
        raise SystemExit('Checksum mismatch: a character of the recovery sheet was mistyped')
    return mc.Keyring.loads(data, 'recovery-sheet')


def media_files(dirs):
    for directory in dirs:
        for path in Path(directory).rglob('*'):
            try:
                if path.is_file() and not path.is_symlink() and path.suffix.lower() in MEDIA_SUFFIXES:
                    yield path
            except OSError:
                continue


def header_key_id(path):
    with open(path, 'rb') as f:
        head = f.read(mc.HEADER_SIZE)
    if len(head) == mc.HEADER_SIZE and head[:8] == mc.MAGIC:
        return head[8:24].rstrip(b'\x00').decode('ascii', 'replace')
    return None


def scan(dirs):
    used, plaintext, unreadable = {}, 0, 0
    for path in media_files(dirs):
        try:
            kid = header_key_id(path)
        except OSError:
            unreadable += 1
            continue
        if kid is None:
            plaintext += 1
        else:
            used[kid] = used.get(kid, 0) + 1
    return {'encrypted_by_key': used, 'unencrypted_media_files': plaintext, 'unreadable': unreadable}


def rewrap(dirs, ring):
    """Re-wrap each file key under the active master key: header-only change, written as a new file and swapped
    in atomically (the media payload is copied unchanged)."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    done = skipped = 0
    for path in media_files(dirs):
        head = None
        with open(path, 'rb') as f:
            head = f.read(mc.HEADER_SIZE)
        if len(head) < mc.HEADER_SIZE or head[:8] != mc.MAGIC:
            continue
        kid = head[8:24].rstrip(b'\x00').decode('ascii')
        if kid == ring.active:
            skipped += 1
            continue
        context = b'|' + path.name.encode('utf-8')
        tail = head[84:96]
        file_key = AESGCM(ring.key(kid)).decrypt(head[24:36], head[36:84], head[0:24] + tail + context)
        new_head = mc.MAGIC + ring.active.encode('ascii').ljust(16, b'\x00')
        nonce = os.urandom(12)
        wrapped = AESGCM(ring.key(ring.active)).encrypt(nonce, file_key, new_head + tail + context)
        fd, temp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.part', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as dst, open(path, 'rb') as src:
                dst.write(new_head + nonce + wrapped + tail)
                src.seek(mc.HEADER_SIZE)
                while block := src.read(1024 * 1024):
                    dst.write(block)
                dst.flush()
                os.fsync(dst.fileno())
            st = path.stat()
            if hasattr(os, 'chown') and os.geteuid() == 0:
                os.chown(temp, st.st_uid, st.st_gid)
            os.utime(temp, ns=(st.st_atime_ns, st.st_mtime_ns))
            with mc.DecryptingReader(temp, context=path.name, keyring=ring) as check:
                check.verify()
            os.replace(temp, path)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
        done += 1
    return {'rewrapped': done, 'already_active': skipped, 'active': ring.active}


def require_root():
    if not hasattr(os, 'geteuid') or os.geteuid() != 0:
        raise SystemExit('Run this as root on the server')


def creds(*args, data=None):
    result = subprocess.run(['systemd-creds', *args], input=data, capture_output=True, timeout=60)
    if result.returncode != 0:
        raise SystemExit('systemd-creds failed: ' + result.stderr.decode(errors='replace')[:300])
    return result.stdout


def server_install(volatile):
    require_root()
    ring = mc.Keyring.loads(sys.stdin.buffer.read(), 'stdin')
    creds('setup')  # creates the host key (/var/lib/systemd/credential.secret, root-only) when missing
    store = Path('/run/credstore.encrypted' if volatile else '/etc/credstore.encrypted')
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(store, 0o700)
    target = store / mc.CREDENTIAL_NAME
    staged = store / ('.' + mc.CREDENTIAL_NAME + '.new')
    staged.unlink(missing_ok=True)
    creds('encrypt', '--with-key=host', f'--name={mc.CREDENTIAL_NAME}', '-', str(staged), data=ring.dumps())
    os.chmod(staged, 0o600)
    unsealed = mc.Keyring.loads(creds('decrypt', f'--name={mc.CREDENTIAL_NAME}', str(staged), '-'), 'verify')
    if unsealed.keys != ring.keys or unsealed.active != ring.active:
        staged.unlink()
        raise SystemExit('Verification of the sealed keyring failed; nothing was changed')
    if target.exists():
        os.replace(target, store / (mc.CREDENTIAL_NAME + '.previous'))
    os.replace(staged, target)
    removed = None
    if volatile:
        persistent = Path('/etc/credstore.encrypted') / mc.CREDENTIAL_NAME
        if persistent.exists():
            persistent.unlink()
            removed = str(persistent)
    out({'installed': str(target), 'volatile': volatile, 'removed_persistent_copy': removed, **ring.describe()})


def server_export(force):
    require_root()
    if sys.stdout.isatty() and not force:
        raise SystemExit('Refusing to print the keyring to a terminal; pipe it (or use --force)')
    ring = mc._systemd_creds_decrypt()
    if ring is None:
        raise SystemExit('No sealed keyring in ' + ' or '.join(mc.CREDSTORES))
    sys.stdout.buffer.write(ring.dumps())


def server_status():
    found = [str(Path(s) / mc.CREDENTIAL_NAME) for s in mc.CREDSTORES if (Path(s) / mc.CREDENTIAL_NAME).exists()]
    info = {'sealed_keyrings': found}
    if found and hasattr(os, 'geteuid') and os.geteuid() == 0:
        info.update(mc._systemd_creds_decrypt().describe())
    out(info)


def ssh_run(ssh, remote, data=None):
    command = shlex.split(ssh, posix=True) + [remote]
    result = subprocess.run(command, input=data, capture_output=True, timeout=180)
    if result.returncode != 0:
        raise SystemExit('Remote command failed: ' + result.stderr.decode(errors='replace')[-500:])
    return result.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate'); g.add_argument('--out', required=True, type=Path)
    s = sub.add_parser('status'); s.add_argument('--keyring', type=Path)
    t = sub.add_parser('self-test'); t.add_argument('--keyring', type=Path)
    r = sub.add_parser('recovery-sheet'); r.add_argument('--keyring', required=True, type=Path)
    rs = sub.add_parser('restore-sheet'); rs.add_argument('--out', required=True, type=Path)
    ro = sub.add_parser('rotate'); ro.add_argument('--keyring', required=True, type=Path); ro.add_argument('--out', required=True, type=Path)
    re_ = sub.add_parser('retire'); re_.add_argument('key_id'); re_.add_argument('--keyring', required=True, type=Path)
    re_.add_argument('--out', required=True, type=Path); re_.add_argument('--scan', nargs='+', required=True)
    sc = sub.add_parser('scan'); sc.add_argument('dirs', nargs='+')
    rw = sub.add_parser('rewrap'); rw.add_argument('dirs', nargs='+'); rw.add_argument('--keyring', type=Path)
    pu = sub.add_parser('push'); pu.add_argument('--keyring', required=True, type=Path); pu.add_argument('--ssh', required=True)
    pu.add_argument('--remote-script', default=DEFAULT_REMOTE_SCRIPT); pu.add_argument('--volatile', action='store_true')
    pl = sub.add_parser('pull'); pl.add_argument('--out', required=True, type=Path); pl.add_argument('--ssh', required=True)
    pl.add_argument('--remote-script', default=DEFAULT_REMOTE_SCRIPT)
    si = sub.add_parser('server-install'); si.add_argument('--volatile', action='store_true')
    se = sub.add_parser('server-export'); se.add_argument('--force', action='store_true')
    sub.add_parser('server-status')
    a = p.parse_args()
    os.umask(0o077)

    if a.cmd == 'generate':
        ring = mc.Keyring.generate()
        mc.self_test(ring)
        mc.write_keyring_file(ring, a.out)
        out({'written': str(a.out), **ring.describe(),
             'next': 'Print the recovery sheet once and store it in a password manager (recovery-sheet).'})
    elif a.cmd == 'status':
        out(keyring_from(a.keyring).describe())
    elif a.cmd == 'self-test':
        ring = keyring_from(a.keyring)
        mc.self_test(ring)
        out({'self_test': 'passed', 'active': ring.active, 'fingerprint': ring.fingerprint(ring.active)})
    elif a.cmd == 'recovery-sheet':
        ring = mc.read_keyring_file(a.keyring)
        print('Eyecept media keyring recovery sheet. Anyone holding this text can decrypt Eyecept media.')
        print('Store it in a password manager (two people), never in e-mail, chat, Git or a backup.')
        print('Keys:', ', '.join(f"{k['id']} ({k['fingerprint']})" for k in ring.describe()['keys']))
        print()
        print(sheet_text(ring))
    elif a.cmd == 'restore-sheet':
        ring = parse_sheet(sys.stdin.read())
        mc.write_keyring_file(ring, a.out)
        out({'written': str(a.out), **ring.describe()})
    elif a.cmd == 'rotate':
        ring = mc.read_keyring_file(a.keyring).rotated()
        mc.write_keyring_file(ring, a.out)
        out({'written': str(a.out), **ring.describe(),
             'next': 'push the new keyring, restart eyecept, then rewrap and retire the old key'})
    elif a.cmd == 'retire':
        ring = mc.read_keyring_file(a.keyring)
        usage = scan(a.scan)
        if usage['encrypted_by_key'].get(a.key_id):
            raise SystemExit(f"{usage['encrypted_by_key'][a.key_id]} file(s) still use {a.key_id}; rewrap first")
        new = ring.without(a.key_id)
        mc.write_keyring_file(new, a.out)
        out({'written': str(a.out), **new.describe()})
    elif a.cmd == 'scan':
        out(scan(a.dirs))
    elif a.cmd == 'rewrap':
        out(rewrap(a.dirs, keyring_from(a.keyring)))
    elif a.cmd == 'push':
        ring = mc.read_keyring_file(a.keyring)
        remote = f"sudo {REMOTE_PYTHON} -I -B {shlex.quote(a.remote_script)} server-install" + (' --volatile' if a.volatile else '')
        sys.stdout.write(ssh_run(a.ssh, remote, ring.dumps()).decode(errors='replace'))
    elif a.cmd == 'pull':
        data = ssh_run(a.ssh, f"sudo {REMOTE_PYTHON} -I -B {shlex.quote(a.remote_script)} server-export")
        ring = mc.Keyring.loads(data, 'server')
        mc.write_keyring_file(ring, a.out)
        out({'written': str(a.out), **ring.describe()})
    elif a.cmd == 'server-install':
        server_install(a.volatile)
    elif a.cmd == 'server-export':
        server_export(a.force)
    elif a.cmd == 'server-status':
        server_status()


if __name__ == '__main__':
    main()
