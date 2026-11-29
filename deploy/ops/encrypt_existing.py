"""Encrypt Eyecept media that was stored before encryption at rest existed. Safe, verified and resumable.

Order (each step refuses to run if the previous one did not succeed):
  inventory  --root APP                       what is stored, encrypted or not (counts and sizes only)
  dry-run    --root APP [--db DB]             what would change; checks every file is readable and that alert
                                              records resolve; writes nothing
  backup     --root APP --out FILE.tar.enc    encrypted tar of every unencrypted in-scope file with a manifest
                                              of SHA-256 hashes, then re-read, decrypted and compared file by file
  migrate    --root APP --journal FILE --backup FILE.tar.enc [--db DB]
                                              per file: hash -> encrypt to a temp file (fsync) -> decrypt and
                                              compare -> atomic replace under the SAME name (database references
                                              stay valid, timestamps and owner kept) -> decrypt and compare again
                                              -> journal. Interrupted runs resume; files in use are skipped.
  verify     --root APP --journal FILE [--db DB]   every migrated file decrypts to its original hash; every
                                              alert snapshot/clip reference resolves and authenticates
  purge-derivatives --root APP                remove unencrypted clip-conversion caches (clips/.browser-clips),
                                              which are regenerated encrypted on demand
  restore-backup --backup FILE.tar.enc --target NEWDIR   recover the original files into a new directory

Originals are replaced only after their encrypted copy decrypted back byte-identical AND the verified encrypted
backup exists. Run on the server as the eyecept user with the media key (see EYECEPT_ENCRYPTION_REPORT.md).
"""
import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import sys
import tarfile
import tempfile
import time

_BASE = Path(__file__).resolve().parents[1]
# Deployed layout: <EYECEPT_HOME>/app/media_crypto.py; a source checkout keeps the app beside ops/.
sys.path.insert(0, str(_BASE / 'app' if (_BASE / 'app' / 'media_crypto.py').is_file() else _BASE))
import media_crypto as mc  # noqa: E402

MEDIA = {'.jpg', '.jpeg', '.png', '.mp4', '.m4v', '.mov', '.avi', '.mkv'}
# (folder relative to the app root, recursive?)
SCOPE = [('snapshots', False), ('clips', False), ('recorded_videos', True), ('debug_uploads', True),
         ('debug_reports', True), ('debug_reid', True)]
ARCHIVE_CONTEXT = 'eyecept-migration-backup'


def candidates(root):
    """(relative posix path, Path) of every unencrypted media file in scope. Dot-files and caches are excluded."""
    found, problems = [], []
    for folder, recursive in SCOPE:
        base = root / folder
        if not base.is_dir():
            continue
        walker = base.rglob('*') if recursive else base.glob('*')
        try:
            for path in walker:
                try:
                    rel = path.relative_to(root)
                    if (path.is_symlink() or not path.is_file() or path.suffix.lower() not in MEDIA
                            or any(part.startswith('.') for part in rel.parts)):
                        continue
                    if not mc.is_encrypted(path):
                        found.append((rel.as_posix(), path))
                except OSError as exc:
                    problems.append(f'{path}: {exc.__class__.__name__}')
        except OSError as exc:
            problems.append(f'{base}: {exc.__class__.__name__}')
    return sorted(found), problems


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    summary = {}
    for folder, recursive in SCOPE:
        base = root / folder
        stats = {'encrypted': 0, 'unencrypted': 0, 'bytes': 0, 'unreadable': 0}
        if base.is_dir():
            walker = base.rglob('*') if recursive else base.glob('*')
            try:
                for path in walker:
                    try:
                        if path.is_file() and not path.is_symlink() and path.suffix.lower() in MEDIA \
                                and not any(p.startswith('.') for p in path.relative_to(root).parts):
                            stats['encrypted' if mc.is_encrypted(path) else 'unencrypted'] += 1
                            stats['bytes'] += path.stat().st_size
                    except OSError:
                        stats['unreadable'] += 1
            except OSError:
                stats['unreadable'] += 1
        summary[folder] = stats
    cache = root / 'clips' / '.browser-clips'
    summary['clips/.browser-clips (derivatives)'] = {
        'unencrypted': sum(1 for p in cache.glob('*.mp4') if not mc.is_encrypted(p)) if cache.is_dir() else 0,
        'encrypted': sum(1 for p in cache.glob('*.mp4') if mc.is_encrypted(p)) if cache.is_dir() else 0}
    return summary


def db_references(root, db_path):
    """Alert evidence references: how many resolve to a file, and how many of those authenticate/open."""
    if not db_path:
        return None
    sys.path.insert(0, str(root))
    from model.evidence import safe_file
    result = {'snapshot': {'records': 0, 'resolved': 0, 'readable': 0, 'encrypted': 0},
              'clip': {'records': 0, 'resolved': 0, 'readable': 0, 'encrypted': 0}}
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        rows = conn.execute('SELECT snapshot_path, clip_path FROM alerts').fetchall()
    for snapshot, clip in rows:
        for kind, stored in (('snapshot', snapshot), ('clip', clip)):
            if not stored:
                continue
            entry = result[kind]
            entry['records'] += 1
            path = safe_file(root, kind, stored)
            if path is None:
                continue
            entry['resolved'] += 1
            try:
                if mc.is_encrypted(path):
                    with mc.DecryptingReader(path) as reader:
                        reader.verify()
                    entry['encrypted'] += 1
                else:
                    with open(path, 'rb') as f:
                        f.read(16)
                entry['readable'] += 1
            except (OSError, mc.MediaCryptoError):
                pass
    return result


class _HashingReader(io.RawIOBase):
    def __init__(self, raw):
        self.raw, self.digest = raw, hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, b):
        n = self.raw.readinto(b)
        if n:
            self.digest.update(memoryview(b)[:n])
        return n


class _StreamReader(io.RawIOBase):
    """File-like view over mc.iter_decrypt_stream (for tarfile's streaming mode)."""

    def __init__(self, stream, context, keyring):
        self.chunks, self.buffer = mc.iter_decrypt_stream(stream, context, keyring), b''

    def readable(self):
        return True

    def readinto(self, b):
        while not self.buffer:
            try:
                self.buffer = next(self.chunks)
            except StopIteration:
                return 0
        n = min(len(b), len(self.buffer))
        b[:n], self.buffer = self.buffer[:n], self.buffer[n:]
        return n


def backup(root, out, ring):
    files, problems = candidates(root)
    manifest = {}
    with open(out, 'xb') as raw:
        writer = mc.EncryptingWriter(raw, ARCHIVE_CONTEXT, ring)
        with tarfile.open(fileobj=writer, mode='w|') as tar:
            for rel, path in files:
                st = path.stat()
                info = tarfile.TarInfo(rel)
                info.size, info.mtime, info.mode = st.st_size, int(st.st_mtime), 0o600
                with open(path, 'rb') as f:
                    hashing = _HashingReader(f)
                    tar.addfile(info, io.BufferedReader(hashing, 1024 * 1024))
                manifest[rel] = {'sha256': hashing.digest.hexdigest(), 'bytes': st.st_size}
            data = json.dumps({'root': str(root), 'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                               'files': manifest}, indent=1).encode()
            info = tarfile.TarInfo('MANIFEST.json')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        writer.finish()
        raw.flush()
        os.fsync(raw.fileno())
    checked = verify_backup(out, ring, root)
    return {'backup': str(out), 'files': len(manifest), 'bytes': sum(v['bytes'] for v in manifest.values()),
            'verified_against_originals': checked, 'problems': problems, 'key': ring.active}


def read_backup(path, ring):
    """Yield (member name, sha256, size) of every file in an encrypted backup, then the manifest dict."""
    with open(path, 'rb') as raw:
        stream = io.BufferedReader(_StreamReader(raw, ARCHIVE_CONTEXT, ring), 1024 * 1024)
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                with tar.extractfile(member) as f:
                    if member.name == 'MANIFEST.json':
                        yield 'MANIFEST.json', json.loads(f.read()), None
                        continue
                    digest = hashlib.sha256()
                    while block := f.read(1024 * 1024):
                        digest.update(block)
                    yield member.name, digest.hexdigest(), member.size


def verify_backup(path, ring, root=None):
    seen, manifest = {}, None
    for name, value, size in read_backup(path, ring):
        if name == 'MANIFEST.json':
            manifest = value['files']
        else:
            seen[name] = value
    if manifest is None or set(manifest) != set(seen):
        raise SystemExit('Backup manifest does not match its contents')
    for name, digest in seen.items():
        if manifest[name]['sha256'] != digest:
            raise SystemExit(f'Backup content mismatch for {name}')
        if root is not None:
            original = root / PurePosixPath(name)
            if not mc.is_encrypted(original) and sha256_file(original) != digest:
                raise SystemExit(f'Backup differs from the original {name}')
    return len(seen)


def load_journal(path):
    state = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                entry = json.loads(line)
                state[entry['path']] = entry
    return state


def append_journal(handle, entry):
    handle.write(json.dumps(entry) + '\n')
    handle.flush()
    os.fsync(handle.fileno())


def migrate(root, journal_path, backup_path, ring, min_age, limit):
    if not backup_path.is_file():
        raise SystemExit('Create and verify the encrypted backup first (backup --out ...)')
    backed_up = {}
    for name, value, _ in read_backup(backup_path, ring):
        if name == 'MANIFEST.json':
            backed_up = {k: v['sha256'] for k, v in value['files'].items()}
    state = load_journal(journal_path)
    # Leftovers of an interrupted run: temporary files are removed; originals were never touched before
    # their encrypted copy verified.
    for folder, _ in SCOPE:
        for leftover in (root / folder).rglob('.*.mig.part') if (root / folder).is_dir() else ():
            leftover.unlink(missing_ok=True)
    files, problems = candidates(root)
    done = skipped = 0
    started = time.time()
    with open(journal_path, 'a', encoding='utf-8') as journal:
        # Files replaced in a run that stopped before its 'done' entry: confirm against the 'pending' hash.
        for rel, entry in state.items():
            if entry['status'] == 'pending':
                path = root / PurePosixPath(rel)
                if mc.is_encrypted(path) and mc.sha256_plaintext(path) == entry['sha256']:
                    append_journal(journal, dict(entry, status='done', resumed=True))
        for rel, path in files:
            if limit and done >= limit:
                break
            st = path.stat()
            if time.time() - st.st_mtime < min_age:
                skipped += 1  # possibly still being written
                continue
            digest = sha256_file(path)
            if backed_up.get(rel) != digest:
                problems.append(f'{rel}: not in the verified backup (or changed since); left unencrypted')
                continue
            fd, temp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.mig.part', dir=path.parent)
            try:
                with os.fdopen(fd, 'wb') as raw, open(path, 'rb') as src:
                    writer = mc.EncryptingWriter(raw, path.name, ring)
                    while block := src.read(1024 * 1024):
                        writer.write(block)
                    writer.finish()
                    raw.flush()
                    os.fsync(raw.fileno())
                if hasattr(os, 'chown') and os.geteuid() == 0:
                    os.chown(temp, st.st_uid, st.st_gid)
                os.chmod(temp, 0o600)
                os.utime(temp, ns=(st.st_atime_ns, st.st_mtime_ns))
                with mc.DecryptingReader(temp, context=path.name, keyring=ring) as reader:
                    check = hashlib.sha256()
                    while block := reader.read(1024 * 1024):
                        check.update(block)
                if check.hexdigest() != digest:
                    raise SystemExit(f'Encrypted copy of {rel} did not decrypt to the original; stopped')
                append_journal(journal, {'path': rel, 'sha256': digest, 'bytes': st.st_size, 'status': 'pending'})
                os.replace(temp, path)
            except BaseException:
                Path(temp).unlink(missing_ok=True)
                raise
            if mc.sha256_plaintext(path) != digest:
                raise SystemExit(f'{rel} failed verification after replacement; restore it from the backup')
            append_journal(journal, {'path': rel, 'sha256': digest, 'bytes': st.st_size, 'status': 'done',
                                     'key': ring.active})
            done += 1
    return {'encrypted_now': done, 'skipped_recently_modified': skipped, 'remaining_unencrypted': len(files) - done,
            'problems': problems, 'seconds': round(time.time() - started, 1)}


def verify(root, journal_path, ring, db_path):
    state = load_journal(journal_path)
    ok, failed = 0, []
    for rel, entry in state.items():
        if entry['status'] != 'done':
            failed.append(f'{rel}: not completed')
            continue
        path = root / PurePosixPath(rel)
        try:
            if not mc.is_encrypted(path) or mc.sha256_plaintext(path) != entry['sha256']:
                failed.append(rel)
            else:
                ok += 1
        except (OSError, mc.MediaCryptoError) as exc:
            failed.append(f'{rel}: {exc.__class__.__name__}')
    return {'verified': ok, 'failed': failed, 'database_references': db_references(root, db_path)}


def purge_derivatives(root):
    cache = root / 'clips' / '.browser-clips'
    removed = 0
    if cache.is_dir():
        for path in cache.glob('*.mp4'):
            if not mc.is_encrypted(path):
                path.unlink()
                removed += 1
    return {'removed_unencrypted_derivatives': removed}


def restore_backup(path, target, ring):
    target.mkdir(parents=True, exist_ok=False)
    count = 0
    with open(path, 'rb') as raw:
        stream = io.BufferedReader(_StreamReader(raw, ARCHIVE_CONTEXT, ring), 1024 * 1024)
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts
                if not member.isfile() or member.name.startswith('/') or '..' in parts or '\\' in member.name:
                    raise SystemExit('Unexpected archive member')
                dest = target.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(dest, 'xb') as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                count += 1
    return {'restored_files': count, 'target': str(target)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keyring', type=Path)
    p.add_argument('--folders', help='comma-separated folders under --root to cover instead of the default '
                   'evidence folders, all recursive ("." = the whole root), e.g. evaluation outputs')
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('inventory', 'dry-run', 'backup', 'migrate', 'verify', 'purge-derivatives'):
        s = sub.add_parser(name)
        s.add_argument('--root', required=True, type=Path)
        if name in ('dry-run', 'migrate', 'verify'):
            s.add_argument('--db', type=Path)
        if name == 'backup':
            s.add_argument('--out', required=True, type=Path)
        if name in ('migrate', 'verify'):
            s.add_argument('--journal', required=True, type=Path)
        if name == 'migrate':
            s.add_argument('--backup', required=True, type=Path)
            s.add_argument('--min-age', type=float, default=120.0)
            s.add_argument('--limit', type=int, default=0)
    r = sub.add_parser('restore-backup'); r.add_argument('--backup', required=True, type=Path)
    r.add_argument('--target', required=True, type=Path)
    a = p.parse_args()
    os.umask(0o077)
    if a.folders:
        SCOPE[:] = [(folder.strip(), True) for folder in a.folders.split(',') if folder.strip()]

    if a.cmd == 'inventory':
        print(json.dumps(inventory(a.root.resolve()), indent=2))
        return
    if a.cmd == 'dry-run':
        root = a.root.resolve()
        files, problems = candidates(root)
        unreadable = []
        for rel, path in files:
            try:
                with open(path, 'rb') as f:
                    f.read(16)
            except OSError as exc:
                unreadable.append(f'{rel}: {exc.__class__.__name__}')
        largest = max((path.stat().st_size for _, path in files), default=0)
        print(json.dumps({'would_encrypt': len(files), 'bytes': sum(path.stat().st_size for _, path in files),
                          'largest_file_bytes': largest, 'unreadable': unreadable, 'problems': problems,
                          'database_references': db_references(root, a.db),
                          'note': 'nothing was written'}, indent=2))
        return
    ring = mc.read_keyring_file(a.keyring) if a.keyring else mc.load_keyring()
    if ring is None:
        raise SystemExit('No media keyring available (systemd credential, root, or --keyring FILE)')
    mc.use_keyring(ring)  # every helper (verification, database checks) uses the same keyring
    if a.cmd == 'backup':
        result = backup(a.root.resolve(), a.out, ring)
    elif a.cmd == 'migrate':
        result = migrate(a.root.resolve(), a.journal, a.backup, ring, a.min_age, a.limit)
    elif a.cmd == 'verify':
        result = verify(a.root.resolve(), a.journal, ring, a.db)
    elif a.cmd == 'purge-derivatives':
        result = purge_derivatives(a.root.resolve())
    else:
        result = restore_backup(a.backup, a.target, ring)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
