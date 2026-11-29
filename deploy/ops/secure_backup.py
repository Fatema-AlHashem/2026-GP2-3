"""Encrypted SQLite backups. A consistent copy is taken with SQLite's online backup API into memory, checked, and
written only as an AES-256-GCM encrypted file (*.db.enc): no plaintext database copy touches disk.

  db-backup --db PATH --out-dir DIR [--label NAME]       new encrypted backup (prints its plaintext SHA-256)
  verify FILE.db.enc...                                   decrypt in memory and run PRAGMA integrity_check
  db-restore FILE.db.enc --output NEW.db                  decrypt to a NEW file (never overwrites), then check it
  encrypt-existing --dir DIR [--pattern GLOB] [--delete-plaintext] [--dry-run]
                                                          encrypt older plaintext backups; the plaintext copies are
                                                          removed only with --delete-plaintext, and only after every
                                                          encrypted copy decrypted back byte-identical
Keys come from the media keyring (ops/media_keys.py): the systemd credential, root via systemd-creds, or
--keyring FILE. The keyring is never part of a backup.
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

_BASE = Path(__file__).resolve().parents[1]
# Deployed layout: <EYECEPT_HOME>/app/media_crypto.py; a source checkout keeps the app beside ops/.
sys.path.insert(0, str(_BASE / 'app' if (_BASE / 'app' / 'media_crypto.py').is_file() else _BASE))
import media_crypto as mc  # noqa: E402

CONTEXT = 'eyecept-database-backup'  # fixed, so a backup stays restorable after it is renamed or moved


def serialize(db_path):
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as source, \
            closing(sqlite3.connect(':memory:')) as memory:
        source.backup(memory)
        check(memory)
        return memory.serialize()


def check(conn):
    if conn.execute('PRAGMA integrity_check').fetchone() != ('ok',):
        raise SystemExit('SQLite integrity check failed')


def check_bytes(data):
    image = bytearray(data)
    if image[18:20] == b'\x02\x02':
        # A WAL-mode database file (as Eyecept's live database is). An in-memory image cannot use WAL, so the check
        # opens a copy marked as rollback-journal; the stored backup keeps the original bytes.
        image[18:20] = b'\x01\x01'
    with closing(sqlite3.connect(':memory:')) as memory:
        memory.deserialize(bytes(image))
        check(memory)
        return {row[0]: memory.execute(f'SELECT count(*) FROM "{row[0]}"').fetchone()[0]
                for row in memory.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def write_encrypted(data, target, ring):
    with mc.encrypted_output(target, context=CONTEXT, keyring=ring, fsync=True) as writer:
        writer.write(data)
    with mc.DecryptingReader(target, context=CONTEXT, keyring=ring) as reader:
        if hashlib.sha256(reader.read()).digest() != hashlib.sha256(data).digest():
            Path(target).unlink()
            raise SystemExit(f'Read-back verification failed for {target}')


def decrypt(path, ring):
    with mc.DecryptingReader(path, context=CONTEXT, keyring=ring) as reader:
        return reader.read()


def keyring(path):
    if path:
        return mc.read_keyring_file(path)
    ring = mc.load_keyring()
    if ring is None:
        raise SystemExit('No media keyring available (run as root on the server, or pass --keyring FILE)')
    return ring


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keyring', type=Path)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('db-backup'); b.add_argument('--db', required=True, type=Path)
    b.add_argument('--out-dir', required=True, type=Path); b.add_argument('--label', default='backup')
    v = sub.add_parser('verify'); v.add_argument('files', nargs='+', type=Path)
    r = sub.add_parser('db-restore'); r.add_argument('file', type=Path); r.add_argument('--output', required=True, type=Path)
    e = sub.add_parser('encrypt-existing'); e.add_argument('--dir', required=True, type=Path)
    e.add_argument('--pattern', default='*.db'); e.add_argument('--delete-plaintext', action='store_true')
    e.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    os.umask(0o077)
    ring = keyring(a.keyring)

    if a.cmd == 'db-backup':
        data = serialize(a.db)
        stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        target = a.out_dir / f'{a.db.stem}_{a.label}_{stamp}.db.enc'
        a.out_dir.mkdir(parents=True, exist_ok=True)
        write_encrypted(data, target, ring)
        print(json.dumps({'backup': str(target), 'plaintext_sha256': hashlib.sha256(data).hexdigest(),
                          'bytes': len(data), 'key': ring.active}))
    elif a.cmd == 'verify':
        for f in a.files:
            data = decrypt(f, ring)
            print(json.dumps({'file': str(f), 'integrity': 'ok', 'tables': len(check_bytes(data)),
                              'plaintext_sha256': hashlib.sha256(data).hexdigest()}))
    elif a.cmd == 'db-restore':
        data = decrypt(a.file, ring)
        check_bytes(data)
        with open(a.output, 'xb') as dst:
            dst.write(data)
        with closing(sqlite3.connect(a.output)) as conn:  # read-write: a WAL-mode file needs its -wal/-shm
            check(conn)
        print(json.dumps({'restored': str(a.output), 'plaintext_sha256': hashlib.sha256(data).hexdigest()}))
    elif a.cmd == 'encrypt-existing':
        results, verified = [], []
        for src in sorted(a.dir.glob(a.pattern)):
            if not src.is_file() or mc.is_encrypted(src):
                continue
            data = src.read_bytes()
            tables = check_bytes(data)
            target = src.with_name(src.name + '.enc')
            entry = {'source': src.name, 'encrypted': target.name, 'bytes': len(data),
                     'plaintext_sha256': hashlib.sha256(data).hexdigest(), 'tables': len(tables)}
            if a.dry_run:
                entry['action'] = 'would encrypt'
            elif target.exists():
                if hashlib.sha256(decrypt(target, ring)).digest() != hashlib.sha256(data).digest():
                    raise SystemExit(f'{target.name} exists and differs from {src.name}; resolve manually')
                entry['action'] = 'already encrypted (verified)'
                verified.append(src)
            else:
                write_encrypted(data, target, ring)
                st = src.stat()
                if hasattr(os, 'chown') and os.geteuid() == 0:
                    os.chown(target, st.st_uid, st.st_gid)
                os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
                entry['action'] = 'encrypted and verified'
                verified.append(src)
            results.append(entry)
        removed = []
        if a.delete_plaintext and not a.dry_run:
            for src in verified:
                target = src.with_name(src.name + '.enc')
                if hashlib.sha256(decrypt(target, ring)).digest() == hashlib.sha256(src.read_bytes()).digest():
                    src.unlink()
                    removed.append(src.name)
        print(json.dumps({'results': results, 'plaintext_removed': removed, 'key': ring.active}, indent=2))


if __name__ == '__main__':
    main()
