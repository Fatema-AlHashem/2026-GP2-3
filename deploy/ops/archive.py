"""Offline staged backup/restore.

The archive (database, configuration, saved media) is encrypted with the media keyring (AES-256-GCM, see
app/media_crypto.py) unless --no-encrypt is given, e.g. to pipe it through age with a separately held key instead.
The keyring itself is never part of the archive: restoring on a new host needs the keyring from its recovery copy.
"""
import argparse
from contextlib import closing
import io
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import sys
import tarfile
import tempfile

_BASE = Path(__file__).resolve().parents[1]
# Deployed layout: <EYECEPT_HOME>/app/media_crypto.py; a source checkout keeps the app beside ops/.
sys.path.insert(0, str(_BASE / 'app' if (_BASE / 'app' / 'media_crypto.py').is_file() else _BASE))
import media_crypto  # noqa: E402

CONTEXT = "eyecept-archive"

SAVED = ("snapshots", "clips", "recorded_videos", "debug_uploads", "debug_reports/annotated_videos",
         "debug_reports/replay_evidence", "debug_reports/batch_processing")
DB = "state/eyecept.db"
CONF = "private/eyecept.env"


def check_db(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")


def create(root, config, stream):
    if not config.is_file() or not (root/DB).is_file():
        raise ValueError("Missing environment file or existing staged database")
    with tempfile.TemporaryDirectory(dir=root/"state") as tmp:
        dbcopy=Path(tmp)/"eyecept.db"
        with closing(sqlite3.connect((root/DB).resolve().as_uri()+"?mode=ro",uri=True)) as old, closing(sqlite3.connect(dbcopy)) as new:
            old.backup(new)
        check_db(dbcopy)
        with tarfile.open(fileobj=stream,mode="w|") as tar:
            tar.add(dbcopy,arcname=DB)
            tar.add(config,arcname=CONF)
            for directory in SAVED:
                top=root/"app"/directory
                if top.is_symlink(): raise ValueError("Expected a real data directory")
                for path in sorted(top.rglob("*")):
                    if path.is_symlink(): raise ValueError("Unexpected link in saved data")
                    if path.is_file(): tar.add(path,arcname=path.relative_to(root).as_posix())


class _Decrypted(io.RawIOBase):
    def __init__(self, stream):
        self.chunks, self.buffer = media_crypto.iter_decrypt_stream(stream, CONTEXT), b""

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


def restore(target,stream):
    stream = io.BufferedReader(stream, 1024 * 1024) if not hasattr(stream, "peek") else stream
    if stream.peek(8)[:8] == media_crypto.MAGIC:
        stream = io.BufferedReader(_Decrypted(stream), 1024 * 1024)
    target.mkdir(mode=0o700,parents=True,exist_ok=False)
    prefixes=tuple("app/"+d+"/" for d in SAVED)
    with tarfile.open(fileobj=stream,mode="r|") as tar:
        for item in tar:
            name=item.name
            if (not item.isfile() or name not in (DB,CONF) and not name.startswith(prefixes)
                    or "\\" in name or ":" in name or ".." in PurePosixPath(name).parts):
                raise ValueError("Unexpected archive member")
            path=target/name
            if not path.resolve().is_relative_to(target.resolve()): raise ValueError("Invalid path")
            path.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(item) as source, path.open("xb") as dest:
                shutil.copyfileobj(source,dest)
            path.chmod(0o600)
    if not (target/CONF).is_file(): raise ValueError("Missing environment file")
    check_db(target/DB)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest="action",required=True)
    c=actions.add_parser("create")
    home=Path(os.environ.get("EYECEPT_HOME","/srv/eyecept"))
    c.add_argument("--root",type=Path,default=home)
    c.add_argument("--config",type=Path,default=home/"config"/"eyecept.env")
    c.add_argument("--no-encrypt",action="store_true",help="emit a plain tar for an external encryptor (age)")
    r=actions.add_parser("restore")
    r.add_argument("new_directory",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    if args.action=="create":
        if sys.stdout.isatty(): p.error("Pipe the backup to a file or to another program")
        if args.no_encrypt:
            create(args.root,args.config,sys.stdout.buffer)
        else:
            writer = media_crypto.EncryptingWriter(sys.stdout.buffer, CONTEXT, media_crypto.get_keyring(required=True))
            create(args.root,args.config,writer)
            writer.finish()
            sys.stdout.buffer.flush()
    else:
        restore(args.new_directory,sys.stdin.buffer)
        print("Restored SQLite and saved files to the new directory.",file=sys.stderr)
