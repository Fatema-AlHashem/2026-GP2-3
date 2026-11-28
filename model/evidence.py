"""Resolve only registered evidence within the application's two media directories."""
from pathlib import Path, PureWindowsPath
from contextlib import closing
import os
import re
import stat
from .db import get_connection


KINDS = {'snapshot': ('snapshots', 'snapshot_path', {'.jpg', '.jpeg', '.png'}),
         'clip': ('clips', 'clip_path', {'.mp4'})}


def recording_key(bucket, filename):
    return bucket + '/' + Path(filename).stem.casefold()


def register_recording(video_path, camera_id, owner_id):
    path = Path(video_path)
    bucket = path.parent.name if path.parent.parent.name == 'videos' else 'legacy'
    with closing(get_connection()) as conn, conn:
        conn.execute('INSERT INTO recording_permissions VALUES (?,?,?)',
                     (recording_key(bucket, path.name), camera_id, owner_id))


def recording_grants():
    with closing(get_connection()) as conn:
        return {key: (cid, uid) for key, cid, uid in
                conn.execute('SELECT file_key,camera_id,owner_id FROM recording_permissions')}


def recording_visible(grants, bucket, filename, camera_id, user_id):
    grant = grants.get(recording_key(bucket, filename))
    if grant:
        return grant[0] == camera_id and grant[1] in (None, user_id)
    # Historic exports did not carry an owner. Preserve local archival access.
    if os.getenv('EYECEPT_ENV', 'local').lower() == 'production':
        return False
    match = re.search(r'(?:^|_)cam(\d+)(?:_|\.)', filename, re.I)
    return match is None or int(match[1]) == camera_id


def regular_under(root, path):
    root, path = Path(root), Path(path)
    try:
        if not path.is_relative_to(root):
            return False
        for part in (path, *path.parents):
            info = part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
            if part == root:
                break
        return path.is_file() and path.resolve(strict=True).is_relative_to(root.resolve(strict=True))
    except (OSError, RuntimeError, ValueError):
        return False


def safe_file(root, kind, stored):
    if not isinstance(stored, str) or not stored:
        return None
    directory, _, extensions = KINDS[kind]
    base = Path(root) / directory
    # Older Windows records can contain backslashes or absolute names.
    value = stored.replace('\\', '/')
    name = value.rsplit('/', 1)[-1]
    if (not name or name.startswith('.') or name.rstrip(' .') != name
            or PureWindowsPath(name).is_reserved() or re.search(r'[<>:"|?*\x00-\x1f]', name)
            or Path(name).suffix.lower() not in extensions):
        return None
    path = base / name
    if value not in (name, f'{directory}/{name}', path.as_posix()):
        return None
    try:
        for part in (base, path):
            info = part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return None
        if stat.S_ISREG(info.st_mode) and path.resolve(strict=True).parent == base.resolve(strict=True):
            return path
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def find_evidence(conn, root, kind, *, alert_id=None, filename=None, field=False):
    directory, column, _ = KINDS[kind]
    visible = "status IS NOT 'Archived'" + (' AND false_positive=0' if field else '')
    if alert_id is not None:
        if not 0 < alert_id < 2**63:
            return None
        rows = conn.execute(f'SELECT id,{column} FROM alerts WHERE id=? AND {visible}', (alert_id,))
    else:
        if not filename or '/' in filename or '\\' in filename:
            return None
        absolute = (Path(root) / directory / filename).as_posix()
        values = (filename, f'{directory}/{filename}', absolute)
        rows = conn.execute(f"""SELECT id,{column} FROM alerts
            WHERE replace({column},char(92),'/') IN (?,?,?) AND {visible}""", values)
    for record_id, stored in rows:
        path = safe_file(root, kind, stored)
        if path:
            return record_id, path
    # Historical analysis views can also associate media directly with an appearance.
    if alert_id is None and not field:
        columns = {row[1] for row in conn.execute('PRAGMA table_info(analysis_occurrences)')}
        if {column, 'alert_id'} <= columns:
            rows = conn.execute(f"""SELECT alert_id,{column} FROM analysis_occurrences o
                WHERE replace({column},char(92),'/') IN (?,?,?) AND NOT EXISTS (
                SELECT 1 FROM alerts a WHERE a.id=o.alert_id AND a.status='Archived')""", values)
            for record_id, stored in rows:
                path = safe_file(root, kind, stored)
                if path:
                    return record_id, path
    return None


def clip_details(conn, record_id, path):
    alert = conn.execute('''SELECT a.camera_id, c.name, a.created_at
        FROM alerts a LEFT JOIN cameras c ON c.id=a.camera_id WHERE a.id=?''', (record_id,)).fetchone()
    if alert:
        camera_id, name, timestamp = alert
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analysis_camera_names'").fetchone():
            historical = conn.execute('''SELECT name FROM analysis_camera_names
                WHERE camera_id=? AND first_alert_id<=? ORDER BY first_alert_id DESC LIMIT 1''',
                                      (camera_id, record_id)).fetchone()
            if historical:
                name = historical[0]
        return name or (f'Camera {camera_id}' if camera_id is not None else 'Unknown camera'), timestamp

    # Appearance evidence can have its own metadata and no associated alert.
    columns = {row[1] for row in conn.execute('PRAGMA table_info(analysis_occurrences)')}
    if {'clip_path', 'alert_id', 'camera_name', 'observed_at'} <= columns:
        details = conn.execute('''SELECT camera_name,observed_at FROM analysis_occurrences
            WHERE alert_id IS ? AND replace(clip_path,char(92),'/') IN (?,?,?)
            ORDER BY observed_at LIMIT 1''',
                               (record_id, path.name, f'clips/{path.name}', path.as_posix())).fetchone()
        if details:
            return details[0] or 'Unknown camera', details[1]
    return 'Unknown camera', None
