"""SQLite-backed account credentials, revocable sessions and recovery challenges."""
from contextlib import closing
import hashlib
import hmac
import re
import secrets
import time

from werkzeug.security import check_password_hash, generate_password_hash

from .db import get_connection


PASSWORD_HELP = 'Use 8–128 characters with an uppercase letter, a lowercase letter, a number and one of !@#$%^&*.'
IDLE_SECONDS = 30 * 60
SESSION_SECONDS = 8 * 60 * 60
RESET_SECONDS = 10 * 60
# Obsolete factory credential. Existing installations using it must enroll via recovery.
FACTORY_DIGEST = 'ef797c8118f02dfb649607dd5d3f8c7623048c9c063d532cc95c5ed7a898a64f'
DUMMY_HASH = generate_password_hash(secrets.token_urlsafe(32), method='scrypt')
EMAIL = re.compile(r'^(?!.*\.\.)[A-Za-z0-9]+(?:[._%+-][A-Za-z0-9]+)*\.eyecept@(gmail|outlook|hotmail|yahoo)\.(com|net)$')


def strong_password(value):
    return (isinstance(value, str) and 8 <= len(value) <= 128
            and all(re.search(pattern, value) for pattern in ('[a-z]', '[A-Z]', '[0-9]', '[!@#$%^&*]')))


def hash_password(password):
    if not strong_password(password):
        raise ValueError(PASSWORD_HELP)
    return generate_password_hash(password, method='scrypt')


def matches(stored, password):
    if not isinstance(password, str) or len(password) > 1024 or not stored or stored == FACTORY_DIGEST:
        return False
    if re.fullmatch('[a-f0-9]{64}', stored):
        return hmac.compare_digest(stored, hashlib.sha256(password.encode()).hexdigest())
    return check_password_hash(stored, password)


def install_schema(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS auth_sessions (
            digest TEXT PRIMARY KEY, user_id INTEGER NOT NULL, role TEXT NOT NULL,
            last_seen INTEGER NOT NULL, expires INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS auth_sessions_user ON auth_sessions(user_id);
        CREATE TABLE IF NOT EXISTS account_recovery (
            flow TEXT PRIMARY KEY, user_id INTEGER UNIQUE NOT NULL, proof TEXT NOT NULL,
            stage TEXT NOT NULL, expires INTEGER NOT NULL, attempts INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS auth_limits (
            scope TEXT PRIMARY KEY, hits INTEGER NOT NULL, expires INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS auth_limits_expiry ON auth_limits(expires);
        CREATE TABLE IF NOT EXISTS alert_archive (
            alert_id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL, previous_status TEXT);
        CREATE TABLE IF NOT EXISTS recording_permissions (
            file_key TEXT PRIMARY KEY, camera_id INTEGER NOT NULL, owner_id INTEGER);
        CREATE TABLE IF NOT EXISTS security_events (
            id INTEGER PRIMARY KEY, happened_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            action TEXT NOT NULL, user_id INTEGER, object_id INTEGER);
    """)


def event(conn, action, user_id=None, object_id=None):
    return conn.execute('INSERT INTO security_events(action,user_id,object_id) VALUES(?,?,?)',
                        (action, user_id, object_id)).lastrowid


def revoke_user(conn, user_id):
    conn.execute('DELETE FROM auth_sessions WHERE user_id=?', (user_id,))
    conn.execute('DELETE FROM account_recovery WHERE user_id=?', (user_id,))


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def issue_session(user):
    now = int(time.time())
    token = secrets.token_urlsafe(32)
    with closing(get_connection()) as conn, conn:
        conn.execute('DELETE FROM auth_sessions WHERE expires<=? OR last_seen<=?', (now, now - IDLE_SECONDS))
        issued = conn.execute("""INSERT INTO auth_sessions(digest,user_id,role,last_seen,expires)
            SELECT ?, id, role, ?, ? FROM users WHERE id=? AND password=? AND role=?""",
                              (digest(token), now, now + SESSION_SECONDS, user[0], user[3], user[4]))
        if issued.rowcount:
            event(conn, 'login', user[0])
            return token


def session_user(token):
    if not isinstance(token, str) or len(token) != 43:
        return None
    key, now = digest(token), int(time.time())
    with closing(get_connection()) as conn, conn:
        user = conn.execute("""SELECT u.id,u.name,u.role,s.last_seen FROM auth_sessions s
            JOIN users u ON u.id=s.user_id AND u.role=s.role
            WHERE s.digest=? AND s.expires>? AND s.last_seen>?""", (key, now, now - IDLE_SECONDS)).fetchone()
        if user and user[3] <= now - 60:
            conn.execute('UPDATE auth_sessions SET last_seen=? WHERE digest=? AND last_seen=?', (now, key, user[3]))
        return user


def end_session(token):
    if token:
        with closing(get_connection()) as conn, conn:
            key = digest(token)
            row = conn.execute('SELECT user_id FROM auth_sessions WHERE digest=?', (key,)).fetchone()
            conn.execute('DELETE FROM auth_sessions WHERE digest=?', (key,))
            if row:
                event(conn, 'logout', row[0])


def keyed(secret, *parts):
    key = secret.encode() if isinstance(secret, str) else secret
    return hmac.new(key, '\0'.join(parts).encode(), hashlib.sha256).hexdigest()


def allow_attempt(secret, action, source, account, limits, seconds):
    now = int(time.time())
    with closing(get_connection()) as conn, conn:
        conn.execute('DELETE FROM auth_limits WHERE expires<=?', (now,))
        for scope, value, limit in [('source', source, limits[0]), ('account', account.casefold(), limits[1])]:
            key = keyed(secret, action, scope, value)
            result = conn.execute("""INSERT INTO auth_limits VALUES (?,1,?)
                ON CONFLICT(scope) DO UPDATE SET hits=hits+1 WHERE hits<?""", (key, now + seconds, limit))
            if not result.rowcount:
                return False
        return True


def start_recovery(secret, flow, user_id, email):
    code = f'{secrets.randbelow(1000000):06d}'
    with closing(get_connection()) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        if not conn.execute('SELECT 1 FROM users WHERE id=? AND email=?', (user_id, email)).fetchone():
            return None
        conn.execute('DELETE FROM account_recovery WHERE expires<=? OR user_id=?', (int(time.time()), user_id))
        conn.execute("INSERT INTO account_recovery VALUES(?,?,?,'code',?,5)",
                     (digest(flow), user_id, keyed(secret, 'code', flow, code), int(time.time()) + RESET_SECONDS))
    return code


def verify_recovery(secret, flow, code):
    if not flow or not isinstance(code, str) or len(code) > 32:
        return None
    with closing(get_connection()) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        key = digest(flow)
        row = conn.execute("""SELECT proof FROM account_recovery WHERE flow=?
            AND stage='code' AND expires>? AND attempts>0""", (key, int(time.time()))).fetchone()
        if not row:
            return None
        if not hmac.compare_digest(row[0], keyed(secret, 'code', flow, code)):
            conn.execute('UPDATE account_recovery SET attempts=attempts-1 WHERE flow=?', (key,))
            return None
        grant = secrets.token_urlsafe(32)
        conn.execute("""UPDATE account_recovery SET stage='grant',proof=?,expires=? WHERE flow=?""",
                     (digest(grant), int(time.time()) + RESET_SECONDS, key))
        return grant


def finish_recovery(flow, grant, password):
    if not flow or not grant or not strong_password(password):
        return False
    password_hash = hash_password(password)
    with closing(get_connection()) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        row = conn.execute("""SELECT user_id FROM account_recovery WHERE flow=? AND proof=?
            AND stage='grant' AND expires>?""", (digest(flow), digest(grant), int(time.time()))).fetchone()
        if not row:
            return False
        changed = conn.execute('UPDATE users SET password=? WHERE id=?', (password_hash, row[0]))
        revoke_user(conn, row[0])
        event(conn, 'password_reset', row[0])
        return bool(changed.rowcount)
