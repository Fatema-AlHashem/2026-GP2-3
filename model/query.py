import sqlite3
import ssl
from urllib.parse import urlsplit
from werkzeug.security import generate_password_hash
from . import account_security as auth
from .account_security import hash_password
import uuid
from datetime import datetime
from .db import get_connection
from .camera_history import preserve_camera_name
from contextlib import closing
import os
from dotenv import load_dotenv

if os.getenv('EYECEPT_ENV', 'local').lower() == 'local':
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))


def create_user(name, email, password, role, phone):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO users (name, email, password, role, phone)
            VALUES (?, ?, ?, ?, ?)
        """,
            (name, email, hash_password(password), role, phone),
        )

        conn.commit()
        return True

    except Exception as e:
        print(type(e).__name__, e)
        return False

    finally:
        conn.close()


def get_user_by_email(email):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()

    conn.close()
    return user

def get_user_by_phone(phone):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE phone = ?", (phone,))
    user = cursor.fetchone()

    conn.close()
    return user



def verify_user(email, password, role):
    user = get_user_by_email(email)

    if not auth.matches(user[3] if user else auth.DUMMY_HASH, password) or not user or user[4] != role:
        return None
    if len(user[3]) == 64:
        # Existing users keep their working passwords until their next password change.
        encoded = generate_password_hash(password, method='scrypt')
        with closing(get_connection()) as conn, conn:
            if not conn.execute('UPDATE users SET password=? WHERE id=? AND password=? AND role=?',
                                (encoded, user[0], user[3], role)).rowcount:
                return None
        user = (*user[:3], encoded, *user[4:])
    return user


def get_user_by_id(user_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM users WHERE id = ?
    """, (user_id,))

    user = cursor.fetchone()

    conn.close()
    return user



def update_user(user_id, name, email, phone, role, password=None):
    encoded = hash_password(password) if password else None
    with closing(get_connection()) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        old = conn.execute("SELECT email,role FROM users WHERE id=? AND role!='Admin'", (user_id,)).fetchone()
        if not old or role not in ('Security Operator', 'Security Field'):
            return False
        conn.execute("UPDATE users SET name=?,email=?,phone=?,role=?,password=COALESCE(?,password) WHERE id=?",
                     (name, email, phone, role, encoded, user_id))
        if old != (email, role) or encoded:
            auth.revoke_user(conn, user_id)
            auth.event(conn, 'account_updated', object_id=user_id)
        return True


def update_password(user_id, password, previous_hash):
    with closing(get_connection()) as conn, conn:
        changed = conn.execute('UPDATE users SET password=? WHERE id=? AND password=?',
                               (hash_password(password), user_id, previous_hash))
        if changed.rowcount:
            auth.revoke_user(conn, user_id)
            auth.event(conn, 'password_changed', user_id)
        return bool(changed.rowcount)


def delete_user(user_id):
    with closing(get_connection()) as conn, conn:
        changed = conn.execute("DELETE FROM users WHERE id=? AND role!='Admin'", (user_id,))
        if changed.rowcount:
            auth.revoke_user(conn, user_id)
            auth.event(conn, 'account_deleted', object_id=user_id)
        return bool(changed.rowcount)


def update_profile(user_id, data):
    if not data or set(data) - {'name', 'email', 'phone'}:
        raise ValueError('Invalid profile fields')
    with closing(get_connection()) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        if 'email' in data:
            current = conn.execute('SELECT email FROM users WHERE id=?', (user_id,)).fetchone()
            if current and current[0] != data['email']:
                auth.revoke_user(conn, user_id)
        fields = ', '.join(f'{key}=?' for key in data)
        conn.execute(f'UPDATE users SET {fields} WHERE id=?', (*data.values(), user_id))


def get_all_users():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(" SELECT * FROM users WHERE role != 'Admin' ORDER BY id DESC")
    users = cursor.fetchall()

    conn.close()
    return users


# =========================
# PASSWORD RESET
# =========================

def get_all_cameras():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM cameras
        ORDER BY id DESC
    """)

    data = cursor.fetchall()

    conn.close()

    return data

def get_all_active_cameras():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM cameras
        WHERE is_active = 1
        ORDER BY id ASC
    """)

    data = cursor.fetchall()

    conn.close()

    return data


# =========================
# SMS LOGS
# =========================


def log_sms(alert_id, user_id, message):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO sms_logs (alert_id, user_id, message)
        VALUES (?, ?, ?)
    """,
        (alert_id, user_id, message),
    )

    conn.commit()
    conn.close()  




# =========================
# ALERTS
# =========================

def create_alert(
    level,
    threat_level,
    snapshot_path,
    clip_path,
    reason,
    camera_id
):
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO alerts (
            level,
            threat_level,
            snapshot_path,
            clip_path,
            reason,
            camera_id,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, datetime('now', '+3 hours'))
        """,
        (
            level,
            threat_level,
            snapshot_path,
            clip_path,
            reason,
            camera_id
        ),
    )

    alert_id = cursor.lastrowid

    conn.commit()

    conn.close()

    return alert_id


def mark_false_positive(alert_id, actor):
    with closing(get_connection()) as conn, conn:
        changed = conn.execute("""UPDATE alerts SET false_positive=1,status='False Positive'
            WHERE id=? AND false_positive=0 AND status IS NOT 'Archived'""", (alert_id,))
        if changed.rowcount:
            auth.event(conn, 'false_positive', actor, alert_id)
        return bool(changed.rowcount)


def get_alerts():
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
       SELECT
        alerts.*,
        cameras.name
    FROM alerts
    LEFT JOIN cameras
    ON alerts.camera_id = cameras.id
    WHERE alerts.false_positive = 0 AND alerts.status IS NOT 'Archived'
    ORDER BY alerts.created_at DESC
    """)

    data = cursor.fetchall()

    conn.close()

    return data


def get_security_fields():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, phone FROM users
        WHERE role = 'Security Field'
    """)

    data = cursor.fetchall()
    conn.close()

    return data


def get_alert(alert_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM alerts WHERE id=?", (alert_id,))
    alert = cursor.fetchone()

    conn.close()
    return alert


# =========================
# EMAIL 
# =========================

import smtplib
from email.mime.text import MIMEText


def send_email(to_email, code):
    body = f"""Hello,

We received a request to reset your Eyecept account password.

Your verification code is: {code}

If you did not request this, please ignore this email.

Eyecept Team
"""

    msg = MIMEText(body)
    msg['Subject'] = "Eyecept Password Reset Code"
    smtp_user = os.environ["EMAIL_USER"]
    smtp_password = os.environ["EMAIL_PASS"]
    sender = os.environ.get("EMAIL_FROM") or smtp_user
    msg["From"] = f"Eyecept <{sender}>"
    msg['To'] = to_email

    smtp_host = os.environ.get("EMAIL_SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.environ.get("EMAIL_SMTP_PORT", "587"))
    with smtplib.SMTP(smtp_host, smtp_port, timeout=8) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(smtp_user, smtp_password)
        server.send_message(msg)


# =========================
# SMS
# =========================

import requests
from requests.auth import HTTPBasicAuth


def send_sms_gateway(to_phone, message):
    # Load the installation's private Android gateway configuration at delivery time.
    url, username, password = (os.getenv(name) for name in
                               ('SMSGATE_URL', 'SMSGATE_USERNAME', 'SMSGATE_PASSWORD'))
    if not all((url, username, password)):
        raise RuntimeError('Android SMS Gateway is not configured')
    destination = urlsplit(url)
    if (not destination.hostname or destination.username or destination.password or destination.fragment
            or destination.scheme not in ('http', 'https')
            or (os.getenv('EYECEPT_ENV', 'local').lower() == 'production' and destination.scheme != 'https')):
        raise RuntimeError('A private HTTPS SMS gateway is required in production')
    response = requests.post(
        url,
        json={
            "textMessage": {
                "text": message
            },
            "phoneNumbers": [
                to_phone
            ]
        },
        auth=HTTPBasicAuth(
            username,
            password
        ),
        timeout=10,
        allow_redirects=False
    )

    if response.is_redirect is True:
        raise RuntimeError("SMS gateway redirection is disabled")
    response.raise_for_status()
    return response.json()
    
def create_camera(
        name,
        source,
        camera_type
    ):
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO cameras (
                name,
                source,
                camera_type,
                status,
                is_active
            )
            VALUES (?, ?, ?, 'unchecked', 1)
        """, (
            name,
            source,
            camera_type
        ))

        conn.commit()
        conn.close()
        
        
def get_camera_by_id(camera_id):
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM cameras
            WHERE id = ?
        """, (camera_id,))

        data = cursor.fetchone()

        conn.close()

        return data


def update_camera(
        camera_id,
        *,
        name,
        source,
        camera_type,
        is_active
    ):
    with closing(get_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        preserve_camera_name(conn, camera_id, name)
        conn.execute("""
            UPDATE cameras
            SET
                name = ?,
                source = ?,
                camera_type = ?,
                status = CASE
                    WHEN ? = 0 THEN 'disabled'
                    WHEN source IS NOT ? OR camera_type IS NOT ? OR is_active IS NOT 1 THEN 'unchecked'
                    ELSE status
                END,
                last_seen = CASE WHEN source IS NOT ? OR camera_type IS NOT ?
                    THEN NULL ELSE last_seen END,
                is_active = ?
            WHERE id = ?
        """, (
            name,
            source,
            camera_type,
            is_active,
            source,
            camera_type,
            source,
            camera_type,
            is_active,
            camera_id
        ))

def record_camera_health(camera_id, source, camera_type, status):
    """Store an observation only if it belongs to the current active source."""
    conn = get_connection()
    try:
        conn.execute("""
            UPDATE cameras
            SET status = ?,
                last_seen = CASE WHEN ? = 'online' THEN CURRENT_TIMESTAMP ELSE last_seen END
            WHERE id = ? AND source = ? AND camera_type = ? AND is_active = 1
        """, (status, status, camera_id, source, camera_type))
        conn.commit()
    finally:
        conn.close()
        
        
def delete_camera(camera_id):
    with closing(get_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        preserve_camera_name(conn, camera_id)
        conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))



def get_camera_by_name(name):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM cameras WHERE name = ?",
        (name,)
    )

    camera = cursor.fetchone()
    conn.close()

    return camera


def get_camera_by_source(source):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM cameras WHERE source = ?",
        (source,)
    )

    camera = cursor.fetchone()
    conn.close()

    return camera        
    
    
def get_latest_alert():
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM alerts
        WHERE status IS NOT 'Archived' AND false_positive=0
        ORDER BY id DESC
        LIMIT 1
    """)

    data = cursor.fetchone()

    conn.close()

    return data    




def warning_alerts_after(alert_id):
    conn = get_connection()
    try:
        return conn.execute(
            'SELECT id, level, threat_level, snapshot_path, reason FROM alerts '
            "WHERE id > ? AND level IN (2, 3) AND false_positive = 0 AND status IS NOT 'Archived' ORDER BY id LIMIT 100",
            (alert_id,)).fetchall()
    finally:
        conn.close()
