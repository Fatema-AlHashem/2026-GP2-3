"""Browser cameras on the hosted server: a webcam on an administrator's computer, opened by that computer's browser
only while an operator monitors the camera. Frames are processed on the server like any other live camera.

Choosing the camera in Add/Update Camera links the browser that chose it: an HttpOnly, SameSite=Strict device cookie,
of which only the SHA-256 is stored. Only that browser can send frames for the camera, and its page script opens the
webcam only while a live worker waits for frames, which only an operator can start."""
import hashlib
import hmac
import math
import re
import secrets
from contextlib import closing

import cv2
import numpy as np
from flask import Blueprint, abort, request

from live_camera import BROWSER_SOURCE, browser_frames, browser_source, production
from model import db

COOKIE = 'eyecept_camera_device'
KEEP = 'current'
LINK = re.compile(r'[0-9a-f]{24}')
TOKEN = re.compile(r'[A-Za-z0-9_-]{43}')
DEVICE = re.compile(r'[\x21-\x7e]{1,256}')
MAX_SIDE = 1920
SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}

bp = Blueprint('browser_camera', __name__)


def enabled():
    """On the hosted server a USB camera is a webcam on the administrator's computer, sent by its browser."""
    return production()


_ready = set()


def get_connection():
    """The Eyecept database, with the link table created on first use (also in a fresh database)."""
    conn = db.get_connection()
    if db.DB_PATH not in _ready:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS browser_camera_links (
                    link_id TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )""")
        _ready.add(db.DB_PATH)
    return conn


def install(app):
    get_connection().close()
    app.register_blueprint(bp)


def _digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def device_token():
    token = request.cookies.get(COOKIE, '')
    return token if TOKEN.fullmatch(token) else None


def prepare(form, saved_source=None):
    """(source, pending link) for the camera chosen in the Source list. The saved camera is kept, still linked to its
    own computer, while its current entry stays selected."""
    device = (form.get('source') or '').strip()
    if device == KEEP and saved_source and BROWSER_SOURCE.fullmatch(saved_source):
        return saved_source, None
    label = ''.join(c for c in (form.get('source_label') or '') if c.isprintable()).strip()[:120]
    if device == KEEP or not DEVICE.fullmatch(device) or not label:
        raise ValueError('Choose a camera connected to this computer.')
    link = secrets.token_hex(12)
    token = device_token() or secrets.token_urlsafe(32)
    return browser_source(link, label), {'link': link, 'token': token, 'device': device}


def _camera_of(conn, link):
    return conn.execute("SELECT id, source, is_active FROM cameras WHERE camera_type = 'usb' AND source LIKE ?",
                        (f'browser:{link}:%',)).fetchone()


def conflict(pending, camera_id=None):
    """One webcam of one browser serves one camera."""
    with closing(get_connection()) as conn:
        for (link,) in conn.execute('SELECT link_id FROM browser_camera_links WHERE token_hash = ? AND device_id = ?',
                                    (_digest(pending['token']), pending['device'])).fetchall():
            camera = _camera_of(conn, link)
            if camera and camera[0] != camera_id:
                return 'Camera source already exists'
    return None


def save(pending):
    with closing(get_connection()) as conn, conn:
        conn.execute('INSERT INTO browser_camera_links(link_id, token_hash, device_id) VALUES (?, ?, ?)',
                     (pending['link'], _digest(pending['token']), pending['device']))


def prune():
    """Forget links no camera uses any more (deleted, linked to another computer, or changed to IP)."""
    with closing(get_connection()) as conn, conn:
        conn.execute("""
            DELETE FROM browser_camera_links WHERE NOT EXISTS (
                SELECT 1 FROM cameras WHERE cameras.camera_type = 'usb'
                AND cameras.source LIKE 'browser:' || browser_camera_links.link_id || ':%')""")


def remember(response, pending):
    if pending:
        response.set_cookie(COOKIE, pending['token'], max_age=400 * 86400, secure=production(), httponly=True,
                            samesite='Strict', path='/')
    return response


def jpeg_size(data):
    """(width, height) from a JPEG header, read before decoding anything."""
    if data[:2] != b'\xff\xd8':
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            i += 2
            continue
        length = int.from_bytes(data[i + 2:i + 4], 'big')
        if length < 2 or marker == 0xDA:
            return None
        if marker in SOF_MARKERS:
            if i + 9 > len(data):
                return None
            height, width = int.from_bytes(data[i + 5:i + 7], 'big'), int.from_bytes(data[i + 7:i + 9], 'big')
            return (width, height) if width and height else None
        i += 2 + length
    return None


@bp.get('/browser_camera/assignments')
def assignments():
    """The cameras this browser serves, and whether a live worker wants frames from each now."""
    token = device_token()
    if not enabled() or not token:
        return {'linked': False, 'cameras': []}
    with closing(get_connection()) as conn:
        links = conn.execute('SELECT link_id, device_id FROM browser_camera_links WHERE token_hash = ?',
                             (_digest(token),)).fetchall()
        linked = [(link, device, _camera_of(conn, link)) for link, device in links]
    cameras = []
    for link, device, camera in linked:
        source = BROWSER_SOURCE.fullmatch(camera[1]) if camera else None
        if source and camera[2] == 1:
            browser_frames.touch(link)
            cameras.append({'link': link, 'device': device, 'label': source[2], 'want': browser_frames.wanted(link)})
    return {'linked': any(camera for _, _, camera in linked), 'cameras': cameras}


@bp.post('/browser_camera/<link>/frame')
def frame(link):
    token = device_token()
    if not enabled() or not token or not LINK.fullmatch(link):
        abort(404)
    with closing(get_connection()) as conn:
        row = conn.execute('SELECT token_hash FROM browser_camera_links WHERE link_id = ?', (link,)).fetchone()
        if not row or not hmac.compare_digest(row[0], _digest(token)):
            abort(404)
        camera = _camera_of(conn, link)
    if request.headers.get('X-Eyecept-Camera-State') == 'stopped':
        # The linked browser's camera ended (unplugged) or could not be opened: shown Offline at once (PBI-15).
        try:
            stopped_at = float(request.headers.get('X-Frame-Time', ''))
        except ValueError:
            stopped_at = None
        browser_frames.report_device_lost(link, stopped_at if stopped_at is not None and math.isfinite(stopped_at) else None)
        return {'want': False}
    if not camera or camera[2] != 1 or not browser_frames.wanted(link):
        browser_frames.touch(link)
        return {'want': False}
    data = request.get_data(cache=False)
    size = jpeg_size(data)
    if size is None or max(size) > MAX_SIDE:
        abort(400)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        abort(400)
    try:
        frame_time = float(request.headers.get('X-Frame-Time', '0'))
    except ValueError:
        frame_time = 0.0
    if not math.isfinite(frame_time):
        frame_time = 0.0
    return {'want': browser_frames.push(link, frame_time, image)}
