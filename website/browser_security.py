"""Shared browser protections and the intentionally public asset endpoints."""
from pathlib import Path, PureWindowsPath
from contextlib import ExitStack
from datetime import timedelta
import hmac
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from urllib.parse import urlsplit

from flask import abort, current_app, g, request, send_file, session
from model.account_security import session_user


ASSETS = {'.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.ico',
          '.ttf', '.woff', '.woff2', '.eot', '.mp3'}


def csrf_token():
    if 'csrf' not in session:
        session['csrf'] = secrets.token_urlsafe(32)
    return session['csrf']


def configure_sessions(app, profile, secret):
    if profile not in ('local', 'production'):
        raise RuntimeError('EYECEPT_ENV must be local or production.')
    production = profile == 'production'
    if (secret is not None and len(secret.encode()) < 32) or (production and not secret):
        raise RuntimeError('Configure EYECEPT_SECRET_KEY with at least 32 random bytes.')
    app.config.update(SECRET_KEY=secret or secrets.token_urlsafe(48), SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=production,
                      PERMANENT_SESSION_LIFETIME=timedelta(hours=8), SESSION_REFRESH_EACH_REQUEST=False)
    return production


def authorized_frames(source, credential, slot=None):
    deadline = 0
    try:
        for frame in source:
            now = time.monotonic()
            if now >= deadline:
                if not session_user(credential):
                    break
                deadline = now + 5
            yield frame
    finally:
        try:
            close = getattr(source, 'close', None)
            if close:
                close()
        finally:
            if slot:
                slot.close()


def serve_assets(app):
    root = Path(app.root_path) / 'website'

    @app.get('/assets/<path:filename>', endpoint='static')
    def asset(filename):
        parts = filename.split('/')
        if any(not re.fullmatch(r'[\w. @()+-]+', p) or p.startswith('.') or p.rstrip(' .') != p
               or PureWindowsPath(p).is_reserved() for p in parts):
            abort(404)
        base = root / 'assets'
        path = base.joinpath(*parts)
        if path.suffix.lower() not in ASSETS:
            abort(404)
        try:
            for item in (path, *path.parents):
                if item == root:
                    break
                info = item.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    abort(404)
            if not path.is_file() or not path.resolve().is_relative_to(base.resolve()):
                abort(404)
        except (OSError, RuntimeError, ValueError):
            abort(404)
        return send_file(path)

    @app.get('/monitoring_stream.js')
    def monitoring_script():
        return send_file(root / 'monitoring_stream.js')

    @app.get('/paired_replay.js')
    def paired_script():
        return send_file(root / 'paired_replay.js')


def _https_origin(value):
    url = urlsplit(value or '')
    if (url.scheme != 'https' or not url.hostname or url.username or url.password
            or url.path not in ('', '/') or url.query or url.fragment):
        raise RuntimeError('Set EYECEPT_PUBLIC_ORIGIN to the HTTPS origin of this deployment.')
    _ = url.port  # validates an optional port
    return url


def protect_browser(app, production=False, origin=None, additional_origins=None, trust_local_proxy=False):
    """additional_origins: further HTTPS origins of the same deployment, separated by '|' (e.g. a public address next
    to the private Tailscale one). trust_local_proxy: the app listens only on a local socket behind the reverse proxy,
    so the proxy's X-Forwarded-For (one hop, overwritten by nginx) is the real client address."""
    if production:
        urls = [_https_origin(origin)] + [_https_origin(o) for o in (additional_origins or '').split('|') if o.strip()]
        origins = {f'https://{u.netloc}' for u in urls}
        # Requests must name one of these hosts; a cross-site page cannot make a browser send their Origin.
        app.config['TRUSTED_HOSTS'] = sorted({u.hostname for u in urls})
        origin = None if len(origins) > 1 else origins.pop()
        if trust_local_proxy:
            from werkzeug.middleware.proxy_fix import ProxyFix
            app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=0, x_host=0, x_port=0, x_prefix=0)
    app.config.setdefault('EYECEPT_UPLOAD_LIMIT', 1024 ** 3)
    app.config.setdefault('EYECEPT_BATCH_LIMIT', 4 * 1024 ** 3)
    app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024
    app.config['MAX_FORM_PARTS'] = 250
    app.jinja_env.globals['csrf_token'] = csrf_token
    upload_lock = threading.Lock()
    reservations = {}
    single_replays = threading.BoundedSemaphore(2)

    @app.before_request
    def check_write():
        if production and not request.is_secure:
            abort(400)
        # Werkzeug enforces these limits as the body is read, including streamed bodies.
        size = current_app.config['EYECEPT_UPLOAD_LIMIT']
        limits = {'hand_debug_config': size, 'paired_replay.start': size * 2,
                  'batch_processing.upload': current_app.config['EYECEPT_BATCH_LIMIT']}
        if request.endpoint in limits:
            request.max_content_length = limits[request.endpoint] + 1024 * 1024
        if request.endpoint == 'video_feed' and request.args.get('source_mode') == 'mp4':
            from website.session import is_operator, valid_replay
            if is_operator() and valid_replay(request.view_args['camera_id'], request.args.get('session_id')):
                if not single_replays.acquire(blocking=False):
                    return {'error': 'Two single replays are already streaming'}, 429
                g.replay_slot = ExitStack()
                g.replay_slot.callback(single_replays.release)
        if request.method in ('GET', 'HEAD', 'OPTIONS') or request.url_rule is None:
            return
        expected_origin = origin or request.host_url.rstrip('/')
        if request.headers.get('Origin') not in (None, expected_origin) or request.headers.get('Sec-Fetch-Site') == 'cross-site':
            abort(403)
        if request.content_length and request.content_length > request.max_content_length:
            abort(413)
        if request.endpoint == 'browser_camera.frame':
            # Authenticated by the browser's device cookie (HttpOnly, SameSite=Strict), not by a login session, so a
            # registered webcam keeps streaming when someone signs out on that computer. Cross-site pages cannot
            # send the cookie, and the custom header requires a CORS preflight that is never granted.
            if request.headers.get('Origin') != expected_origin or request.headers.get('X-Eyecept-Camera') != '1':
                abort(403)
            return
        token = request.headers.get('X-CSRF-Token')
        if not token and request.mimetype == 'application/x-www-form-urlencoded':
            token = request.form.get('csrf_token')
        expected = session.get('csrf')
        if not expected or not isinstance(token, str) or not token.isascii() or not hmac.compare_digest(expected, token):
            abort(403)
        if request.endpoint in limits and request.mimetype == 'multipart/form-data':
            from website.session import is_operator
            if not is_operator():
                abort(403)
            # Allow space for the multipart spool and destination copy, including concurrent writers.
            reserve = 2 * (request.content_length or request.max_content_length)
            with upload_lock:
                if len(reservations) >= 2:
                    return {'error': 'Two uploads are already active'}, 429
                free = min(shutil.disk_usage(path).free for path in (tempfile.gettempdir(), app.root_path))
                if free < reserve + sum(reservations.values()) + 1024 ** 3:
                    return {'error': 'Insufficient free space for this upload'}, 507
                g.upload_reservation = object()
                reservations[g.upload_reservation] = reserve

    @app.teardown_request
    def release_upload(_error):
        slot = g.pop('replay_slot', None)
        if slot:
            slot.close()
        key = g.pop('upload_reservation', None)
        if key is not None:
            with upload_lock:
                reservations.pop(key, None)

    @app.after_request
    def response_headers(response):
        if response.is_streamed and response.status_code == 200 and request.endpoint in ('video_feed', 'paired_replay.preview'):
            slot = g.pop('replay_slot', None)
            response.response = authorized_frames(response.response, session.get('auth_token'), slot)
            if slot:
                response.call_on_close(slot.close)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Content-Security-Policy'] = "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self'"
        if request.endpoint not in ('static', 'monitoring_script', 'paired_script'):
            response.headers['Cache-Control'] = 'private, no-store'
        if production:
            response.headers['Strict-Transport-Security'] = 'max-age=31536000'
        return response
