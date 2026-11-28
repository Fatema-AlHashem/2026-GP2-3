import hmac
import secrets
from flask import current_app, g, session
from model import account_security as auth


def principal():
    if 'principal' not in g:
        g.principal = auth.session_user(session.get('auth_token'))
    return g.principal


def begin_login(user):
    token = auth.issue_session(user)
    if not token:
        return False
    logout()
    session['auth_token'] = token
    session.permanent = True
    g.pop('principal', None)
    return True


def is_login():
    return principal() is not None


def get_user_id():
    return principal()[0] if principal() else None


def get_user_name():
    return principal()[1] if principal() else ''


def get_role():
    return principal()[2] if principal() else ''


def is_admin():
    return get_role() == 'Admin'


def is_operator():
    return get_role() == 'Security Operator'


def is_field():
    return get_role() == 'Security Field'


def replay_handle(camera_id):
    nonce = secrets.token_hex(12)
    signature = auth.keyed(current_app.secret_key, 'replay', session['auth_token'], str(camera_id), nonce)
    return nonce + signature[:32]


def valid_replay(camera_id, handle):
    token = session.get('auth_token')
    if not token or not isinstance(handle, str) or len(handle) != 56 or not handle.isascii():
        return False
    expected = auth.keyed(current_app.secret_key, 'replay', token, str(camera_id), handle[:24])
    return hmac.compare_digest(handle[24:], expected[:32])


def logout():
    auth.end_session(session.get('auth_token'))
    session.clear()
    g.pop('principal', None)
