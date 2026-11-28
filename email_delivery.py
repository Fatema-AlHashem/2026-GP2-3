"""Password-reset e-mail delivery: SMTP (Gmail by default, as in the original local version) or an HTTPS e-mail API.

EMAIL_PROVIDERS lists the transports to try, in order (default "smtp"); the first that succeeds delivers the message.
HTTPS APIs (port 443, no SMTP needed): brevo (BREVO_API_KEY), mailjet (MAILJET_API_KEY + MAILJET_SECRET_KEY),
smtp2go (SMTP2GO_API_KEY), mailersend (MAILERSEND_API_KEY), elasticemail (ELASTICEMAIL_API_KEY), resend, sendgrid,
mailgun, gmail_api. The sender is EMAIL_FROM (a sender address verified with that provider) and EMAIL_FROM_NAME.
EMAIL_SMTP_PORT may list fall-back ports ("587,465"). Credentials are read from the environment when a message is
sent and are never logged; failures name only the transport and the error type or HTTP status.
"""
import base64
import re
import os
import smtplib
import socket
import ssl
from email.message import EmailMessage

import requests

TIMEOUT = 15


class DeliveryError(RuntimeError):
    """Every configured transport failed; the message lists each transport and the error type only."""


def _sender():
    sender = os.environ.get('EMAIL_FROM') or os.environ.get('EMAIL_USER')
    if not sender:
        raise RuntimeError('no sender address (EMAIL_FROM / EMAIL_USER)')
    return sender, os.environ.get('EMAIL_FROM_NAME', 'Eyecept')


def _message(to_email, subject, body):
    sender, name = _sender()
    message = EmailMessage()
    message['Subject'] = subject
    message['From'] = f'{name} <{sender}>'
    message['To'] = to_email
    message.set_content(body)
    return message


def _require(*names):
    values = [os.environ.get(name) for name in names]
    missing = [name for name, value in zip(names, values) if not value]
    if missing:
        raise RuntimeError('not configured (' + ', '.join(missing) + ')')
    return values


def _login(server, user, password):
    """AUTH PLAIN only when offered: smtplib would otherwise fall back to AUTH LOGIN after a refusal, and Gmail then
    drops the connection, hiding its real answer (535 wrong password / 534 sign-in challenge) behind a disconnect."""
    server.ehlo_or_helo_if_needed()
    if 'plain' in server.esmtp_features.get('auth', '').lower().split():
        server.user, server.password = user, password
        server.auth('PLAIN', server.auth_plain)
    else:
        server.login(user, password)


def _smtp(to_email, subject, body):
    user, password = _require('EMAIL_USER', 'EMAIL_PASS')
    host = os.environ.get('EMAIL_SMTP_HOST', 'smtp.gmail.com')
    ports = [int(p) for p in os.environ.get('EMAIL_SMTP_PORT', '587').replace(' ', '').split(',') if p]
    message = _message(to_email, subject, body)
    last = None
    for port in ports:
        try:
            if port == 465:
                with smtplib.SMTP_SSL(host, port, timeout=TIMEOUT, context=ssl.create_default_context()) as server:
                    _login(server, user, password)
                    server.send_message(message)
            else:
                with smtplib.SMTP(host, port, timeout=TIMEOUT) as server:
                    server.starttls(context=ssl.create_default_context())
                    _login(server, user, password)
                    server.send_message(message)
            return f'smtp:{port}'
        except (TimeoutError, socket.timeout, socket.gaierror, ConnectionError, smtplib.SMTPConnectError,
                smtplib.SMTPServerDisconnected) as exc:
            last = exc  # this port is unreachable from here: try the next one
    raise last


def _https(method, url, **kwargs):
    response = requests.request(method, url, timeout=TIMEOUT, allow_redirects=False, **kwargs)
    if response.status_code >= 300:
        # The provider's own short reason (e.g. "unauthorized: Key not found", "sender not valid"); any e-mail
        # address in it is masked so recipients never reach the log.
        try:
            data = response.json()
            if isinstance(data, dict):
                inner = (data.get('Messages') or [{}])[0] if isinstance(data.get('Messages'), list) else {}
                errors = (inner.get('Errors') or [{}])[0] if isinstance(inner, dict) else {}
                reason = ' '.join(str(v) for v in (data.get('code') or data.get('ErrorCode') or '',
                                                   data.get('message') or data.get('ErrorMessage')
                                                   or errors.get('ErrorMessage') or (data.get('data') or {})
                                                   .get('error') or '') if v)
            else:
                reason = ''
        except ValueError:
            reason = ''
        reason = re.sub(r'[\w.+-]+@[\w.-]+', '<address>', reason)[:120]
        raise RuntimeError(f'HTTP {response.status_code}' + (f' {reason}' if reason else ''))
    return response


def _gmail_api(to_email, subject, body):
    client_id, client_secret, refresh = _require('GMAIL_CLIENT_ID', 'GMAIL_CLIENT_SECRET', 'GMAIL_REFRESH_TOKEN')
    token = _https('POST', 'https://oauth2.googleapis.com/token',
                   data={'client_id': client_id, 'client_secret': client_secret, 'refresh_token': refresh,
                         'grant_type': 'refresh_token'}).json()['access_token']
    raw = base64.urlsafe_b64encode(_message(to_email, subject, body).as_bytes()).decode()
    _https('POST', 'https://gmail.googleapis.com/gmail/v1/users/me/messages/send',
           headers={'Authorization': f'Bearer {token}'}, json={'raw': raw})
    return 'gmail_api'


def _brevo(to_email, subject, body):
    (key,) = _require('BREVO_API_KEY')
    sender, name = _sender()
    _https('POST', 'https://api.brevo.com/v3/smtp/email', headers={'api-key': key, 'accept': 'application/json'},
           json={'sender': {'name': name, 'email': sender}, 'to': [{'email': to_email}], 'subject': subject,
                 'textContent': body})
    return 'brevo'


def _resend(to_email, subject, body):
    (key,) = _require('RESEND_API_KEY')
    sender, name = _sender()
    _https('POST', 'https://api.resend.com/emails', headers={'Authorization': f'Bearer {key}'},
           json={'from': f'{name} <{sender}>', 'to': [to_email], 'subject': subject, 'text': body})
    return 'resend'


def _sendgrid(to_email, subject, body):
    (key,) = _require('SENDGRID_API_KEY')
    sender, name = _sender()
    _https('POST', 'https://api.sendgrid.com/v3/mail/send', headers={'Authorization': f'Bearer {key}'},
           json={'personalizations': [{'to': [{'email': to_email}]}], 'from': {'email': sender, 'name': name},
                 'subject': subject, 'content': [{'type': 'text/plain', 'value': body}]})
    return 'sendgrid'


def _mailgun(to_email, subject, body):
    key, domain = _require('MAILGUN_API_KEY', 'MAILGUN_DOMAIN')
    sender, name = _sender()
    base = os.environ.get('MAILGUN_API_BASE', 'https://api.mailgun.net').rstrip('/')
    _https('POST', f'{base}/v3/{domain}/messages', auth=('api', key),
           data={'from': f'{name} <{sender}>', 'to': to_email, 'subject': subject, 'text': body})
    return 'mailgun'


def _mailjet(to_email, subject, body):
    key, secret = _require('MAILJET_API_KEY', 'MAILJET_SECRET_KEY')
    sender, name = _sender()
    reply = _https('POST', 'https://api.mailjet.com/v3.1/send', auth=(key, secret),
                   json={'Messages': [{'From': {'Email': sender, 'Name': name}, 'To': [{'Email': to_email}],
                                       'Subject': subject, 'TextPart': body}]}).json()
    status = ((reply.get('Messages') or [{}])[0]).get('Status')
    if status != 'success':
        raise RuntimeError(f'Mailjet status {status}')
    return 'mailjet'


def _smtp2go(to_email, subject, body):
    (key,) = _require('SMTP2GO_API_KEY')
    sender, name = _sender()
    # The key goes in the header and the body: the live API answered a header-only request with
    # "The 'api_key' parameter was not found" (probe from Hyperstack, 2026-11-29).
    reply = _https('POST', 'https://api.smtp2go.com/v3/email/send', headers={'X-Smtp2go-Api-Key': key},
                   json={'api_key': key, 'sender': f'{name} <{sender}>', 'to': [to_email], 'subject': subject,
                         'text_body': body}).json()
    if (reply.get('data') or {}).get('succeeded') != 1:
        raise RuntimeError('SMTP2GO did not accept the message')
    return 'smtp2go'


def _mailersend(to_email, subject, body):
    (key,) = _require('MAILERSEND_API_KEY')
    sender, name = _sender()
    _https('POST', 'https://api.mailersend.com/v1/email', headers={'Authorization': f'Bearer {key}'},
           json={'from': {'email': sender, 'name': name}, 'to': [{'email': to_email}], 'subject': subject,
                 'text': body})
    return 'mailersend'


def _elasticemail(to_email, subject, body):
    (key,) = _require('ELASTICEMAIL_API_KEY')
    sender, name = _sender()
    _https('POST', 'https://api.elasticemail.com/v4/emails/transactional',
           headers={'X-ElasticEmail-ApiKey': key},
           json={'Recipients': {'To': [to_email]},
                 'Content': {'From': f'{name} <{sender}>', 'Subject': subject,
                             'Body': [{'ContentType': 'PlainText', 'Content': body}]}})
    return 'elasticemail'


TRANSPORTS = {'smtp': _smtp, 'gmail_api': _gmail_api, 'brevo': _brevo, 'resend': _resend, 'sendgrid': _sendgrid,
              'mailgun': _mailgun, 'mailjet': _mailjet, 'smtp2go': _smtp2go, 'mailersend': _mailersend,
              'elasticemail': _elasticemail}


def _reason(exc):
    code = getattr(exc, 'smtp_code', None)
    text = str(exc) if isinstance(exc, RuntimeError) else ''
    return type(exc).__name__ + (f' {code}' if code else '') + (f' ({text[:80]})' if text else '')


def send_message(to_email, subject, body):
    """Deliver with the first configured transport that works; returns its name, or raises DeliveryError."""
    failures = []
    for name in [n.strip() for n in os.environ.get('EMAIL_PROVIDERS', 'smtp').split(',') if n.strip()]:
        transport = TRANSPORTS.get(name)
        if transport is None:
            failures.append(f'{name}: unknown transport')
            continue
        try:
            used = transport(to_email, subject, body)
        except Exception as exc:
            failures.append(f'{name}: {_reason(exc)}')
            continue
        print(f'[EMAIL] message accepted by {used}', flush=True)
        return used
    raise DeliveryError('; '.join(failures) or 'no e-mail transport configured')
