"""Level 3 SMS delivery through the Android SMS Gateway, off the camera thread.

The camera stores the alert and hands the Field Security Officers to one background sender, so a slow or unreachable
gateway never delays monitoring. Each (alert, officer) pair is claimed once in the database (``sms_delivery``), so it
is sent at most once even if the same alert is offered twice. A request that certainly did not reach the gateway (no
connection, gateway busy or failing) is retried twice with a back-off. A request that may have reached the phone (the
answer timed out) is never resent blindly: the gateway is asked for the message id first. After the gateway accepts a
message, the phone's own sending state (Sent / Delivered / Failed) is read back for up to two minutes, so the operator
sees what actually happened, not only that a request was made.
"""
import heapq
import itertools
import logging
import queue
import threading
import time

import requests

log = logging.getLogger('eyecept.sms')

RETRY_DELAYS = (3.0, 15.0)                 # after a failure that certainly did not reach the gateway
STATE_CHECKS = (4.0, 10.0, 25.0, 60.0, 120.0)  # seconds after acceptance at which the phone's state is read
FINAL_STATES = {'Processed': 'processed', 'Sent': 'sent', 'Delivered': 'delivered', 'Failed': 'failed'}


def _classify(exc):
    """'retry' (did not reach the gateway), 'unknown' (may have reached it) or 'fail' (will not work by retrying)."""
    if isinstance(exc, (requests.exceptions.ConnectTimeout, requests.exceptions.SSLError)):
        return 'retry'
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return 'unknown'
    if isinstance(exc, requests.exceptions.ConnectionError):
        return 'retry'
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        return 'retry' if code == 429 or code >= 500 else 'fail'
    return 'fail'


def _describe(exc):
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return f'gateway answered HTTP {exc.response.status_code}'
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return 'gateway not reachable (connection timed out)'
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return 'gateway did not answer in time'
    if isinstance(exc, requests.exceptions.ConnectionError):
        return 'gateway not reachable'
    if isinstance(exc, RuntimeError):
        return str(exc)[:120]
    return type(exc).__name__


class SmsDispatcher:
    """One background thread; jobs are (due time, sequence, action, job)."""

    def __init__(self, send, state, log_accepted, claim, update, retry_delays=RETRY_DELAYS, state_checks=STATE_CHECKS,
                 clock=time.monotonic):
        self.send, self.state, self.log_accepted = send, state, log_accepted
        self.claim, self.update = claim, update
        self.retry_delays, self.state_checks, self.clock = retry_delays, state_checks, clock
        self.inbox = queue.Queue()
        self.counter = itertools.count()
        self.lock = threading.Lock()
        self.thread = None

    def submit(self, alert_id, recipients, message):
        """Queue the message for every (user_id, phone) not yet claimed for this alert; returns how many were queued."""
        queued = 0
        for user_id, phone in recipients:
            message_id = self.claim(alert_id, user_id)
            if message_id is None:
                continue  # already sent or being sent for this alert
            job = {'alert_id': alert_id, 'user_id': user_id, 'phone': phone, 'message': message,
                   'message_id': message_id, 'attempts': 0, 'checks': 0}
            self.inbox.put((self.clock(), next(self.counter), 'send', job))
            queued += 1
        if queued:
            self._ensure_thread()
        return queued

    def _ensure_thread(self):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name='eyecept-sms', daemon=True)
                self.thread.start()

    def _run(self):
        pending = []
        while True:
            timeout = None if not pending else max(0.0, pending[0][0] - self.clock())
            try:
                heapq.heappush(pending, self.inbox.get(timeout=timeout))
                continue  # collect everything already queued before acting
            except queue.Empty:
                pass
            while pending and pending[0][0] <= self.clock():
                _, _, action, job = heapq.heappop(pending)
                try:
                    follow_up = self._send(job) if action == 'send' else self._check(job)
                except Exception:
                    log.exception('SMS job failed unexpectedly')
                    follow_up = None
                if follow_up is not None:
                    delay, next_action = follow_up
                    heapq.heappush(pending, (self.clock() + delay, next(self.counter), next_action, job))

    def _send(self, job):
        job['attempts'] += 1
        try:
            reply = self.send(job['phone'], job['message'], job['message_id'])
        except Exception as exc:
            kind = _classify(exc)
            detail = _describe(exc)
            retries_left = job['attempts'] <= len(self.retry_delays)
            if kind == 'unknown':
                # The phone may already have it: ask the gateway about this message id before any resend.
                self.update(job['alert_id'], job['user_id'], 'checking', job['attempts'], detail)
                return self.state_checks[0], 'check'
            if kind == 'retry' and retries_left:
                self.update(job['alert_id'], job['user_id'], 'retrying', job['attempts'], detail)
                log.warning('SMS for alert %s: %s; retrying', job['alert_id'], detail)
                return self.retry_delays[job['attempts'] - 1], 'send'
            self.update(job['alert_id'], job['user_id'], 'failed', job['attempts'], detail)
            log.warning('SMS for alert %s failed: %s', job['alert_id'], detail)
            return None
        self._accepted(job, reply)
        return self.state_checks[0], 'check'

    def _accepted(self, job, reply):
        if job.get('accepted'):
            return
        job['accepted'] = True
        # sms_logs keeps its meaning: the gateway accepted the request for this officer.
        self.log_accepted(job['alert_id'], job['user_id'], job['message'])
        state = FINAL_STATES.get((reply or {}).get('state'))
        self.update(job['alert_id'], job['user_id'], state or 'accepted', job['attempts'], None)
        log.info('SMS for alert %s accepted by the gateway', job['alert_id'])

    def _check(self, job):
        job['checks'] += 1
        try:
            info = self.state(job['message_id'])
        except Exception as exc:
            info, error = None, exc
        else:
            error = None
        if info is None and not job.get('accepted'):
            # The timed-out request never reached the gateway (unknown id): it is safe to send again.
            if error is None and job['attempts'] <= len(self.retry_delays):
                return self.retry_delays[job['attempts'] - 1], 'send'
            if job['checks'] < len(self.state_checks):
                return self.state_checks[job['checks']] - self.state_checks[job['checks'] - 1], 'check'
            self.update(job['alert_id'], job['user_id'], 'failed', job['attempts'], 'gateway state unknown')
            return None
        if info is not None:
            if not job.get('accepted'):
                self._accepted(job, info)
            state = FINAL_STATES.get(info.get('state'))
            if state:
                detail = None
                if state == 'failed':
                    reasons = [r.get('error') for r in info.get('recipients') or [] if r.get('error')]
                    detail = ('phone reported: ' + str(reasons[0])[:100]) if reasons else 'phone reported a failure'
                self.update(job['alert_id'], job['user_id'], state, job['attempts'], detail)
                if state not in ('sent', 'processed'):
                    return None  # delivered or failed: final
        if job['checks'] < len(self.state_checks):
            return self.state_checks[job['checks']] - self.state_checks[job['checks'] - 1], 'check'
        return None


_dispatcher = None
_dispatcher_lock = threading.Lock()


def dispatcher():
    global _dispatcher
    with _dispatcher_lock:
        if _dispatcher is None:
            from model import query
            _dispatcher = SmsDispatcher(send=query.send_sms_gateway, state=query.sms_gateway_state,
                                        log_accepted=query.log_sms, claim=query.claim_sms_delivery,
                                        update=query.update_sms_delivery)
        return _dispatcher


def queue_level3_sms(alert_id, recipients, message):
    """Hand a stored Level 3 alert to the background sender; never blocks on the gateway."""
    try:
        identity, separator, _ = message.partition(' - Level 3 Alarm:')
        if separator:
            from contextlib import closing
            from model.db import get_connection
            with closing(get_connection()) as conn:
                row = conn.execute("SELECT c.name FROM alerts a LEFT JOIN cameras c ON c.id = a.camera_id "
                                   "WHERE a.id = ?", (alert_id,)).fetchone()
            camera_name = row[0] if row and row[0] else 'Unknown camera'
            person = identity if identity.startswith('Person ') and identity[7:].isdigit() else 'Unconfirmed'
            message = (f'Level 3 Alarm\nCamera: {camera_name}\nPerson: {person}\n'
                       'Reason: Hand entered protected ROI.')
        return dispatcher().submit(alert_id, recipients, message)
    except Exception:
        log.exception('SMS for alert %s could not be queued', alert_id)
        return 0
