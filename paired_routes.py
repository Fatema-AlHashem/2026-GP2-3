"""Operator-owned, temporary paired replay jobs. No physical-camera or database lookup.

Lifecycle: uploading -> initializing -> processing <-> paused -> completed | failed; reset ends a job at any time.
A job is registered while its videos upload, so limits and Reset apply to it, and it is removed again on ANY
upload failure (refresh, dropped connection, size limit), so it can never block the next Start.
"""
import json
import re
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
from flask import Blueprint, abort, jsonify, request, send_file, session
from werkzeug.exceptions import ClientDisconnected, RequestEntityTooLarge

from batch_processing import MAX_FILE, probe
from media_upload import UploadTooLarge, copy_limited
import media_crypto
from website.protected_media import media_problem, send_media
from flask import current_app
from threat_levels import DepartureRule
from website.session import is_login, is_operator

bp = Blueprint('paired_replay', __name__, url_prefix='/paired_replay')
jobs = {}
lock = threading.RLock()
IDLE_SECONDS = 3600            # any job nobody has looked at for an hour is removed
FINISHED_IDLE_SECONDS = 600    # finished jobs (and their temporary files) nobody has looked at for 10 minutes
ACTIVE = ('uploading', 'initializing', 'processing', 'paused')
FINISHED = ('completed', 'failed', 'reset')


def failure_message(exc, root=None):
    """A short, specific reason for the operator; temporary paths are removed."""
    text = f'{exc}'
    if root is not None:
        text = text.replace(str(root), '')
    text = re.sub(r'(/[^\s:]+)+/', '', text)[:240]
    name = type(exc).__name__
    if name in ('AcceleratorUnavailable', 'AcceleratorFailure'):
        return 'GPU model failure: ' + text
    if isinstance(exc, FileNotFoundError):
        return 'A required file is missing on the server: ' + text
    if isinstance(exc, MemoryError):
        return 'The server ran out of memory while processing the replay'
    return f'Replay processing failed ({name}): {text}' if text else f'Replay processing failed ({name})'


class ReplayJob:
    def __init__(self, owner, departure_rule=DepartureRule()):
        self.id = uuid.uuid4().hex
        self.owner = owner
        self.departure_rule = departure_rule
        self.storage = tempfile.TemporaryDirectory(prefix='eyecept-pair-')
        self.root = Path(self.storage.name)
        self.condition = threading.Condition()
        self.status = 'uploading'
        self.touched = time.monotonic()
        self.progressed = time.monotonic()
        self.stamp = 0.
        self.duration = 0.
        self.preview = None
        self.error = None
        self.cancelled = False
        self.thread = None

    def gate(self):
        with self.condition:
            while self.status == 'paused' and not self.cancelled:
                self.condition.wait(5)
                if time.monotonic()-self.touched > IDLE_SECONDS:
                    self.cancelled = True
            if self.cancelled:
                raise InterruptedError('Replay reset')

    def publish(self, frame, timestamp):
        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,82])
        if ok:
            with self.condition:
                self.preview, self.stamp = jpg.tobytes(), timestamp
                self.progressed = time.monotonic()
                if self.status == 'initializing':
                    self.status = 'processing'

    def run(self, sources):
        try:
            from paired_replay import render_pair
            render_pair(sources, self.root, gate=self.gate, preview=self.publish, departure_rule=self.departure_rule)
            with self.condition:
                self.status = 'completed'
        except InterruptedError:
            with self.condition:
                self.status = 'reset'
        except Exception as exc:
            # The cause goes to the service log (no video content, no original file names) and, briefly, to the operator.
            print(f'[PAIRED REPLAY FAILED] job={self.id[:8]} {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            with self.condition:
                self.status, self.error = 'failed', failure_message(exc, self.root)
        finally:
            with self.condition:
                if self.cancelled:
                    self.storage.cleanup()

    def reset(self):
        with self.condition:
            self.cancelled = True
            self.condition.notify_all()
            if self.thread is None or not self.thread.is_alive() or self.status in FINISHED:
                self.storage.cleanup()


def reap():
    """Remove jobs nobody is looking at any more, including jobs whose browser session ended."""
    now = time.monotonic()
    with lock:
        for key, job in list(jobs.items()):
            idle = now - job.touched
            if idle > IDLE_SECONDS or (job.status in FINISHED and idle > FINISHED_IDLE_SECONDS):
                jobs.pop(key, None)
                job.reset()


@bp.before_request
def authorize():
    if not is_login() or not is_operator():
        abort(403)
    reap()


def get_job(job_id):
    with lock:
        job = jobs.get(job_id)
        if job is None or job.owner != session.get('paired_owner'):
            abort(404)
        job.touched = time.monotonic()
        return job


def read_source(job, key, default):
    upload = request.files.get(key)
    if upload is None or not (upload.filename or '').lower().endswith('.mp4'):
        raise ValueError('Select an MP4 for each camera')
    roi = json.loads(request.form.get(key+'_roi','null'))
    if roi is not None and not (isinstance(roi,list) and len(roi)==4 and all(type(v) is int for v in roi)
             and 0 <= roi[0] < roi[2] <= 480 and 0 <= roi[1] < roi[3] <= 270):
        raise ValueError('Invalid camera ROI')
    path = job.root/(key+'.mp4')
    copy_limited(upload.stream, path, min(MAX_FILE, current_app.config.get('EYECEPT_UPLOAD_LIMIT', MAX_FILE)))
    info = probe(path)
    if isinstance(info, dict) and info.get('fps'):
        job.duration = max(job.duration, float(info.get('total_frames', 0)) / float(info['fps']))
    return {'name':request.form.get(key+'_name','').strip()[:32] or default,'roi':roi,'path':path}


def describe(job):
    with job.condition:
        return dict(id=job.id, status=job.status, timestamp=job.stamp, duration=round(job.duration, 2),
                    preview=job.preview is not None, error=job.error,
                    seconds_since_progress=round(time.monotonic() - job.progressed, 1),
                    **job.departure_rule.settings())


@bp.post('')
def start():
    # Admission is decided before the request body is read: reading any form field makes the server receive the
    # whole upload, so a conflict or limit would otherwise only be reported after the videos had arrived.
    if 'paired_owner' not in session:
        session['paired_owner'] = uuid.uuid4().hex
    owner = session['paired_owner']
    with lock:
        current = next((j for j in jobs.values() if j.owner == owner), None)
        if current is not None and current.status in FINISHED:
            # A new experiment replaces this operator's finished one (its temporary files are removed).
            jobs.pop(current.id, None)
            current.reset()
            current = None
        if current is not None:
            conflict = describe(current)
            conflict['error'] = ('This browser session already has a replay ' + current.status
                                 + '. Reset it before starting another.')
            return jsonify(conflict), 409
        if sum(j.status in ACTIVE for j in jobs.values()) >= 2:
            return jsonify(error='Two paired replays are already active on the server. Try again when one ends.'), 429
        job = ReplayJob(owner)
        jobs[job.id] = job
    try:
        job.departure_rule = DepartureRule.from_settings(request.form)   # a ValueError answers 400 below
        sources = [read_source(job,'a','Camera A'),read_source(job,'b','Camera B')]
        with job.condition:
            if job.cancelled:
                raise InterruptedError
            job.status = 'initializing'
            job.progressed = time.monotonic()
        job.thread = threading.Thread(target=job.run,args=(sources,),daemon=True,name='eyecept-pair-'+job.id[:8])
        job.thread.start()
    except BaseException as exc:
        # Any failure while the videos arrive removes the job, so it can never block a later Start.
        with lock:
            jobs.pop(job.id, None)
        reset_by_operator = job.cancelled
        job.reset()
        if reset_by_operator or isinstance(exc, InterruptedError):
            return jsonify(error='The replay was reset while its videos were uploading.'), 409
        if isinstance(exc, ClientDisconnected):
            return jsonify(error='The upload was interrupted before it finished. Choose Start to try again.'), 400
        if isinstance(exc, (RequestEntityTooLarge, UploadTooLarge)):
            return jsonify(error='A video exceeds the upload size limit.'), 413
        if isinstance(exc, ValueError):
            return jsonify(error=str(exc)), 400
        if isinstance(exc, OSError):
            return jsonify(error='The server could not store the uploaded videos.'), 507
        if not isinstance(exc, Exception):
            raise
        print(f'[PAIRED REPLAY UPLOAD FAILED] {type(exc).__name__}: {exc}', flush=True)
        return jsonify(error='The replay could not be prepared ('+type(exc).__name__+').'), 500
    return jsonify(id=job.id, status=job.status, duration=round(job.duration, 2), **job.departure_rule.settings()),201


@bp.get('/current')
def current():
    with lock:
        owner = session.get('paired_owner')
        active = next((j for j in jobs.values() if j.owner == owner), None)
        if active is None:
            return jsonify(id=None)
        active.touched = time.monotonic()
    return jsonify(**describe(active))


@bp.get('/<job_id>')
def status(job_id):
    return jsonify(**describe(get_job(job_id)))


@bp.post('/<job_id>/<action>')
def control(job_id, action):
    job = get_job(job_id)
    if action == 'reset':
        with lock:
            jobs.pop(job_id,None)
        job.reset()
    else:
        with job.condition:
            if action == 'pause' and job.status == 'processing':
                job.status = 'paused'
            elif action == 'resume' and job.status == 'paused':
                job.status = 'processing'
                job.progressed = time.monotonic()
                job.condition.notify_all()
            else:
                return jsonify(error='Control unavailable in the current replay state'),409
    return jsonify(status=job.status)


@bp.get('/<job_id>/preview')
def preview(job_id):
    job = get_job(job_id)
    with job.condition:
        if not job.preview:
            abort(404)
        return job.preview,200,{'Content-Type':'image/jpeg','Cache-Control':'no-store'}


@bp.get('/<job_id>/combined.mp4')
def combined(job_id):
    job = get_job(job_id)
    if job.status != 'completed':
        abort(409)
    try:
        return send_media(job.root/'combined.mp4', mimetype='video/mp4', as_attachment=request.args.get('save')=='1',
                          download_name='Eyecept-combined.mp4', evidence=False)
    except media_crypto.MediaCryptoError as exc:
        status, message = media_problem(exc)
        return jsonify(error=message), status
