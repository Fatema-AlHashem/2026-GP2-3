"""Persistent, single-worker queue for isolated full-pipeline MP4 replay."""
import copy
import json
import shutil
import os
import math
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path

import cv2
from flask import Blueprint, Response, abort, current_app, has_app_context, jsonify, request, send_file
from media_upload import copy_limited, probe_mp4 as probe
import media_crypto
from website.protected_media import media_problem, send_media
from website.session import get_user_id, is_login, is_operator
from model.evidence import register_recording

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'debug_reports' / 'batch_processing'
UPLOADS = DATA / 'uploads'
STATE = DATA / 'batches.json'
MAX_FILE = 1024 ** 3
MAX_TOTAL = 4 * 1024 ** 3
MAX_FILES = 200
from hand_detectors import HAND_MODES
import operating_profile as profile
MODES = tuple(HAND_MODES)
REID_MODES = ('legacy', 'experiment_d', 'managed')
lock = threading.RLock()
batches = []
worker = None
latest_frame = None
current_control = None
bp = Blueprint('batch_processing', __name__)


def persist():
    DATA.mkdir(parents=True, exist_ok=True)
    temp = DATA / ('state-' + uuid.uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(batches, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, STATE)


def load():
    global batches
    if STATE.exists():
        with STATE.open(encoding='utf-8') as f:
            batches = json.load(f)
        for batch in batches:
            if batch['status'] in ('processing', 'queued'):
                batch['status'] = 'interrupted'
            for item in batch['videos']:
                if item['status'] in ('processing', 'queued'):
                    if item['status'] == 'processing' and item.get('output_video'):
                        item.setdefault('attempts', []).append({
                            'status': 'interrupted', 'output_video': item.get('output_video'),
                            'output_metadata': item.get('output_metadata'),
                            'frames_processed': item.get('frames_processed', 0),
                            'error': 'Backend stopped before completion'})
                    item['status'] = 'interrupted'
        persist()


load_error = None
try:
    load()
except (OSError, ValueError, TypeError, KeyError) as exc:
    # Keep a damaged state file intact and let the rest of Eyecept start.
    load_error = str(exc)


def find_batch(bid):
    return next((b for b in batches if b['id'] == bid), None)


def find_video(batch, vid):
    return next((v for v in batch['videos'] if v['id'] == vid), None)


def visible_batch(batch):
    owner = batch.get('owner_id')
    if owner is None:
        return os.getenv('EYECEPT_ENV', 'local').lower() != 'production'
    return owner == get_user_id()


def require_batch(bid):
    b = find_batch(bid)
    if b is None or not visible_batch(b):
        abort(404)
    return b


def require_video(b, vid):
    v = find_video(b, vid)
    if v is None:
        abort(404)
    return v


def authorized():
    if not is_login() or not is_operator():
        abort(403)


def save_upload(stream, filename, expected=None, allowance=MAX_FILE):
    # Archive paths are never used as filesystem paths.
    name = filename.replace('\\', '/').split('/')[-1]
    if not name.lower().endswith('.mp4'):
        raise ValueError('Only MP4 files are supported')
    if expected is not None and expected > min(MAX_FILE, allowance):
        raise ValueError('Video or batch exceeds its size limit')
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / (uuid.uuid4().hex + '.mp4')
    file_limit = current_app.config.get('EYECEPT_UPLOAD_LIMIT', MAX_FILE) if has_app_context() else MAX_FILE
    count = copy_limited(stream, path, min(MAX_FILE, allowance, file_limit))
    video = {'id': uuid.uuid4().hex, 'filename': name, 'path': str(path), 'input_bytes': count,
             'status': 'ready', 'roi': None, 'progress': 0, 'error': None}
    try:
        video.update(probe(path))
    except Exception as exc:
        path.unlink(missing_ok=True)
        video.update(status='failed', error='Unsupported or unreadable MP4', width=0, height=0, total_frames=0, fps=0)
    return video


def snapshot():
    with lock:
        return copy.deepcopy(batches)


def consume_queue():
    global current_control, latest_frame, worker
    import camera
    try:
        while True:
            with lock:
                b = min((x for x in batches if x['status'] == 'queued'),
                        key=lambda x: x.get('queued_at', x['created']), default=None)
                if not b:
                    return
                b['status'] = 'processing'
                b['started'] = time.time()
                persist()
            for v in b['videos']:
                with lock:
                    if b.get('cancel_requested'):
                        break
                    if v['status'] != 'queued':
                        continue
                    v.update(status='processing', progress=0, error=None, started=time.time())
                    current_control = {'batch': b['id'], 'video': v['id'], 'stop': None}
                    latest_frame = None
                    persist()
                session = 'batch_' + uuid.uuid4().hex
                config = {'model': b['hand_model'], 'video': v['path'], 'session_id': session,
                          'original_filename': v['filename'],
                          'reid_mode': b.get('reid_mode', 'legacy'),
                          'estimated_hands': b.get('estimated_hands', False),
                          'person_pipeline_mode': b['person_pipeline_mode'],
                          'person_confidence': b['person_confidence'],
                          'batch_metadata': {'batch_id': b['id'], 'batch_name': b['name'],
                                             'video_id': v['id'], 'original_filename': v['filename'],
                                             'hand_model': b['hand_model'], 'roi_mode': b['roi_mode'],
                                             'reid_mode': b.get('reid_mode', 'legacy'),
                                             'estimated_hands_enabled': b.get('estimated_hands', False),
                                             'person_pipeline_mode': b['person_pipeline_mode'],
                                             'person_confidence': b['person_confidence'],
                                             'person_model': 'yolov8n.pt' if b['person_pipeline_mode'] == 'pytorch_corrected' else 'yolov8n_openvino_model',
                                             'person_imgsz': 640 if b['person_pipeline_mode'] == 'pytorch_corrected' else 320,
                                             'roi_editor_480x270': v['roi']}}
                def recording(video_path, metadata_path):
                    register_recording(video_path, b['camera_id'], b.get('owner_id'))
                    with lock:
                        v['output_video'] = video_path
                        v['output_metadata'] = metadata_path
                        match = re.search(r'__Run(\d+)\.mp4$', os.path.basename(video_path), re.I)
                        config['batch_metadata']['run_number'] = int(match.group(1)) if match else None
                        persist()
                config['recording_callback'] = recording
                if b['roi_mode'] == 'individual':
                    camera.set_roi(*v['roi'], camera_id=b['camera_id'], replay=True, session_id=session)
                last_save = [0.0]
                frame_counter = [0]   # analysed frames (one recording frame and metadata line each)
                source_reached = [0]  # source frame index reached; replay is live-equivalent, so it can skip frames
                def result(result):
                    frame_counter[0] += 1
                    source_reached[0] = max(source_reached[0], int(result.get('frame') or 0))
                    if time.time() - last_save[0] >= 1:
                        with lock:
                            v['frames_processed'] = frame_counter[0]
                            v['source_frames_reached'] = source_reached[0]
                            v['progress'] = min(99, round(100 * source_reached[0] / v['total_frames'], 1)) if v['total_frames'] else 0
                            persist()
                        last_save[0] = time.time()
                generator = None
                error = None
                try:
                    generator = camera.generate_frames(v['path'], b['camera_id'], result_callback=result, debug_config_override=config)
                    for part in generator:
                        with lock:
                            latest_frame = part
                            stop = current_control['stop']
                        if stop:
                            break
                except Exception as exc:
                    error = str(exc)
                finally:
                    if generator is not None:
                        try:
                            generator.close()
                        except Exception as exc:
                            error = error or str(exc)
                    with camera.camera_states_lock:
                        camera.replay_camera_states.pop((b['camera_id'], session), None)
                        camera.hand_debug_settings.pop((b['camera_id'], session), None)
                with lock:
                    stop = current_control['stop']
                    v['duration'] = round(time.time() - v['started'], 2)
                    v['frames_processed'] = frame_counter[0]
                    v['source_frames_reached'] = source_reached[0]
                    if stop:
                        v['status'] = 'skipped' if stop == 'skip' else 'cancelled'
                        v['error'] = 'Incomplete recording retained after ' + stop
                    elif error:
                        v['status'], v['error'] = 'failed', error
                    elif not frame_counter[0] or not os.path.isfile(v.get('output_video', '')) or not os.path.isfile(v.get('output_metadata', '')):
                        v['status'], v['error'] = 'failed', 'Replay produced no complete recording'
                    elif v['total_frames'] and source_reached[0] < v['total_frames']:
                        # The last source frame is always analysed, so a shortfall means the input ended early.
                        v['status'], v['error'] = 'failed', 'Input ended before its declared frame count; recording is incomplete'
                    else:
                        try:
                            recorded = probe(v['output_video'])
                            with open(v['output_metadata'], encoding='utf-8') as sidecar:
                                metadata_count = sum(1 for line in sidecar if line.strip())
                            if recorded['total_frames'] != frame_counter[0] or metadata_count != frame_counter[0]:
                                raise ValueError('Recording or metadata frame count does not match processing')
                            v['status'], v['progress'] = 'completed', 100
                        except Exception as exc:
                            v['status'], v['error'] = 'failed', str(exc)
                    v.setdefault('attempts', []).append({
                        'status': v['status'], 'error': v.get('error'),
                        'output_video': v.get('output_video'),
                        'output_metadata': v.get('output_metadata'),
                        'frames_processed': frame_counter[0], 'source_frames_reached': source_reached[0],
                        'duration': v['duration']})
                    current_control = None
                    persist()
            with lock:
                if b.get('cancel_requested'):
                    for v in b['videos']:
                        if v['status'] == 'queued':
                            v['status'] = 'cancelled'
                    b['status'] = 'cancelled'
                else:
                    b['status'] = 'completed'
                b['finished'] = time.time()
                persist()
    finally:
        with lock:
            worker = None
            current_control = None
            if any(b['status'] == 'queued' for b in batches):
                start_worker()


def start_worker():
    global worker
    if worker is None or not worker.is_alive():
        worker = threading.Thread(target=consume_queue, daemon=True, name='eyecept-batch-worker')
        worker.start()


@bp.before_request
def check_auth():
    authorized()
    if load_error:
        return {'error': 'Batch state could not be loaded; preserve batches.json and repair it: ' + load_error}, 503


@bp.route('/api/batches', methods=['GET', 'POST'])
def batch_list():
    if request.method == 'GET':
        return jsonify([b for b in snapshot() if visible_batch(b)])
    data = request.get_json() or {}
    model = data.get('hand_model', profile.HAND if profile.production() else 'mediapipe')
    roi_mode = data.get('roi_mode', 'none')
    reid_mode = data.get('reid_mode', profile.REID if profile.production() else 'legacy')
    try:
        profile.validate_selection(model, reid_mode)
    except ValueError as exc:
        return {'error': str(exc)}, 400
    estimated_hands = data.get('estimated_hands', False)
    if (model not in MODES or roi_mode not in ('none', 'individual') or
            reid_mode not in REID_MODES or not isinstance(estimated_hands, bool)):
        return {'error': 'Invalid configuration'}, 400
    from model.query import get_camera_by_id
    try:
        camera_id = int(data['camera_id'])
    except (ValueError, KeyError, TypeError):
        return {'error': 'Select a camera'}, 400
    if not get_camera_by_id(camera_id):
        return {'error': 'Camera not found'}, 404
    b = {'id': uuid.uuid4().hex, 'owner_id': get_user_id(), 'name': str(data.get('name') or 'Batch')[:120], 'camera_id': camera_id,
         'hand_model': model, 'reid_mode': reid_mode, 'estimated_hands': estimated_hands,
         'roi_mode': roi_mode, 'status': 'draft', 'videos': [], 'created': time.time()}
    with lock:
        batches.append(b)
        persist()
    return jsonify(b)


@bp.route('/api/batches/<bid>/upload', methods=['POST'])
def upload(bid):
    if request.content_length and request.content_length > MAX_TOTAL + 100 * 1024 * 1024:
        return {'error': 'Upload exceeds the batch request size limit'}, 413
    with lock:
        b = require_batch(bid)
        if b['status'] != 'draft':
            return {'error': 'Batch is locked'}, 409
        files = request.files.getlist('files')
        added = []
        errors = []
        remaining = min(MAX_TOTAL, current_app.config.get('EYECEPT_BATCH_LIMIT', MAX_TOTAL)) - sum(os.path.getsize(v['path']) for v in b['videos'] if os.path.isfile(v['path']))
        for f in files:
            try:
                if f.filename.lower().endswith('.zip'):
                    with zipfile.ZipFile(f.stream) as archive:
                        members = [i for i in archive.infolist() if not i.is_dir() and i.filename.lower().endswith('.mp4')]
                        if len(members) + len(b['videos']) + len(added) > MAX_FILES or sum(i.file_size for i in members) > remaining:
                            raise ValueError('ZIP exceeds batch limits')
                        for info in members:
                            try:
                                parts = info.filename.replace('\\', '/').split('/')
                                if info.filename.startswith(('/', '\\')) or '..' in parts or ':' in parts[0]:
                                    raise ValueError('Unsafe archive path')
                                if info.file_size > MAX_FILE or (info.file_size > 50*1024*1024 and info.file_size / max(1, info.compress_size) > 200):
                                    raise ValueError('Unsafe archive size or compression ratio')
                                with archive.open(info) as stream:
                                    video = save_upload(stream, info.filename, info.file_size, remaining)
                                    added.append(video)
                                    remaining -= video['input_bytes']
                            except Exception as exc:
                                errors.append(info.filename + ': ' + str(exc))
                else:
                    if len(b['videos']) + len(added) >= MAX_FILES:
                        raise ValueError('Batch exceeds video limit')
                    video = save_upload(f.stream, f.filename, allowance=remaining)
                    added.append(video)
                    remaining -= video['input_bytes']
            except Exception as exc:
                errors.append(f.filename + ': ' + str(exc))
        b['videos'].extend(added)
        persist()
    return {'videos': added, 'errors': errors}


@bp.route('/api/batches/<bid>', methods=['PATCH'])
def update_batch(bid):
    with lock:
        b = require_batch(bid)
        if b['status'] != 'draft':
            return {'error': 'Batch is locked'}, 409
        name = str((request.get_json() or {}).get('name', '')).strip()
        if not name:
            return {'error': 'Batch name cannot be empty'}, 400
        b['name'] = name[:120]
        persist()
        return {'status': 'ok'}


@bp.route('/api/batches/<bid>/videos/<vid>/source')
def source(bid, vid):
    with lock:
        v = require_video(require_batch(bid), vid)
        if not os.path.isfile(v['path']):
            abort(404)
        return protected(v['path'], mimetype='video/mp4')


@bp.route('/api/batches/<bid>/videos/<vid>/roi', methods=['POST'])
def roi(bid, vid):
    with lock:
        b = require_batch(bid)
        v = require_video(b, vid)
        if b['status'] != 'draft' or b['roi_mode'] != 'individual':
            return {'error': 'Batch is locked or ROI is disabled'}, 409
        r = (request.get_json() or {}).get('roi')
        if not isinstance(r, list) or len(r) != 4 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in r):
            return {'error': 'Invalid ROI'}, 400
        x1,y1,x2,y2 = r
        if not (0 <= x1 < x2 <= 480 and 0 <= y1 < y2 <= 270 and x2-x1 >= 3 and y2-y1 >= 3):
            return {'error': 'ROI must be a nonempty rectangle in editor coordinates'}, 400
        v['roi'] = [round(x) for x in r]
        persist()
        return {'status': 'ok'}


@bp.route('/api/batches/<bid>/queue', methods=['POST'])
def queue_batch(bid):
    with lock:
        b = require_batch(bid)
        if b['status'] not in ('draft', 'interrupted'):
            return {'error': 'Batch cannot be queued'}, 409
        if not profile.batch_compatible(b):
            return {'error': 'Create a new production batch to process these inputs with PINTO and Managed Re-ID.'}, 409
        todo = [v for v in b['videos'] if v['status'] in ('ready', 'interrupted')]
        if not todo:
            return {'error': 'No ready videos'}, 400
        if b['roi_mode'] == 'individual' and any(not v['roi'] for v in todo):
            return {'error': 'Draw an ROI for every video before queuing'}, 400
        for v in todo:
            v['status'] = 'queued'
        if 'person_pipeline_mode' not in b:
            b['person_pipeline_mode'] = os.getenv('EYECEPT_PIPELINE_MODE', 'pytorch_corrected').lower()
            b['person_confidence'] = os.getenv('EYECEPT_PERSON_CONFIDENCE', '0.25')
        b['status'] = 'queued'
        b['queued_at'] = time.time()
        b['cancel_requested'] = False
        persist()
        start_worker()
    return {'status': 'queued'}


@bp.route('/api/batches/<bid>/action', methods=['POST'])
def action(bid):
    with lock:
        b = require_batch(bid)
        data = request.get_json() or {}
        op = data.get('action')
        if op == 'skip' and current_control and current_control['batch'] == bid:
            current_control['stop'] = 'skip'
        elif op == 'cancel':
            b['cancel_requested'] = True
            if current_control and current_control['batch'] == bid:
                current_control['stop'] = 'cancel'
            elif b['status'] == 'queued':
                b['status'] = 'cancelled'
                for v in b['videos']:
                    if v['status'] == 'queued': v['status'] = 'cancelled'
        elif op == 'retry':
            if not profile.batch_compatible(b):
                return {'error': 'A historical batch with different model settings cannot be retried in production.'}, 409
            v = require_video(b, data.get('video_id'))
            if v['status'] not in ('failed', 'skipped', 'cancelled', 'interrupted') or b['status'] in ('processing', 'queued'):
                return {'error': 'Cannot retry this video now'}, 409
            if b['roi_mode'] == 'individual' and not v['roi']:
                return {'error': 'An individual ROI is required before retry'}, 400
            if 'person_pipeline_mode' not in b:
                b['person_pipeline_mode'] = os.getenv('EYECEPT_PIPELINE_MODE', 'pytorch_corrected').lower()
                b['person_confidence'] = os.getenv('EYECEPT_PERSON_CONFIDENCE', '0.25')
            v['status'] = 'queued'
            b['status'] = 'queued'
            b['queued_at'] = time.time()
            b['cancel_requested'] = False
            start_worker()
        else:
            return {'error': 'Action unavailable'}, 400
        persist()
    return {'status': 'ok'}


@bp.route('/api/batches/cancel-all', methods=['POST'])
def cancel_all():
    with lock:
        for b in batches:
            if visible_batch(b) and b['status'] in ('processing', 'queued'):
                b['cancel_requested'] = True
                if b['status'] == 'queued':
                    b['status'] = 'cancelled'
                    for v in b['videos']:
                        if v['status'] == 'queued': v['status'] = 'cancelled'
        if current_control and visible_batch(find_batch(current_control['batch'])):
            current_control['stop'] = 'cancel'
        persist()
    return {'status': 'ok'}


@bp.route('/api/batches/current-frame')
def current_frame():
    with lock:
        part = latest_frame if current_control and visible_batch(find_batch(current_control['batch'])) else None
    if not part:
        abort(404)
    # The existing stream format contains one JPEG after multipart headers.
    start = part.find(b'\xff\xd8')
    end = part.rfind(b'\xff\xd9')
    if start < 0 or end < start:
        abort(404)
    return Response(part[start:end+2], mimetype='image/jpeg', headers={'Cache-Control': 'no-store'})


@bp.route('/api/batches/<bid>/videos/<vid>/result/<kind>')
def result_file(bid, vid, kind):
    with lock:
        v = require_video(require_batch(bid), vid)
        if v['status'] != 'completed' or kind not in ('video', 'metadata'):
            abort(404)
        path = v.get('output_' + kind)
        if not path or not os.path.isfile(path): abort(404)
        return protected(path, as_attachment=request.args.get('inline') != '1')


def protected(path, **options):
    """Original bytes of a batch file (decrypted in memory when stored encrypted), never cached."""
    try:
        return send_media(path, evidence=False, **options)
    except media_crypto.MediaCryptoError as exc:
        status, message = media_problem(exc)
        return {'error': message}, status


@bp.route('/api/batches/<bid>/download')
def download_batch(bid):
    import tempfile
    with lock:
        b = copy.deepcopy(require_batch(bid))
    # TemporaryFile is automatically removed when its response stream closes. With media encryption on, the
    # ZIP (which holds decrypted recordings for the authorized download) is assembled in a ScratchFile instead,
    # in RAM on Linux, so no decrypted copy is written to disk.
    DATA.mkdir(parents=True, exist_ok=True)
    scratch = media_crypto.ScratchFile('batch.zip') if media_crypto.encrypting() else None
    archive = scratch.open('w+b') if scratch else tempfile.TemporaryFile(mode='w+b', prefix='batch-', suffix='.zip', dir=DATA)
    try:
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
            z.writestr('batch_summary.json', json.dumps(b, ensure_ascii=False, indent=2))
            for v in b['videos']:
                if v['status'] == 'completed':
                    for kind in ('video', 'metadata'):
                        path = v.get('output_' + kind)
                        if path and os.path.isfile(path):
                            name = kind + '/' + os.path.basename(path)
                            if media_crypto.is_encrypted(path):
                                with media_crypto.open_media(path, evidence=False) as source, \
                                        z.open(name, 'w', force_zip64=True) as target:
                                    shutil.copyfileobj(source, target, 1024 * 1024)
                            else:
                                z.write(path, name)
        archive.seek(0)
        response = send_file(archive, mimetype='application/zip', as_attachment=True,
                             download_name='Eyecept_batch_' + bid + '.zip')
        response.call_on_close(archive.close)
        if scratch is not None:
            response.call_on_close(scratch.close)
        response.headers['Cache-Control'] = 'private, no-store, max-age=0'
        return response
    except BaseException:
        archive.close()
        if scratch is not None:
            scratch.close()
        raise
