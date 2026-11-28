"""Runtime of the behavioural learning layer.

The camera loop calls three cheap, exception-proof methods of a StreamLayer:
    observe(...)   every processed frame  - append numbers to the rolling buffer (no model, no database)
    on_alert(...)  right AFTER Eyecept has published an alert (alert row and SMS already done)
    close()
Everything else (optical flow, feature computation, database writes, model scoring, training) runs on one background
worker thread, so the detection pipeline, the alert and the SMS are never delayed. Any failure inside this layer is
logged once and ignored: Eyecept keeps working exactly as without it.

Advisory states stored per alert (bl_assessments.state):
    learning     no valid model exists for this level                   (State A)
    analyzing    a model exists; waiting for the post-alert second      (State B)
    available    the model assessed the event (outcome stored)          (State C)
    unavailable  a model exists but the event could not be assessed     (State D)
The official threat level, the alert and the SMS never depend on any of this.

Record status (bl_alert_features.status): pending -> complete | incomplete | ineligible. Only 'complete' records are
assessed or used for training. 'ineligible' = the observations cannot be attributed reliably (hand owner not
confirmed, identity under review, ownership unstable); 'incomplete' = not enough valid observations.
"""
import json
import queue
import threading
import time
import traceback
import uuid
from collections import deque

from . import config, features, learner, store

REASON_TEXT = {
    'hand_owner_unconfirmed': "The hand's owner was not confirmed, so this interaction cannot be assessed.",
    'identity_under_review': "The person's identity was under review during this event.",
    'identity_not_confirmed': "The person's identity was not confirmed for this event.",
    'hand_ownership_unstable': 'Hand ownership was uncertain during this event.',
    'insufficient_post_observations': 'Not enough behavioral data was recorded after the alert.',
    'insufficient_hand_observations': ('The hand was not detected reliably after the alert. '
                                       'Missing detections are not treated as a withdrawal.'),
    'insufficient_observations': 'Not enough behavioral data was recorded before the notification.',
    'model_error': 'The behavioral model could not assess this event.',
}


def _log(message):
    print(f'[BEHAVIOUR] {message}', flush=True)


class Service:
    """Process-wide singleton: worker thread, model cache, training."""

    def __init__(self):
        self.jobs = queue.Queue()
        self.models = {}                 # (kind, level, scope) -> (model dict or None, loaded-at)
        self.lock = threading.Lock()
        self.train_lock = threading.RLock()
        self.errors = set()
        self.reach_validation = {}       # scope -> last validation summary of the reach-anticipation model
        self.thread = threading.Thread(target=self._run, name='behaviour-learning', daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------------------------------ plumbing
    def submit(self, fn, *args):
        self.jobs.put((fn, args))

    def _run(self):
        while True:
            fn, args = self.jobs.get()
            try:
                fn(*args)
            except Exception as exc:                        # never let the worker die
                self.report('worker', exc)

    def report(self, where, exc):
        key = (where, type(exc).__name__)
        if key not in self.errors:
            self.errors.add(key)
            _log(f'{where} failed ({type(exc).__name__}: {exc}); the security pipeline is not affected')
            traceback.print_exc()

    def drain(self, timeout=10.0):
        """Wait until queued jobs are done (tests and the demo script)."""
        done = threading.Event()
        self.submit(done.set)
        return done.wait(timeout)

    # -------------------------------------------------------------------------------------------- models
    def model(self, kind, level, scope='live', refresh=False):
        key = (kind, level, scope)
        now = time.monotonic()
        with self.lock:
            if not refresh and key in self.models and now - self.models[key][1] < 30.0:
                return self.models[key][0]
        try:
            m = store.active_model(kind, level, scope)
            if m is not None and m.get('feature_schema') != config.FEATURE_SCHEMA:
                m = None                                    # trained on other feature definitions: never used
        except Exception as exc:
            self.report('model load', exc)
            m = None
        with self.lock:
            self.models[key] = (m, now)
        return m

    def invalidate(self):
        with self.lock:
            self.models.clear()

    # ------------------------------------------------------------------------------------------ training
    def training_status(self, level, scope='live'):
        sources = _sources(scope)
        counts = store.label_counts(level, sources)
        active = self.model('assessment', level, scope, refresh=True)
        latest = store.latest_attempt('assessment', level, scope)
        usable = counts['usable_confirmed'] + counts['usable_harmless']
        ready = (usable >= config.MIN_LABELS and counts['usable_confirmed'] >= config.MIN_PER_CLASS
                 and counts['usable_harmless'] >= config.MIN_PER_CLASS)
        if latest:
            latest = {k: v for k, v in latest.items() if k not in ('training_alert_ids', 'training_labels')}
        return dict(level=level, counts=counts, usable=usable, ready=ready,
                    required=dict(total=config.MIN_LABELS, per_class=config.MIN_PER_CLASS),
                    active=None if active is None else dict(
                        version=active['version'], trained_at=active.get('trained_at'), cv_auc=active.get('cv_auc'),
                        n_confirmed=active.get('n_confirmed'), n_harmless=active.get('n_harmless'),
                        top_features=active.get('top_features'), thresholds=active.get('thresholds'),
                        validation=active.get('validation')),
                    latest=latest)

    def revalidate(self, level, scope='live'):
        """Withdraw the active model if a label it was trained on has since been corrected or withdrawn.

        A model that learned from a label the operator later changed (to another class, to Uncertain or to a
        detection error) must not keep producing assessments. It is marked 'invalidated' (kept for traceability)
        and the level returns to the learning state until a model trained on the current valid feedback is accepted.
        Returns True when the active model was withdrawn."""
        with self.train_lock:
            active = store.active_model('assessment', level, scope)
            if active is None:
                return False
            current = {str(r['alert_id']): r['label'] for r in store.training_rows(level, _sources(scope))}
            used = active.get('training_labels') or {}
            stale = sorted((k for k, v in used.items() if current.get(k) != v), key=lambda k: int(k))
            if not stale:
                return False
            store.set_model_status(active['version'], 'invalidated',
                                   'training feedback corrected or withdrawn for alert(s) ' + ', '.join(stale[:20]))
            self.invalidate()
            _log(f"level {level} model v{active['version']} withdrawn: feedback changed for alert(s) {stale[:10]}")
            return True

    def maybe_retrain(self, level, scope='live', force=False):
        """Train when enough usable labels exist and something changed since the last attempt.

        Ordinary retraining (new labels only): a replacement that fails the quality gate is stored as 'rejected' and
        the previous valid model stays active. After a corrected or withdrawn label the previous model is withdrawn
        first (revalidate), so it can never stay active by default."""
        with self.train_lock:
            withdrawn = self.revalidate(level, scope)
            rows = store.training_rows(level, _sources(scope))
            n1 = sum(r['label'] for r in rows)
            n0 = len(rows) - n1
            if len(rows) < config.MIN_LABELS or min(n1, n0) < config.MIN_PER_CLASS:
                return dict(trained=False, reason='not enough reviewed examples', usable=len(rows),
                            confirmed=n1, harmless=n0, previous_model_withdrawn=withdrawn)
            latest = store.latest_attempt('assessment', level, scope)
            no_active = store.active_model('assessment', level, scope) is None
            if latest and not force and not withdrawn:
                previous = latest.get('training_labels') or {}
                current = {str(r['alert_id']): r['label'] for r in rows}
                new = len(set(current) - set(previous))
                changed = any(current.get(k) != v for k, v in previous.items())
                if new < config.RETRAIN_EVERY and not changed and not (no_active and latest['status'] == 'invalidated'):
                    return dict(trained=False, reason='waiting for more new labels', new_labels=new)
            names = features.FEATURE_NAMES['assessment'][level]
            try:
                model = learner.train(rows, names, C=config.LR_C, min_cv_auc=config.MIN_CV_AUC)
            except Exception as exc:
                self.report('training', exc)
                store.save_model('assessment', level, {'training_alert_ids': [r['alert_id'] for r in rows],
                                                       'training_labels': {str(r['alert_id']): r['label'] for r in rows},
                                                       'n_confirmed': n1, 'n_harmless': n0},
                                 'failed', scope, note=f'{type(exc).__name__}: {exc}')
                return dict(trained=False, reason='training failed', previous_model_withdrawn=withdrawn)
            model['feature_schema'] = config.FEATURE_SCHEMA
            status = 'active' if model['accepted'] else 'rejected'
            note = None if model['accepted'] else (
                f"cross-validated ROC-AUC {model['cv_auc']} below {config.MIN_CV_AUC}"
                + ('; no valid previous model' if (withdrawn or no_active) else '; previous model kept'))
            version = store.save_model('assessment', level, model, status, scope, note)
            self.invalidate()
            _log(f"level {level} model v{version} {status}: {n1} confirmed / {n0} harmless, cv_auc={model['cv_auc']}")
            return dict(trained=True, accepted=model['accepted'], version=version, cv_auc=model['cv_auc'],
                        confirmed=n1, harmless=n0, note=note, previous_model_withdrawn=withdrawn)

    def reach_status(self, scope='live'):
        rows = store.reach_rows(_sources(scope))
        groups = {r['group'] for r in rows}
        pos_groups = {r['group'] for r in rows if r['label'] == 1}
        return dict(samples=dict(positive=sum(r['label'] for r in rows), negative=sum(1 - r['label'] for r in rows)),
                    independent_groups=len(groups), groups_with_reach=len(pos_groups),
                    required=dict(positive=config.REACH_MIN_POS, negative=config.REACH_MIN_NEG,
                                  groups=config.REACH_MIN_GROUPS, groups_with_reach=config.REACH_MIN_POS_GROUPS),
                    last_validation=self.reach_validation.get(scope))

    def maybe_retrain_reach(self, scope='live', force=False):
        """Self-supervised reach-anticipation model. Validation is grouped by interaction episode (samples that are
        close in time on the same stream stay together), so neighbouring samples of one reach can never be split
        between training and validation. Without enough independent episodes no model is trained."""
        with self.train_lock:
            rows = store.reach_rows(_sources(scope))
            n1 = sum(r['label'] for r in rows)
            n0 = len(rows) - n1
            groups = {r['group'] for r in rows}
            pos_groups = {r['group'] for r in rows if r['label'] == 1}
            summary = dict(positive=n1, negative=n0, independent_groups=len(groups), groups_with_reach=len(pos_groups))
            if n1 < config.REACH_MIN_POS or n0 < config.REACH_MIN_NEG:
                self.reach_validation[scope] = dict(summary, result='not enough samples')
                return dict(trained=False, reason='not enough samples', **summary)
            if len(groups) < config.REACH_MIN_GROUPS or len(pos_groups) < config.REACH_MIN_POS_GROUPS:
                self.reach_validation[scope] = dict(summary, result='insufficient independent validation evidence')
                return dict(trained=False, reason='insufficient independent validation evidence', **summary)
            latest = store.latest_attempt('reach', 3, scope)
            if latest and not force and n1 - (latest['n_confirmed'] or 0) < 10:
                return dict(trained=False, reason='waiting for more samples', **summary)
            try:
                model = learner.train(rows, features.REACH_FEATURES, C=config.LR_C,
                                      min_cv_auc=config.REACH_MIN_CV_AUC, strict_groups=True,
                                      min_groups=config.REACH_MIN_GROUPS)
            except Exception as exc:
                self.report('reach training', exc)
                return dict(trained=False, reason='training failed', **summary)
            model['training_alert_ids'], model['training_labels'] = [], {}     # sample ids are not alert ids
            model['feature_schema'] = config.FEATURE_SCHEMA
            if (model.get('validation') or {}).get('result') == 'insufficient_independent_groups':
                self.reach_validation[scope] = dict(summary, result='insufficient independent validation evidence')
                return dict(trained=False, reason='insufficient independent validation evidence', **summary)
            status = 'active' if model['accepted'] else 'rejected'
            version = store.save_model('reach', 3, model, status, scope,
                                       note='self-supervised from Eyecept observations; internal grouped validation')
            self.reach_validation[scope] = dict(summary, result=status, cv_auc=model['cv_auc'],
                                                validation=model.get('validation'))
            self.invalidate()
            _log(f"reach-anticipation model v{version} {status}: {n1} reaches / {n0} others in {len(groups)} "
                 f"independent episodes, grouped cv_auc={model['cv_auc']}")
            return dict(trained=True, accepted=model['accepted'], version=version, cv_auc=model['cv_auc'], **summary)


def _sources(scope):
    return config.TRAINING_SOURCES if scope == 'live' else (scope,)


_service = None
_service_lock = threading.Lock()


def get_service():
    global _service
    with _service_lock:
        if _service is None:
            _service = Service()
        return _service


# ====================================================================================================
class StreamLayer:
    """Per-stream collector. Every public method swallows its own errors."""

    def __init__(self, camera_id, source='live', sink=None, pose=None):
        self.camera_id = camera_id
        self.source = source
        self.sink = sink                     # None -> operational database; callable(record) for replay logging
        self.session = uuid.uuid4().hex[:12]  # one stream run; keeps related reach samples together
        self.service = get_service()
        self.buffer = features.StreamBuffer(config.BUFFER_SECONDS, config.GRAY_SECONDS, config.GRAY_WIDTH,
                                            config.GRAY_INTERVAL_S)
        self.pending = []                    # Level 3 events waiting for the post-alert second
        self.alarm_times = deque(maxlen=64)  # (t, subject, track_id)
        self.samples = deque()               # live reach-anticipation samples
        self.last_sample_t = None
        self.pose = pose
        self.failed = False
        self.error_count = 0
        self.reach_enabled = True
        self.frames = 0
        self._last_neg = None

    # ---------------------------------------------------------------------------------------- per frame
    def observe(self, t, frame, roi, association, subjects_by_track, hands_by_subject, persons_state):
        if self.failed:
            return
        try:
            self._observe(t, frame, roi, association, subjects_by_track, hands_by_subject, persons_state)
            self.error_count = 0
        except Exception as exc:
            self.error_count += 1
            if self.error_count >= 5:          # repeated failures: stop collecting on this stream
                self.failed = True             # (Eyecept itself continues unchanged in every case)
            self.service.report(f'observe (camera {self.camera_id})', exc)

    def _observe(self, t, frame, roi, association, subjects_by_track, hands_by_subject, persons_state):
        """Copies numbers out of Eyecept's per-frame results. Nothing passed in is modified."""
        self.frames += 1
        h, w = frame.shape[:2]
        boxes = {p.get('track_id'): p.get('box') for p in (association or {}).get('persons', [])}
        persons = {}
        for p in persons_state or ():
            subject = p.get('subject')
            if not subject:
                continue
            head = p.get('head')
            head_roi = p.get('head_roi') or {}
            box = boxes.get(p.get('track_id'))
            persons[subject] = {
                'box': None if box is None else [float(v) for v in box],
                'track_id': p.get('track_id'), 'person_id': p.get('person_id'),
                'identity_state': p.get('identity_state'),
                'under_review': bool(p.get('under_review')),
                'quarantined': bool(p.get('behaviour_identity_quarantined')),
                'head': None if not head else {'yaw': head.get('yaw'), 'pitch': head.get('pitch'),
                                               'ownership': head.get('ownership')},
                'attending': (head_roi.get('mode') == 'ATTENDING') if head_roi.get('mode') is not None else None,
                'angle_to_roi': head_roi.get('angle_to_roi'),
                'attention_seconds': p.get('attention_seconds'),
                'uncertain_attention_seconds': p.get('uncertain_attention_seconds'),
                'occurrences': p.get('occurrences'), 'watched': p.get('watched'),
                'threat_level': p.get('threat_level')}
        hands = []
        for subject, items in (hands_by_subject or {}).items():
            for item in items:
                box = item[2] if len(item) > 2 else None
                hands.append((subject, bool(item[0]), float(item[1]), None if box is None else [float(v) for v in box]))
        gray = self.buffer.make_gray(frame) if self.buffer.wants_gray(t) else None
        obs = features.Obs(t, roi, (w, h), persons, hands, gray)
        self.buffer.add(obs)
        if self.pending:
            self._check_pending(t)
        if self.pose is not None and roi is not None:
            self.pose.maybe_submit(obs, frame)
        if self.reach_enabled and roi is not None and (
                self.last_sample_t is None or t - self.last_sample_t >= config.REACH_SAMPLE_INTERVAL_S
                or t < self.last_sample_t):
            self.last_sample_t = t
            try:
                self._sample_reach(t)
            except Exception as exc:           # anticipation is optional context: never disturb the rest
                self.reach_enabled = False
                self.service.report('reach anticipation', exc)

    # ------------------------------------------------------------------------------- reach anticipation
    def _sample_reach(self, t):
        rows = self.buffer.snapshot()
        obs = rows[-1]
        subjects = set(obs.persons) | {h[0] for h in obs.hands}
        model = self.service.model('reach', 3, _scope(self.source))
        for subject in subjects:
            if features.hand_inside(rows, subject, t - 0.3, t):
                continue                                   # the hand is already in the region: nothing to anticipate
            feats = features.reach_features(rows, subject, t)
            if feats is None:
                continue
            body_d = feats.get('f2_body_d_last')
            if feats.get('f4_hand_d_last') is None and (body_d is None or body_d > 6.0):
                continue                                   # nowhere near the protected region
            person = obs.persons.get(subject) or {}
            sample = {'t': t, 'subject': subject, 'track_id': person.get('track_id'), 'features': feats,
                      'score': None, 'indicated': None, 'model_version': None, 'resolved': False}
            if model is not None:
                s = learner.score(model, feats)
                sample.update(score=round(s, 4), model_version=model['version'],
                              indicated=bool(s > (model.get('thresholds') or {}).get('concerning_above', 2.0)))
            self.samples.append(sample)
        self._resolve_negatives(t)

    def _reach_row(self, sample, label, lead=None):
        return {'camera_id': self.camera_id, 'source': self.source, 'session': self.session, 't': sample['t'],
                'label': label, 'lead_s': lead, 'features': sample['features'],
                'kind': 'person' if sample['track_id'] is not None else 'unattributed'}

    def _resolve_negatives(self, t):
        """A sample becomes a negative example when no hand entered the region for REACH_NEGATIVE_AFTER_S after it."""
        out = []
        while self.samples and t - self.samples[0]['t'] > max(config.REACH_NEGATIVE_AFTER_S, 3.0):
            s = self.samples.popleft()
            if s['resolved']:
                continue
            if any(s['t'] < a[0] <= s['t'] + config.REACH_NEGATIVE_AFTER_S for a in self.alarm_times):
                continue
            key = (s['subject'], int(s['t'] // 2))           # at most one negative per subject per 2 s
            if self._last_neg == key:
                continue
            self._last_neg = key
            out.append(self._reach_row(s, 0))
        if out and self.sink is None:
            self.service.submit(store.add_reach_samples, out, config.REACH_MAX_NEG_ROWS)

    def _anticipation(self, subject, track_id, t_alarm):
        """Label the live samples that preceded this entry and summarise what was known BEFORE it."""
        positives, timeline = [], []
        for s in self.samples:
            lead = t_alarm - s['t']
            same = s['subject'] == subject or (track_id is not None and s['track_id'] == track_id)
            if not same or not (0.15 <= lead <= config.REACH_HORIZON_S + 0.25):
                continue
            timeline.append({'lead_s': round(lead, 2), 'score': s['score'], 'indicated': s['indicated'],
                             'model_version': s['model_version'],
                             'hand_distance': s['features'].get('f4_hand_d_last'),
                             'hand_distance_change_per_s': s['features'].get('f4_hand_d_slope'),
                             'wrist_distance': s['features'].get('f4_wrist_d_last'),
                             'arm_extension': s['features'].get('f4_arm_ext_last')})
            if not s['resolved'] and lead <= config.REACH_HORIZON_S:
                s['resolved'] = True
                positives.append(self._reach_row(s, 1, round(lead, 3)))
        if positives and self.sink is None:
            self.service.submit(store.add_reach_samples, positives, config.REACH_MAX_NEG_ROWS)
            self.service.submit(self.service.maybe_retrain_reach, _scope(self.source))
        scored = [x for x in timeline if x['score'] is not None]
        earliest = max((x['lead_s'] for x in scored if x['indicated']), default=None)
        summary = {'horizon_s': config.REACH_HORIZON_S, 'samples_before_entry': len(timeline),
                   'model_available': bool(scored),
                   'indicated_before_entry': None if not scored else bool(earliest is not None),
                   'earliest_indication_lead_s': earliest,
                   'note': ('Experimental context. Scores were computed live from observations before the hand '
                            'entered the protected region, by a model that learns from this installation\'s own '
                            'observations. Its internal validation is not the Stage 4B held-out evaluation, which '
                            'used retail interaction video.')}
        for lead_target in (0.5, 1.0):
            near = min(timeline, key=lambda x: abs(x['lead_s'] - lead_target), default=None)
            if near is not None and abs(near['lead_s'] - lead_target) <= 0.2:
                summary[f'at_{lead_target:g}s_before'] = near
        return summary

    # ------------------------------------------------------------------------------------------ alerts
    def on_alert(self, alert_id, level, subject, t, roi_machine=None):
        try:
            self._on_alert(alert_id, level, subject, t)
        except Exception as exc:
            self.service.report(f'on_alert (camera {self.camera_id})', exc)

    def _on_alert(self, alert_id, level, subject, t):
        if level not in (2, 3) or (alert_id is None and self.sink is None):
            return
        rows = self.buffer.snapshot()
        unattributed = features.is_unattributed(subject)
        # An unattributed hand is never assigned to a person: no track, no identity.
        person = {} if unattributed else ((rows[-1].persons.get(subject) if rows else None) or {})
        meta = dict(alert_id=alert_id, camera_id=self.camera_id, level=level, source=self.source, subject=subject,
                    track_id=person.get('track_id'), person_uid=person.get('person_id'),
                    identity_state=person.get('identity_state'),
                    owner_confirmed=not unattributed,          # LOCAL hand ownership (association), not ReID identity
                    event_time=float(t),
                    trigger='hand_in_roi' if level == 3 else 'prolonged_attention')
        scope = _scope(self.source)
        has_model = self.service.model('assessment', level, scope) is not None
        if level == 3:
            prev = [a[0] for a in self.alarm_times]
            anticipation = self._anticipation(subject, person.get('track_id'), t)
            self.alarm_times.append((t, subject, person.get('track_id')))
            self.pending.append(dict(meta=meta, t=t, wall=time.monotonic(), prev=prev, anticipation=anticipation))
            if self.sink is None:
                self.service.submit(self._store_pending, meta, 'analyzing' if has_model else 'learning')
        else:
            summary = {k: person.get(k) for k in ('attention_seconds', 'uncertain_attention_seconds', 'occurrences')}
            self.service.submit(self._finalize_l2, meta, rows, summary)

    def _store_pending(self, meta, state):
        store.insert_alert_record(schema=config.FEATURE_SCHEMA, status='pending', **meta)
        store.set_assessment(meta['alert_id'], meta['level'], state, displayed=config.MODE == 'advisory',
                             source=meta['source'])

    def _check_pending(self, t):
        now = time.monotonic()
        keep = []
        for p in self.pending:
            ready = t >= p['t'] + config.POST_ALERT_SECONDS or t < p['t']
            # Live streams run in real time, so wall time bounds the wait. A replay may be processed far
            # slower than real time; it waits for the stream itself to pass the post-alert second.
            timed_out = now - p['wall'] >= (config.PENDING_TIMEOUT_S if self.source == 'live' else 600.0)
            if ready or timed_out:
                self.service.submit(self._finalize_l3, p, self.buffer.snapshot(), timed_out and not ready)
            else:
                keep.append(p)
        self.pending = keep

    # --------------------------------------------------------------------- worker-thread computations
    def _finalize_l3(self, p, rows, timed_out):
        meta = p['meta']
        subject = meta['subject']
        rec = features.l3_record(rows, subject, p['t'], p['prev'], config.POST_ALERT_SECONDS,
                                 require_identity=config.L3_REQUIRE_CONFIRMED_IDENTITY)
        rec['quality']['timed_out'] = bool(timed_out)
        rec['validity']['identity_state'] = meta['identity_state']
        rec['validity']['subject_kind'] = _kind(subject)
        feats = rec['features']
        context = {
            'window': {'alert_time_s': p['t'], 'pre_s': 1.0, 'post_s': config.POST_ALERT_SECONDS},
            'quality': rec['quality'], 'validity': rec['validity'],
            'eligibility': {'status': rec['status'], 'reasons': rec['reasons']},
            'orientation': features.orientation_evidence(rows, subject, p['t']) if meta['owner_confirmed'] else None,
            'reach_anticipation': p['anticipation'],
            'post_alert': dict(rec['post_alert'], hand_inside_share_of_observed=feats.get('f1_intrusion_share'),
                               hand_distance_last=feats.get('f4_hand_d_last'),
                               hand_distance_change_per_s=feats.get('f4_hand_d_slope')),
        }
        self._assess_and_store(meta, feats, context, rec['status'], rec['reasons'])

    def _finalize_l2(self, meta, rows, summary):
        rec = features.l2_record(rows, meta['subject'], meta['event_time'], summary, meta['identity_state'])
        rec['validity']['identity_state'] = meta['identity_state']
        rec['validity']['subject_kind'] = _kind(meta['subject'])
        context = {
            'window': {'alert_time_s': meta['event_time'], 'pre_s': 10.0, 'post_s': 0.0},
            'quality': rec['quality'], 'validity': rec['validity'],
            'eligibility': {'status': rec['status'], 'reasons': rec['reasons']},
            'orientation': features.orientation_evidence(rows, meta['subject'], meta['event_time']),
        }
        self._assess_and_store(meta, rec['features'], context, rec['status'], rec['reasons'])

    def _assess_and_store(self, meta, feats, context, status, reasons):
        """Only a 'complete' record is assessed. Incomplete or ineligible evidence gives 'unavailable' (never a
        guessed outcome) when a model exists, and the learning state otherwise. The alert itself is untouched."""
        level, scope = meta['level'], _scope(meta['source'])
        model = self.service.model('assessment', level, scope)
        state, result, score, version, reason = 'learning', None, None, None, None
        if model is not None:
            version = model.get('version')
            if status == 'complete':
                try:
                    score = learner.score(model, feats)
                    result = learner.outcome(model, score)
                    state = 'available'
                except Exception as exc:                      # a broken model must never affect the alert
                    self.service.report('scoring', exc)
                    state, score, result = 'unavailable', None, None
                    reason = REASON_TEXT['model_error']
            else:
                state = 'unavailable'
                reason = REASON_TEXT.get(reasons[0] if reasons else '', 'This event could not be assessed.')
        elif status != 'complete':
            reason = REASON_TEXT.get(reasons[0] if reasons else '')   # kept for the incident details
        context['assessment'] = {'state': state, 'outcome': result, 'score': score, 'model_version': version,
                                 'mode': config.MODE}
        if self.sink is not None:                                     # replay / test logging, never the database
            self.sink(dict(meta, status=status, features=feats, context=context))
            return
        if meta['level'] == 2:
            store.insert_alert_record(schema=config.FEATURE_SCHEMA, status=status, features=feats, context=context,
                                      **meta)
        else:
            store.complete_alert_record(meta['alert_id'], status, feats, context)
        store.set_assessment(meta['alert_id'], level, state, result, score, version, reason,
                             displayed=config.MODE == 'advisory', source=meta['source'])

    # ------------------------------------------------------------------------------------------- close
    def close(self):
        try:
            for p in self.pending:                                    # stream ended before the post-alert second
                self.service.submit(self._finalize_l3, p, self.buffer.snapshot(), True)
            self.pending = []
            if self.pose is not None:
                self.pose.close()
        except Exception as exc:
            self.service.report('close', exc)


def _scope(source):
    return 'live' if source == 'live' else source


def _kind(subject):
    if features.is_unattributed(subject):
        return 'unattributed_hand'
    if str(subject).startswith('P'):
        return 'confirmed_person'
    if str(subject).startswith('T'):
        return 'unconfirmed_track'
    return 'unknown'


def file_sink(path):
    lock = threading.Lock()

    def write(record):
        with lock, open(path, 'a', encoding='utf8') as fh:
            fh.write(json.dumps(record, default=float) + '\n')
    return write
