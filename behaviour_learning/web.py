"""Flask routes of the behavioural learning layer: operator feedback, advisory assessment, status, details.

Registered from website/routes.py with one guarded call. All routes read and write the bl_* tables only. No route
changes an alert row: a reported detection error stays in the alert list, labelled, and can be corrected.
"""
from flask import Blueprint, jsonify, request

from display_time import display_timestamp

from . import config, store
from .learner import HARMLESS, CONCERNING, INSUFFICIENT
from .service import get_service

bp = Blueprint('behaviour_learning', __name__)

EXPLANATION = ("Eyecept's behavioral learning model learns from security operator feedback on previously reviewed "
               "incidents to provide additional behavioral assessments for future alerts. These assessments support "
               "security operator decisions and do not change the original security threat level or alert.")
FEEDBACK_TEXT = {'confirmed': 'Confirmed Alert', 'behavioral_false_positive': 'Behavioral False Positive',
                 'uncertain': 'Uncertain', 'detection_error': 'Detection Error'}
ERROR_TEXT = {'no_behavior': 'The detected behavior did not happen', 'wrong_region': 'Wrong protected region',
              'wrong_person_or_hand': 'Wrong person or hand owner', 'identity_uncertain': 'Identity uncertain',
              'other': 'Other detection problem'}
PATTERN_TEXT = {
    'observed_withdrawal': 'The hand was observed leaving the region.',
    'continued_interaction': 'The hand was observed staying in the region.',
    'intermittent_interaction': 'The hand was observed moving in and out of the region.',
    'hand_not_detected': ('The hand was not detected (hidden or missed by the detector). '
                          'This is not counted as the hand leaving.'),
    'uncertain_ownership': 'A hand was at the region, but its owner could not be confirmed.',
    'person_not_observed': 'The person was not observed after the alert.',
    'insufficient_observations': 'Too few observations were recorded after the alert.',
}
WITHDRAWN_TEXT = ('This assessment was withdrawn because feedback used to train its model was corrected. '
                  'The alert itself is unchanged.')
STALE_PENDING_S = 30.0
FRESH_ALERT_S = 8.0


@bp.record_once
def _prepare_database(state):
    """Create the additive bl_* tables and the analysis_feedback view when Eyecept starts."""
    try:
        if config.MODE != 'off':
            store.connect().close()
            service = get_service()
            for level in (3, 2):                     # periodic check at start-up: revalidate, train if allowed
                service.submit(service.maybe_retrain, level, 'live')
    except Exception as exc:
        print(f'[BEHAVIOUR] database not prepared ({type(exc).__name__}: {exc})', flush=True)


def _auth():
    from website.session import is_login, is_operator, is_admin
    return is_login() and (is_operator() or is_admin())


def present(row, has_model):
    """Operator-facing Behavioral Assessment for one alert (dict) or None when the section does not apply."""
    level = row.get('alert_level')
    if level not in (2, 3):
        return None
    noun = 'interaction' if level == 3 else 'behavior'
    state = row.get('state')
    age = row.get('age_s') or 0.0
    if state is None:                                   # no behavioural record (yet)
        if age <= FRESH_ALERT_S:
            state = 'analyzing' if has_model else 'learning'
        else:
            state = 'unavailable'
            row = dict(row, reason='No behavioral data was recorded for this alert.')
    elif state == 'analyzing' and age > STALE_PENDING_S:
        state = 'unavailable'
        row = dict(row, reason='The behavioral assessment could not be completed for this event.')
    elif state == 'available' and row.get('model_status') == 'invalidated':
        state = 'unavailable'                           # never show a prediction of a withdrawn model
        row = dict(row, reason=WITHDRAWN_TEXT)
    if config.MODE == 'shadow' and state in ('available', 'analyzing'):
        state = 'learning'                              # assessments are logged but not displayed
    view = {'state': state, 'level': level, 'model_version': row.get('model_version'), 'outcome': None}
    if state == 'learning':
        view.update(title='Learning in progress',
                    text='Eyecept learns from reviewed incidents and operator feedback to improve future '
                         'behavioral assessments.')
    elif state == 'analyzing':
        view.update(title='Analyzing interaction...' if level == 3 else 'Analyzing attention patterns...',
                    text='Security alert is active. Behavioral assessment is in progress.')
    elif state == 'available':
        outcome = row.get('outcome') or INSUFFICIENT
        view['outcome'] = outcome
        if outcome == HARMLESS:
            view.update(title=f'Potentially harmless {noun}',
                        text='Based on learned behavioral patterns. Operator verification is required.')
        elif outcome == CONCERNING:
            view.update(title=f'Potentially concerning {noun}',
                        text='Based on learned behavioral patterns. Operator verification is required.')
        else:
            view.update(title='Insufficient evidence for assessment',
                        text='The learned behavioral patterns do not clearly indicate either way. '
                             'Operator verification is required.')
    else:
        view['state'] = 'unavailable'
        view.update(title='Behavioral assessment unavailable',
                    text=row.get('reason') or 'This event could not be assessed.')
    return view


def _items(ids):
    rows = store.assessments(ids)
    service = get_service()
    has = {level: service.model('assessment', level) is not None for level in (2, 3)}
    out = {}
    for alert_id, row in rows.items():
        view = present(row, has.get(row.get('alert_level'), False))
        label = row.get('feedback')
        out[str(alert_id)] = {
            'assessment': view,
            'feedback': None if not label else {'label': label, 'text': FEEDBACK_TEXT.get(label, label),
                                                'reason': ERROR_TEXT.get(row.get('feedback_reason')),
                                                'at': row.get('feedback_at')},
            'review': 'reviewed' if label else 'unreviewed',
            'legacy_false_positive': bool(row.get('false_positive')) and not label,
            'record_status': row.get('feature_status'),
            'has_record': row.get('feature_status') is not None}
    return out


@bp.get('/behaviour/assessment')
def assessment():
    if not _auth():
        return jsonify(status='fail'), 401
    if config.MODE == 'off':
        return jsonify(enabled=False, items={})
    try:
        ids = [int(x) for x in request.args.get('ids', '').split(',') if x.strip().isdigit()]
        return jsonify(enabled=True, mode=config.MODE, explanation=EXPLANATION, items=_items(ids))
    except Exception as exc:                               # the alert itself is never affected
        get_service().report('assessment route', exc)
        return jsonify(enabled=False, items={}, error='unavailable')


@bp.post('/behaviour/feedback')
def feedback():
    """Store one operator classification. The alert row (level, threat level, flags, evidence) is not modified.

    If the change corrects or withdraws a label that the active model was trained on, that model is withdrawn
    immediately (before the response) and retraining on the current valid feedback is queued."""
    if not _auth():
        return jsonify(status='fail'), 401
    if config.MODE == 'off':
        return jsonify(status='disabled'), 409
    data = request.get_json(silent=True) or {}
    label = data.get('label')
    try:
        alert_id = int(data.get('alert_id'))
    except (TypeError, ValueError):
        return jsonify(status='fail', error='alert_id required'), 400
    if label not in store.FEEDBACK_LABELS:
        return jsonify(status='fail', error='unknown feedback'), 400
    from website.session import get_user_id
    try:
        record = store.assessments([alert_id]).get(alert_id) or {}
        replay = ' [MP4 replay at ' in (record.get('alert_reason') or '')
        store.add_feedback(alert_id, label, get_user_id(), data.get('error_reason'), source='replay' if replay else 'live')
    except LookupError:
        return jsonify(status='fail', error='alert not found'), 404
    service = get_service()
    level = record.get('alert_level')
    withdrawn = False
    if not replay and level in (2, 3):
        withdrawn = service.revalidate(level, 'live')      # synchronous: no prediction from a model with a stale label
        service.submit(service.maybe_retrain, level, 'live')
    return jsonify(status='ok', item=_items([alert_id]).get(str(alert_id)), model_withdrawn=withdrawn)


@bp.get('/behaviour/status')
def status():
    if not _auth():
        return jsonify(status='fail'), 401
    if config.MODE == 'off':
        return jsonify(enabled=False)
    service = get_service()
    reach = service.reach_status()
    reach.update(model=_brief(store.active_model('reach', 3)),
                 note=('Experimental. Learns from this installation\'s own observations with validation grouped by '
                       'interaction episode. Its score is internal and is not the Stage 4B held-out result.'))
    levels = {str(level): service.training_status(level) for level in (3, 2)}
    for level_status in levels.values():
        active = level_status['active']
        if active is not None:
            active['trained_at_display'] = display_timestamp(active.get('trained_at'))
    return jsonify(enabled=True, mode=config.MODE, explanation=EXPLANATION,
                   levels=levels, reach=reach, models=store.model_history(10))


def _brief(model):
    return None if model is None else dict(version=model['version'], cv_auc=model.get('cv_auc'),
                                           trained_at=model.get('trained_at'), validation=model.get('validation'))


@bp.post('/behaviour/retrain')
def retrain():
    if not _auth():
        return jsonify(status='fail'), 401
    if config.MODE == 'off':
        return jsonify(status='disabled'), 409
    data = request.get_json(silent=True) or {}
    service = get_service()
    results = {}
    for level in (3, 2):
        if data.get('level') in (None, level, str(level)):
            results[str(level)] = service.maybe_retrain(level, 'live', force=True)
    return jsonify(status='ok', results=results)


@bp.get('/behaviour/details/<int:alert_id>')
def details(alert_id):
    if not _auth():
        return jsonify(status='fail'), 401
    if config.MODE == 'off':
        return jsonify(enabled=False)
    alert, record, assessment_row, history = store.details(alert_id)
    if alert is None:
        return jsonify(status='fail', error='alert not found'), 404
    return jsonify(enabled=True, alert=alert, lines=describe(alert, record, assessment_row),
                   record=record, assessment=assessment_row,
                   feedback=[dict(h, text=FEEDBACK_TEXT.get(h['label'], h['label']),
                                  created_at_display=display_timestamp(h['created_at']),
                                  reason=ERROR_TEXT.get(h.get('error_reason'))) for h in history])


def _pct(v):
    return 'not available' if v is None else f'{100 * float(v):.0f}%'


def describe(alert, record, assessment_row):
    """Plain-language behavioural evidence for incident review (numbers come from the stored record only)."""
    if record is None:
        return [['Behavioral record', 'No behavioral data was recorded for this alert.']]
    from .service import REASON_TEXT
    ctx = record.get('context') or {}
    feats = record.get('features') or {}
    validity = ctx.get('validity') or {}
    eligibility = ctx.get('eligibility') or {}
    status_text = {'complete': 'Complete - usable for assessment and, once reviewed, for learning',
                   'incomplete': 'Incomplete - not enough valid observations; not assessed, not used for learning',
                   'ineligible': 'Not attributable - not assessed, not used for learning',
                   'pending': 'Still being collected'}.get(record.get('status'), record.get('status'))
    lines = [['Triggering behavior', 'Hand entering a protected region' if record['level'] == 3
              else 'Prolonged attention to the protected region'],
             ['Observed subject', {'confirmed_person': 'Person with confirmed identity',
                                   'unconfirmed_track': 'Tracked person, identity not confirmed',
                                   'unattributed_hand': 'Hand without a confirmed owner (not assigned to any person)'}.get(
                                       validity.get('subject_kind'), 'Unknown')],
             ['Behavioral record', status_text]]
    for reason in eligibility.get('reasons') or []:
        lines.append(['Why', REASON_TEXT.get(reason, reason)])
    if record['level'] == 3:
        lines.append(['Hand ownership (this camera view)',
                      'Confirmed' if validity.get('hand_ownership') == 'confirmed_local' else 'Not confirmed'])
        lines.append(['Persistent identity (ReID)',
                      {'confirmed': 'Confirmed', 'not_confirmed': 'Not confirmed', 'none': 'Not applicable'}.get(
                          validity.get('persistent_identity'), 'Unknown')
                      + (' - under review during the event' if validity.get('identity_conflict_in_window') else '')])
        post = ctx.get('post_alert') or {}
        if post.get('pattern'):
            lines.append(['First second after the alert',
                          PATTERN_TEXT.get(post['pattern'], post['pattern'])
                          + f" (hand seen in {post.get('hand_observed', 0)} of {post.get('observations', 0)} observations)"])
        if feats.get('f1_intrusion_share') is not None:
            lines.append(['Hand inside the region, of the observations that show the hand',
                          _pct(feats['f1_intrusion_share'])])
        if feats.get('f1_prev_alarms_30s') is not None:
            lines.append(['Earlier hand-entry alerts on this camera (last 30 s)', str(int(feats['f1_prev_alarms_30s']))])
        ra = ctx.get('reach_anticipation') or {}
        if ra.get('samples_before_entry'):
            if not ra.get('model_available'):
                text = ('Approach movement was recorded before the hand entered the region. '
                        'The experimental reach-anticipation model has not been validated yet.')
            elif ra.get('indicated_before_entry'):
                text = (f"Movement consistent with an upcoming reach was indicated "
                        f"{ra['earliest_indication_lead_s']:.1f} s before the hand entered the region.")
            else:
                text = 'No upcoming reach was indicated before the hand entered the region.'
            lines.append(['Reach anticipation (experimental context, not an alert)', text])
        else:
            lines.append(['Reach anticipation (experimental context, not an alert)',
                          'No approach observations were available before the entry.'])
    else:
        lines.append(['Persistent identity (ReID)',
                      'Confirmed' if validity.get('persistent_identity') == 'confirmed' else 'Not confirmed'])
        if feats.get('f1_attention_s') is not None:
            lines.append(['Cumulative attention (Eyecept rule)', f"{feats['f1_attention_s']:.1f} s"])
        if feats.get('f1_occurrences') is not None:
            lines.append(['Qualifying appearances', str(int(feats['f1_occurrences']))])
    orient = ctx.get('orientation') or {}
    if orient:
        lines.append(['Head detected (last 10 s)', _pct(orient.get('head_detected_share'))])
        lines.append(['Head ownership confirmed', _pct(orient.get('head_ownership_confirmed_share'))])
        if orient.get('body_pose_available_share'):
            lines.append(['Body orientation available', _pct(orient.get('body_pose_available_share'))])
            lines.append(['Body-orientation fallback evidence (head not detected)',
                          f"{orient.get('body_fallback_evidence_s') or 0:.1f} s (recorded only; not used by alerts)"])
        else:
            lines.append(['Body orientation', 'Not available for this event'])
    if assessment_row and assessment_row.get('model_version'):
        text = f"Version {assessment_row['model_version']}"
        if assessment_row.get('model_status') == 'invalidated':
            text += ' (withdrawn after a feedback correction)'
        lines.append(['Assessment model', text])
    return lines
