"""Persistence of the behavioural learning layer (SQLite, same database as Eyecept; additive tables only).

Tables (all prefixed bl_; nothing existing is altered):
  bl_alert_features  one numeric behavioural record per Level 2 / Level 3 alert (no images, no embeddings)
  bl_feedback        append-only operator feedback history; the newest row per alert is the current classification
  bl_assessments     the advisory / shadow assessment of each alert (state, outcome, score, model version)
  bl_models          every trained model version with its training information (JSON parameters)
  bl_reach_samples   self-labelled samples for reach anticipation
View:
  analysis_feedback  (alert_id, status) - the view the Aggregate Security Analysis page reads

'source' separates genuine production data ('live') from 'demo' and 'replay' records everywhere.
"""
import json
import sqlite3
import threading
from contextlib import closing

FEEDBACK_LABELS = ('confirmed', 'behavioral_false_positive', 'uncertain', 'detection_error')
TRAINABLE = {'confirmed': 1, 'behavioral_false_positive': 0}
ERROR_REASONS = ('no_behavior', 'wrong_region', 'wrong_person_or_hand', 'identity_uncertain', 'other')
NOW = "datetime('now', '+3 hours')"          # Saudi Arabia time, as the alerts table

_schema_lock = threading.Lock()
_schema_ready = set()

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS bl_alert_features (
    alert_id INTEGER PRIMARY KEY,
    camera_id INTEGER,
    level INTEGER NOT NULL,
    source TEXT NOT NULL DEFAULT 'live',
    trigger TEXT,
    subject TEXT,
    track_id INTEGER,
    person_uid INTEGER,
    identity_state TEXT,
    owner_confirmed INTEGER,
    event_time REAL,
    feature_schema TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    features_json TEXT,
    context_json TEXT,
    created_at TEXT DEFAULT ({NOW}),
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS bl_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id INTEGER NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('confirmed','behavioral_false_positive','uncertain','detection_error')),
    error_reason TEXT,
    user_id INTEGER,
    source TEXT NOT NULL DEFAULT 'live',
    created_at TEXT DEFAULT ({NOW})
);
CREATE INDEX IF NOT EXISTS bl_feedback_alert ON bl_feedback(alert_id, id);
CREATE TABLE IF NOT EXISTS bl_assessments (
    alert_id INTEGER PRIMARY KEY,
    level INTEGER,
    state TEXT NOT NULL,
    outcome TEXT,
    score REAL,
    model_version INTEGER,
    reason TEXT,
    displayed INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'live',
    created_at TEXT DEFAULT ({NOW}),
    updated_at TEXT DEFAULT ({NOW})
);
CREATE TABLE IF NOT EXISTS bl_models (
    version INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    level INTEGER NOT NULL,
    source_scope TEXT NOT NULL DEFAULT 'live',
    status TEXT NOT NULL,
    n_confirmed INTEGER,
    n_harmless INTEGER,
    cv_auc REAL,
    model_json TEXT,
    note TEXT,
    created_at TEXT DEFAULT ({NOW})
);
CREATE TABLE IF NOT EXISTS bl_reach_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id INTEGER,
    source TEXT NOT NULL DEFAULT 'live',
    session TEXT,
    sample_time REAL,
    subject_kind TEXT,
    label INTEGER NOT NULL,
    lead_s REAL,
    features_json TEXT,
    created_at TEXT DEFAULT ({NOW})
);
CREATE VIEW IF NOT EXISTS analysis_feedback AS
    SELECT f.alert_id AS alert_id, f.label AS status
    FROM bl_feedback f
    WHERE f.source = 'live' AND f.id = (SELECT MAX(g.id) FROM bl_feedback g WHERE g.alert_id = f.alert_id);
"""


def connect():
    from model.db import get_connection, DB_PATH
    conn = get_connection()
    ensure_schema(conn, DB_PATH)
    return conn


def ensure_schema(conn, key='default'):
    with _schema_lock:
        if key in _schema_ready:
            return
        conn.executescript(SCHEMA)
        columns = {r[1] for r in conn.execute('PRAGMA table_info(bl_reach_samples)')}
        if 'session' not in columns:                       # database created by the first integration version
            conn.execute('ALTER TABLE bl_reach_samples ADD COLUMN session TEXT')
        conn.commit()
        _schema_ready.add(key)


def reset_schema_cache():
    with _schema_lock:
        _schema_ready.clear()


# ------------------------------------------------------------------------------------------- feature records
def insert_alert_record(alert_id, camera_id, level, source, trigger, subject, track_id, person_uid, identity_state,
                        owner_confirmed, event_time, schema, status='pending', features=None, context=None):
    with closing(connect()) as conn, conn:
        conn.execute(f"""
            INSERT OR REPLACE INTO bl_alert_features
              (alert_id, camera_id, level, source, trigger, subject, track_id, person_uid, identity_state,
               owner_confirmed, event_time, feature_schema, status, features_json, context_json, completed_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, CASE WHEN ?='pending' THEN NULL ELSE {NOW} END)
        """, (alert_id, camera_id, level, source, trigger, subject, track_id, person_uid, identity_state,
              None if owner_confirmed is None else int(bool(owner_confirmed)), event_time, schema, status,
              _dump(features), _dump(context), status))


def complete_alert_record(alert_id, status, features, context):
    with closing(connect()) as conn, conn:
        conn.execute(f"""UPDATE bl_alert_features SET status=?, features_json=?, context_json=?, completed_at={NOW}
                         WHERE alert_id=?""", (status, _dump(features), _dump(context), alert_id))


def set_assessment(alert_id, level, state, outcome=None, score=None, model_version=None, reason=None,
                   displayed=True, source='live'):
    with closing(connect()) as conn, conn:
        conn.execute(f"""
            INSERT INTO bl_assessments (alert_id, level, state, outcome, score, model_version, reason, displayed, source)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(alert_id) DO UPDATE SET state=excluded.state, outcome=excluded.outcome, score=excluded.score,
                model_version=excluded.model_version, reason=excluded.reason, displayed=excluded.displayed,
                updated_at={NOW}
        """, (alert_id, level, state, outcome, score, model_version, reason, int(bool(displayed)), source))


def assessments(alert_ids):
    """alert_id -> dict(assessment row + feature status + current feedback + alert level/age)."""
    ids = [int(a) for a in alert_ids][:500]
    if not ids:
        return {}
    marks = ','.join('?' * len(ids))
    out = {}
    with closing(connect()) as conn:
        conn.row_factory = sqlite3.Row
        for r in conn.execute(f"""
            SELECT a.id AS alert_id, a.level AS alert_level, a.false_positive, a.reason AS alert_reason,
                   (julianday({NOW}) - julianday(a.created_at)) * 86400.0 AS age_s,
                   s.state, s.outcome, s.score, s.model_version, s.reason, s.displayed,
                   f.status AS feature_status, f.source AS feature_source, m.status AS model_status
            FROM alerts a LEFT JOIN bl_assessments s ON s.alert_id=a.id
                          LEFT JOIN bl_alert_features f ON f.alert_id=a.id
                          LEFT JOIN bl_models m ON m.version=s.model_version
            WHERE a.status IS NOT 'Archived' AND a.id IN ({marks})""", ids):
            out[r['alert_id']] = dict(r)
        for r in conn.execute(f"""
            SELECT f.alert_id, f.label, f.error_reason, f.created_at FROM bl_feedback f
            WHERE f.alert_id IN ({marks}) AND f.id=(SELECT MAX(g.id) FROM bl_feedback g WHERE g.alert_id=f.alert_id)
        """, ids):
            if r['alert_id'] in out:
                out[r['alert_id']].update(feedback=r['label'], feedback_reason=r['error_reason'],
                                          feedback_at=r['created_at'])
    return out


def details(alert_id):
    with closing(connect()) as conn:
        conn.row_factory = sqlite3.Row
        rec = conn.execute("SELECT * FROM bl_alert_features WHERE alert_id=?", (alert_id,)).fetchone()
        ass = conn.execute("""SELECT s.*, m.status AS model_status FROM bl_assessments s
                              LEFT JOIN bl_models m ON m.version=s.model_version WHERE s.alert_id=?""",
                           (alert_id,)).fetchone()
        hist = conn.execute("""SELECT label, error_reason, user_id, created_at FROM bl_feedback
                               WHERE alert_id=? ORDER BY id""", (alert_id,)).fetchall()
        alert = conn.execute("SELECT id, level, threat_level, reason, camera_id, created_at FROM alerts WHERE id=? AND status IS NOT 'Archived'",
                             (alert_id,)).fetchone()
    return (dict(alert) if alert else None, _row(rec), dict(ass) if ass else None, [dict(h) for h in hist])


def _row(rec):
    if rec is None:
        return None
    d = dict(rec)
    d['features'] = _load(d.pop('features_json'))
    d['context'] = _load(d.pop('context_json'))
    return d


# ------------------------------------------------------------------------------------------------- feedback
def add_feedback(alert_id, label, user_id=None, error_reason=None, source='live'):
    if label not in FEEDBACK_LABELS:
        raise ValueError('unknown feedback label')
    if label != 'detection_error':
        error_reason = None
    elif error_reason not in ERROR_REASONS:
        error_reason = 'other'
    with closing(connect()) as conn, conn:
        if conn.execute("SELECT 1 FROM alerts WHERE id=? AND status IS NOT 'Archived'", (alert_id,)).fetchone() is None:
            raise LookupError('alert not found')
        conn.execute("INSERT INTO bl_feedback (alert_id, label, error_reason, user_id, source) VALUES (?,?,?,?,?)",
                     (alert_id, label, error_reason, user_id, source))


def training_rows(level, sources=('live',)):
    """Usable supervised examples. ALL of these must hold:
      * the current label is Confirmed or Behavioral False Positive (Uncertain, detection errors and unreviewed
        alerts never train);
      * the behavioural record is 'complete' (enough valid observations) - 'incomplete' and 'ineligible' never train;
      * Level 3: LOCAL hand ownership was confirmed (an unattributed hand is never used as a person's behaviour);
        Level 2: the persistent identity was confirmed (cumulative attention belongs to an identity);
      * the record uses the current feature schema and comes from an allowed source."""
    from . import config
    marks = ','.join('?' * len(sources))
    rows = []
    with closing(connect()) as conn:
        conn.row_factory = sqlite3.Row
        for r in conn.execute(f"""
            SELECT r.alert_id, r.subject, r.person_uid, r.features_json, r.created_at, f.label
            FROM bl_alert_features r JOIN bl_feedback f ON f.alert_id=r.alert_id
            WHERE r.level=? AND r.status='complete' AND r.feature_schema=?
              AND r.source IN ({marks}) AND f.source IN ({marks})
              AND ((r.level=3 AND r.owner_confirmed=1) OR (r.level=2 AND r.identity_state='confirmed'))
              AND f.id=(SELECT MAX(g.id) FROM bl_feedback g WHERE g.alert_id=r.alert_id)
              AND f.label IN ('confirmed','behavioral_false_positive')
            ORDER BY r.alert_id""", (level, config.FEATURE_SCHEMA, *sources, *sources)):
            feats = _load(r['features_json'])
            if not feats:
                continue
            group = (f"P{r['person_uid']}" if r['person_uid'] is not None else f"alert{r['alert_id']}")
            rows.append({'alert_id': r['alert_id'], 'label': TRAINABLE[r['label']], 'features': feats,
                         'group': group})
    return rows


def label_counts(level, sources=('live',)):
    """Counts for the status display: every current classification, plus how many are usable for training."""
    marks = ','.join('?' * len(sources))
    counts = {k: 0 for k in FEEDBACK_LABELS}
    with closing(connect()) as conn:
        for label, n in conn.execute(f"""
            SELECT f.label, COUNT(*) FROM bl_feedback f JOIN alerts a ON a.id=f.alert_id
            WHERE a.level=? AND f.source IN ({marks})
              AND f.id=(SELECT MAX(g.id) FROM bl_feedback g WHERE g.alert_id=f.alert_id)
            GROUP BY f.label""", (level, *sources)):
            counts[label] = n
    usable = training_rows(level, sources)
    counts['usable_confirmed'] = sum(r['label'] == 1 for r in usable)
    counts['usable_harmless'] = sum(r['label'] == 0 for r in usable)
    return counts


# --------------------------------------------------------------------------------------------------- models
def save_model(kind, level, model, status, scope='live', note=None):
    with closing(connect()) as conn, conn:
        cur = conn.execute("""INSERT INTO bl_models (kind, level, source_scope, status, n_confirmed, n_harmless,
                              cv_auc, model_json, note) VALUES (?,?,?,?,?,?,?,?,?)""",
                           (kind, level, scope, status, model.get('n_confirmed'), model.get('n_harmless'),
                            model.get('cv_auc'), json.dumps(model), note))
        version = cur.lastrowid
        if status == 'active':
            conn.execute("""UPDATE bl_models SET status='superseded'
                            WHERE kind=? AND level=? AND source_scope=? AND status='active' AND version<>?""",
                         (kind, level, scope, version))
    return version


def set_model_status(version, status, note=None):
    """Change the status of a stored model version (the row and its parameters are kept for traceability)."""
    with closing(connect()) as conn, conn:
        conn.execute("UPDATE bl_models SET status=?, note=COALESCE(?, note) WHERE version=?", (status, note, version))


def active_model(kind, level, scope='live'):
    with closing(connect()) as conn:
        r = conn.execute("""SELECT version, model_json, created_at FROM bl_models
                            WHERE kind=? AND level=? AND source_scope=? AND status='active'
                            ORDER BY version DESC LIMIT 1""", (kind, level, scope)).fetchone()
    if not r:
        return None
    model = json.loads(r[1])
    model['version'], model['trained_at'] = r[0], r[2]
    return model


def latest_attempt(kind, level, scope='live'):
    with closing(connect()) as conn:
        r = conn.execute("""SELECT version, status, n_confirmed, n_harmless, cv_auc, note, created_at, model_json
                            FROM bl_models WHERE kind=? AND level=? AND source_scope=?
                            ORDER BY version DESC LIMIT 1""", (kind, level, scope)).fetchone()
    if not r:
        return None
    stored = (json.loads(r[7]) or {}) if r[7] else {}
    return dict(version=r[0], status=r[1], n_confirmed=r[2], n_harmless=r[3], cv_auc=r[4], note=r[5],
                created_at=r[6], training_alert_ids=stored.get('training_alert_ids') or [],
                training_labels=stored.get('training_labels') or {})


def model_history(limit=20):
    with closing(connect()) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("""SELECT version, kind, level, source_scope, status, n_confirmed,
                    n_harmless, cv_auc, note, created_at FROM bl_models ORDER BY version DESC LIMIT ?""", (limit,))]


# --------------------------------------------------------------------------------------------- reach samples
def add_reach_samples(samples, max_negatives=4000):
    if not samples:
        return
    with closing(connect()) as conn, conn:
        conn.executemany("""INSERT INTO bl_reach_samples (camera_id, source, session, sample_time, subject_kind, label,
                            lead_s, features_json) VALUES (?,?,?,?,?,?,?,?)""",
                         [(s['camera_id'], s['source'], s.get('session'), s['t'], s['kind'], s['label'],
                           s.get('lead_s'), json.dumps(s['features'])) for s in samples])
        conn.execute("""DELETE FROM bl_reach_samples WHERE label=0 AND id NOT IN
                        (SELECT id FROM bl_reach_samples WHERE label=0 ORDER BY id DESC LIMIT ?)""", (max_negatives,))


def reach_rows(sources=('live',), gap_s=None):
    """Reach-anticipation samples with an EPISODE group for validation.

    Samples of one stream run that follow each other within gap_s seconds form one interaction episode (the few
    samples before one hand entry, and the non-reach samples around it, always share a group). A new stream run,
    another camera, a longer pause or a clock reset starts a new episode."""
    from . import config
    gap_s = config.REACH_GROUP_GAP_S if gap_s is None else gap_s
    marks = ','.join('?' * len(sources))
    out, key, last_t, group = [], None, None, 0
    with closing(connect()) as conn:
        for i, src, cam, session, t, lab, fj in conn.execute(f"""
                SELECT id, source, camera_id, COALESCE(session, ''), sample_time, label, features_json
                FROM bl_reach_samples WHERE source IN ({marks})
                ORDER BY source, camera_id, COALESCE(session, ''), sample_time, id""", tuple(sources)):
            t = float(t or 0.0)
            if (src, cam, session) != key or last_t is None or t - last_t > gap_s:
                group += 1
            key, last_t = (src, cam, session), t
            out.append({'alert_id': i, 'label': lab, 'features': json.loads(fj), 'group': f'episode{group}',
                        'time': t})
    return out


def reach_counts(sources=('live',)):
    marks = ','.join('?' * len(sources))
    with closing(connect()) as conn:
        c = dict(conn.execute(f"SELECT label, COUNT(*) FROM bl_reach_samples WHERE source IN ({marks}) GROUP BY label",
                              tuple(sources)).fetchall())
    return {'positive': c.get(1, 0), 'negative': c.get(0, 0)}


def _dump(obj):
    return None if obj is None else json.dumps(obj, default=_default)


def _default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)


def _load(text):
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None
