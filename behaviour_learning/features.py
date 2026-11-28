"""Reusable numeric behavioural features (no Eyecept imports; NumPy and OpenCV only).

A StreamBuffer keeps the last seconds of light per-frame observations of one camera stream:
    time, protected region, per person (subject): body box, head pose / ownership, attention state and ledger totals,
    identity-review flags; per hand: owner subject, box, inside-region flag; optional body-pose keypoints; a small
    grey frame every ~0.1 s (kept in memory only, for optical flow).
Feature functions read ONLY observations up to the stated decision time, so every value is causal.

Feature groups (same definitions as Stage 4B.3 / 4B.4, adapted to what Eyecept measures):
  F1 intrusion / attention context   F2 body trajectory   F3 head and body orientation
  F4 hand and wrist movement relative to the protected region   F5 optical flow
Distances are divided by a body scale (0.25 x person-box height) so they do not depend on camera distance.
Identity, camera and clock time are never features.

Reliability rules (schema eyecept-bl-2):
  * Two different things are kept apart: LOCAL HAND OWNERSHIP (Eyecept's association assigned the hand to a tracked
    body in that frame) and PERSISTENT IDENTITY (Managed ReID confirmed who that body is). A hand without a confirmed
    owner is never assigned to a person: its record is 'ineligible' for training and for assessment.
  * A hand that is NOT DETECTED is not a hand that LEFT. Every observation of the subject's hand is classified as
    inside / observed outside / not detected (person visible: occluded or missed) / ownership uncertain (only an
    unattributed hand is at the region) / person not observed. Hand statistics use detected hands only, and a Level 3
    record is 'complete' only when enough post-alert observations actually show the hand.
"""
import math
from collections import Counter, deque

import numpy as np

try:
    import cv2
except Exception:                                    # pragma: no cover - OpenCV is always present in Eyecept
    cv2 = None

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, NOSE = 5, 6, 7, 8, 9, 10, 11, 12, 0
KP_CONF = 0.3

# classification of one observation of the subject's hand
INSIDE, OUTSIDE, NOT_DETECTED, UNCERTAIN_OWNER, PERSON_MISSING = 2, 1, 0, -1, -2
HAND_CLASS_NAMES = {INSIDE: 'inside_region', OUTSIDE: 'observed_outside', NOT_DETECTED: 'hand_not_detected',
                    UNCERTAIN_OWNER: 'ownership_uncertain', PERSON_MISSING: 'person_not_observed'}
MIN_VALID_POST_OBS = 3            # post-alert observations that actually show the subject's hand
MIN_VALID_POST_SHARE = 0.5        # ... and their minimum share of all post-alert observations
MAX_UNCERTAIN_OWNER_SHARE = 0.3   # more ownership-uncertain observations than this -> record not attributable

L3_FEATURES = [
    'f1_intrusion_share', 'f1_intrusion_onsets', 'f1_intrusion_onsets_prev10s', 'f1_dwell_near_s',
    'f1_prev_alarms_30s', 'f1_time_since_prev_alarm_s',
    'f4_hand_d_last', 'f4_hand_d_min', 'f4_hand_d_mean', 'f4_hand_d_slope', 'f4_hand_speed_mean',
    'f4_hand_speed_max', 'f4_hand_count_mean',
    'f4_wrist_d_last', 'f4_wrist_d_min', 'f4_wrist_d_mean', 'f4_wrist_d_slope',
    'f4_arm_ext_last', 'f4_arm_ext_max', 'f4_arm_ext_slope', 'f4_wrist_speed_mean', 'f4_wrist_speed_max',
    'f5_flow_roi_mean', 'f5_flow_roi_max', 'f5_flow_roi_last', 'f5_flow_person_mean', 'f5_flow_person_max',
]
L2_FEATURES = [
    'f1_attention_s', 'f1_uncertain_attention_s', 'f1_occurrences', 'f1_attending_share_10s', 'f1_attention_bouts_10s',
    'f1_angle_to_roi_mean',
    'f2_speed_mean', 'f2_speed_max', 'f2_stop_share', 'f2_path', 'f2_net_disp', 'f2_tortuosity', 'f2_radius',
    'f2_body_d_last', 'f2_body_d_min', 'f2_body_d_slope', 'f2_dwell_near_s',
    'f3_head_detected_share', 'f3_head_owner_confirmed_share', 'f3_head_yaw_abs_mean',
    'f3_body_pose_share', 'f3_body_frontality_mean', 'f3_body_facing_camera_share', 'f3_nose_to_roi_mean',
    'f3_body_fallback_share',
]
REACH_FEATURES = [
    'f4_hand_d_last', 'f4_hand_d_min', 'f4_hand_d_slope', 'f4_hand_speed_mean', 'f4_hand_speed_max',
    'f4_wrist_d_last', 'f4_wrist_d_min', 'f4_wrist_d_slope', 'f4_arm_ext_last', 'f4_arm_ext_max', 'f4_arm_ext_slope',
    'f4_wrist_speed_mean', 'f4_wrist_speed_max',
    'f2_body_d_last', 'f2_body_d_slope', 'f2_speed_mean', 'f3_nose_to_roi_last', 'f3_nose_to_roi_mean',
    'f1_intrusion_onsets_prev10s', 'f1_dwell_near_s',
]
FEATURE_NAMES = {'assessment': {2: L2_FEATURES, 3: L3_FEATURES}, 'reach': {3: REACH_FEATURES}}


def is_unattributed(subject):
    return not subject or str(subject).startswith('UNATTRIBUTED')


class Obs:
    __slots__ = ('t', 'roi', 'size', 'gray', 'persons', 'hands', 'poses')

    def __init__(self, t, roi, size, persons, hands, gray=None):
        self.t = float(t)
        self.roi = None if roi is None else tuple(float(v) for v in roi)
        self.size = size
        self.persons = persons          # subject -> dict
        self.hands = hands              # list of (subject, inside, overlap, box)
        self.gray = gray
        self.poses = {}                 # subject -> (keypoints (17,2), scores (17,))


class StreamBuffer:
    """Rolling observations of one stream. Appended by the camera thread; snapshots are read by a worker."""

    def __init__(self, seconds=12.0, gray_seconds=4.0, gray_width=320, gray_interval=0.09):
        self.seconds, self.gray_seconds = seconds, gray_seconds
        self.gray_width, self.gray_interval = gray_width, gray_interval
        self.obs = deque()
        self._last_gray_t = None

    def wants_gray(self, t):
        return self._last_gray_t is None or t - self._last_gray_t >= self.gray_interval or t < self._last_gray_t

    def make_gray(self, frame):
        h, w = frame.shape[:2]
        gw = self.gray_width
        gh = max(8, int(round(h * gw / float(w))))
        small = cv2.resize(frame, (gw, gh), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    def add(self, obs):
        if self.obs and obs.t < self.obs[-1].t:           # source restarted / replay rewound
            self.obs.clear()
            self._last_gray_t = None
        if obs.gray is not None:
            self._last_gray_t = obs.t
        self.obs.append(obs)
        limit = obs.t - self.seconds
        while self.obs and self.obs[0].t < limit:
            self.obs.popleft()
        glimit = obs.t - self.gray_seconds
        for o in self.obs:                                # drop old grey frames, keep the numbers
            if o.t >= glimit:
                break
            o.gray = None

    def snapshot(self):
        return list(self.obs)


# ------------------------------------------------------------------------------------------------ geometry
def dist_to_box(p, box):
    dx = max(box[0] - p[0], 0.0, p[0] - box[2])
    dy = max(box[1] - p[1], 0.0, p[1] - box[3])
    return math.hypot(dx, dy)


def _center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _stat(out, name, t, v, how, span):
    """Add summary statistics of the finite values of v (aligned with times t) to out."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 1:
        return
    x = v[ok]
    if 'last' in how: out[f'{name}_last'] = float(x[-1])
    if 'min' in how: out[f'{name}_min'] = float(x.min())
    if 'max' in how: out[f'{name}_max'] = float(x.max())
    if 'mean' in how: out[f'{name}_mean'] = float(x.mean())
    if 'slope' in how and ok.sum() >= 2:
        out[f'{name}_slope'] = float((x[-1] - x[0]) / max(span, 1e-3))


def _speed(t, pts):
    """Speed between consecutive finite points (per second); NaN where undefined."""
    sp = np.full(len(t), np.nan)
    prev = None
    for i, p in enumerate(pts):
        if p is None or not np.all(np.isfinite(p)):
            continue
        if prev is not None and t[i] > t[prev[0]]:
            sp[i] = math.hypot(p[0] - prev[1][0], p[1] - prev[1][1]) / (t[i] - t[prev[0]])
        prev = (i, p)
    return sp


def _kp(pose, idx):
    if pose is None:
        return None
    kp, sc = pose
    return (float(kp[idx][0]), float(kp[idx][1])) if sc[idx] >= KP_CONF else None


def _as_set(who):
    return who if isinstance(who, (set, frozenset)) else {who}


def subject_aliases(rows, subject, t0, t1):
    """Subject keys that denote the SAME tracked body as `subject` inside [t0, t1].

    When Managed ReID confirms an identity, Eyecept's key changes from T<track> to P<uid> for the same body track.
    Observations are joined through the unchanged body track id, never through appearance or position."""
    who = {subject}
    if is_unattributed(subject):
        return who
    tracks = {o.persons[subject].get('track_id') for o in rows
              if t0 <= o.t <= t1 and subject in o.persons and o.persons[subject].get('track_id') is not None}
    if tracks:
        for o in rows:
            if t0 <= o.t <= t1:
                who.update(s for s, p in o.persons.items() if p.get('track_id') in tracks)
    return who


def _person(o, who):
    for s in who:
        p = o.persons.get(s)
        if p is not None:
            return s, p
    return None, None


def subject_scale(rows, who):
    """Body scale in pixels and where it came from."""
    who = _as_set(who)
    hs = []
    for o in rows:
        _, p = _person(o, who)
        if p is not None and p.get('box'):
            hs.append(p['box'][3] - p['box'][1])
    if hs:
        return 0.25 * float(np.median(hs)), 'person_box'
    hs = [p['box'][3] - p['box'][1] for o in rows for p in o.persons.values() if p.get('box')]
    if hs:
        return 0.25 * float(np.median(hs)), 'other_persons'
    size = next((o.size for o in rows if o.size), None)
    return (0.12 * float(size[1]) if size else 40.0), 'frame'


def hand_class(o, who, scale):
    """What this observation shows about the subject's hand (see module docstring)."""
    hands = [h for h in o.hands if h[0] in who]
    if any(h[1] for h in hands):
        return INSIDE
    if hands:
        return OUTSIDE
    if o.roi and not all(is_unattributed(s) for s in who):
        for h in o.hands:
            if is_unattributed(h[0]) and (h[1] or (h[3] is not None
                                                   and dist_to_box(_center(h[3]), o.roi) / scale < 1.0)):
                return UNCERTAIN_OWNER           # a hand is at the region, but nobody can say it is this person's
    return NOT_DETECTED if _person(o, who)[1] is not None else PERSON_MISSING


def _signals(rows, who, scale):
    """Per-observation signals of one subject (arrays aligned with rows)."""
    who = _as_set(who)
    n = len(rows)
    sig = {k: np.full(n, np.nan) for k in ('hand_d', 'wrist_d', 'arm_ext', 'body_d', 'nose_to_roi', 'frontality',
                                           'facing', 'inside', 'hand_count', 'head_detected', 'head_owned', 'yaw_abs',
                                           'attending', 'angle', 'pose', 'hand_class', 'identity_conflict')}
    hand_pt, body_pt = [None] * n, [None] * n
    wrist_pts = {L_WR: [None] * n, R_WR: [None] * n}
    for i, o in enumerate(rows):
        key, person = _person(o, who)
        pose = o.poses.get(key) if key is not None else None
        roi = o.roi
        hands = [h for h in o.hands if h[0] in who]
        cls = hand_class(o, who, scale)
        sig['hand_class'][i] = cls
        sig['inside'][i] = 1.0 if cls == INSIDE else 0.0
        sig['hand_count'][i] = float(len(hands))
        if hands and roi:
            ds = [(dist_to_box(_center(h[3]), roi), _center(h[3])) for h in hands if h[3] is not None]
            if ds:
                d, c = min(ds)
                sig['hand_d'][i] = d / scale
                hand_pt[i] = c
        sh_l, sh_r = _kp(pose, L_SH), _kp(pose, R_SH)
        sig['pose'][i] = 1.0 if pose is not None else 0.0
        if sh_l and sh_r:
            body_pt[i] = ((sh_l[0] + sh_r[0]) / 2.0, (sh_l[1] + sh_r[1]) / 2.0)
        elif person is not None and person.get('box'):
            b = person['box']
            body_pt[i] = ((b[0] + b[2]) / 2.0, b[1] + 0.2 * (b[3] - b[1]))
        if body_pt[i] is not None and roi:
            sig['body_d'][i] = dist_to_box(body_pt[i], roi) / scale
        if pose is not None:
            wds, exts = [], []
            for wr, sh in ((L_WR, sh_l), (R_WR, sh_r)):
                w = _kp(pose, wr)
                wrist_pts[wr][i] = w
                if w and roi:
                    wds.append(dist_to_box(w, roi) / scale)
                if w and sh:
                    exts.append(math.hypot(w[0] - sh[0], w[1] - sh[1]) / scale)
            if wds: sig['wrist_d'][i] = min(wds)
            if exts: sig['arm_ext'][i] = max(exts)
            nose = _kp(pose, NOSE)
            if nose and sh_l and sh_r and roi:
                mid = body_pt[i]
                rc = _center(roi)
                v = (rc[0] - mid[0], rc[1] - mid[1])
                norm = math.hypot(*v)
                if norm > 1e-6:
                    sig['nose_to_roi'][i] = ((nose[0] - mid[0]) * v[0] + (nose[1] - mid[1]) * v[1]) / norm / scale
            hip_l, hip_r = _kp(pose, L_HIP), _kp(pose, R_HIP)
            if sh_l and sh_r:
                sig['facing'][i] = 1.0 if sh_l[0] > sh_r[0] else 0.0     # person's left shoulder on the image right
                if hip_l and hip_r:
                    torso = math.hypot((sh_l[0] + sh_r[0] - hip_l[0] - hip_r[0]) / 2.0,
                                       (sh_l[1] + sh_r[1] - hip_l[1] - hip_r[1]) / 2.0)
                    if torso > 1e-6:
                        sig['frontality'][i] = math.hypot(sh_l[0] - sh_r[0], sh_l[1] - sh_r[1]) / torso
        if person is not None:
            head = person.get('head')
            sig['head_detected'][i] = 1.0 if head else 0.0
            sig['head_owned'][i] = 1.0 if head and head.get('ownership') == 'confirmed' else 0.0
            sig['identity_conflict'][i] = 1.0 if (person.get('under_review') or person.get('quarantined')) else 0.0
            if head and head.get('yaw') is not None:
                sig['yaw_abs'][i] = abs(float(head['yaw']))
            if person.get('attending') is not None:
                sig['attending'][i] = 1.0 if person['attending'] else 0.0
            if person.get('angle_to_roi') is not None:
                sig['angle'][i] = abs(float(person['angle_to_roi']))
    return sig, hand_pt, body_pt, wrist_pts


def _onsets(flags):
    f = np.nan_to_num(np.asarray(flags, float))
    return int(np.sum(np.diff(np.r_[0.0, f]) > 0))


def _valid_onsets(classes):
    """Entries into the region counted on observations that actually show the hand (missing ones are skipped,
    so a detection gap during a continuous contact is not counted as leaving and entering again)."""
    seen = [c for c in classes if c in (INSIDE, OUTSIDE)]
    return _onsets([1.0 if c == INSIDE else 0.0 for c in seen])


def _window(rows, t0, t1):
    return [o for o in rows if t0 <= o.t <= t1]


def _hand_wrist_features(out, t, sig, hand_pt, wrist_pts, scale, span, how_d=('last', 'min', 'mean', 'slope')):
    _stat(out, 'f4_hand_d', t, sig['hand_d'], how_d, span)
    hs = _speed(t, hand_pt) / scale
    _stat(out, 'f4_hand_speed', t, hs, ('mean', 'max'), span)
    _stat(out, 'f4_wrist_d', t, sig['wrist_d'], how_d, span)
    _stat(out, 'f4_arm_ext', t, sig['arm_ext'], ('last', 'max', 'slope'), span)
    ws = np.fmax(_speed(t, wrist_pts[L_WR]), _speed(t, wrist_pts[R_WR])) / scale
    _stat(out, 'f4_wrist_speed', t, ws, ('mean', 'max'), span)


def flow_features(rows, who, t0, t1):
    """Dense optical-flow magnitude (Farneback) between consecutive stored grey frames, pooled inside the protected
    region and inside the subject's body box. Units: pixels of the 320-px-wide grey frame per 0.1 s."""
    who = _as_set(who)
    out, pairs = {}, 0
    if cv2 is None:
        return out, pairs
    grays = [(o, o.gray) for o in rows if t0 - 0.15 <= o.t <= t1]      # hold the arrays: the buffer may drop them
    grays = [(o, g) for o, g in grays if g is not None]
    roi_vals, per_vals = [], []
    for (a, ga), (b, gb) in zip(grays, grays[1:]):
        dt = b.t - a.t
        if not (0.03 <= dt <= 0.5) or ga.shape != gb.shape or b.t < t0:
            continue
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2) * (0.1 / dt)
        gh, gw = mag.shape
        sx, sy = gw / float(b.size[0]), gh / float(b.size[1])
        pairs += 1

        def pool(box):
            x0, x1 = int(max(0, box[0] * sx)), int(min(gw, math.ceil(box[2] * sx)))
            y0, y1 = int(max(0, box[1] * sy)), int(min(gh, math.ceil(box[3] * sy)))
            return float(mag[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else np.nan
        if b.roi:
            roi_vals.append(pool(b.roi))
        _, person = _person(b, who)
        if person is not None and person.get('box'):
            per_vals.append(pool(person['box']))
    _stat(out, 'f5_flow_roi', None, roi_vals, ('mean', 'max', 'last'), 1.0)
    _stat(out, 'f5_flow_person', None, per_vals, ('mean', 'max'), 1.0)
    return out, pairs


def post_alert_evidence(t, classes, t_alarm, post_s):
    """What the first second after the alarm actually shows about the hand. Missing detections are reported as
    missing; they are never counted as the hand leaving."""
    post = [(tt, int(c)) for tt, c in zip(t, classes) if tt > t_alarm]
    counts = Counter(c for _, c in post)
    valid = [(tt, c) for tt, c in post if c in (INSIDE, OUTSIDE)]
    n_in, n_out = counts[INSIDE], counts[OUTSIDE]
    sufficient = (len(valid) >= MIN_VALID_POST_OBS and len(valid) >= MIN_VALID_POST_SHARE * len(post)
                  and valid[-1][0] - t_alarm >= 0.5 * post_s)
    if sufficient:
        if valid[-1][1] == OUTSIDE and n_out >= 2:
            pattern = 'observed_withdrawal'
        elif n_out == 0 or (valid[-1][1] == INSIDE and n_in >= n_out):
            pattern = 'continued_interaction'
        else:
            pattern = 'intermittent_interaction'
    elif len(post) < 2:
        pattern = 'insufficient_observations'
    elif counts[UNCERTAIN_OWNER] > 0 and counts[UNCERTAIN_OWNER] >= max(counts[NOT_DETECTED], counts[PERSON_MISSING]):
        pattern = 'uncertain_ownership'
    elif counts[PERSON_MISSING] > counts[NOT_DETECTED]:
        pattern = 'person_not_observed'
    else:
        pattern = 'hand_not_detected'                    # occluded or missed: unknown, NOT a withdrawal
    return {'pattern': pattern, 'sufficient_hand_observations': bool(sufficient), 'observations': len(post),
            'hand_observed': len(valid),
            'counts': {HAND_CLASS_NAMES[c]: int(counts[c]) for c in HAND_CLASS_NAMES}}


# ------------------------------------------------------------------------------------------- Level 3 record
def l3_record(rows, subject, t_alarm, prev_alarm_times=(), post_s=1.0, with_flow=True, require_identity=False):
    """Features of the window [t_alarm - 1 s, t_alarm + post_s] (the development-selected 'one second after the
    alarm' set: F1 intrusion context + F4 hand / wrist + F5 flow), with quality, reliability and eligibility.

    Returns a dict: features, quality, post_alert, validity, status ('complete' | 'incomplete' | 'ineligible'), reasons.
    """
    t0, t1 = t_alarm - 1.0, t_alarm + post_s + 0.05
    win = _window(rows, t0, t1)
    who = subject_aliases(rows, subject, t0, t1)
    scale, scale_src = subject_scale(_window(rows, t_alarm - 10.0, t1), who)
    owner_confirmed = not is_unattributed(subject)
    f = {}
    quality = {'n_pre': 0, 'n_post': 0, 'post_span_s': 0.0, 'scale_source': scale_src, 'flow_pairs': 0}
    validity = {'hand_ownership': 'confirmed_local' if owner_confirmed else 'unattributed',
                'persistent_identity': ('confirmed' if str(subject).startswith('P') else
                                        'not_confirmed' if owner_confirmed else 'none'),
                'identity_conflict_in_window': False, 'ownership_uncertain_share': None}
    post = {'pattern': 'insufficient_observations', 'sufficient_hand_observations': False, 'observations': 0,
            'hand_observed': 0, 'counts': {}}
    if win:
        t = np.array([o.t for o in win])
        sig, hand_pt, body_pt, wrist_pts = _signals(win, who, scale)
        classes = sig['hand_class']
        seen = np.isin(classes, (INSIDE, OUTSIDE))
        span = t1 - t0
        quality.update(n_pre=int(np.sum(t <= t_alarm)), n_post=int(np.sum(t > t_alarm)),
                       post_span_s=float(max(0.0, t.max() - t_alarm)),
                       hand_obs_share=float(np.mean(seen)),
                       pose_share=float(np.nanmean(sig['pose'])))
        validity['identity_conflict_in_window'] = bool(np.nansum(sig['identity_conflict']) > 0)
        validity['ownership_uncertain_share'] = float(np.mean(classes == UNCERTAIN_OWNER))
        post = post_alert_evidence(t, classes, t_alarm, post_s)
        if seen.any():                                   # statistics over observations that show the hand
            f['f1_intrusion_share'] = float(np.mean(classes[seen] == INSIDE))
            f['f4_hand_count_mean'] = float(np.mean(sig['hand_count'][seen]))
        f['f1_intrusion_onsets'] = _valid_onsets(classes)
        ctx = _window(rows, t1 - 10.0, t1)
        csig, _, _, _ = _signals(ctx, who, scale)
        f['f1_intrusion_onsets_prev10s'] = _valid_onsets(csig['hand_class'])
        ct = np.array([o.t for o in ctx])
        f['f1_dwell_near_s'] = _duration(ct, csig['body_d'] < 1.0)
        prev = [a for a in prev_alarm_times if a < t_alarm - 1e-6]
        f['f1_prev_alarms_30s'] = int(sum(1 for a in prev if t_alarm - a <= 30.0))
        f['f1_time_since_prev_alarm_s'] = float(min(30.0, t_alarm - max(prev))) if prev else 30.0
        _hand_wrist_features(f, t, sig, hand_pt, wrist_pts, scale, span)
        if with_flow:
            ff, pairs = flow_features(rows, who, t0, t1)
            f.update(ff)
            quality['flow_pairs'] = pairs
    reasons = []
    if not owner_confirmed:
        status = 'ineligible'
        reasons.append('hand_owner_unconfirmed')
    elif validity['identity_conflict_in_window']:
        status = 'ineligible'
        reasons.append('identity_under_review')
    elif require_identity and validity['persistent_identity'] != 'confirmed':
        status = 'ineligible'
        reasons.append('identity_not_confirmed')
    elif (validity['ownership_uncertain_share'] or 0.0) > MAX_UNCERTAIN_OWNER_SHARE:
        status = 'ineligible'
        reasons.append('hand_ownership_unstable')
    elif quality['n_pre'] < 2 or quality['n_post'] < 2 or quality['post_span_s'] < 0.6 * post_s:
        status = 'incomplete'
        reasons.append('insufficient_post_observations')
    elif not post['sufficient_hand_observations'] or f.get('f4_hand_d_last') is None:
        status = 'incomplete'
        reasons.append('insufficient_hand_observations')
    else:
        status = 'complete'
    return {'features': _finish(f, L3_FEATURES), 'quality': quality, 'post_alert': post, 'validity': validity,
            'status': status, 'reasons': reasons}


# ------------------------------------------------------------------------------------------- Level 2 record
def l2_record(rows, subject, t_alarm, summary=None, identity_state=None):
    """Features at the moment of a Level 2 notification: Eyecept's own attention quantities, trajectory over the
    last 10 s, and head / body orientation evidence (body orientation is recorded as fallback evidence only).
    Cumulative attention belongs to an identity, so the record needs a confirmed, undisputed identity."""
    t0 = t_alarm - 10.0
    who = subject_aliases(rows, subject, t0, t_alarm + 0.05)
    win = [o for o in _window(rows, t0, t_alarm + 0.05) if _person(o, who)[1] is not None]
    scale, scale_src = subject_scale(win, who)
    f = {}
    summary = summary or {}
    for key, name in (('attention_seconds', 'f1_attention_s'), ('uncertain_attention_seconds', 'f1_uncertain_attention_s'),
                      ('occurrences', 'f1_occurrences')):
        if summary.get(key) is not None:
            f[name] = float(summary[key])
    quality = {'n_obs': len(win), 'span_s': 0.0, 'scale_source': scale_src}
    confirmed = str(subject).startswith('P') and identity_state in (None, 'confirmed')
    validity = {'persistent_identity': 'confirmed' if confirmed else 'not_confirmed',
                'identity_conflict_in_window': False}
    if len(win) >= 2:
        t = np.array([o.t for o in win])
        span = float(t[-1] - t[0])
        quality['span_s'] = span
        sig, _, body_pt, _ = _signals(win, who, scale)
        validity['identity_conflict_in_window'] = bool(np.nansum(sig['identity_conflict']) > 0)
        f['f1_attending_share_10s'] = _share(sig['attending'])
        f['f1_attention_bouts_10s'] = _onsets(sig['attending'])
        _stat(f, 'f1_angle_to_roi', t, sig['angle'], ('mean',), span)
        height = 4.0 * scale                                   # speeds in body heights per second
        sp = _speed(t, body_pt) / height
        _stat(f, 'f2_speed', t, sp, ('mean', 'max'), span)
        if np.isfinite(sp).any():
            f['f2_stop_share'] = float(np.mean(sp[np.isfinite(sp)] < 0.15))
        pts = np.array([p for p in body_pt if p is not None], float)
        if len(pts) >= 2:
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            f['f2_path'] = float(seg.sum() / height)
            f['f2_net_disp'] = float(np.linalg.norm(pts[-1] - pts[0]) / height)
            f['f2_tortuosity'] = float(min(50.0, seg.sum() / max(np.linalg.norm(pts[-1] - pts[0]), 1e-3 * height)))
            f['f2_radius'] = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max() / height)
        _stat(f, 'f2_body_d', t, sig['body_d'], ('last', 'min', 'slope'), max(span, 1e-3))
        f['f2_dwell_near_s'] = _duration(t, sig['body_d'] < 1.0)
        f['f3_head_detected_share'] = _share(sig['head_detected'])
        f['f3_head_owner_confirmed_share'] = _share(sig['head_owned'])
        _stat(f, 'f3_head_yaw_abs', t, sig['yaw_abs'], ('mean',), span)
        f['f3_body_pose_share'] = _share(sig['pose'])
        _stat(f, 'f3_body_frontality', t, sig['frontality'], ('mean',), span)
        f['f3_body_facing_camera_share'] = _share(sig['facing'])
        _stat(f, 'f3_nose_to_roi', t, sig['nose_to_roi'], ('mean',), span)
        f['f3_body_fallback_share'] = fallback_share(sig)
    reasons = []
    if not confirmed:
        status = 'ineligible'
        reasons.append('identity_not_confirmed')
    elif validity['identity_conflict_in_window']:
        status = 'ineligible'
        reasons.append('identity_under_review')
    elif len(win) < 5 or quality['span_s'] < 3.0 or f.get('f1_attention_s') is None:
        status = 'incomplete'
        reasons.append('insufficient_observations')
    else:
        status = 'complete'
    return {'features': _finish(f, L2_FEATURES), 'quality': quality, 'validity': validity, 'status': status,
            'reasons': reasons}


def fallback_share(sig):
    """Share of observations in which the head was NOT detected but body pose shows the upper body turned toward the
    protected region (nose displaced toward it). Recorded as additional evidence only; Eyecept's attention logic and
    thresholds do not use it."""
    head = np.nan_to_num(sig['head_detected'])
    toward = np.nan_to_num(sig['nose_to_roi'], nan=-1.0) > 0.0
    return float(np.mean((head == 0) & toward)) if len(head) else None


def orientation_evidence(rows, subject, t, seconds=10.0):
    """Head / body orientation evidence for the incident record (shadow information for later validation)."""
    who = subject_aliases(rows, subject, t - seconds, t + 0.05)
    win = [o for o in _window(rows, t - seconds, t + 0.05) if _person(o, who)[1] is not None]
    if not win:
        return None
    scale, _ = subject_scale(win, who)
    sig, _, _, _ = _signals(win, who, scale)
    tt = np.array([o.t for o in win])
    return {'window_s': seconds, 'observations': len(win),
            'head_detected_share': _share(sig['head_detected']),
            'head_ownership_confirmed_share': _share(sig['head_owned']),
            'head_attending_s': _duration(tt, sig['attending'] > 0),
            'body_pose_available_share': _share(sig['pose']),
            'body_facing_camera_share': _share(sig['facing']),
            'body_fallback_share': fallback_share(sig),
            'body_fallback_evidence_s': _duration(tt, (np.nan_to_num(sig['head_detected']) == 0)
                                                  & (np.nan_to_num(sig['nose_to_roi'], nan=-1.0) > 0))}


# ---------------------------------------------------------------------------------------- reach anticipation
def reach_features(rows, subject, t):
    """Approach features of the window [t - 1 s, t]. Uses nothing after t."""
    win = _window(rows, t - 1.0, t)
    if len(win) < 3:
        return None
    scale, _ = subject_scale(_window(rows, t - 10.0, t), subject)
    tt = np.array([o.t for o in win])
    sig, hand_pt, body_pt, wrist_pts = _signals(win, subject, scale)
    if not (np.isfinite(sig['hand_d']).any() or np.isfinite(sig['wrist_d']).any() or np.isfinite(sig['body_d']).any()):
        return None
    f = {}
    _hand_wrist_features(f, tt, sig, hand_pt, wrist_pts, scale, 1.0, how_d=('last', 'min', 'slope'))
    _stat(f, 'f2_body_d', tt, sig['body_d'], ('last', 'slope'), 1.0)
    _stat(f, 'f2_speed', tt, _speed(tt, body_pt) / (4.0 * scale), ('mean',), 1.0)
    _stat(f, 'f3_nose_to_roi', tt, sig['nose_to_roi'], ('last', 'mean'), 1.0)
    ctx = _window(rows, t - 10.0, t)
    csig, _, _, _ = _signals(ctx, subject, scale)
    ct = np.array([o.t for o in ctx])
    f['f1_intrusion_onsets_prev10s'] = _valid_onsets(csig['hand_class'])
    f['f1_dwell_near_s'] = _duration(ct, csig['body_d'] < 1.0)
    return _finish(f, REACH_FEATURES)


def hand_inside(rows, subject, t0, t1):
    return any(h[1] for o in rows if t0 <= o.t <= t1 for h in o.hands if h[0] == subject)


# ------------------------------------------------------------------------------------------------ helpers
def _share(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return float(v[ok].mean()) if ok.any() else None


def _duration(t, flags):
    """Seconds during which flags are true (sum of the intervals that follow a true observation, gaps <= 0.5 s)."""
    t = np.asarray(t, float)
    flags = np.asarray(flags, bool)
    if len(t) < 2:
        return 0.0
    dt = np.clip(np.diff(t), 0.0, 0.5)
    return float(np.sum(dt[flags[:-1]]))


def _finish(f, names):
    out = {}
    for n in names:
        v = f.get(n)
        out[n] = None if v is None or not np.isfinite(v) else round(float(v), 5)
    return out
