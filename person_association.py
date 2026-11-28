"""Person-level association of detected heads and hands to tracked bodies (experimental).

The layer consumes results Eyecept has already computed for one frame (tracked
person boxes with their Managed ReID identity state, DirectMHP heads, MediaPipe
hands and MediaPipe pose) and decides which head and which hands belong to each
tracked person. It never feeds anything back into detection, tracking, ReID, ROI
timers or alerts.

Two questions are kept apart:

* identity  - who the body is. Read unchanged from Managed ReID:
              'confirmed', 'tentative' (re-checking / confirming) or 'searching'.
* ownership - which body a head or hand is attached to:
              'confirmed', 'uncertain' (several plausible owners or conflicting
              evidence) or 'unassigned' (no plausible owner).

A part is displayed in its person's colour only when both are confirmed; it is
orange when either is uncertain, grey when there is no owner or the owner has no
UID. All coordinates are pixels of the processed frame.
"""
import math

try:                                    # ships with Ultralytics; imported once, not per frame
    from scipy.optimize import linear_sum_assignment
except ImportError:                     # pragma: no cover - greedy fallback below
    linear_sum_assignment = None

VERSION = 'managed-association-2.2'

# ---------------------------------------------------------------- tunables
# Every value is relative to the size of the people/parts involved, never to a
# particular scene or video. They were set on the development clips only.
POSE_MIN_VIS = 0.5            # MediaPipe pose landmark visibility to trust a point
POSE_LINK_MIN_INSIDE = 0.80   # share of a pose's core points inside a body box
POSE_LINK_MARGIN = 0.20       # tie-break margin between two containing boxes
HEAD_GATE_X = 0.15            # head centre may lie this share of box width outside the box
HEAD_GATE_TOP = 0.45          # head centre must lie in the top 45% of the body box
HEAD_MAX_REL_HEIGHT = 0.60    # head height / body height upper bound
HEAD_MIN_REL_HEIGHT = 0.03
HEAD_MARGIN = 0.25            # geometric cost margin needed to confirm among several bodies
HAND_REACH = 0.30             # hand may lie this share of body height outside the body box
HAND_POSE_RIVAL = 1.5         # rival pose wrist must be this much farther to ignore it
CONTINUITY_MAX_AGE = 1.0      # seconds a direct decision can be carried by continuity
CONTINUITY_HEAD_IOU = 0.30
CONTINUITY_HAND_GATE = 1.0    # x hand diagonal
MERGE_MIN_OVERLAP = 0.30      # share of the smaller box: a vanished track this close was overlapping
MERGE_MAX_SECONDS = 2.0       # a merge suspicion never lasts longer than this
MERGE_CLEAR_SECONDS = 0.30    # survivor clear of the vanished person's last box for this long
MERGE_REEMERGE_TOUCH = 0.10   # a NEW body touching the vanished box or the survivor = hidden person tracked again
MERGE_SWALLOW_COVER = 0.50    # a body holding this share of the vanished box could be hiding that person

FACE_POINTS = (0, 1, 2, 3, 4, 5, 6, 7, 8)          # nose, eyes, ears
TORSO_POINTS = (11, 12, 23, 24)                     # shoulders, hips
ARMS = {'left': (11, 13, 15, (17, 19, 21)), 'right': (12, 14, 16, (18, 20, 22))}


# ---------------------------------------------------------------- geometry
def _center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _wh(box):
    return max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])


def _inside(box, pt, margin=0.0):
    w, h = _wh(box)
    return (box[0] - margin * w <= pt[0] <= box[2] + margin * w and
            box[1] - margin * h <= pt[1] <= box[3] + margin * h)


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _box_distance(box, pt):
    dx = max(box[0] - pt[0], 0.0, pt[0] - box[2])
    dy = max(box[1] - pt[1], 0.0, pt[1] - box[3])
    return math.hypot(dx, dy)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- identity
def identity_view(people):
    """Managed ReID identity per track, plus a same-frame duplicate-UID safety check.

    Managed ReID should never let two visible tracks hold one UID. If it ever
    happens, both claims are shown as uncertain *for that frame only*; nothing is
    remembered, so ReID's own later decisions are always respected.
    """
    holders = {}
    for p in people:
        if p.get('identity_state') == 'confirmed' and p.get('person_id') is not None and p.get('track_id') is not None:
            holders.setdefault(p['person_id'], set()).add(p['track_id'])
    view = {}
    for p in people:
        tid = p.get('track_id')
        uid = p.get('person_id')
        state = p.get('identity_state') or 'searching'
        duplicate = state == 'confirmed' and uid is not None and len(holders.get(uid, ())) > 1
        if state == 'confirmed' and uid is not None and not duplicate:
            effective = 'confirmed'
        elif state in ('confirmed', 'tentative') and uid is not None:
            effective = 'tentative'
        else:
            effective = 'searching'
            uid = None if state == 'searching' else uid
        view[tid] = {'person_id': uid, 'reid_state': state, 'identity': effective, 'duplicate_uid': duplicate}
    return view


# ---------------------------------------------------------------- pose -> body
def _reliable(pose, i):
    if i >= len(pose):
        return None
    x, y, vis = pose[i][0], pose[i][1], pose[i][2] if len(pose[i]) > 2 else 1.0
    return (x, y) if vis is None or vis >= POSE_MIN_VIS else None


def link_poses(people, poses):
    """Return one record per pose: the body track whose box holds its torso and face."""
    tracked = [p for p in people if p.get('track_id') is not None]
    links = []
    for index, pose in enumerate(poses):
        core = [pt for pt in (_reliable(pose, i) for i in TORSO_POINTS + FACE_POINTS) if pt]
        record = {'index': index, 'track_id': None, 'reason': None, 'core_points': len(core)}
        if len(core) < 3:
            record['reason'] = 'too few reliable pose points'
            links.append(record)
            continue
        cx = sum(pt[0] for pt in core) / len(core)
        scored = []
        for p in tracked:
            frac = sum(_inside(p['box'], pt, 0.05) for pt in core) / len(core)
            if frac >= POSE_LINK_MIN_INSIDE:
                w, _ = _wh(p['box'])
                scored.append((abs(_center(p['box'])[0] - cx) / w, p['track_id'], frac))
        scored.sort()
        if not scored:
            record['reason'] = 'pose not inside any body box'
        elif len(scored) == 1 or scored[1][0] - scored[0][0] >= POSE_LINK_MARGIN:
            record.update(track_id=scored[0][1], reason='pose torso/face inside body box',
                          candidates=[s[1] for s in scored])
        else:
            record.update(reason='pose inside several overlapping body boxes', candidates=[s[1] for s in scored])
        links.append(record)
    # Two different poses linked to one body: keep neither (could be two people in one box).
    counts = {}
    for r in links:
        if r['track_id'] is not None:
            counts[r['track_id']] = counts.get(r['track_id'], 0) + 1
    for r in links:
        if r['track_id'] is not None and counts[r['track_id']] > 1:
            r.update(track_id=None, reason='several poses inside one body box')
    return links


# ---------------------------------------------------------------- heads
def _head_cost(head_box, body_box):
    """Geometric cost of a head sitting on a body, or None when implausible."""
    hx, hy = _center(head_box)
    hw, hh = _wh(head_box)
    bw, bh = _wh(body_box)
    if not (body_box[0] - HEAD_GATE_X * bw <= hx <= body_box[2] + HEAD_GATE_X * bw):
        return None
    if not (body_box[1] - 0.5 * hh <= hy <= body_box[1] + HEAD_GATE_TOP * bh):
        return None
    if not (HEAD_MIN_REL_HEIGHT <= hh / bh <= HEAD_MAX_REL_HEIGHT):
        return None
    dx = abs(hx - _center(body_box)[0]) / bw
    dy = min(abs(head_box[1] - body_box[1]) / hh, 3.0)
    return dx + 0.35 * dy


def _face_consistent(pose):
    """Face points of a pose are trusted only if they sit above that pose's own shoulders.

    MediaPipe can put a person's face keypoints on the visible face of someone
    else (e.g. when the person turns away). Such a pose must not decide a head.
    """
    shoulders = [pt for pt in (_reliable(pose, 11), _reliable(pose, 12)) if pt]
    face = [pt for pt in (_reliable(pose, i) for i in FACE_POINTS) if pt]
    if not shoulders or not face:
        return False
    fx = sum(p[0] for p in face) / len(face)
    fy = sum(p[1] for p in face) / len(face)
    sy = sum(p[1] for p in shoulders) / len(shoulders)
    if len(shoulders) == 2:
        left, right = sorted(p[0] for p in shoulders)
        span = max(right - left, 1.0)
    else:
        left = right = shoulders[0][0]
        span = max(abs(fy - sy), 1.0)
    return fy < sy and left - 0.75 * span <= fx <= right + 0.75 * span


UNASSIGNED_COST = 1.0   # leaving a head without a body in the joint assignment
_BIG = 1e6


def _assign(cost_rows, tracks, forced=None, forbid=None):
    """Minimum-cost one-head-per-body assignment; heads may stay unassigned.

    cost_rows: list of {track: cost}. Returns (total, [track or None per head]).
    forced: {head index: track}; forbid: (head index, track) excluded.
    """
    n, m = len(cost_rows), len(tracks)
    if n == 0:
        return 0.0, []
    matrix = [[_BIG] * (m + n) for _ in range(n)]
    for i, row in enumerate(cost_rows):
        for j, t in enumerate(tracks):
            if t in row and not (forbid and forbid == (i, t)):
                matrix[i][j] = row[t]
        matrix[i][m + i] = UNASSIGNED_COST
        if forced and i in forced:
            matrix[i] = [_BIG] * (m + n)
            matrix[i][tracks.index(forced[i])] = 0.0
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(matrix)
        pairs = list(zip(rows, cols))
    else:                          # greedy fallback; scipy ships with Ultralytics
        pairs, used = [], set()
        for i in sorted(range(n), key=lambda i: min(matrix[i])):
            j = min((j for j in range(m + n) if j not in used), key=lambda j: matrix[i][j])
            used.add(j)
            pairs.append((i, j))
    total, result = 0.0, [None] * n
    for i, j in pairs:
        total += matrix[i][j]
        result[i] = tracks[j] if j < m and matrix[i][j] < _BIG else None
    return total, result


def associate_heads(heads, people, pose_links, poses):
    tracked = [p for p in people if p.get('track_id') is not None]
    tracks = [p['track_id'] for p in tracked]
    results = []
    for index, head in enumerate(heads):
        box = head['box']
        costs = {}
        for p in tracked:
            c = _head_cost(box, p['box'])
            if c is not None:
                costs[p['track_id']] = c
        # Pose evidence: face keypoints of a pose (linked to a body, face above its
        # own shoulders) inside this head box.
        pose_owners, pose_unlinked = set(), 0
        for link in pose_links:
            pose = poses[link['index']]
            face = [pt for pt in (_reliable(pose, i) for i in FACE_POINTS) if pt]
            if face and sum(_inside(box, pt, 0.30) for pt in face) >= max(1, len(face) // 2):
                if link['track_id'] is None:
                    pose_unlinked += 1
                elif _face_consistent(pose):
                    pose_owners.add(link['track_id'])
        results.append({'index': index, 'box': list(box), 'costs': costs,
                        'pose_owners': sorted(pose_owners), 'pose_unlinked': pose_unlinked,
                        'owner': None, 'state': None, 'reason': None,
                        'candidates': sorted(costs, key=lambda t: costs[t])})
    rows = [r['costs'] for r in results]
    # 1) Geometry alone, jointly for all heads: used to check pose decisions.
    geo_total, geo_assign = _assign(rows, tracks)
    forced = {}
    for i, r in enumerate(results):
        if len(r['pose_owners']) > 1:
            r.update(state='uncertain', reason='head box holds faces of several posed people')
        elif len(r['pose_owners']) == 1:
            b = r['pose_owners'][0]
            if not (b in r['costs'] or _loose_head_ok(r['box'], _box_of(tracked, b))):
                continue
            g = geo_assign[i]
            if g is not None and g != b:
                alt_total, _ = _assign(rows, tracks, forbid=(i, g))
                if alt_total - geo_total >= HEAD_MARGIN:
                    r.update(state='uncertain', reason='pose and head geometry point to different bodies')
                    continue
            r.update(owner=b, state='confirmed', reason='pose face keypoints in head; pose torso in body')
            r['costs'].setdefault(b, 0.0)
            forced[i] = b
    # 2) Remaining heads: joint geometric assignment with pose-confirmed heads fixed.
    rows = [r['costs'] for r in results]
    total, assign = _assign(rows, tracks, forced=forced)
    for i, r in enumerate(results):
        if r['state'] is not None:
            continue
        if not r['costs']:
            r.update(state='unassigned', reason='no body box can carry this head')
            continue
        b = assign[i]
        if b is None:
            r.update(state='uncertain', reason='bodies that could carry this head already carry better-fitting heads')
            continue
        alt_total, _ = _assign(rows, tracks, forced=forced, forbid=(i, b))
        margin = alt_total - total
        r['assignment_margin'] = round(min(margin, 9.99), 3)
        if margin >= HEAD_MARGIN:
            r.update(owner=b, state='confirmed',
                     reason='head on top of one body' if len(r['costs']) == 1 else 'head clearly fits one body best')
        else:
            r.update(state='uncertain', reason='several head/body pairings fit about equally')
    # One body cannot carry two heads: if it happens (duplicate head boxes), none is confirmed.
    per_body = {}
    for r in results:
        if r['state'] == 'confirmed':
            per_body.setdefault(r['owner'], []).append(r)
    for owner, items in per_body.items():
        if len(items) > 1:
            for r in items:
                r.update(owner=None, state='uncertain', reason='several heads were assigned to one body')
    for r in results:
        r['costs'] = {str(k): round(v, 3) for k, v in r['costs'].items()}
    return results


def _box_of(people, track_id):
    return next((p['box'] for p in people if p['track_id'] == track_id), None)


def _loose_head_ok(head_box, body_box):
    """Pose-confirmed heads only need to lie above the body's lower half."""
    if body_box is None:
        return False
    hx, hy = _center(head_box)
    bw, bh = _wh(body_box)
    return (body_box[0] - 0.3 * bw <= hx <= body_box[2] + 0.3 * bw and
            body_box[1] - 0.6 * (head_box[3] - head_box[1]) <= hy <= body_box[1] + 0.6 * bh)


# ---------------------------------------------------------------- hands
def hand_geometry(hand):
    """Box, wrist, palm centre and palm size of a hand given as landmarks or as a box."""
    lms = hand.get('landmarks')
    if lms:
        xs = [p[0] for p in lms]
        ys = [p[1] for p in lms]
        box = [min(xs), min(ys), max(xs), max(ys)]
        palm_ids = [i for i in (0, 5, 9, 13, 17) if i < len(lms)]
        palm = (sum(lms[i][0] for i in palm_ids) / len(palm_ids), sum(lms[i][1] for i in palm_ids) / len(palm_ids))
        size = _dist(lms[5], lms[17]) if len(lms) > 17 else max(_wh(box))
        return box, (lms[0][0], lms[0][1]), palm, max(size, 6.0)
    box = list(hand['box'])
    c = _center(box)
    return box, None, c, max(6.0, 0.5 * max(_wh(box)))


def _wrists_elsewhere(track_id, pose_links, poses, anchor, palm_size):
    """True if a pose linked to this body has both wrists reliably located away from ``anchor``."""
    for link in pose_links:
        if link['track_id'] != track_id:
            continue
        pose = poses[link['index']]
        wrists = [_reliable(pose, 15), _reliable(pose, 16)]
        if any(w is None for w in wrists):
            return False
        return all(_dist(anchor, w) > 2.5 * max(22.0, 1.1 * palm_size) for w in wrists)
    return False


def associate_hands(hands, people, pose_links, poses):
    tracked = [p for p in people if p.get('track_id') is not None]
    link_of = {l['index']: l['track_id'] for l in pose_links}
    results = []
    for index, hand in enumerate(hands):
        box, wrist, palm, palm_size = hand_geometry(hand)
        status = str(hand.get('status', 'VALID')).upper()
        r = {'index': index, 'box': [round(v, 1) for v in box], 'detection_status': status,
             'wrist': None if wrist is None else [round(wrist[0], 1), round(wrist[1], 1)]}
        if status == 'REJECTED':
            r.update(owner=None, state='unassigned', reason='candidate rejected as not a hand', candidates=[])
            results.append(r)
            continue
        # Bodies the hand can physically belong to.
        reach = []
        for p in tracked:
            _, bh = _wh(p['box'])
            d = _box_distance(p['box'], palm)
            if d <= HAND_REACH * bh:
                reach.append((d / bh, p['track_id']))
        reach.sort()
        r['candidates'] = [t for _, t in reach]
        # Bodies whose box actually contains the hand: a hand inside two boxes is in
        # the contact zone (handshake, high five, embrace) where history is unsafe.
        r['inside_tracks'] = [p['track_id'] for p in tracked if _inside(p['box'], palm)]
        # Pose arm evidence: a pose wrist (or hand point) at this hand.
        anchor = wrist or palm
        matches = []
        for link in pose_links:
            pose = poses[link['index']]
            for side, (sh, el, wr, tips) in ARMS.items():
                pw = _reliable(pose, wr)
                if pw is None:
                    continue
                pe = _reliable(pose, el)
                forearm = _dist(pw, pe) if pe else 0.0
                tol = max(22.0, 1.1 * palm_size, 0.40 * forearm)
                # Same wrist-to-wrist rule as the pipeline's own hand validator; pose
                # finger points are too unreliable when two hands meet.
                d = _dist(anchor, pw)
                if d <= tol:
                    matches.append((d / tol, link['index'], link_of[link['index']], side))
        matches.sort()
        r['pose_matches'] = [{'score': round(m[0], 3), 'pose': m[1], 'track_id': m[2], 'side': m[3]} for m in matches]
        if matches:
            m0 = matches[0]
            rival = next((m for m in matches[1:] if m[1] != m0[1]), None)
            if rival is not None and rival[0] < HAND_POSE_RIVAL * m0[0] + 0.15 and rival[2] != m0[2]:
                r.update(owner=None, state='uncertain', reason='wrists of two posed people are at this hand')
                results.append(r)
                continue
            if m0[2] is not None and m0[2] in r['candidates']:
                # Contact zone: the hand also lies inside another person's box (handshake,
                # high five, embrace). One wrist decides only if that other person's
                # wrists have been located somewhere else; a missing pose is no evidence.
                unaccounted = [c for c in r['inside_tracks'] if c != m0[2]
                               and not _wrists_elsewhere(c, pose_links, poses, anchor, palm_size)]
                if unaccounted:
                    r.update(owner=None, state='uncertain', pose_side=m0[3],
                             reason="hand is inside another person's box whose wrists are not located")
                    results.append(r)
                    continue
                r.update(owner=m0[2], state='confirmed', reason=f'pose {m0[3]} wrist at hand; pose torso in body',
                         pose_side=m0[3])
                results.append(r)
                continue
        if not reach:
            r.update(owner=None, state='unassigned', reason='no body within reach')
        elif len(reach) == 1:
            r.update(owner=reach[0][1], state='confirmed', reason='only one body within reach')
        else:
            r.update(owner=None, state='uncertain', reason='several bodies within reach and no decisive pose wrist')
        results.append(r)
    return results


# ---------------------------------------------------------------- continuity
class _PartTracks:
    """Short-term continuity of a part's owner across frames (heads or hands separately)."""

    def __init__(self, kind):
        self.kind = kind
        self.tracks = {}   # id -> {'box', 'owner', 'direct_time', 'last_time'}
        self.next_id = 1

    def _match(self, items, now):
        live = {k: v for k, v in self.tracks.items() if now - v['last_time'] <= CONTINUITY_MAX_AGE}
        pairs = []
        for i, it in enumerate(items):
            for k, tr in live.items():
                if self.kind == 'head':
                    score = _iou(it['box'], tr['box'])
                    ok = score >= CONTINUITY_HEAD_IOU
                else:
                    diag = math.hypot(*_wh(it['box']))
                    d = _dist(_center(it['box']), _center(tr['box']))
                    score = -d
                    ok = d <= CONTINUITY_HAND_GATE * max(diag, 30.0)
                if ok:
                    pairs.append((score, i, k))
        pairs.sort(key=lambda x: -x[0])
        assigned, used = {}, set()
        for score, i, k in pairs:
            if i in assigned or k in used:
                continue
            assigned[i] = k
            used.add(k)
        # A part is "unambiguous" if no other current part is also near the matched track.
        ambiguous = set()
        for i, k in assigned.items():
            rivals = [j for _, j, kk in pairs if kk == k and j != i]
            if rivals:
                ambiguous.add(i)
        return assigned, ambiguous

    def update(self, items, now, present_tracks):
        assigned, ambiguous = self._match(items, now)
        for i, it in enumerate(items):
            k = assigned.get(i)
            if k is None:
                k = self.next_id
                self.next_id += 1
                self.tracks[k] = {'box': it['box'], 'owner': None, 'direct_time': None, 'last_time': now}
            tr = self.tracks[k]
            it['part_track'] = k
            if it['state'] == 'confirmed':
                tr['owner'], tr['direct_time'] = it['owner'], now
            elif (it['state'] == 'uncertain' and tr['owner'] is not None and i not in ambiguous
                  and tr['direct_time'] is not None and now - tr['direct_time'] <= CONTINUITY_MAX_AGE
                  and tr['owner'] in present_tracks and tr['owner'] in it.get('candidates', [])
                  and not it.get('hard_conflict')
                  and not any(t != tr['owner'] for t in it.get('inside_tracks', []))
                  and (self.kind == 'head' or tr['owner'] in it.get('inside_tracks', []))):
                it.update(owner=tr['owner'], state='confirmed', continuity=True,
                          reason=f'kept owner from {now - tr["direct_time"]:.2f}s ago; '
                                 f'current evidence ambiguous ({it["reason"]})')
            tr['box'], tr['last_time'] = it['box'], now
        self.tracks = {k: v for k, v in self.tracks.items() if now - v['last_time'] <= CONTINUITY_MAX_AGE}


# ---------------------------------------------------------------- overlap loss (merged boxes)
def _covered(inner, outer):
    """Share of box `inner` lying inside box `outer`."""
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    w, h = _wh(inner)
    return iw * ih / (w * h)


class _MergeGuard:
    """Remembers tracks that vanished while overlapping another body.

    When two people overlap and the detector keeps only one box, the survivor's box can hold the
    hidden person's head or hands. Parts inside the vanished person's last box are therefore not
    confirmed to the survivor until the hidden person is tracked again (any other body covering that
    box), the survivor moves clear of it, the survivor disappears, or MERGE_MAX_SECONDS pass.
    Nothing here touches tracking or ReID; it only withholds ownership.
    """

    def __init__(self):
        self.previous = {}
        self.events = {}     # survivor track -> {lost track: {'box', 'start', 'clear_since'}}

    def update(self, now, people):
        # Untracked detections carry per-frame pseudo IDs (< 0): never a vanished track, but they can
        # show that a hidden person is visible again.
        current = {p['track_id']: list(p['box']) for p in people
                   if p.get('track_id') is not None and p['track_id'] >= 0}
        every_box = [(p['track_id'], list(p['box'])) for p in people if p.get('track_id') is not None]
        for lost in set(self.previous) - set(current):
            lost_box = self.previous[lost]
            # Nobody needs to be hidden if another distinct visible body - one that does not swallow the
            # vanished box - stands where it was: the vanished box can be that (still tracked) person,
            # e.g. a duplicate box the tracker dropped.
            explained = any(_covered(lost_box, b) < MERGE_SWALLOW_COVER
                            and max(_covered(b, lost_box), _covered(lost_box, b)) >= MERGE_MIN_OVERLAP
                            for t, b in every_box if t != lost)
            if explained:
                continue
            for survivor in set(self.previous) & set(current):
                if survivor == lost:
                    continue
                pair = max(_covered(lost_box, self.previous[survivor]), _covered(self.previous[survivor], lost_box))
                if pair >= MERGE_MIN_OVERLAP:
                    self.events.setdefault(survivor, {})[lost] = {'box': lost_box, 'start': now, 'clear_since': None,
                                                                  'known': set(current)}
        for survivor in list(self.events):
            if survivor not in current:
                del self.events[survivor]
                continue
            for lost, ev in list(self.events[survivor].items()):
                # The hidden person is tracked again: the vanished track returns, or a body that was not
                # there when it vanished (or an untracked detection) appears touching its last box or the
                # survivor - people keep walking, so it rarely reappears exactly where it vanished.
                newcomers = [b for t, b in every_box if t != survivor and (t < 0 or t not in ev['known'])]
                reemerged = lost in current or any(
                    max(_covered(b, ev['box']), _covered(ev['box'], b), _covered(b, current[survivor]))
                    >= MERGE_REEMERGE_TOUCH for b in newcomers)
                if reemerged or now - ev['start'] > MERGE_MAX_SECONDS:
                    del self.events[survivor][lost]
                    continue
                if _covered(ev['box'], current[survivor]) >= MERGE_MIN_OVERLAP:
                    ev['clear_since'] = None
                elif ev['clear_since'] is None:
                    ev['clear_since'] = now
                elif now - ev['clear_since'] >= MERGE_CLEAR_SECONDS:
                    del self.events[survivor][lost]
            if not self.events[survivor]:
                del self.events[survivor]
        self.previous = current
        return {s: [(lost, ev['box']) for lost, ev in evs.items()] for s, evs in self.events.items()}


# ---------------------------------------------------------------- frame association
def display_state(ownership, owner_identity):
    if ownership == 'confirmed':
        if owner_identity is None or owner_identity['identity'] == 'searching':
            return 'unassigned'
        return 'confirmed' if owner_identity['identity'] == 'confirmed' else 'uncertain'
    return ownership


class PersonAssociator:
    """Stateful per stream (only for short-term part continuity); one call per frame."""

    def __init__(self, continuity=True):
        self.continuity = continuity
        self.heads = _PartTracks('head')
        self.hands = _PartTracks('hand')
        self.merge_guard = _MergeGuard()

    def update(self, timestamp, people, heads, hands, poses):
        # Detections the tracker returned without IDs still count as possible owners
        # (so nothing is confirmed to a neighbour by mistake) but can never be shown
        # as an identity. They get negative pseudo track IDs internally.
        people = [dict(p, track_id=-(i + 1), untracked=True) if p.get('track_id') is None else p
                  for i, p in enumerate(people)]
        identity = identity_view(people)
        links = link_poses(people, poses)
        head_results = associate_heads(heads, people, links, poses)
        hand_results = associate_hands(hands, people, links, poses)
        head_conflicts = {'head box holds faces of several posed people',
                          'pose and head geometry point to different bodies',
                          'several heads were assigned to one body'}
        for r in head_results:
            # Contradicting current evidence is never overridden by history.
            r['hard_conflict'] = r['reason'] in head_conflicts
        for r in hand_results:
            r['hard_conflict'] = (r['reason'] == 'wrists of two posed people are at this hand'
                                  or r['detection_status'] == 'REJECTED')
        present = {p['track_id'] for p in people if p.get('track_id') is not None}
        if self.continuity:
            self.heads.update(head_results, timestamp, present)
            self.hands.update(hand_results, timestamp, present)
        # Overlap loss: a body that just swallowed an overlapping, vanished person may hold that
        # person's head or hands. Those parts are uncertain until the hidden person is tracked again.
        merges = self.merge_guard.update(timestamp, people)
        for part in head_results + hand_results:
            owner = part.get('owner')
            if part.get('state') != 'confirmed' or owner not in merges:
                continue
            centre = _center(part['box'])
            is_hand = part in hand_results
            for lost_track, lost_box in merges[owner]:
                # Heads lie within a body box; hands can reach beyond it (and the hidden person keeps
                # moving), so a hand counts within the same reach the association itself allows.
                near = (_box_distance(lost_box, centre) <= HAND_REACH * _wh(lost_box)[1] if is_hand
                        else _inside(lost_box, centre, 0.10))
                if near:
                    part.update(owner=None, state='uncertain', continuity=False, merge_suspect=lost_track,
                                reason=f'body may also hold a hidden person (track {lost_track} vanished into it)')
                    break
        # One body cannot carry two heads, whatever confirmed them (continuity included).
        per_body = {}
        for r in head_results:
            if r['state'] == 'confirmed':
                per_body.setdefault(r['owner'], []).append(r)
        for items in per_body.values():
            if len(items) > 1:
                for r in items:
                    r.update(owner=None, state='uncertain', continuity=False,
                             reason='several heads on one body (possible merged box)')
        for part in head_results + hand_results:
            owner = part.get('owner')
            ident = identity.get(owner) if owner is not None else None
            if owner is not None and owner < 0:
                part['owner_untracked_body'] = True
                owner, ident = None, None
            part['candidates'] = [t if t >= 0 else None for t in part.get('candidates', [])]
            if 'inside_tracks' in part:
                part['inside_tracks'] = [t if t >= 0 else None for t in part['inside_tracks']]
            part['owner_track_id'] = owner
            part['owner_person_id'] = ident['person_id'] if (ident and part['state'] == 'confirmed') else None
            part['ownership_state'] = part.pop('state')
            part['ownership_reason'] = part.pop('reason')
            part.pop('owner', None)
            part.pop('hard_conflict', None)
            part['display_state'] = display_state(part['ownership_state'], ident)
            if (part.get('detection_status') == 'UNCERTAIN' and part['display_state'] == 'confirmed'):
                part['display_state'] = 'uncertain'
                part['display_note'] = 'hand detection not validated by pose/verifier'
            if part['ownership_state'] == 'confirmed' and ident is not None and ident['identity'] != 'confirmed':
                part['display_note'] = f"owner identity {ident['identity']}"
        for i, h in enumerate(heads):
            for key in ('confidence', 'yaw', 'pitch', 'roll'):
                if key in h:
                    head_results[i][key] = h[key]
        for link in links:
            if link['track_id'] is not None and link['track_id'] < 0:
                link['track_id'] = None
                link['reason'] = 'pose belongs to an untracked body'
        persons = []
        for p in people:
            tid = p.get('track_id')
            if tid is not None and tid < 0:
                persons.append({'track_id': None, 'person_id': None, 'reid_state': 'untracked',
                                'identity_state': 'searching', 'duplicate_uid': False, 'box': list(p['box']),
                                'head': None, 'hands': []})
                continue
            ident = identity.get(tid, {'person_id': None, 'reid_state': p.get('identity_state'),
                                       'identity': 'searching', 'duplicate_uid': False})
            own_heads = [h['index'] for h in head_results
                         if h['owner_track_id'] == tid and tid is not None and h['ownership_state'] == 'confirmed']
            own_hands = [h['index'] for h in hand_results
                         if h['owner_track_id'] == tid and tid is not None and h['ownership_state'] == 'confirmed']
            head = head_results[own_heads[0]] if len(own_heads) == 1 else None
            persons.append({'track_id': tid, 'person_id': ident['person_id'], 'reid_state': ident['reid_state'],
                            'identity_state': ident['identity'], 'duplicate_uid': ident['duplicate_uid'],
                            'box': list(p['box']), 'head': own_heads[0] if len(own_heads) == 1 else None,
                            'hands': own_hands,
                            # Convenience copies for behaviour analysis (same data as the part records).
                            'head_box': head['box'] if head else None,
                            'head_pose': ({k: head[k] for k in ('yaw', 'pitch', 'roll') if k in head} or None)
                                         if head else None,
                            'hand_boxes': [hand_results[i]['box'] for i in own_hands]})
        return {'version': VERSION, 'persons': persons, 'heads': head_results, 'hands': hand_results,
                'poses': links}
