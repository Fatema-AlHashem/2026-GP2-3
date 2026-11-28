"""Per-person behavioural state: head attention, hand-ROI interactions, threat levels and alerts.

Every observation is attributed to exactly one SUBJECT:

* ``P<uid>``        a person whose Managed ReID identity is confirmed in this frame
* ``T<track>``      a tracked body whose identity is not confirmed yet (searching / confirming /
                    re-checking). Its observations are held provisionally and handed over to the
                    person as soon as Managed ReID confirms who the track is.
* ``UNATTRIBUTED``  hands whose owner is not confirmed. They are never charged to anybody, but a
                    hand in the ROI is still timed and can still raise the existing alert levels.

Managed ReID and the existing association layer supply identity and ownership. The hand ROI
machine retains its entry, exit and loss debounce. Each new intrusion alarms immediately.
The camera-local ledger keeps cumulative head attention, qualifying appearances and Watch.
"""
import math
import os
from threat_levels import ThreatLedger

UNATTRIBUTED = 'UNATTRIBUTED'
CROSSING_IOU = 0.30          # same overlap rule Managed ReID uses to re-check a mapped track ('overlap')


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

HEAD_VERTICAL_THRESHOLD = math.sin(math.radians(15))     # same as the former |pitch| >= 15 for a frontal head
HEAD_HORIZONTAL_THRESHOLD = math.sin(math.radians(25))   # same as the former |yaw| >= 25
HEAD_AWAY_YAW = 150                                       # same as the former BACKWARD threshold


# ---------------------------------------------------------------- head direction (camera view)
def head_screen_vector(yaw, pitch):
    """DirectMHP's official forward axis in image coordinates (x right, y down) and its depth sign.

    Same vector as DirectMHP's demo drawing and Eyecept's head-ROI geometry: +yaw turns the face
    toward the left of the image, and the vertical component depends on yaw as well as pitch (a head
    turned away from the camera with positive pitch is looking DOWN).
    """
    y, p = math.radians(float(yaw)), math.radians(float(pitch))
    return -math.sin(y), -math.cos(y) * math.sin(p), math.cos(y) * math.cos(p)


def head_direction_label(yaw, pitch):
    """Direction as the camera viewer sees it: LEFT/RIGHT/UP/DOWN of the image, FORWARD = toward the
    camera, AWAY = turned away from the camera. Thresholds equal the former label's (25 deg / 15 deg)."""
    vx, vy, vz = head_screen_vector(yaw, pitch)
    if abs(float(yaw)) >= HEAD_AWAY_YAW:
        horizontal = 'AWAY'
    elif vx <= -HEAD_HORIZONTAL_THRESHOLD:
        horizontal = 'LEFT'
    elif vx >= HEAD_HORIZONTAL_THRESHOLD:
        horizontal = 'RIGHT'
    else:
        horizontal = None
    vertical = None
    if vy <= -HEAD_VERTICAL_THRESHOLD:
        vertical = 'UP'
    elif vy >= HEAD_VERTICAL_THRESHOLD:
        vertical = 'DOWN'
    if horizontal is None:
        if vertical is None:
            return 'FORWARD' if vz >= 0 else 'AWAY'
        return vertical
    return horizontal if vertical is None else f'{horizontal} + {vertical}'


# ---------------------------------------------------------------- hand ROI (one per subject)
class HandRoiInteraction:
    """Keep one contact incident per subject. A new detected entry immediately raises Level 3.

    The existing three-outside-frame exit and loss grace period determine when a new
    incident may begin. The inside timer remains diagnostic.
    """

    def __init__(self, medium_limit, high_limit, lost_grace):
        self.medium_limit, self.high_limit, self.lost_grace = medium_limit, high_limit, lost_grace
        self.state = 'OUTSIDE'
        self.timer = 0.0
        self.last_update = None
        self.exit_streak = 0
        self.inside_streak = 0
        self.interaction_number = 0
        self.timer_status = 'STOPPED'
        self.interaction_start = None
        self.last_seen = None
        self.lost_since = None
        self.alerted_levels = set()
        self.best_frame = None
        self.best_overlap = 0.0
        self.threat = None
        self.inside = False
        self.decision = ''
        self.best_improved = False   # set when this frame is the interaction's best evidence frame

    def _end(self):
        self.state = 'OUTSIDE'
        self.timer = 0.0
        self.timer_status = 'STOPPED'
        self.interaction_start = self.last_seen = self.lost_since = None
        self.alerted_levels.clear()
        self.best_frame = None
        self.best_overlap = 0.0

    def update(self, now, hand_seen, inside, overlap, frame=None):
        """One frame. Returns a list of (threat_level, level) triggers (at most one)."""
        decision = ''
        self.best_improved = False
        dt = max(0.0, now - self.last_update) if self.last_update is not None else 0.0
        self.last_update = now
        if inside:
            self.inside_streak += 1
            self.exit_streak = 0
            if self.state == 'OUTSIDE':
                self.interaction_number += 1
                self.timer = 0.0
                self.alerted_levels.clear()
                self.best_frame = None
                self.best_overlap = 0.0
                self.interaction_start = now
                decision = f'NEW_INTERACTION_{self.interaction_number}'
            elif self.state in ('UNCERTAIN', 'EXIT_CANDIDATE'):
                decision = 'RESUMED_INSIDE'
            else:
                # Add only observed inside-to-inside time; never count a gap.
                self.timer += min(dt, 0.5)
            self.state = 'INSIDE_CONFIRMED'
            self.timer_status = 'RUNNING'
            self.last_seen = now
            self.lost_since = None
            if overlap >= self.best_overlap:
                self.best_overlap = overlap
                self.best_improved = True    # camera.py stores the annotated frame after drawing
                if frame is not None:
                    self.best_frame = frame.copy()
        elif self.state != 'OUTSIDE':
            self.inside_streak = 0
            if hand_seen:
                self.exit_streak += 1
                self.state = 'EXIT_CANDIDATE'
                self.timer_status = 'PAUSED'
                decision = f'EXIT_CANDIDATE_{self.exit_streak}/3'
                if self.exit_streak >= 3:
                    decision = 'EXIT_CONFIRMED'
                    self._end()
                    self.exit_streak = 0
            else:
                self.exit_streak = 0
                if self.lost_since is None:
                    self.lost_since = now
                self.state = 'UNCERTAIN'
                self.timer_status = 'PAUSED'
                decision = 'HAND_MISSING_TIMER_PAUSED'
                # A prolonged absence ends the session, never generates an alert.
                if now - self.lost_since >= self.lost_grace:
                    decision = 'MISSING_TIMEOUT_RESET'
                    self._end()
        else:
            self.inside_streak = 0
            self.timer_status = 'STOPPED'
        triggers = []
        self.threat = None
        self.inside = bool(inside)
        # One immediate alarm per confirmed intrusion, rearmed by the existing exit/loss logic.
        if self.state == 'INSIDE_CONFIRMED' and inside:
            self.threat, level = 'High', 3
            if self.threat not in self.alerted_levels:
                self.alerted_levels.add(self.threat)
                decision = (decision + ';' if decision else '') + self.threat.upper() + '_TRIGGER'
                triggers.append((self.threat, level))
        self.decision = decision
        return triggers

    def absorb(self, other):
        """Hand a provisional subject's interaction over to the confirmed person."""
        if other.state == 'OUTSIDE':
            return
        if self.state == 'OUTSIDE':
            keep_number = self.interaction_number
            self.__dict__.update({k: v for k, v in other.__dict__.items()
                                  if k not in ('medium_limit', 'high_limit', 'lost_grace')})
            self.alerted_levels = set(other.alerted_levels)
            self.interaction_number = keep_number + 1
            return
        self.timer += other.timer
        self.alerted_levels |= other.alerted_levels
        if (other.last_update or 0) >= (self.last_update or 0):
            self.state, self.timer_status = other.state, other.timer_status
            self.last_seen, self.lost_since = other.last_seen, other.lost_since
        if other.best_overlap > self.best_overlap:
            self.best_overlap, self.best_frame = other.best_overlap, other.best_frame

    def summary(self):
        return {'state': self.state, 'timer': round(self.timer, 3), 'timer_status': self.timer_status,
                'interactions': self.interaction_number, 'threat': self.threat, 'inside': self.inside,
                'alerted_levels': sorted(self.alerted_levels), 'decision': self.decision}


# ---------------------------------------------------------------- the per-stream manager
class PersonBehaviour:
    """Per-stream registry of subjects and their head-attention and hand-ROI states."""

    def __init__(self, head_update, medium_limit, high_limit, lost_grace, head_forget_seconds=2.0, ledger=None):
        self.ledger = ledger if ledger is not None else ThreatLedger()
        self.contacts = {}
        self.head_update = head_update          # Eyecept's calibrated ROI-direction state
        self.alarm_enabled = os.getenv('EYECEPT_LEVEL3_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on')
        self.limits = (medium_limit, high_limit, lost_grace)
        self.head_forget_seconds = head_forget_seconds
        self.head = {}          # subject -> roi_debug_update state dict
        self.head_seen = {}     # subject -> last timestamp its body was visible
        self.hands = {}         # subject -> HandRoiInteraction
        self.hand_seen = {}     # subject -> last timestamp
        self.track_subject = {}  # track -> subject in the previous frame
        self.history = {}       # subject -> list of trigger records (behavioural history)
        self.frame_decisions = []  # (subject, decision) for subjects updated in the current frame
        # Behavioral safety only: never alter the tracker or its ReID decisions.
        # A duplicate UID has no reliable owner until independent confirmation;
        # this stream does not expose such an event, so retain the quarantine.
        self.quarantined_person_ids = set()
        self.tainted_provisional_tracks = set()
        self.segment_conflict = {}      # track -> duplicate / quarantined UID seen in the current provisional segment
        self.unattributed_provisional_history = {}
        self.suspended_subjects = set()
        # A suspended UID's elapsed timers must not include time during which
        # ReID explicitly says its identity is unresolved.
        self._head_suspended_since = {}
        self._hand_suspended_since = {}

    # -------------------------------------------------- subjects
    @staticmethod
    def subject_of(person):
        """Subject key for one association person record (identity from Managed ReID)."""
        if person.get('track_id') is None:
            return None
        if person.get('identity_state') == 'confirmed' and person.get('person_id') is not None:
            return f"P{person['person_id']}"
        return f"T{person['track_id']}"

    @staticmethod
    def label(subject):
        if subject == UNATTRIBUTED:
            return 'Unattributed (owner not confirmed)'
        if subject.startswith('UNATTRIBUTED_HAND_'):
            return f"Unattributed hand {subject[len('UNATTRIBUTED_HAND_'):]}"
        if subject.startswith('P'):
            return f'Person {subject[1:]}'
        return f'Unconfirmed track {subject[1:]}'

    def reset(self):
        self.ledger.clear()
        self.segment_conflict.clear()
        self.contacts.clear()
        self.history.clear()
        self.head.clear()
        self.head_seen.clear()
        self.hands.clear()
        self.hand_seen.clear()
        self.track_subject.clear()
        self.suspended_subjects.clear()
        self._head_suspended_since.clear()
        self._hand_suspended_since.clear()

    def resolve(self, persons, now):
        """Map visible tracks to subjects; hand provisional state over when an identity is confirmed.

        Returns (subjects by track, set of suspended person subjects). A person whose identity Managed
        ReID is re-checking is SUSPENDED: their own state neither advances nor times out until ReID
        decides, while the track's observations are held provisionally under ``T<track>``.

        F1 (2026-11-25): provisional history is attributed by identity evidence, never by track number:
        * an untainted track (searching -> confirmed) transfers exactly as before;
        * a tainted track (was tentative / weak-match / under re-check) transfers only once Managed ReID's
          watch-transfer proof exists for that UID; until then its history waits in the ledger's pending pool;
        * conflicting candidate UIDs, a duplicate / quarantined UID, or an overlap with another body (crossing)
          keep the affected segment pending and uncredited. Nothing is deleted because ownership is uncertain.
        """
        by_track, suspended = {}, set()
        ledger = self.ledger
        events = ledger.events
        # Defensive detection also handles callers that have not already
        # downgraded duplicate claims in the association layer.
        claims = {}
        for p in persons:
            uid, tid = p.get('person_id'), p.get('track_id')
            if uid is not None and tid is not None and (p.get('identity_state') == 'confirmed'
                                                        or p.get('duplicate_uid')):
                claims.setdefault(uid, set()).add(tid)
            if uid is not None and p.get('duplicate_uid'):
                self.quarantined_person_ids.add(uid)
        self.quarantined_person_ids.update(uid for uid, tracks in claims.items() if len(tracks) > 1)
        suspended.update(f'P{uid}' for uid in self.quarantined_person_ids)
        boxes = {p['track_id']: p['box'] for p in persons if p.get('track_id') is not None and p.get('box')}
        for p in persons:
            tid = p.get('track_id')
            uid = p.get('person_id')
            if tid is None:
                continue
            quarantined = uid is not None and uid in self.quarantined_person_ids
            if quarantined or p.get('under_review') or (uid is not None and p.get('identity_state') == 'tentative') or (uid is not None and not p.get('behaviour_match_verified', True)):
                self.tainted_provisional_tracks.add(tid)
            # Keep disputed UIDs isolated by track, even after a competing
            # track disappears; a disappearance does not prove identity.
            subject = f'T{tid}' if quarantined or not p.get('behaviour_match_verified', True) else self.subject_of(p)
            if subject is None:
                continue
            by_track[tid] = subject
            p['behaviour_identity_quarantined'] = quarantined
            if subject.startswith('T') and p.get('person_id') is not None and p.get('under_review'):
                suspended.add(f"P{p['person_id']}")
            provisional = f'T{tid}'
            if uid is not None and p.get('watch_transfer_verified'):
                ledger.verified.setdefault(provisional, set()).add(uid)
            conflict = self.segment_conflict.setdefault(tid, False)
            if subject.startswith('T'):
                if tid in boxes and any(_box_iou(boxes[tid], box) > CROSSING_IOU for other, box in boxes.items()
                                        if other != tid):
                    # Before a crossing this track may have followed somebody else: keep that part pending.
                    if provisional in ledger.records:
                        ledger.seal(provisional, 'crossing')
                    self.head.pop(provisional, None)
                    self.segment_conflict[tid] = conflict = False
                if uid is not None:
                    counts = ledger.candidates.setdefault(provisional, {})
                    counts[uid] = counts.get(uid, 0) + 1
                if quarantined or p.get('duplicate_uid'):
                    self.segment_conflict[tid] = conflict = True
            previous = self.track_subject.get(tid)
            if subject.startswith('P') and (previous == provisional or provisional in self.head
                                            or provisional in self.hands or provisional in ledger.records):
                target = int(subject[1:])
                others = set(ledger.candidates.get(provisional, {})) - {target}
                if conflict or others:
                    ledger.merge(provisional, subject, transfer=False,
                                 reason='duplicate_uid' if conflict else f'conflicting_candidates {sorted(others)}')
                    self._discard_provisional(provisional)
                elif (tid not in self.tainted_provisional_tracks or p.get('watch_transfer_verified')
                      or target in ledger.verified.get(provisional, ())):
                    # Untainted: exactly the former transfer. Tainted: only with the watch-transfer proof.
                    evidence = ('untainted_track' if tid not in self.tainted_provisional_tracks
                                else 'watch_transfer_verified')
                    self._merge(provisional, subject, evidence=evidence)
                else:
                    # Confirmed, but ownership of the provisional part is not proven yet: keep it pending.
                    ledger.merge(provisional, subject, transfer=False, reason='awaiting_verification',
                                 track=tid, uid=target)
                    self._continue_state(provisional, subject)
                self.segment_conflict.pop(tid, None)
                self.tainted_provisional_tracks.discard(tid)
            if subject.startswith('P'):
                ledger.attribute_pending(subject, track=tid, verified=bool(p.get('watch_transfer_verified')))
        if events is not None:
            for p in persons:
                tid = p.get('track_id')
                if tid is None or tid not in by_track:
                    continue
                before, after = self.track_subject.get(tid), by_track[tid]
                if before is None or before == after:
                    continue
                if after.startswith('P') and before.startswith('T'):
                    events.emit('identity_verified', after, track=tid, from_subject=before,
                                identity_state=p.get('identity_state'),
                                watch_transfer_verified=bool(p.get('watch_transfer_verified')))
                elif after.startswith('T'):
                    events.emit('identity_uncertain', after, track=tid, from_subject=before, person_candidate=p.get('person_id'),
                                reason='quarantined' if p.get('behaviour_identity_quarantined') else
                                'under_review' if p.get('under_review') else
                                'weak_match_unverified' if not p.get('behaviour_match_verified', True) else
                                p.get('identity_state'))
                else:
                    events.emit('identity_changed', after, track=tid, from_subject=before)
            events.track_of = {subject: tid for tid, subject in by_track.items()}
        self.track_subject = dict(by_track)
        self.suspended_subjects = set(suspended)
        return by_track, suspended

    def _discard_provisional(self, subject):
        """Keep uncertain-period events separate from a subsequently confirmed UID."""
        self.head.pop(subject, None)
        self.head_seen.pop(subject, None)
        self.hands.pop(subject, None)
        self.hand_seen.pop(subject, None)
        records = self.history.pop(subject, [])
        if records:
            self.unattributed_provisional_history.setdefault(subject, []).extend(records)

    def _continue_state(self, source, target):
        """Same body, same UID, ownership of the provisional history not proven yet: keep the head and hand
        state machines continuous (they hold no attributable history) but leave trigger history unattributed."""
        records = self.history.pop(source, [])
        if records:
            self.unattributed_provisional_history.setdefault(source, []).extend(records)
        self._merge(source, target)

    def _merge(self, source, target, evidence='untainted_track'):
        self.ledger.merge(source, target, evidence=evidence)
        target_hand = self.hands.get(target)
        target_head = self.head.get(target)
        source_head = self.head.get(source)
        overlapping = ((target_hand is not None and target_hand.state != 'OUTSIDE'
                        and source in self.hands and self.hands[source].state != 'OUTSIDE')
                       or (target_head is not None and source_head is not None
                           and target_head.get('mode') not in (None, 'SESSION ENDED', 'NO ROI', 'NOT FACING')
                           and source_head.get('mode') not in (None, 'SESSION ENDED', 'NO ROI', 'NOT FACING')))
        if source in self.head:
            src = self.head.pop(source)
            dst = self.head.get(target)
            if dst is None or dst.get('mode') in (None, 'SESSION ENDED', 'NO ROI') or (
                    dst.get('total', 0.0) == 0.0 and dst.get('mode') == 'NOT FACING'):
                src['track'] = target
                self.head[target] = src
            # If the UID already has an active head state, time intervals may
            # overlap. Retain that state rather than adding provisional time.
            self.head_seen[target] = max(self.head_seen.get(target, now_or(src)), self.head_seen.pop(source, 0))
        if source in self.hands:
            src = self.hands.pop(source)
            dst = self.hands.setdefault(target, HandRoiInteraction(*self.limits))
            # Do not sum potentially overlapping interactions or escalate a
            # person based on a second provisional interaction.
            if dst.state == 'OUTSIDE':
                dst.absorb(src)
            self.hand_seen[target] = max(self.hand_seen.get(target, 0), self.hand_seen.pop(source, 0))
        records = self.history.pop(source, [])
        if overlapping:
            self.unattributed_provisional_history.setdefault(source, []).extend(records)
        else:
            for record in records:
                self.history.setdefault(target, []).append(dict(record, provisional_subject=source))

    # -------------------------------------------------- head attention
    def update_heads(self, now, fresh, roi, visible, owned_heads, suspended):
        """Run the existing head-attention state machine once per subject.

        visible: subjects whose body is visible now. owned_heads: subject -> selected head dict. The caller resolves confirmed owners and optional unique candidates.
        """
        for subject in set(visible) | set(self.head):
            if subject in suspended:
                state = self.head.get(subject, {})
                last = state.get('last')
                self._head_suspended_since.setdefault(subject, last if last is not None else now)
                continue
            head = owned_heads.get(subject) if subject in visible else None
            state = self.head.setdefault(subject, {})
            suspended_since = self._head_suspended_since.pop(subject, None)
            if suspended_since is not None:
                paused_for = max(0.0, now - suspended_since)
                for key in ('lost', 'away'):
                    if state.get(key) is not None:
                        state[key] += paused_for
                # The first fresh result after a suspension resumes the state
                # without crediting the unobserved interval as attention.
                state['last'] = None
                if state.get('mode') == 'ATTENDING':
                    state['mode'] = 'LOST / PAUSED'
            state['max_gap'] = self.ledger.max_gap / 1e6
            mode_before = state.get('mode')
            self.head_update(state, now, fresh, head, roi, subject if head is not None else None)
            if (self.ledger.events is not None and mode_before in ('ATTENDING', 'LOST / PAUSED')
                    and state.get('mode') == 'SESSION ENDED'):
                # Only the current-interval display resets; cumulative attention in the ledger is unaffected.
                self.ledger.events.emit('head_interval_reset', subject,
                                        reason='head_lost' if state.get('lost') is not None else 'looked_away')
            if subject in visible:
                self.head_seen[subject] = now
        for subject in list(self.head):
            if subject in suspended or subject in visible:
                continue
            if now - self.head_seen.get(subject, now) > self.head_forget_seconds:
                self.head.pop(subject, None)
                self.head_seen.pop(subject, None)

    # -------------------------------------------------- hand ROI
    def resume_hands(self, machines, contacts):
        for subject, machine in machines.items():
            if machine.state != 'OUTSIDE' and (subject.startswith('P') or subject == UNATTRIBUTED):
                machine.last_update = machine.lost_since = None
                self.hands[subject] = machine
        # Re-anchor the old contact positions on the first captured frame after a pause.
        self.contacts.update({s: (None, boxes) for s, (_, boxes) in contacts.items()})

    def update_hands(self, now, roi, hands_by_subject, suspended, frame=None):
        """hands_by_subject: subject -> list of (inside, overlap) for that subject's valid hands.

        Returns [(subject, threat_level, level, machine)] for new triggers this frame.
        """
        self.frame_decisions = []
        if roi is None or not self.alarm_enabled:
            for subject in self.hands:
                self.ledger.mark_alarm(subject, False)
            self.contacts.clear()
            self.hands.clear()
            self.hand_seen.clear()
            self._hand_suspended_since.clear()
            return []
        triggers = []
        inside_subjects = {who for who, observations in hands_by_subject.items() if any(o[0] for o in observations)}
        for who, (seen, boxes) in list(self.contacts.items()):
            if seen is None:
                self.contacts[who] = (now, boxes)
            elif now-seen > self.limits[2] and who not in self.hands:
                self.contacts.pop(who)
        recent = dict(self.contacts)
        for subject, hands in hands_by_subject.items():
            if subject not in self.hands and subject in inside_subjects:
                self.hands[subject] = HandRoiInteraction(*self.limits)
        for subject, machine in list(self.hands.items()):
            if subject in suspended:
                last = machine.last_update
                self._hand_suspended_since.setdefault(subject, last if last is not None else now)
                continue
            suspended_since = self._hand_suspended_since.pop(subject, None)
            if suspended_since is not None:
                if machine.lost_since is not None:
                    machine.lost_since += max(0.0, now - suspended_since)
                # A first observation after re-confirmation must not count the
                # unobserved suspension interval as hand-in-ROI time.
                machine.last_update = now
            hands = hands_by_subject.get(subject, [])
            inside = subject in inside_subjects
            boxes = [v[2] for v in hands if v[0] and len(v) > 2]
            overlap = max((v[1] for v in hands if v[0]), default=0.0)
            for threat, level in machine.update(now, bool(hands), inside, overlap, frame):
                # An ownership change on the same spatial contact is still one incident.
                continued = any(old != subject and old not in inside_subjects and
                                (not old.startswith('P') or not subject.startswith('P')) and
                                now - seen <= machine.lost_grace and
                                any(touching(a, b) for a in boxes for b in old_boxes)
                                for old, (seen, old_boxes) in recent.items())
                if not continued:
                    triggers.append((subject, threat, level, machine))
            if inside:
                self.contacts[subject] = (now, boxes)
                self.ledger.mark_alarm(subject)
            elif machine.state == 'OUTSIDE':
                self.ledger.mark_alarm(subject, False)
                self.contacts.pop(subject, None)
            if machine.decision:
                self.frame_decisions.append((subject, machine.decision))
            if hands:
                self.hand_seen[subject] = now
            # Forget a subject's finished interaction record only when it is idle and long unseen.
            if (machine.state == 'OUTSIDE'
                    and (subject.startswith('T') or subject.startswith('UNATTRIBUTED_HAND_'))
                    and now - self.hand_seen.get(subject, now) > machine.lost_grace):
                self.hands.pop(subject, None)
        return self.record_triggers(now, triggers)

    def risk(self):
        """Highest current threat among subjects with a confirmed hand inside the ROI this frame."""
        return max((m.threat for subject, m in self.hands.items()
                    if subject not in self.suspended_subjects and m.inside and m.state == 'INSIDE_CONFIRMED'),
                   key=lambda t: THREAT_ORDER.get(t, 0), default=None)

    def record_triggers(self, now, triggers):
        for subject, threat, level, machine in triggers:
            self.history.setdefault(subject, []).append(
                {'time': now, 'threat_level': threat, 'level': level,
                 'interaction': machine.interaction_number, 'duration': round(machine.timer, 3)})
        return triggers

    # -------------------------------------------------- reporting
    def head_summary(self, subject):
        s = self.head.get(subject)
        if not s:
            return None
        return {'mode': s.get('mode'), 'total': round(float(s.get('total', 0.0)), 3),
                'angle_to_roi': None if s.get('angles') is None else round(float(s['angles']), 1)}

    def hand_summary(self, subject):
        m = self.hands.get(subject)
        return m.summary() if m else None


def touching(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def now_or(state):
    return state.get('last') or 0.0


# ---------------------------------------------------------------- helpers used by camera.py
THREAT_ORDER = {None: 0, 'Low': 1, 'Medium': 2, 'High': 3}


def hand_box_roi_overlap(box, roi):
    """Share of a hand box inside the ROI (identical to camera.py's box-mode criterion)."""
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = roi
    overlap = max(0, min(x2, rx2) - max(x1, rx1)) * max(0, min(y2, ry2) - max(y1, ry1))
    return overlap / max(1, (x2 - x1) * (y2 - y1))


def roi_subject_for_hand(assoc_hand, subjects_by_track):
    """Use the visible confirmed owner, or the shared unattributed intrusion state.

    Changes in association during one continuous contact must not send a second alert.
    """
    owner = assoc_hand.get('owner_track_id') if assoc_hand.get('ownership_state') == 'confirmed' else None
    if owner is None:
        return UNATTRIBUTED
    return subjects_by_track.get(owner) or UNATTRIBUTED


def hand_association_fields(association, index, subjects_by_track):
    """Per-hand owner fields for the frame metadata, from the association record."""
    hands = (association or {}).get('hands', [])
    if index is None or index >= len(hands):
        return {'associated_track_id': None, 'associated_person_id': None, 'associated_identity_state': None,
                'association_candidates': 0, 'association_state': 'unassigned', 'subject': UNATTRIBUTED}
    hand = hands[index]
    owner = hand['owner_track_id'] if hand['ownership_state'] == 'confirmed' else None
    identity = next((p['identity_state'] for p in association['persons'] if p['track_id'] == owner), None)
    return {'associated_track_id': owner, 'associated_person_id': hand['owner_person_id'],
            'associated_identity_state': identity, 'association_candidates': len(hand.get('candidates') or []),
            'association_state': hand['ownership_state'], 'association_display': hand['display_state'],
            'association_reason': hand['ownership_reason'],
            'subject': (subjects_by_track.get(owner, UNATTRIBUTED) if owner is not None
                        else hand.get('unattributed_subject', UNATTRIBUTED))}


def build_persons_state(association, subjects_by_track, behaviour):
    """Everything Eyecept knows about each visible person this frame (metadata + website panel)."""
    persons = []
    for p in (association or {}).get('persons', []):
        tid = p.get('track_id')
        if tid is None:
            continue
        subject = subjects_by_track.get(tid)
        head = next((h for h in association['heads']
                     if h['owner_track_id'] == tid and h['ownership_state'] == 'confirmed'), None)
        hands = [h for h in association['hands'] if h['owner_track_id'] == tid and h['ownership_state'] == 'confirmed']
        hand_roi = behaviour.hand_summary(subject) if subject else None
        color = p.get('color_bgr') or [190, 190, 190]
        # F2 display only (never used by any level): a provisional body shows its own provisional attention, and
        # the candidate person's CONFIRMED totals are reported separately as kept, never as this body's history.
        uid = p.get('person_id')
        ledger = behaviour.ledger
        provisional = bool(subject) and subject.startswith('T')
        confirmed_person = None
        if provisional and uid is not None and f'P{uid}' in ledger.records:
            kept = ledger.summary(f'P{uid}')
            confirmed_person = {'person_id': uid, 'attention_seconds': kept['attention_seconds'],
                                'occurrences': kept['occurrences'], 'level_label': kept['level_label']}
        display = {'provisional': provisional,
                   'provisional_seconds': ledger.summary(subject)['attention_seconds'] if provisional else 0.0,
                   'confirmed_person': confirmed_person,
                   'pending_seconds': ledger.pending_seconds(uid) if uid is not None and hasattr(ledger, 'pending_seconds') else 0.0}
        persons.append({
            'subject': subject, 'label': PersonBehaviour.label(subject) if subject else None,
            'track_id': tid, 'person_id': p.get('person_id'), 'identity_state': p.get('identity_state'),
            'reid_state': p.get('reid_state'), 'under_review': bool(p.get('under_review')),
            'behaviour_identity_quarantined': bool(p.get('behaviour_identity_quarantined')),
            'color_bgr': color, 'color': '#%02x%02x%02x' % (color[2], color[1], color[0]),
            'head': None if head is None else {
                'ownership': head['ownership_state'], 'display': head['display_state'],
                'direction': (head.get('display_direction') if head.get('display_direction') is not None
                              else head_direction_label(head['yaw'], head['pitch']) if 'yaw' in head else None),
                'yaw': head.get('yaw'), 'pitch': head.get('pitch'), 'roll': head.get('roll'), 'box': head['box']},
            'head_roi': behaviour.head_summary(subject) if subject else None,
            'hands': [{'box': h['box'], 'display': h['display_state']} for h in hands],
            **behaviour.ledger.summary(subject),
            **display,
            'hand_roi': hand_roi,
            'threat': hand_roi['threat'] if hand_roi else None,
            'history': behaviour.history.get(subject, [])[-5:] if subject else []})
    return persons
