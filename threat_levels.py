"""Camera-local attention and qualifying appearances. Only a confirmed Managed UID can share Watch."""
from dataclasses import dataclass, field
import json
import math

LEVEL_NAMES = ('Normal', 'LEVEL 1 - WATCH', 'LEVEL 2 - NOTIFY', 'LEVEL 3 - ALARM')
WATCH_US = 50_000_000
NOTIFY_US = 91_000_000
WATCH_OCCURRENCES = 3
REPLAY_NOTICE_SECONDS = 4.0
WATCH_MATCH_SIMILARITY = 0.80
WATCH_CONFIRMATIONS = 2


@dataclass(frozen=True)
class DepartureRule:
    # F3 (2026-11-25): default = 2 consecutive fresh processed frames (best compromise measured at ~0.75-0.9 s per
    # processed frame). Both modes stay available and configurable; re-evaluate after GPU timing changes the speed.
    mode: str = 'frames'
    value: float | int | None = None

    def __post_init__(self):
        if self.mode not in ('time', 'frames'):
            raise ValueError('Departure mode must be time or frames')
        value = self.value if self.value is not None else (2 if self.mode == 'frames' else 3.0)
        try:
            number = float(value) if not isinstance(value, bool) else math.nan
        except (TypeError, ValueError, OverflowError):
            number = math.nan
        if self.mode == 'frames':
            if not math.isfinite(number) or not number.is_integer() or number < 1:
                raise ValueError('Departure frames must be a positive whole number')
            number = int(number)
        elif not math.isfinite(number * 1_000_000) or number < 0.000001:
            raise ValueError('Departure seconds must be a positive number of at least 0.000001')
        object.__setattr__(self, 'value', number)

    @classmethod
    def from_settings(cls, settings):
        return cls(settings.get('departure_mode', 'frames'), settings.get('departure_value'))

    def settings(self):
        return {'departure_mode': self.mode, 'departure_value': self.value}


class BehaviourEvents:
    """Compact JSONL log of behavioural state transitions (F4). Never one line per frame.

    Every line holds the event name, source timestamp (s), source frame index, processed frame number, camera,
    subject, track and person when known, and the values involved. Lines are buffered and appended every 20
    events and on close. A write error never interrupts monitoring. No image data is ever written.
    """
    FLUSH_EVERY = 20

    def __init__(self, path=None, camera_id=None, memory=None):
        self.path, self.camera_id, self.memory = path, camera_id, memory
        self.ts = self.source_frame = self.processed = None
        self.track_of = {}
        self.buffer = []
        self.count = 0

    def at(self, timestamp, source_frame=None, processed=None):
        self.ts, self.source_frame, self.processed = timestamp, source_frame, processed

    def emit(self, event, subject=None, **values):
        record = {'event': event, 'ts': None if self.ts is None else round(float(self.ts), 3),
                  'frame': self.source_frame, 'processed': self.processed, 'camera': self.camera_id}
        if subject is not None:
            record['subject'] = subject
            if subject.startswith('P'):
                record['person_id'] = int(subject[1:])
            elif subject.startswith('T'):
                record['track_id'] = int(subject[1:])
            if self.track_of.get(subject) is not None:
                record['track_id'] = self.track_of[subject]
        for key, value in values.items():
            record[key] = round(value, 3) if isinstance(value, float) else value
        self.count += 1
        if self.memory is not None:
            self.memory.append(record)
        if self.path:
            self.buffer.append(json.dumps(record, separators=(',', ':'), default=str))
            if len(self.buffer) >= self.FLUSH_EVERY:
                self.flush()

    def flush(self):
        if self.path and self.buffer:
            try:
                with open(self.path, 'a', encoding='utf-8') as handle:
                    handle.write('\n'.join(self.buffer) + '\n')
            except OSError:
                pass
            self.buffer = []

    def close(self):
        self.flush()


def eligible_head_track(head, by_track, allow_uncertain):
    owner = head.get('owner_track_id')
    if head.get('ownership_state') == 'confirmed':
        return owner if owner in by_track else None
    if not allow_uncertain or head.get('ownership_state') != 'uncertain' or head.get('merge_suspect') is not None:
        return None
    candidates = head.get('candidates') or []
    if len(candidates) == 1 and candidates[0] in by_track:
        return candidates[0]
    return None


def attention_heads(pairs, by_track, allow_uncertain):
    """Prefer one confirmed head, then a single unambiguous candidate. Preserve association display fields."""
    choices = {}
    for head, raw in pairs:
        track = eligible_head_track(head, by_track, allow_uncertain)
        if track is not None:
            choices.setdefault(track, []).append((head, raw))
    selected = {}
    for track, options in choices.items():
        confirmed = [item for item in options if item[0]['ownership_state'] == 'confirmed']
        usable = confirmed or options
        if len(usable) == 1:
            head, raw = usable[0]
            head['attention_candidate_track_id'] = track
            head['attention_association'] = head['ownership_state']
            selected[track] = (raw, head['ownership_state'] == 'uncertain')
    return selected


@dataclass
class AttentionRecord:
    total_us: int = 0
    uncertain_us: int = 0
    occurrences: int = 0
    qualified_here: bool = False
    local_watch: bool = False
    notified: bool = False
    alarm: bool = False
    first_frame: int = -1
    last_frame: int = -1
    last_attention: int = -1
    last_uncertain: bool = False
    # Absence starts in source microseconds or processed frames, depending on the rule.
    absent_since: int = -1
    departure_frame: int = -1
    unverified_return_frame: int = -1
    # Verified absences of a confirmed person, [first absent frame, return frame or None] (DAE attribution of
    # visits made under an unconfirmed track), and the (absence, departure) pairs already credited.
    absent_frame: int = -1
    absences: list = field(default_factory=list)
    credited_absences: set = field(default_factory=set)

    def end_departure(self, returned_at):
        if 0 <= self.departure_frame <= returned_at or self.unverified_return_frame == returned_at:
            self.qualified_here = False
            if self.departure_frame >= 0 and self.absences and self.absences[-1][1] is None:
                self.absences[-1][1] = returned_at
        self.absent_since = self.departure_frame = self.unverified_return_frame = -1


def _intervals_overlap(first, second):
    return any(a0 <= b1 and b0 <= a1 for a0, a1 in first for b0, b1 in second)


class ThreatLedger:
    """Camera-local attention / occurrence ledger keyed by behaviour subject (P<uid> confirmed, T<track> provisional).

    F1 (2026-11-25): provisional history is never deleted because ownership is uncertain. A provisional record that
    cannot be credited yet is SEALED into a bounded pending pool with its reason, the ReID candidate UIDs proposed
    for its track and its visit intervals. Pending history never counts toward any level. It is credited to P<uid>
    only on identity evidence (Managed ReID's watch-transfer proof, never a track number) and only when its frames do
    not overlap the person's own visits. Retention: at most PENDING_MAX_ITEMS segments per stream, each kept for
    PENDING_MAX_AGE_S source seconds after it was sealed; the oldest are expired first (logged).
    """
    PENDING_MAX_ITEMS = 32
    PENDING_MAX_AGE_S = 600.0

    def __init__(self, max_gap=0.5, managed_session=None, *, departure_rule=DepartureRule()):
        self.max_gap = round(max_gap * 1_000_000)
        self.session = managed_session
        self.remote_verified = None
        self.records = {}
        self.previous_frame = None
        self.frame_number = 0
        # Frame-based departure counts only fresh observations: a repeated / non-increasing source timestamp
        # is processed but never advances the consecutive-absence count.
        self.fresh_number = 0
        self.transitions = []
        self.departure_rule = departure_rule
        self.events = None          # BehaviourEvents (F4); None disables logging
        self.pending = []           # sealed provisional segments (F1)
        self.visits = {}            # subject -> [[first, last], ...] processed-frame intervals
        self.candidates = {}        # provisional subject -> {uid: frames on which ReID proposed it}
        self.verified = {}          # provisional subject -> UIDs the track carried the watch-transfer proof for

    def _emit(self, event, subject=None, **values):
        if self.events is not None:
            self.events.emit(event, subject, **values)

    # ------------------------------------------------------------------ pending history (F1)
    def seal(self, subject, reason, **extra):
        """Move a provisional record into the pending pool (nothing is credited or deleted)."""
        row = self.records.pop(subject, None)
        # A departed provisional visit is kept even without attention: it may be a separate appearance of a person
        # that identity evidence (watch-transfer proof) can later attribute.
        if row is not None and (row.total_us or row.occurrences or row.uncertain_us
                                or (reason == 'departed' and self.visits.get(subject))):
            item = {'subject': subject, 'row': row, 'reason': reason, 'sealed_us': self.previous_frame or 0,
                    'sealed_frame': self.frame_number,
                    'candidates': dict(self.candidates.get(subject, {})),
                    'verified': set(self.verified.get(subject, ())),
                    'visits': [list(v) for v in self.visits.get(subject, [])], **extra}
            self.pending.append(item)
            self._emit('pending_created', subject, reason=reason, attention_s=row.total_us / 1e6,
                       occurrences=row.occurrences, candidates=item['candidates'],
                       verified=sorted(item['verified']), uid=extra.get('uid'))
            self._retain()
        self.visits.pop(subject, None)
        self.candidates.pop(subject, None)
        return row

    def _retain(self):
        now = self.previous_frame or 0
        limit = round(self.PENDING_MAX_AGE_S * 1_000_000)
        keep = []
        for item in self.pending:
            if now - item['sealed_us'] > limit:
                self._emit('pending_expired', item['subject'], reason='retention_age',
                           attention_s=item['row'].total_us / 1e6, occurrences=item['row'].occurrences)
            else:
                keep.append(item)
        while len(keep) > self.PENDING_MAX_ITEMS:
            # Appearance-only segments (no attention) are far more numerous since DAE counts appearances; drop
            # the oldest of those first so that pending attention is not pushed out by them.
            index = next((i for i, it in enumerate(keep) if not (it['row'].total_us or it['row'].uncertain_us)), 0)
            item = keep.pop(index)
            self._emit('pending_expired', item['subject'], reason='retention_count',
                       attention_s=item['row'].total_us / 1e6, occurrences=item['row'].occurrences)
        self.pending = keep

    def attribute_pending(self, target, track=None, verified=False):
        """Credit pending segments whose ownership is now proven; everything else stays pending."""
        row = self.records.get(target)
        if row is None or not self.pending:
            return
        uid = int(target[1:])
        keep = []
        for item in self.pending:
            cands, mine = item['candidates'], self.visits.get(target, [])
            departed_ok = (item['reason'] == 'departed' and set(cands) == {uid} and uid in item['verified']
                           and not _intervals_overlap(item['visits'], mine))
            awaiting_ok = (item['reason'] == 'awaiting_verification' and verified and item.get('track') == track
                           and item.get('uid') == uid and set(cands) <= {uid}
                           and not _intervals_overlap(item['visits'], mine))
            if not (departed_ok or awaiting_ok):
                keep.append(item)
                continue
            r = item['row']
            row.total_us += r.total_us
            row.uncertain_us += r.uncertain_us
            appearance = 0
            if departed_ok:
                # A departed unconfirmed visit is a separate appearance only if it began while this person was in
                # a verified absence (otherwise it was part of an appearance already counted); one appearance per
                # departure event that ended it.
                start = min((v[0] for v in item['visits']), default=None)
                gap = next((k for k, (a, b) in enumerate(row.absences)
                            if start is not None and a <= start and (b is None or start < b)), None)
                key = (gap, item.get('sealed_frame'))
                if gap is not None and key not in row.credited_absences:
                    row.credited_absences.add(key)
                    appearance = 1
                    row.occurrences += 1
            elif r.occurrences:
                # same appearance as the confirmed part: never count it twice
                row.occurrences += 0 if row.qualified_here else r.occurrences
                row.qualified_here = True
            row.alarm |= r.alarm
            self.visits[target] = sorted(mine + item['visits'])
            self._emit('pending_recovered', target, source=item['subject'], reason=item['reason'],
                       evidence='watch_transfer_verified', recovered_attention_s=r.total_us / 1e6,
                       recovered_occurrences=appearance if departed_ok else r.occurrences,
                       attention_s=row.total_us / 1e6,
                       occurrences=row.occurrences)
        self.pending = keep

    def pending_seconds(self, uid):
        """Attention waiting for proof that it belongs to this UID (never counted toward a level)."""
        return sum(i['row'].total_us for i in self.pending
                   if set(i['candidates']) == {uid} or i.get('uid') == uid) / 1e6

    # ------------------------------------------------------------------ stream lifecycle
    def disconnect(self, *, departure_rule=None):
        """Keep verified totals and visit flags across a live pause without bridging unseen time."""
        self.previous_frame = None
        for key in [k for k in self.records if not k.startswith('P')]:
            self.seal(key, 'stream_paused')
        for row in self.records.values():
            row.last_attention = row.absent_since = row.unverified_return_frame = -1
            if departure_rule is not None and departure_rule != self.departure_rule:
                row.departure_frame = -1
                if row.absences and row.absences[-1][1] is None:
                    row.absences[-1][1] = self.frame_number
        if departure_rule is not None:
            self.departure_rule = departure_rule
        self._emit('stream_disconnect', departure_rule=[self.departure_rule.mode, self.departure_rule.value],
                   pending_segments=len(self.pending))

    def clear(self):
        self.records.clear()
        self.pending.clear()
        self.visits.clear()
        self.candidates.clear()
        self.verified.clear()

    def merge(self, source, target, *, transfer=True, reason='not_transferable', **extra):
        """Hand a provisional record to a person. Without transfer it is kept pending, never discarded."""
        provisional = self.records.get(source)
        if provisional is None:
            return
        row = self.records.get(target)
        concurrent = row is not None and row.last_frame >= provisional.first_frame
        if not transfer or concurrent:
            if row is not None and not concurrent:
                # ReID can confirm a match several frames after the track actually returned.
                row.end_departure(provisional.first_frame)
            why = reason if not transfer else 'seen_concurrently_with_person'
            self._emit('attribution_rejected', source, target=target, reason=why,
                       provisional_attention_s=provisional.total_us / 1e6,
                       provisional_occurrences=provisional.occurrences)
            self.seal(source, why, **extra)
            return
        self.records.pop(source)
        values = dict(provisional_attention_s=provisional.total_us / 1e6, provisional_occurrences=provisional.occurrences)
        if row is None:
            self.records[target] = provisional
            row = provisional
        else:
            row.end_departure(provisional.first_frame)
            row.total_us += provisional.total_us
            row.uncertain_us += provisional.uncertain_us
            row.occurrences += max(0, provisional.occurrences - int(row.qualified_here and provisional.occurrences > 0))
            row.qualified_here |= provisional.qualified_here
            row.alarm |= provisional.alarm
            row.last_frame = provisional.last_frame
            row.last_attention = provisional.last_attention
            row.last_uncertain = provisional.last_uncertain
        self.visits[target] = sorted(self.visits.get(target, []) + self.visits.pop(source, []))
        self.candidates.pop(source, None)
        self._emit('history_transfer', target, source=source, **values, reason=extra.get('evidence', 'untainted_track'),
                   attention_s=row.total_us / 1e6, occurrences=row.occurrences)

    def watched(self, subject):
        row = self.records.get(subject)
        if row and row.local_watch:
            return True
        if (self.session is not None and subject and subject.startswith('P')
                and (self.remote_verified is None or subject in self.remote_verified)):
            with self.session['lock']:
                return subject in self.session.get('watched', ())
        return False

    def observe(self, timestamp, visible, attending, *, empty, confirmed_exits=(), suspended=()):
        """Record a processed frame with scene evidence for an empty view or individual exits."""
        now = round(timestamp * 1_000_000)
        fresh = self.previous_frame is None or now > self.previous_frame
        consecutive = self.previous_frame is not None and 0 < now-self.previous_frame <= self.max_gap
        self.previous_frame = now
        self.frame_number += 1
        self.fresh_number += int(fresh)
        frame = self.frame_number
        frame_based = self.departure_rule.mode == 'frames'
        position = self.fresh_number if frame_based else now
        interval = self.departure_rule.value - 1 if frame_based else round(self.departure_rule.value * 1_000_000)
        self.transitions = []
        provisional_visible = any(subject.startswith('T') for subject in visible)
        for subject in set(self.records) - visible.keys():
            row = self.records[subject]
            row.last_attention = -1
            if not frame_based and not consecutive:
                if row.absent_since >= 0 and row.departure_frame < 0:
                    self._emit('absence_interrupted', subject, reason='frame_gap_exceeds_ledger_gap')
                row.absent_since = -1
            # F7: an individual exit no longer requires every other visible body to be verified; DepartureEvidence
            # itself rejects exits that a still-visible track or a nearby newcomer could explain.
            absence_supported = (empty and not visible) or subject in confirmed_exits
            if subject in suspended or not absence_supported:
                if (not frame_based and provisional_visible and subject.startswith('P') and row.absent_since >= 0
                        and position - row.absent_since >= interval):
                    # Only the track seen on this boundary frame can later close the time interval.
                    row.unverified_return_frame = frame
                if row.absent_since >= 0 and row.departure_frame < 0:
                    self._emit('absence_interrupted', subject,
                               reason='identity_suspended' if subject in suspended else
                               'no_scene_evidence')
                row.absent_since = -1
                continue
            if row.absent_since < 0:
                row.absent_since = position
                row.absent_frame = frame
            if position - row.absent_since >= interval:
                reason = 'empty_scene' if (empty and not visible) else 'edge_exit'
                if not subject.startswith('P'):
                    # F1: a provisional visit that ended is kept pending, never deleted.
                    self.seal(subject, 'departed', departure_reason=reason)
                elif row.departure_frame < 0:
                    row.departure_frame = frame
                    row.absences.append([row.absent_frame if row.absent_frame >= 0 else frame, None])
                    self._emit('departure_confirmed', subject, reason=reason,
                               rule=[self.departure_rule.mode, self.departure_rule.value],
                               absent_for=(position - row.absent_since + 1) if frame_based
                               else (position - row.absent_since) / 1e6,
                               attention_s=row.total_us / 1e6, occurrences=row.occurrences)
        for subject in visible:
            if subject not in self.records:
                self._emit('record_created', subject)
            row = self.records.setdefault(subject, AttentionRecord(first_frame=frame))
            if (not frame_based and consecutive and row.departure_frame < 0 <= row.absent_since
                    and position - row.absent_since >= interval):
                row.departure_frame = frame
                row.absences.append([row.absent_frame if row.absent_frame >= 0 else frame, None])
                self._emit('departure_confirmed', subject, reason='return_frame',
                           rule=[self.departure_rule.mode, self.departure_rule.value],
                           absent_for=(position - row.absent_since) / 1e6,
                           attention_s=row.total_us / 1e6, occurrences=row.occurrences)
            if row.departure_frame >= 0:
                self._emit('returned_after_departure', subject, departure_frame=row.departure_frame)
            row.end_departure(frame)
            row.last_frame = frame
            spans = self.visits.setdefault(subject, [])
            if spans and spans[-1][1] == frame - 1:
                spans[-1][1] = frame
            else:
                spans.append([frame, frame])
            # DAE (PBI-12, approved requirement; corrected 2026-11-30): a Distinct Appearance Episode is an
            # appearance, counted independently of head orientation and CAD. It is counted on the first frame of
            # an appearance in which the subject is visible and not under identity review; another one only
            # after a verified departure (row.end_departure resets qualified_here). A provisional track's
            # appearance reaches a Person ID only through the existing identity-evidence paths: on merge (Re-ID
            # confirmation of the same track) the person counts on its next frame if it had departed; a departed
            # unconfirmed visit is credited from the pending pool only with watch-transfer proof (attribute_pending).
            if subject.startswith('P') and not row.qualified_here and subject not in suspended:
                row.occurrences += 1
                row.qualified_here = True
                self._emit('occurrence', subject, occurrences=row.occurrences,
                           reason='first_appearance' if row.occurrences == 1 else 'appearance_after_departure',
                           attention_s=row.total_us / 1e6)
            # CAD: strictly qualifying attention (head toward the ROI), unchanged.
            if subject not in attending:
                row.last_attention = -1
            else:
                uncertain = attending[subject]
                if consecutive and row.last_attention >= 0:
                    delta = now - row.last_attention
                    row.total_us += delta
                    if uncertain or row.last_uncertain:
                        row.uncertain_us += delta
                row.last_attention, row.last_uncertain = now, uncertain
            if not subject.startswith('P') or subject in suspended:
                continue
            if not row.local_watch and row.total_us >= WATCH_US and row.occurrences >= WATCH_OCCURRENCES:
                row.local_watch = True
                if self.session is not None:
                    with self.session['lock']:
                        self.session.setdefault('watched', set()).add(subject)
                self.transitions.append((subject, 1))
                self._emit('level_change', subject, level=1, attention_s=row.total_us / 1e6,
                           occurrences=row.occurrences)
            if not row.notified and row.total_us >= NOTIFY_US and self.watched(subject):
                row.notified = True
                self.transitions.append((subject, 2))
                self._emit('level_change', subject, level=2, attention_s=row.total_us / 1e6,
                           occurrences=row.occurrences)
        if self.pending and frame % 50 == 0:
            self._retain()
        return self.transitions

    def mark_alarm(self, subject, active=True):
        if subject in self.records:
            self.records[subject].alarm = active

    def summary(self, subject):
        row = self.records.get(subject) or AttentionRecord()
        watch = self.watched(subject)
        level = 3 if row.alarm else 2 if row.notified else int(watch)
        return dict(attention_seconds=row.total_us/1e6, uncertain_attention_seconds=row.uncertain_us/1e6,
                    occurrences=row.occurrences, watched=watch, threat_level=level, level_label=LEVEL_NAMES[level])


def visible_edges(persons, by_track, width, height):
    visible = {}
    for p in persons:
        subject = by_track.get(p.get('track_id'))
        if subject:
            x1, y1, x2, y2 = p['box']
            # A floor crop often cuts off the feet of someone standing still. Use lateral or top exits.
            visible[subject] = x1 <= .035*width or x2 >= .965*width or y1 <= .025*height
    return visible

class DepartureEvidence:
    """Corroborate missing bodies against the last occupied image.

    F7 (2026-11-25): an individual can leave while other visitors stay, even if some of them are not verified yet.
    The original empty-scene check, the original background model and the original all-confirmed exit check are
    unchanged. When some visible body is not a confirmed person, an edge exit of subject S is confirmed only if:
      1. S's last footprint at the image edge is free of every current body and head;
      2. the TRACK that last carried S is not visible under any label (S did not merely become unverified);
      3. no body that was NOT visible together with S on S's last frame (a new or re-found track, or an
         untracked detection) lies within EXIT_REACH of S's last footprint (S did not merely become another
         track). EXIT_REACH = 0.45 of the frame width = 99th percentile of body displacement over 2.25 s measured
         on the authorized footage;
      4. the footprint shows the background again (separate exit background, learned only from pixels far from
         every body that stayed stable since the previous processed frame) and changed since S was last seen.
    Bodies visible on the same frame as S cannot be S, so they do not block S's exit.

    Empty-scene anchoring (2026-11-30, IP + USB departure fix). Measured on the hosted T3 trials: after the visitors
    left, a single UNTRACKED person box (a low-confidence YOLO box that BoT-SORT never turned into a track: a
    reflection, a door edge, a partial body) replaced the comparison image; nothing changed inside that box
    afterwards, so the scene was never recognised as empty again (trial 40: empty for 7 frames, one such box, then
    never empty; trial 41: 51 empty frames, 0 recognised; trial 13: 72/72 not recognised). The departure, and with it
    the next Distinct Appearance Episode, was lost on both camera types. Now:
      * the bodies that must have left are those of the last frame that had a TRACKED body (unchanged test);
      * the boxes of later untracked-only frames block emptiness only while their area still differs from how it
        looked on that tracked frame (something new is there) AND from the learned background;
      * a global exposure / white-balance shift (USB webcams brighten while dark-clothed visitors are in view and
        darken when they leave: +11 grey levels measured on the supplied USB recording) is removed before the
        per-cell thresholds, estimated as the per-channel median over the cells that are not being tested.
    The thresholds (16 % of body cells changed > 18, <= 20 % of other cells changed > 35) are unchanged.
    """
    EXIT_REACH = 0.45
    EXIT_MARGIN_CELLS = 2      # exit background is never learned within 2 cells (~2 % of the width) of a body
    STABLE_DELTA = 18
    MAX_EXPOSURE_SHIFT = 60    # larger global shifts are not treated as exposure (camera moved / lights switched)
    MIN_EXPOSURE_CELLS = 0.20  # share of the 96x54 grid needed to estimate the shift

    def __init__(self):
        self.reference = self.bodies = None
        self.tracked_reference = self.tracked_bodies = None
        self.flicker_bodies = None
        self.background = self.background_known = None
        self.edges = {}
        self.frame_no = 0
        self.exit_background = self.exit_known = self.previous_image = None

    def empty(self, frame, persons):
        return self.observe(frame, persons)[0]

    def observe(self, frame, persons, *, heads=(), by_track=None, visible=None):
        import cv2
        import numpy as np
        by_track, visible = by_track or {}, visible or {}
        self.frame_no += 1
        h, w = frame.shape[:2]
        image = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self.background is None:
            self.background = image.copy()
            self.background_known = np.zeros(image.shape[:2], dtype=bool)
            self.exit_background = image.copy()
            self.exit_known = np.zeros(image.shape[:2], dtype=bool)

        def footprint(box):
            x1, y1, x2, y2 = box
            x1, x2 = max(0, int(x1*96/w)), min(96, max(1, int(x2*96/w)+1))
            y1, y2 = max(0, int(y1*54/h)), min(54, max(1, int(y2*54/h)+1))
            return np.s_[y1:y2, x1:x2]

        def exposure(model, cells):
            """Current image with a global per-channel exposure shift against `model` removed (median over `cells`)."""
            if cells.sum() < self.MIN_EXPOSURE_CELLS * cells.size:
                return image
            shift = np.median(image[cells] - model[cells], axis=0)
            if np.max(np.abs(shift)) > self.MAX_EXPOSURE_SHIFT:
                return image
            return image - np.round(shift).astype(np.int16)

        def changed(reference, region, background):
            if not region.any() or not background.any():
                return False
            delta = np.max(np.abs(exposure(reference, background) - reference), axis=2)
            return np.mean(delta[region] > 18) >= .16 and np.mean(delta[background] > 35) <= .20

        def restored(region, model=None, known_mask=None):
            model = self.background if model is None else model
            known_mask = self.background_known if known_mask is None else known_mask
            known = region & known_mask
            if not region.any() or known.sum() < .5 * region.sum():
                return None
            reference_cells = known_mask & ~region
            if persons:
                reference_cells &= ~self.bodies
            current = exposure(model, reference_cells)
            return np.mean(np.max(np.abs(current[known] - model[known]), axis=1) > 35) <= .20

        def unchanged_since(reference, region, outside):
            """True when `region` looks as it did in `reference` (nothing new arrived there)."""
            if not region.any():
                return True
            delta = np.max(np.abs(exposure(reference, outside) - reference), axis=2)
            return np.mean(delta[region] > 35) <= .20

        empty = False
        if persons:
            mask = np.zeros(image.shape[:2], dtype=bool)
            for person in persons:
                mask[footprint(person['box'])] = True
            self.reference, self.bodies = image, mask
            if any(p.get('track_id') is not None for p in persons):
                self.tracked_reference, self.tracked_bodies = image, mask
                self.flicker_bodies = None
            elif self.tracked_reference is not None:
                # Untracked-only frame: remember where the boxes were, keep the tracked anchor.
                self.flicker_bodies = mask if self.flicker_bodies is None else (self.flicker_bodies | mask)
            for person in persons:
                subject = by_track.get(person.get('track_id'))
                if subject in visible:
                    if visible[subject]:
                        x1, y1, x2, y2 = person['box']
                        together = {p.get('track_id') for p in persons if p.get('track_id') is not None}
                        self.edges[subject] = (image, mask, footprint(person['box']), person.get('track_id'),
                                               together, ((x1 + x2) / 2, (y1 + y2) / 2))
                    else:
                        self.edges.pop(subject, None)
        elif not heads and self.reference is not None:
            if self.tracked_reference is None:
                # Only untracked boxes were ever seen: original test against the last occupied image.
                empty = changed(self.reference, self.bodies, ~self.bodies)
                if empty:
                    restoration = restored(self.bodies)
                    empty = restoration is None or bool(restoration)
            else:
                flicker = self.flicker_bodies if self.flicker_bodies is not None else np.zeros_like(self.tracked_bodies)
                # The tracked bodies must have left (original test, anchored on the last tracked frame).
                empty = changed(self.tracked_reference, self.tracked_bodies, ~(self.tracked_bodies | flicker))
                if empty:
                    restoration = restored(self.tracked_bodies)
                    empty = restoration is None or bool(restoration)
                later = flicker & ~self.tracked_bodies
                if empty and later.any():
                    # Later untracked boxes: block only if something new is still there.
                    outside = ~(self.tracked_bodies | flicker)
                    empty = (unchanged_since(self.tracked_reference, later, outside)
                             or restored(later) is True)

        exits = set()
        occupied = None
        if persons:
            occupied = self.bodies.copy()
            for head in heads:
                occupied[footprint(head['box'])] = True
            visible_tracks = {p.get('track_id') for p in persons if p.get('track_id') is not None}
            all_confirmed = all(by_track.get(p.get('track_id'), '').startswith('P') for p in persons)
            uncovered = ~occupied
            for subject, (reference, previous_bodies, region, track, together, centre) in self.edges.items():
                if subject in visible:
                    continue
                # Keep the previously seen background while a missing edge subject is unresolved.
                uncovered[region] = False
                if occupied[region].any() or track in visible_tracks:
                    continue
                local = np.zeros_like(occupied)
                local[region] = True
                if all_confirmed:
                    # Original rule (unchanged): every visible body is a confirmed person.
                    if restored(local) and changed(reference, local, ~(previous_bodies | occupied)):
                        exits.add(subject)
                    continue
                newcomer = False
                for person in persons:
                    other = person.get('track_id')
                    if other is not None and other in together:
                        continue          # visible on the same frame as S: cannot be S
                    x1, y1, x2, y2 = person['box']
                    if np.hypot((x1 + x2) / 2 - centre[0], (y1 + y2) / 2 - centre[1]) <= self.EXIT_REACH * w:
                        newcomer = True
                        break
                if not newcomer and restored(local, self.exit_background, self.exit_known) \
                        and changed(reference, local, ~(previous_bodies | occupied)):
                    exits.add(subject)
            if all_confirmed:
                self.background[uncovered] = image[uncovered]
                self.background_known |= uncovered
        elif empty:
            self.background[:] = image
            self.background_known[:] = True
        # Separate exit background (F7): only pixels away from every body / head / missing edge subject that stayed
        # stable since the previous processed frame. The original background model above is unaffected.
        if self.previous_image is not None and (persons or empty):
            learn = np.max(np.abs(image - self.previous_image), axis=2) <= self.STABLE_DELTA
            if occupied is not None:
                near = occupied.copy()
                for _ in range(self.EXIT_MARGIN_CELLS):
                    grown = near.copy()
                    grown[1:, :] |= near[:-1, :]
                    grown[:-1, :] |= near[1:, :]
                    grown[:, 1:] |= near[:, :-1]
                    grown[:, :-1] |= near[:, 1:]
                    near = grown
                learn &= ~near
                for subject, (_, _, region, _, _, _) in self.edges.items():
                    if subject not in visible:
                        learn[region] = False
            self.exit_background[learn] = image[learn]
            self.exit_known |= learn
        self.previous_image = image
        return empty, exits
