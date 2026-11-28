"""Glue between camera.py and the person association layer, plus its drawing.

``AssociationOverlay.process`` converts the pipeline's own per-frame objects into
plain inputs, runs ``PersonAssociator`` and returns the association record that is
stored in the frame metadata and used by the per-person behaviour state. Every
colour drawn here is read from that record, so the video shows exactly the
internal association.
"""
import colorsys
import math

import cv2

from threat_levels import REPLAY_NOTICE_SECONDS
from visualization import PersonLayout
from person_association import PersonAssociator, VERSION
from person_behaviour import head_screen_vector

UNCERTAIN_COLOR = (0, 145, 255)     # bright orange (BGR)
UNASSIGNED_COLOR = (190, 190, 190)  # light grey (BGR)
# Production palette entries 5 (peach) and 7 (salmon) are too close to the
# uncertain orange to be used as a person's identity colour.
RESERVED = {(160, 220, 255), (155, 180, 255)}
LEGEND_RECENT_SECONDS = 10.0


def _generated_color(n):
    """Further identity colours: golden-ratio hues that avoid the orange band."""
    k = 0
    while True:
        hue = ((n + k) * 0.61803398875) % 1.0
        if not 0.03 <= hue <= 0.17:          # skip red-orange-yellow-orange hues
            r, g, b = colorsys.hsv_to_rgb(hue, .55, 1.0)
            return (round(b * 255), round(g * 255), round(r * 255))
        k += 1


class AssociationOverlay:
    def __init__(self, continuity=True):
        self.associator = PersonAssociator(continuity=continuity)
        self.shadow_layout = PersonLayout()   # reproduces production's per-track colours
        self.uid_colors = {}
        self.uid_last_seen = {}
        self.notices = []

    # ------------------------------------------------------------ inputs
    @staticmethod
    def inputs_from_pipeline(frame_size, people_visual, untracked_boxes, heads, hand_findings, hand_boxes,
                             pose_landmarks, landmark_hands):
        w, h = frame_size
        # under_review: Managed ReID is re-checking an assigned identity ("Uncertain Person N | Re-checking").
        people = [{'track_id': int(p.track_id), 'box': [float(v) for v in p.box],
                   'person_id': None if p.person_id is None else int(p.person_id),
                   'identity_state': p.identity_state, 'confidence': round(float(p.confidence), 4),
                   'under_review': 'Re-checking' in str(p.identity)}
                  for p in people_visual]
        people += [{'track_id': None, 'box': [float(v) for v in box], 'person_id': None,
                    'identity_state': 'searching', 'untracked': True} for box in untracked_boxes]
        head_items = [{'box': [round(float(v), 1) for v in hd['box']],
                       **{k: round(float(hd[k]), 2) for k in ('confidence', 'yaw', 'pitch', 'roll') if k in hd}}
                      for hd in heads]
        hands = []
        if landmark_hands:
            for lms, status, reason in hand_findings:
                if not lms:
                    continue
                hands.append({'landmarks': [[round(p.x * w, 1), round(p.y * h, 1)] for p in lms],
                              'status': status, 'reason': reason})
        else:
            hands = [{'box': [float(v) for v in box], 'status': 'VALID',
                      'confidence': None if conf is None else round(float(conf), 4)} for box, conf in hand_boxes]
        poses = [[[round(p.x * w, 1), round(p.y * h, 1),
                   None if getattr(p, 'visibility', None) is None else round(float(p.visibility), 3)]
                  for p in lms] for lms in (pose_landmarks or [])]
        return {'people': people, 'heads': head_items, 'hands': hands, 'poses': poses}

    # ------------------------------------------------------------ run
    def process(self, timestamp, inputs, legacy_head_tracks=None):
        people = inputs['people']
        result = self.associator.update(timestamp, people, inputs['heads'], inputs['hands'], inputs['poses'])
        review = {p['track_id']: bool(p.get('under_review')) for p in people if p['track_id'] is not None}
        for person in result['persons']:
            person['under_review'] = review.get(person['track_id'], False)
        # Production per-track colours (shadow copy; production rendering is untouched).
        tracked = [p for p in people if p['track_id'] is not None]
        active = {p['track_id'] for p in tracked}
        self.shadow_layout.colors = {t: c for t, c in self.shadow_layout.colors.items() if t in active}
        production_colors = {p['track_id']: self.shadow_layout._color(p['track_id'])
                             for p in sorted(tracked, key=lambda p: p['track_id'])}
        for person in result['persons']:
            tid, uid = person['track_id'], person['person_id']
            if person['identity_state'] == 'confirmed':
                if uid not in self.uid_colors:
                    self.uid_colors[uid] = self._new_uid_color(production_colors.get(tid))
                person['color_bgr'] = list(self.uid_colors[uid])
                self.uid_last_seen[uid] = timestamp
            elif person['identity_state'] == 'tentative':
                person['color_bgr'] = list(UNCERTAIN_COLOR)
            else:
                person['color_bgr'] = list(UNASSIGNED_COLOR)
            person['production_track_color_bgr'] = (list(production_colors[tid]) if tid in production_colors else None)
        for part in result['heads'] + result['hands']:
            part['color_bgr'] = list(self.part_color(part))
        if legacy_head_tracks is not None:
            for head, legacy in zip(result['heads'], legacy_head_tracks):
                head['legacy_card_track_id'] = legacy
        return result

    def _new_uid_color(self, production_color):
        used = set(self.uid_colors.values())
        if production_color is not None and production_color not in used and production_color not in RESERVED:
            return production_color
        for c in PersonLayout.PALETTE:
            if c not in used and c not in RESERVED:
                return c
        n = len(used)
        while True:
            c = _generated_color(n)
            if c not in used:
                return c
            n += 1

    def part_color(self, part):
        state = part['display_state']
        if state == 'confirmed':
            return self.uid_colors.get(part['owner_person_id'], UNASSIGNED_COLOR)
        return UNCERTAIN_COLOR if state == 'uncertain' else UNASSIGNED_COLOR

    @staticmethod
    def fallback(inputs, error):
        """Association record with no confirmed owners, used only if the association itself fails.

        Every head/hand is unassigned (grey) and every hand goes to UNATTRIBUTED, so ROI timing and
        alerts still run without charging anybody; identities are still Managed ReID's.
        """
        persons = []
        for p in inputs.get('people', []):
            confirmed = p.get('identity_state') == 'confirmed' and p.get('person_id') is not None
            persons.append({'track_id': p.get('track_id'), 'person_id': p.get('person_id'),
                            'reid_state': p.get('identity_state'),
                            'identity_state': 'confirmed' if confirmed else (
                                'tentative' if p.get('person_id') is not None else 'searching'),
                            'duplicate_uid': False, 'box': list(p['box']), 'head': None, 'hands': [],
                            'head_box': None, 'head_pose': None, 'hand_boxes': [],
                            'under_review': bool(p.get('under_review')), 'color_bgr': list(UNASSIGNED_COLOR)})
        part = {'owner_track_id': None, 'owner_person_id': None, 'ownership_state': 'unassigned',
                'ownership_reason': f'association failed: {error}', 'display_state': 'unassigned',
                'candidates': [], 'color_bgr': list(UNASSIGNED_COLOR)}
        heads = [dict(part, index=i, box=list(h['box']),
                      **{k: h[k] for k in ('yaw', 'pitch', 'roll', 'confidence') if k in h})
                 for i, h in enumerate(inputs.get('heads', []))]
        hands = []
        for i, h in enumerate(inputs.get('hands', [])):
            if h.get('landmarks'):
                xs, ys = [q[0] for q in h['landmarks']], [q[1] for q in h['landmarks']]
                box = [min(xs), min(ys), max(xs), max(ys)]
            else:
                box = list(h['box'])
            hands.append(dict(part, index=i, box=box, detection_status=str(h.get('status', 'VALID')).upper()))
        return {'version': VERSION + ' (fallback)', 'persons': persons, 'heads': heads, 'hands': hands,
                'poses': [], 'error': str(error)}

    @staticmethod
    def body_colors(result):
        return {p['track_id']: tuple(p['color_bgr']) for p in result['persons'] if p['track_id'] is not None}

    # ------------------------------------------------------------ drawing
    @staticmethod
    def draw_untracked(frame, result):
        for p in result['persons']:
            if p['track_id'] is None:
                x1, y1, x2, y2 = map(int, p['box'])
                cv2.rectangle(frame, (x1, y1), (x2, y2), UNASSIGNED_COLOR, 1)

    @staticmethod
    def draw_heads(frame, result):
        for head in result['heads']:
            x1, y1, x2, y2 = map(int, head['box'])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (15, 20, 25), 4)
            cv2.rectangle(frame, (x1, y1), (x2, y2), tuple(head['color_bgr']), 2)

    @staticmethod
    def draw_head_arrows(frame, result):
        """Optional verification arrow along DirectMHP's forward axis (the vector the label and the
        head-ROI geometry use), in the head's display colour. Near-frontal heads get only a dot."""
        for head in result['heads']:
            display_vector = head.get('display_vector')
            if display_vector is None and ('yaw' not in head or 'pitch' not in head):
                continue
            x1, y1, x2, y2 = (float(v) for v in head['box'])
            cx, cy = int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))
            if display_vector is not None:
                vx, vy = display_vector
            else:
                vx, vy, _ = head_screen_vector(head['yaw'], head['pitch'])
            scale = max(30.0, min(140.0, 1.4 * max(x2 - x1, y2 - y1)))
            end = (int(round(cx + vx * scale)), int(round(cy + vy * scale)))
            color = tuple(head['color_bgr'])
            cv2.circle(frame, (cx, cy), 3, color, -1, cv2.LINE_AA)
            if math.hypot(vx, vy) * scale >= 7:
                cv2.arrowedLine(frame, (cx, cy), end, (15, 20, 25), 4, cv2.LINE_AA, tipLength=0.25)
                cv2.arrowedLine(frame, (cx, cy), end, color, 2, cv2.LINE_AA, tipLength=0.25)

    def notify(self, timestamp, level, label, reason):
        self.notices.append((timestamp + REPLAY_NOTICE_SECONDS, level, label, reason))

    @staticmethod
    def draw_watch(frame, result, subjects, ledger):
        for p in result['persons']:
            subject = subjects.get(p.get('track_id'))
            if not subject or not ledger.watched(subject):
                continue
            x1, y1, x2, y2 = map(int, p['box'])
            # Give the gold Watch outline more separation from the person outline.
            pad = max(4, round(min(frame.shape[:2]) / 135)) + 2
            a, b = (x1-pad, y1-pad), (x2+pad, y2+pad)
            cv2.rectangle(frame, a, b, (25, 34, 38), 5, cv2.LINE_AA)
            cv2.rectangle(frame, a, b, (28, 222, 255), 3, cv2.LINE_AA)
            p['watch_outline'] = True

    def draw_legend(self, frame, timestamp, protected=(), roi=None, ledger=None, replay=False, persons=()):
        recent = {uid: c for uid, c in self.uid_colors.items()
                  if timestamp - self.uid_last_seen.get(uid, -1e9) <= LEGEND_RECENT_SECONDS}
        self.notices = [notice for notice in self.notices if notice[0] > timestamp]
        if ledger is None:
            return draw_legend(frame, recent, protected, roi)
        entries = self.legend_entries(persons, detailed=replay)
        notices = self.notices if replay else ()
        for _, level, label, reason in notices:
            color = (128, 218, 255) if level == 2 else (115, 112, 255)
            who = 'Unattributed hand' if label.startswith('Unattributed') else label
            entries.append((f"L{level} {'NOTIFY' if level == 2 else 'ALARM'} | {who}", color))
            entries.append(('  ' + reason, color))
        result = draw_legend(frame, recent, protected, roi, entries=entries)
        result['notifications'] = [dict(expires=end, level=lvl, identity=label, reason=reason)
                                   for end, lvl, label, reason in notices]
        return result

    @staticmethod
    def legend_entries(persons, detailed):
        """The identity legend's rows: (text, BGR colour). ``detailed`` adds the attention and occurrence lines
        (always in an MP4 replay's legend; the Monitoring page's strip below live video uses them too)."""
        entries = []
        for p in persons:
            subject, uid, track = p['subject'], p['person_id'], p['track_id']
            if not subject:
                continue
            color = tuple(p['color_bgr'])
            if subject.startswith('P'):
                label = f'Person {uid} (T{track})'
            elif uid is not None:
                label = f'Track {track} (P{uid} unverified)'
            else:
                label = f'Track {track}'
            entries.append((f"{label}  {p['level_label']}", color))
            if detailed:
                if subject.startswith('P'):
                    entries.append((f"  Attention {p['attention_seconds']:.1f}s   Occurrences {p['occurrences']}", color))
                else:
                    # F2: provisional time only; the candidate's confirmed totals are labelled as kept for that person.
                    line = f"  Provisional {p['attention_seconds']:.1f}s"
                    kept = p.get('confirmed_person')
                    if kept:
                        line += f"   P{kept['person_id']} kept {kept['attention_seconds']:.1f}s / {kept['occurrences']} occ"
                    entries.append((line, color))
        entries.append(('Uncertain', UNCERTAIN_COLOR))
        entries.append(('No UID', UNASSIGNED_COLOR))
        return entries


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def draw_legend(frame, uid_colors, protected=(), roi=None, entries=None):
    """Codex's compact two-column legend (experimental_person_association/legend.py), unchanged in
    appearance: 'Person N' rows, then 'Uncertain' and 'No UID', on an opaque dark panel placed in
    the corner that covers the fewest people, parts, labels and ROI pixels. Returns what was drawn."""
    height, width = frame.shape[:2]
    detailed = entries is not None
    if not detailed:
        entries = [(f'Person {uid}', tuple(int(v) for v in color)) for uid, color in sorted(uid_colors.items())]
        entries += [('Uncertain', UNCERTAIN_COLOR), ('No UID', UNASSIGNED_COLOR)]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(.65, max(.37, width / 1950.0)) if detailed else min(.38, max(.25, width / 2500.0))
    columns = max(1, math.ceil(len(entries) / max(5, int((height - 16) / (24*scale+8))))) if detailed else 2
    rows = math.ceil(len(entries) / columns)
    thickness = 1
    while True:
        text_sizes = [cv2.getTextSize(label, font, scale, thickness)[0] for label, _ in entries]
        line_height = max(13, max(h for _, h in text_sizes) + 5)
        col_widths = [max((text_sizes[i][0] for i in range(col * rows, min((col + 1) * rows, len(entries)))),
                          default=0) + 15 for col in range(columns)]
        panel_width = sum(col_widths) + 14
        panel_height = rows * line_height + 8
        if panel_width + 4 <= width and panel_height + 4 <= height:
            break
        if scale <= .22:
            return {'visible': False, 'reason': 'frame too small',
                    'entries': [{'label': label, 'color_bgr': list(c)} for label, c in entries]}
        scale = max(.22, scale - .02)
    margin = max(2, min(8, min(width, height) // 100))
    right, bottom = width - margin - panel_width, height - margin - panel_height
    origins = [(right, margin), (margin, margin), (right, bottom), (margin, bottom)]
    for fraction in (.25, .5, .75):
        x = round(margin + (right - margin) * fraction)
        y = round(margin + (bottom - margin) * fraction)
        origins.extend([(x, margin), (x, bottom), (margin, y), (right, y)])
    areas = [tuple(map(int, r)) for r in protected if r is not None]
    if roi is not None:
        areas.append(tuple(map(int, roi)))
    candidates = [(max(0, min(width - panel_width, x)), max(0, min(height - panel_height, y)))
                  for x, y in origins]

    def overlap(origin):
        x, y = origin
        rect = (x, y, x + panel_width, y + panel_height)
        return sum(_intersection(rect, area) for area in areas)

    x, y = min(candidates, key=overlap)
    rect = (x, y, x + panel_width, y + panel_height)
    cv2.rectangle(frame, (x, y), (x + panel_width - 1, y + panel_height - 1), (20, 20, 20), -1)
    for index, (label, color) in enumerate(entries):
        col, row = divmod(index, rows)
        cx = x + 7 + sum(col_widths[:col])
        cy = y + 4 + row * line_height + line_height // 2
        if not label.startswith('  '):
            cv2.circle(frame, (cx, cy), 3, color, -1, cv2.LINE_AA)
        text_height = text_sizes[index][1]
        cv2.putText(frame, label, (cx + 7, cy + int(math.ceil(text_height / 2))),
                    font, scale, (245, 245, 245), thickness, cv2.LINE_AA)
    return {'visible': True, 'rect': list(rect), 'overlap_pixels': overlap((x, y)),
            'entries': [{'label': label, 'color_bgr': list(c)} for label, c in entries]}


__all__ = ['AssociationOverlay', 'UNCERTAIN_COLOR', 'UNASSIGNED_COLOR', 'VERSION']
