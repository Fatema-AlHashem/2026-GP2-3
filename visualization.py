"""Frame-local person annotations with session-local, collision-aware layout.

This module consumes already computed results. It never changes inference,
tracking, ROI decisions, or model inputs.

Each person gets exactly one on-frame label, chosen jointly for all people:

* a full information card when one fits without covering anyone, or
* a compact identity label (``P1 | T26``, ``P3? | T3``, ``Searching | T6``)
  attached to the person's own box, joined by a leader line when it has to
  sit a few pixels away.

The compact text is derived from the identity state the pipeline supplies; a
tentative or searching identity is never rendered as a confirmed one.
"""
from dataclasses import dataclass, field
import base64
import colorsys
import json
import math
import numbers
import re

import cv2


def normalize_metadata(value):
    """Represent unavailable/non-finite values as null, never invalid JSON."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (list, tuple)):
        return [normalize_metadata(item) for item in value]
    if isinstance(value, dict):
        return {str(key): normalize_metadata(item) for key, item in value.items()}
    return str(value)


def pack_frame(jpeg, metadata):
    """Keep each JPEG and its metadata in the same multipart frame."""
    payload = json.dumps(normalize_metadata(metadata), separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')
    return (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode('ascii') +
            b'\r\nX-Eyecept-Metadata: ' + base64.b64encode(payload) + b'\r\n\r\n' + jpeg + b'\r\n')


@dataclass
class PersonAnnotation:
    track_id: int
    box: tuple
    identity: str
    confidence: float
    details: list = field(default_factory=list)
    # Optional structured identity, set by the pipeline at the same point it
    # builds ``identity``. ``identity_state`` is 'confirmed', 'tentative' or
    # 'searching'. When absent, the state is read from the identity string.
    person_id: object = None
    identity_state: object = None

    def lines(self):
        # Identity is the exact production state string, not reconstructed IDs.
        parts = [part.strip() for part in self.identity.split('|') if part.strip()]
        if not any(part.startswith('YOLO ') for part in parts):
            parts.append(f'YOLO {self.confidence:.2f}')
        return parts + [str(line) for line in self.details if line]


def _parse_identity(identity):
    parts = [part.strip() for part in str(identity).split('|') if part.strip()]
    # A tentative candidate wins over anything confirmed-looking in the string.
    for part in parts:
        match = re.fullmatch(r'Uncertain Person (\d+)', part)
        if match:
            return 'tentative', int(match.group(1))
    for part in parts:
        match = re.fullmatch(r'Person (\d+)', part)
        if match:
            return 'confirmed', int(match.group(1))
    return 'searching', None


def identity_status(person):
    """Return (state, person_id) for display; uncertainty is never upgraded."""
    parsed_state, parsed_id = _parse_identity(person.identity)
    state = getattr(person, 'identity_state', None)
    if state is None:
        return parsed_state, parsed_id
    person_id = getattr(person, 'person_id', None)
    if state not in ('confirmed', 'tentative') or person_id is None:
        return 'searching', None
    # The visible status text still says "Uncertain": do not contradict it.
    if state == 'confirmed' and parsed_state == 'tentative':
        state = 'tentative'
    return state, int(person_id)


def compact_identity_label(person):
    """Person ID and track ID for a space-constrained label."""
    state, person_id = identity_status(person)
    if state == 'confirmed':
        return f'P{person_id} | T{person.track_id}'
    if state == 'tentative':
        return f'P{person_id}? | T{person.track_id}'
    return f'Searching | T{person.track_id}'


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _rect_gap(a, b):
    """Shortest distance between two rectangles (0 when touching/overlapping)."""
    return math.hypot(max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3]))


def _leader_points(rect, box):
    """Ends of the short line joining a detached label to its owner's box."""
    x1, y1, x2, y2 = (int(v) for v in box)
    lx = min(max((x1 + x2) // 2, rect[0]), rect[2])
    ly = min(max((y1 + y2) // 2, rect[1]), rect[3])
    return lx, ly, min(max(lx, x1), x2), min(max(ly, y1), y2)


def _roi_edges(roi):
    if not roi:
        return []
    x1, y1, x2, y2 = roi
    return [(x1-3, y1-3, x2+3, y1+3), (x1-3, y2-3, x2+3, y2+3),
            (x1-3, y1-3, x1+3, y2+3), (x2-3, y1-3, x2+3, y2+3)]


def _external_entry(person, color, width, height, anchor=None, text=None, leader=False):
    state, person_id = identity_status(person)
    return {'track_id': int(person.track_id), 'lines': person.lines(),
            'color': '#%02x%02x%02x' % (color[2], color[1], color[0]),
            'anchor_visible': bool(anchor),
            'anchor_text': text if anchor else None,
            'anchor_rect': list(anchor) if anchor else None,
            'anchor_leader': bool(anchor and leader),
            'identity_state': state, 'person_id': person_id,
            'center_pct': [round(100*(person.box[0]+person.box[2])/(2*width), 1),
                           round(100*(person.box[1]+person.box[3])/(2*height), 1)]}


def placement_metadata(item):
    """Per-person metadata for one drawn placement (existing keys are unchanged)."""
    person, color = item['person'], item['color']
    state, person_id = identity_status(person)
    anchor = item.get('anchor_rect')
    return {'track_id': int(person.track_id), 'box': list(person.box), 'lines': person.lines(),
            'color': '#%02x%02x%02x' % (color[2], color[1], color[0]),
            'label_rect': list(item['rect']) if item['rect'] else None,
            'label_mode': item.get('label_mode') or ('card' if item['rect'] else 'external'),
            'compact_text': item.get('label_text') if anchor else None,
            'compact_rect': list(anchor) if anchor else None,
            'compact_leader': bool(anchor and item.get('leader')),
            'identity_state': state, 'person_id': person_id}


def external_fallback(people, frame_size):
    """Keep every label available if layout fails, without influencing AI."""
    width, height = frame_size
    external, placements = [], []
    for index, person in enumerate(people):
        color = PersonLayout.PALETTE[index % len(PersonLayout.PALETTE)]
        external.append(_external_entry(person, color, width, height))
        placements.append({'person': person, 'color': color, 'lines': person.lines(), 'rect': None,
                           'anchor_rect': None, 'label_mode': 'external', 'label_text': None,
                           'label_lines': None, 'leader': False})
    return external, placements


def draw_hand_markers(frame, hands, protected=(), occupied=(), roi=None):
    """Place compact hand identifiers without covering landmarks or labels."""
    height, width = frame.shape[:2]
    used = list(occupied)
    edges = _roi_edges(roi)
    for hand in hands:
        box = hand.get('box')
        hand['marker_visible'] = False
        hand['marker_rect'] = None
        if not box:
            continue
        x1,y1,x2,y2=box
        hand['center_pct']=[round(100*(x1+x2)/(2*width),1),round(100*(y1+y2)/(2*height),1)]
        label = hand['id']
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .32, 1)[0][0] + 8
        th = 15
        candidates = [(x1,y1-th-18),(x2-tw,y1-th-18),(x1,y2+12),(x2-tw,y2+12),
                      (x1-tw-12,y1),(x2+12,y1),(x1-tw-12,y2-th),(x2+12,y2-th)]
        for ax,ay in candidates:
            rect=(int(ax),int(ay),int(ax+tw),int(ay+th))
            if (rect[0]<0 or rect[1]<0 or rect[2]>width or rect[3]>height or
                any(intersection(rect, area) for area in protected) or
                any(intersection(rect, area) for area in used) or
                any(intersection(rect, edge) for edge in edges)):
                continue
            color = ((55, 200, 255) if hand['status'] in ('UNCERTAIN','PREDICTED') else
                     (60, 80, 255) if hand['status'] == 'REJECTED' else (90, 235, 150))
            cv2.rectangle(frame,rect[:2],rect[2:],(24,31,40),-1)
            cv2.putText(frame,label,(rect[0]+4,rect[1]+11),cv2.FONT_HERSHEY_SIMPLEX,.32,color,1,cv2.LINE_AA)
            used.append(rect)
            hand['marker_visible'] = True
            hand['marker_rect'] = list(rect)
            break


class PersonLayout:
    """Joint beam search over full cards and compact labels for every person."""
    PALETTE = [(80, 220, 250), (255, 190, 95), (130, 230, 150),
               (210, 150, 255), (255, 205, 130), (160, 220, 255),
               (215, 195, 110), (155, 180, 255)]  # BGR
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    SCALE = 0.37
    THICKNESS = 1
    LINE_HEIGHT = 13
    PAD = 6
    COMPACT_HEIGHT = 16
    COMPACT_PAD = 5
    # Costs only rank otherwise-valid choices; they never change what is true.
    COMPACT_COST = 40.0     # a card that fits cleanly always beats a compact label
    INSIDE_COST = 75.0      # compact label on the owner's own lower body
    CROWDED_COST = 110.0    # compact label touching another person's box (not head/hands)
    EXTERNAL_COST = 1000.0  # nothing drawable: listed in the side panel only
    MODE_HOLD_FRAMES = 8    # hysteresis against card/compact flicker
    MODE_HOLD_COST = 60.0
    LEADER_RINGS = (10, 20, 32, 46)
    CARD_MAX_GAP = 10       # a card further than this from its owner must re-attach

    def __init__(self, beam_width=48, cards=True):
        self.beam_width = beam_width
        # cards=False: never place the full information card; every person gets the compact identity label.
        self.cards = cards
        self.previous = {}
        self.colors = {}
        self.previous_slot = {}
        self.mode_state = {}

    def _color(self, track_id):
        if track_id not in self.colors:
            used = set(self.colors.values())
            color = next((c for c in self.PALETTE if c not in used), None)
            if color is None:
                h = (int(track_id) * 0.61803398875) % 1.0
                r, g, b = colorsys.hsv_to_rgb(h, .55, 1.0)
                color = (round(b * 255), round(g * 255), round(r * 255))
            self.colors[track_id] = color
        return self.colors[track_id]

    def _wrap(self, lines, max_width):
        result = []
        for line in lines:
            words = str(line).split() or ['']
            current = ''
            for word in words:
                trial = (current + ' ' + word).strip()
                width = cv2.getTextSize(trial, self.FONT, self.SCALE, self.THICKNESS)[0][0]
                if current and width > max_width:
                    result.append(current)
                    current = word
                else:
                    current = trial
            result.append(current)
        return result

    def _candidates(self, person, width, height, label_w, label_h):
        x1, y1, x2, y2 = person.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        gap = 5
        positions = [
            (x1, y1 - label_h - gap), (x2 - label_w, y1 - label_h - gap),
            (x1, y2 + gap), (x2 - label_w, y2 + gap),
            (x1 - label_w - gap, y1), (x2 + gap, y1),
            (x1 - label_w - gap, y2 - label_h), (x2 + gap, y2 - label_h),
            (cx - label_w / 2, y1 - label_h - gap),
            (cx - label_w / 2, y2 + gap),
            (x1 - label_w - gap, cy - label_h / 2),
            (x2 + gap, cy - label_h / 2),
        ]
        if person.track_id in self.previous:
            # Reuse the last position only while it still sits beside its owner;
            # a card left behind by a walking person reads as someone else's.
            px, py = self.previous[person.track_id][:2]
            if _rect_gap((px, py, px + label_w, py + label_h), person.box) <= self.CARD_MAX_GAP:
                positions.insert(0, (px, py))
        seen = set()
        for x, y in positions:
            x, y = round(x), round(y)
            rect = (x, y, x + label_w, y + label_h)
            if rect in seen or x < 0 or y < 0 or rect[2] > width or rect[3] > height:
                continue
            seen.add(rect)
            yield rect

    def _compact_slots(self, person, width, height, label_w, label_h, ring):
        """Yield (slot, rect) positions around the box at one distance ring."""
        x1, y1, x2, y2 = person.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = label_w, label_h
        if ring == 'inside':
            # On the owner's own lower body: always unambiguous, used only when
            # the surroundings are full.
            slots = [('inside-bottom', cx - w / 2, y2 - h - 1),
                     ('inside-low', cx - w / 2, y1 + (y2 - y1) * .62)]
        else:
            g = 2 + ring
            slots = [
                (f'top-left/{ring}', x1, y1 - h - g), (f'top-right/{ring}', x2 - w, y1 - h - g),
                (f'top-mid/{ring}', cx - w / 2, y1 - h - g),
                (f'bottom-left/{ring}', x1, y2 + g), (f'bottom-right/{ring}', x2 - w, y2 + g),
                (f'bottom-mid/{ring}', cx - w / 2, y2 + g),
                (f'right-top/{ring}', x2 + g, y1), (f'left-top/{ring}', x1 - w - g, y1),
                (f'right-bottom/{ring}', x2 + g, y2 - h), (f'left-bottom/{ring}', x1 - w - g, y2 - h),
                (f'right-mid/{ring}', x2 + g, cy - h / 2), (f'left-mid/{ring}', x1 - w - g, cy - h / 2),
            ]
            if ring:
                slots += [(f'corner-tr/{ring}', x2 + g, y1 - h - g), (f'corner-tl/{ring}', x1 - w - g, y1 - h - g),
                          (f'corner-br/{ring}', x2 + g, y2 + g), (f'corner-bl/{ring}', x1 - w - g, y2 + g)]
        for slot, x, y in slots:
            # Slide along the frame edge rather than discarding a near-edge person.
            x = min(max(0, round(x)), max(0, width - w))
            y = min(max(0, round(y)), max(0, height - h))
            if x + w <= width and y + h <= height:
                yield slot, (x, y, x + w, y + h)

    def _compact_options(self, person, people, width, height, protected, roi_edges):
        text = compact_identity_label(person)
        first, second = text.split(' | ', 1)
        others = [p.box for p in people if p is not person]
        previous_slot = self.previous_slot.get(person.track_id)
        options, seen = [], set()
        attached = found = 0
        # One line hugging the box first, then short leader offsets. The
        # narrower stacked form is tried only when no single line can sit
        # directly against its owner.
        for stacked, lines in ((False, [text]), (True, [first, second])):
            if stacked and attached:
                break
            label_w = max(cv2.getTextSize(line, self.FONT, self.SCALE, self.THICKNESS)[0][0]
                          for line in lines) + 2 * self.COMPACT_PAD + 2
            label_h = self.COMPACT_HEIGHT + (12 if stacked else 0)
            clean = 0
            for ring in (0,) + self.LEADER_RINGS + ('inside',):
                if clean >= 3 or (ring == 'inside' and found):
                    break
                for slot, rect in self._compact_slots(person, width, height, label_w, label_h, ring):
                    if rect in seen:
                        continue
                    seen.add(rect)
                    # Heads, hands and the ROI outline are never covered by a label.
                    if any(intersection(rect, region) for region in protected):
                        continue
                    if any(intersection(rect, edge) for edge in roi_edges):
                        continue
                    own = intersection(rect, person.box)
                    other = sum(intersection(rect, box) for box in others)
                    gap = _rect_gap(rect, person.box)
                    leader = gap > 4 and not own
                    if other:
                        cost = self.CROWDED_COST + other * .05
                    elif own:
                        cost = self.INSIDE_COST + own * .01
                    else:
                        cost = self.COMPACT_COST
                        clean += 1
                        found += 1
                        attached += not leader
                        # A label as close to someone else as to its owner is
                        # easy to misread, even with a leader line.
                        if others and min(_rect_gap(rect, box) for box in others) <= gap + 2:
                            cost += 14
                    cost += gap * .6 + (4 if stacked else 0)
                    if leader:
                        cost += 6
                        lx, ly, tx, ty = _leader_points(rect, person.box)
                        span = (min(lx, tx) - 1, min(ly, ty) - 1, max(lx, tx) + 1, max(ly, ty) + 1)
                        # A leader drawn across somebody else points at them.
                        if any(intersection(span, box) for box in others):
                            cost += 25
                    if stacked:
                        slot = 'stacked-' + slot
                    if previous_slot is not None and slot != previous_slot:
                        cost += 5
                    options.append((cost, slot, rect, leader, text, lines))
        options.sort(key=lambda item: item[0])
        return options[:10]

    def layout(self, people, frame_size, protected=(), roi=None):
        width, height = frame_size
        people = sorted(people, key=lambda p: int(p.track_id))
        active = {p.track_id for p in people}
        self.previous = {k: v for k, v in self.previous.items() if k in active}
        self.colors = {k: v for k, v in self.colors.items() if k in active}
        self.previous_slot = {k: v for k, v in self.previous_slot.items() if k in active}
        self.mode_state = {k: v for k, v in self.mode_state.items() if k in active}
        roi_edges = _roi_edges(roi)
        prepared = []
        for person in people:
            color = self._color(person.track_id)
            lines = self._wrap(person.lines(), max(40, min(170, width - 2 * self.PAD)))
            text_width = max((cv2.getTextSize(line, self.FONT, self.SCALE, self.THICKNESS)[0][0]
                              for line in lines), default=0)
            lw, lh = text_width + 2*self.PAD, len(lines)*self.LINE_HEIGHT + 2*self.PAD
            held_mode, held_frames = self.mode_state.get(person.track_id, (None, 0))
            hold = held_frames < self.MODE_HOLD_FRAMES
            options = []
            for rect in (self._candidates(person, width, height, lw, lh) if self.cards else ()):
                if any(intersection(rect, region) for region in protected):
                    continue
                if any(intersection(rect, edge) for edge in roi_edges):
                    continue
                # A card may brush its owner's box but never sits on anyone else.
                if any(intersection(rect, p.box) for p in people if p is not person):
                    continue
                overlap = intersection(rect, person.box)
                if overlap > lw * lh * .18:
                    continue
                anchor = ((person.box[0]+person.box[2])/2, (person.box[1]+person.box[3])/2)
                center = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
                cost = overlap * .08 + _distance(anchor, center) * .015
                if person.track_id in self.previous:
                    cost += _distance(rect, self.previous[person.track_id]) * .35
                if hold and held_mode == 'compact':
                    cost += self.MODE_HOLD_COST
                options.append((cost, dict(rect=rect, anchor_rect=None, label_mode='card',
                                           label_text=None, label_lines=None, leader=False, slot=None)))
            options.sort(key=lambda item: item[0])
            options = options[:6]
            for cost, slot, rect, leader, text, text_lines in self._compact_options(
                    person, people, width, height, protected, roi_edges):
                if hold and held_mode == 'card':
                    cost += self.MODE_HOLD_COST
                options.append((cost, dict(rect=None, anchor_rect=rect, label_mode='compact',
                                           label_text=text, label_lines=text_lines,
                                           leader=leader, slot=slot)))
            options.sort(key=lambda item: item[0])
            prepared.append((person, color, lines, options))

        # Costs are independent per person, so when everyone's cheapest choice
        # is mutually clear that is already the joint optimum.
        chosen = None
        if all(options for _, _, _, options in prepared):
            first = [options[0][1] for _, _, _, options in prepared]
            rects = [option['rect'] or option['anchor_rect'] for option in first]
            if not any(intersection(a, b) for i, a in enumerate(rects) for b in rects[i+1:]):
                chosen = [dict(person=person, color=color, lines=lines, **option)
                          for (person, color, lines, _), option in zip(prepared, first)]
        if chosen is None:
            # Otherwise optimize assignments across all visible tracks together.
            beam = [(0.0, [], [])]
            for person, color, lines, options in prepared:
                next_beam = []
                for cost, picked, taken in beam:
                    for option_cost, option in options:
                        rect = option['rect'] or option['anchor_rect']
                        if any(intersection(rect, area) for area in taken):
                            continue
                        next_beam.append((cost + option_cost, picked + [option], taken + [rect]))
                    # Listing a person in the side panel is preferable to hiding
                    # text or overlapping labels.
                    next_beam.append((cost + self.EXTERNAL_COST, picked + [None], taken))
                next_beam.sort(key=lambda item: item[0])
                beam = next_beam[:self.beam_width]
            external = dict(rect=None, anchor_rect=None, label_mode='external', label_text=None,
                            label_lines=None, leader=False, slot=None)
            chosen = [dict(person=person, color=color, lines=lines, **(option or external))
                      for (person, color, lines, _), option in zip(prepared, beam[0][1])]
        self.previous = {item['person'].track_id: item['rect'] for item in chosen if item['rect']}
        self.previous_slot = {item['person'].track_id: item['slot'] for item in chosen if item['slot']}
        for item in chosen:
            track_id, mode = item['person'].track_id, item['label_mode']
            held_mode, held_frames = self.mode_state.get(track_id, (None, 0))
            self.mode_state[track_id] = (mode, held_frames + 1 if mode == held_mode else 0)
        return chosen

    def draw(self, frame, people, protected=(), roi=None):
        height, width = frame.shape[:2]
        placements = self.layout(people, (width, height), protected, roi)
        external = []
        for item in placements:
            p, color = item['person'], item['color']
            x1, y1, x2, y2 = map(int, p.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (15, 20, 25), 3)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        for item in placements:
            p, color, rect = item['person'], item['color'], item['rect']
            if rect is None:
                anchor = item['anchor_rect']
                if anchor:
                    ax1, ay1, ax2, ay2 = anchor
                    if item['leader']:
                        lx, ly, tx, ty = _leader_points(anchor, p.box)
                        cv2.line(frame, (lx, ly), (tx, ty), (15, 20, 25), 3, cv2.LINE_AA)
                        cv2.line(frame, (lx, ly), (tx, ty), color, 1, cv2.LINE_AA)
                    cv2.rectangle(frame, (ax1, ay1), (ax2, ay2), (24, 31, 40), -1)
                    cv2.rectangle(frame, (ax1, ay1), (ax1+2, ay2), color, -1)
                    for row, text in enumerate(item['label_lines']):
                        cv2.putText(frame, text, (ax1+self.COMPACT_PAD+2, ay1+12+row*12), self.FONT,
                                    self.SCALE, color, self.THICKNESS, cv2.LINE_AA)
                external.append(_external_entry(p, color, width, height, anchor,
                                                item['label_text'], item['leader']))
                continue
            x1, y1, x2, y2 = rect
            cv2.rectangle(frame, (x1, y1), (x2, y2), (24, 31, 40), -1)
            cv2.rectangle(frame, (x1, y1), (x1+2, y2), color, -1)
            for row, text in enumerate(item['lines']):
                cv2.putText(frame, text, (x1+self.PAD, y1+self.PAD+10+row*self.LINE_HEIGHT),
                            self.FONT, self.SCALE, (245, 247, 250), self.THICKNESS, cv2.LINE_AA)
        return external, placements
