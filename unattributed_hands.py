"""Conservative continuity for hand detections without a confirmed owner (diagnostics only).

The keys identify observations, not people. A hand is continued only for a unique strong overlap
with unchanged candidate-person evidence across adjacent processed frames; source gaps require
stronger overlap and remain time bounded. Ambiguous matches or an observed missing hand start a new
observation, never a UID.

The observation key is recorded in the frame metadata (``unattributed_observation``) only. It does
NOT key the hand-ROI timer: on the test videos these observations broke apart almost every frame
during contact and occlusion, which restarted the interaction and raised a new Low alert each time
(up to ~90 in 3 s) and prevented any Medium / High escalation. Unowned hands are timed by the single
UNATTRIBUTED machine instead (``person_behaviour.roi_subject_for_hand``).
"""


PREFIX = 'UNATTRIBUTED_HAND_'


def _iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


class UnattributedHandTracker:
    """Unique box continuity; it never establishes hand ownership.

    Adjacent source frames retain the original strict quarter-second gate. A
    reported source-index gap can continue a detection only with stronger IoU
    and within the ROI machine's existing maximum observed step of 0.5 seconds.
    An actually processed frame without the hand always breaks continuity.
    """
    def __init__(self, min_iou=0.5, max_gap_seconds=0.25,
                 dropped_min_iou=0.7, dropped_max_gap_seconds=0.5):
        self.min_iou, self.max_gap_seconds = min_iou, max_gap_seconds
        self.dropped_min_iou, self.dropped_max_gap_seconds = dropped_min_iou, dropped_max_gap_seconds
        self.previous = {}
        self.last_frame = None
        self.last_time = None
        self.next_id = 1

    def reset(self):
        self.previous.clear()
        self.last_frame = self.last_time = None

    def update(self, items, frame, timestamp):
        """Return association-index -> unowned observation subject.

        Items contain `index`, `box`, `candidates`. An absent call must be
        represented as an empty list so gaps cannot inherit another hand.
        """
        items = [dict(item, candidates=tuple(sorted(str(c) for c in item.get('candidates', ()))))
                 for item in items]
        elapsed = None if self.last_time is None else timestamp - self.last_time
        frame_delta = None if self.last_frame is None else frame - self.last_frame
        adjacent = frame_delta == 1 and elapsed is not None and 0 <= elapsed <= self.max_gap_seconds
        dropped = (frame_delta is not None and frame_delta > 1 and elapsed is not None
                   and 0 < elapsed <= self.dropped_max_gap_seconds + 1e-9)
        old = self.previous if adjacent or dropped else {}
        min_iou = self.dropped_min_iou if dropped else self.min_iou
        edges = {i: [subject for subject, prev in old.items()
                     if prev['candidates'] == item['candidates'] and _iou(prev['box'], item['box']) >= min_iou]
                 for i, item in enumerate(items)}
        reverse = {subject: [i for i, candidates in edges.items() if subject in candidates]
                   for subject in old}
        current, assignments = {}, {}
        for i, item in enumerate(items):
            matches = edges[i]
            if len(matches) == 1 and len(reverse[matches[0]]) == 1:
                subject = matches[0]
            else:
                subject = f'{PREFIX}{self.next_id}'
                self.next_id += 1
            current[subject] = {'box': list(item['box']), 'candidates': item['candidates']}
            assignments[item['index']] = subject
        self.previous, self.last_frame, self.last_time = current, frame, timestamp
        return assignments
