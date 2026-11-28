"""Per-stream identity guards used by Experiment D."""
import os

OVERLAP_THRESHOLD = 0.30
REASSESS = True
EXCLUSIVITY = True
FREEZE_UPDATES = True

def box_iou(a, b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=w*h
    denom=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-intersection
    return intersection/denom if denom else 0.0

def overlapping_assigned(boxes, ids, identities, threshold=OVERLAP_THRESHOLD):
    if not REASSESS: return set()
    invalid=set()
    for i in range(len(ids)):
        for j in range(i+1,len(ids)):
            if box_iou(boxes[i],boxes[j])>threshold:
                if ids[i] in identities: invalid.add(ids[i])
                if ids[j] in identities: invalid.add(ids[j])
    return invalid

def occupied(candidate, current_track, active_tracks, identities):
    if not EXCLUSIVITY or candidate is None: return False
    return any(t!=current_track and t in active_tracks and pair[0]==candidate for t,pair in identities.items())


class OverlapLossGuard:
    """Research heuristic: sustained mapped overlap then 2 missing frames.

    It intentionally does not claim to solve untracked or continuous takeovers.
    """
    def __init__(self):
        self.last_seen = {}
        self.streaks = {}
        self.signals = {}

    def update(self, frame, boxes, ids, identities):
        if not REASSESS:
            return set()
        current = set(ids)
        affected = set()
        # Use evidence established before the disappearance. Quarantine BOTH
        # sides including the lost track's map, so it cannot return with a stale ID.
        for pair, last_overlap in list(self.signals.items()):
            if frame - last_overlap > 12:
                self.signals.pop(pair, None)
                continue
            for lost, survivor in (pair, pair[::-1]):
                last = self.last_seen.get(lost)
                if (lost not in current and survivor in current and last is not None
                        and frame - last >= 2 and last_overlap >= last - 3):
                    affected.update(t for t in pair if t in identities)
                    self.signals.pop(pair, None)
                    break
        # Signals require two consecutive frames with both identities already
        # mapped and distinct. An unassigned/duplicate box alone cannot trigger.
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                if (a not in identities or b not in identities
                        or identities[a][0] == identities[b][0]
                        or box_iou(boxes[i], boxes[j]) <= OVERLAP_THRESHOLD):
                    continue
                pair = tuple(sorted((int(a), int(b))))
                prev_frame, streak = self.streaks.get(pair, (None, 0))
                streak = streak + 1 if prev_frame == frame - 1 else 1
                self.streaks[pair] = (frame, streak)
                if streak >= 2:
                    self.signals[pair] = frame
        self.last_seen.update({int(t): frame for t in ids})
        self.streaks = {p: value for p, value in self.streaks.items() if frame - value[0] <= 12}
        return affected


FAST_CONFIRM = True

def fast_confirmation_eligible(first_similarity, expected_id, best_id, best_score, runner_up_score):
    # An actual runner-up is required; no competitor does not establish margin.
    return (first_similarity >= 0.70 and expected_id == best_id and best_score >= 0.70
            and runner_up_score is not None and best_score - runner_up_score >= 0.10)
