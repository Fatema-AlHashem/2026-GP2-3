"""Per-subject MediaPipe calibration and the existing continuous ROI timer.

MediaPipe returns at most one face. Unknown ownership never updates a person;
missing faces reset that person's continuous-looking interval, matching the
old timer's behavior. No identity is inferred by this module.
"""
from statistics import median


def viewer_direction(direction):
    """Translate the legacy subject-perspective label to image directions.

    The legacy ROI function maps Looking Left to a positive image x direction,
    so the operator-facing label and arrow must say RIGHT for the same decision.
    """
    return {'Looking Left': 'RIGHT', 'Looking Right': 'LEFT',
            'Looking Up': 'UP', 'Looking Down': 'DOWN',
            'Looking Forward': 'FORWARD'}.get(direction, direction)


def viewer_vector(direction):
    return {'RIGHT': (1.0, 0.0), 'LEFT': (-1.0, 0.0),
            'UP': (0.0, -1.0), 'DOWN': (0.0, 1.0),
            'FORWARD': (0.0, 0.0)}.get(viewer_direction(direction))


class MediapipeAttention:
    def __init__(self, sample_count, yaw_limit, up_limit, down_limit):
        self.sample_count = sample_count
        self.yaw_limit, self.up_limit, self.down_limit = yaw_limit, up_limit, down_limit
        self.calibrations = {}

    def classify(self, subject, pose):
        """Classify using only this subject's calibration samples, as before."""
        if subject is None or pose is None:
            return None
        item = self.calibrations.setdefault(subject, {'samples': [], 'neutral': None})
        yaw, pitch = float(pose['yaw']), float(pose['pitch'])
        if item['neutral'] is None:
            item['samples'].append((yaw, pitch))
            if len(item['samples']) >= self.sample_count:
                item['neutral'] = (median(v[0] for v in item['samples']),
                                   median(v[1] for v in item['samples']))
        if item['neutral'] is None:
            return {'direction': 'Calibrating...'}
        yaw_diff, pitch_diff = yaw - item['neutral'][0], pitch - item['neutral'][1]
        if yaw_diff < -self.yaw_limit:
            direction = 'Looking Left'
        elif yaw_diff > self.yaw_limit:
            direction = 'Looking Right'
        elif pitch_diff > self.down_limit:
            direction = 'Looking Down'
        elif pitch_diff < -self.up_limit:
            direction = 'Looking Up'
        else:
            direction = 'Looking Forward'
        return {'direction': direction, 'yaw_diff': yaw_diff, 'pitch_diff': pitch_diff}

    @staticmethod
    def advance(behaviour, now, visible, observed, facing, roi, suspended):
        """Advance only the confirmed owner's continuous timer for this frame.

        Missing/unowned faces reset continuous time, exactly as the former
        single-face timer did; an explicitly suspended identity stays frozen.
        """
        visible, suspended = set(visible), set(suspended)
        for subject in visible | set(behaviour.head):
            if subject in suspended:
                if subject in behaviour.head:
                    behaviour.head[subject]['mp_was_suspended'] = True
                continue
            state = behaviour.head.setdefault(subject, {})
            valid = subject == observed and roi is not None
            if valid and facing:
                start = state.get('mp_start')
                if state.get('mp_was_suspended') and start is not None:
                    # Resume from the accumulated duration, never count the
                    # unknown identity interval as face-visible attention.
                    start = now - state.get('total', 0.0)
                elif start is None or now-state.get('mp_last', now) > getattr(getattr(behaviour, 'ledger', None), 'max_gap', 2_500_000)/1e6:
                    start = now
                state.update(mp_start=start, mp_last=now, total=max(0.0, now - start), mode='FACING')
            else:
                state.update(mp_start=None, total=0.0,
                             mode='NO ROI' if roi is None else ('NOT FACING' if valid else 'NO HEAD'))
            state['mp_was_suspended'] = False
            if subject in visible:
                behaviour.head_seen[subject] = now
        for subject in list(behaviour.head):
            if subject not in visible and subject not in suspended:
                if now - behaviour.head_seen.get(subject, now) > behaviour.head_forget_seconds:
                    behaviour.head.pop(subject, None)
                    behaviour.head_seen.pop(subject, None)
