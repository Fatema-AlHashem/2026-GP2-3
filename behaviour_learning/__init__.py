"""Eyecept behavioural learning layer (advisory only).

Collects numeric behavioural features for Level 2 / Level 3 alerts, stores operator feedback, trains a logistic
regression from Confirmed / Behavioral False Positive feedback and shows its assessment inside the existing alert.
It never creates, suppresses, delays, downgrades or cancels an alert and never changes a threat level.

Switch:  set EYECEPT_BEHAVIOUR_LEARNING=off before starting Eyecept to disable the whole layer (see config.py).
Docs:    behaviour_learning/README.md
"""
from . import config

__all__ = ['open_stream', 'config']


def _pose_worker():
    if not config.POSE_ENABLED:
        return None
    try:
        from .pose import PoseWorker
        return PoseWorker.create()
    except Exception as exc:                               # body pose is optional
        print(f'[BEHAVIOUR] body pose unavailable ({type(exc).__name__}: {exc}); continuing without it', flush=True)
        return None


def open_stream(camera_id, replay=False):
    """Collector for one camera stream, or None when the layer is off. Never raises."""
    try:
        if config.MODE == 'off':
            return None
        if replay and not config.REPLAY_LOG:
            # MP4 replay / batch / paired replay: nothing is collected and nothing is loaded, unless a log file was
            # requested explicitly. Replay never writes to the operational database.
            return None
        from .service import StreamLayer, file_sink
        if replay:
            return StreamLayer(camera_id, source='replay', sink=file_sink(config.REPLAY_LOG), pose=_pose_worker())
        return StreamLayer(camera_id, source='live', pose=_pose_worker())
    except Exception as exc:
        print(f'[BEHAVIOUR] disabled for camera {camera_id} ({type(exc).__name__}: {exc})', flush=True)
        return None
