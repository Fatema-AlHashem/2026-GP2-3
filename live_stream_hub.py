"""Keep live monitoring independent of individual HTTP viewers and replay."""
import threading
import time

# While a camera delivers no new frame (reconnecting, stalled), each viewer receives a bare CRLF this often. The page's
# stream parser ignores it; writing it lets the server notice a viewer that has gone, so the viewer's request thread
# is released instead of waiting for frames that may not come (the hosted WSGI server has a fixed thread pool).
HEARTBEAT_SECONDS = 5.0
HEARTBEAT = bytes((13, 10))


class _LiveSession:
    def __init__(self, source_factory, config_key):
        self.source_factory = source_factory
        self.config_key = config_key
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = 0
        self.done = False
        self.stop_requested = False
        self.thread = threading.Thread(target=self._run, daemon=True, name='eyecept-live-stream')

    def _run(self):
        generator = None
        try:
            generator = self.source_factory()
            for frame in generator:
                with self.condition:
                    if self.stop_requested:
                        break
                    self.latest = frame
                    self.sequence += 1
                    self.condition.notify_all()
        finally:
            try:
                # A removed or disabled camera resolves to a plain empty iterator without close().
                close = getattr(generator, 'close', None)
                if close is not None:
                    close()
            finally:
                with self.condition:
                    self.done = True
                    self.condition.notify_all()

    def subscribe(self):
        sequence = 0
        idle_since = time.monotonic()
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.sequence != sequence or self.done or self.stop_requested, timeout=2)
                if self.stop_requested:
                    return
                frame = None
                if self.sequence != sequence:
                    sequence, frame = self.sequence, self.latest
                elif self.done:
                    return
            now = time.monotonic()
            if frame is not None:
                idle_since = now
                yield frame
            elif now - idle_since >= HEARTBEAT_SECONDS:
                idle_since = now
                yield HEARTBEAT


class LiveStreamHub:
    """One live worker per camera, shared by every viewer.

    Monitoring intent is kept separately from viewers: a camera is 'inactive' until an operator
    starts it, 'active' while it should monitor (with or without anyone watching), and 'paused'
    after an operator pauses it. Only an active camera may have a worker; opening a page,
    refreshing, another browser tab or a status poll never changes the intent.
    """
    def __init__(self, interrupt):
        self._interrupt = interrupt
        self._sessions = {}
        self._locks = {}
        self._lock = threading.Lock()
        self._intent = {}   # camera_id -> 'active' | 'paused'; absent means 'inactive'

    def _camera_lock(self, camera_id):
        with self._lock:
            return self._locks.setdefault(camera_id, threading.RLock())

    def _stop_locked(self, camera_id):
        session = self._sessions.get(camera_id)
        if session is None:
            return
        with session.condition:
            session.stop_requested = True
            session.condition.notify_all()
        if not session.done:
            self._interrupt(camera_id)
        session.thread.join(timeout=15)
        if session.thread.is_alive():
            raise TimeoutError(f'Camera {camera_id} is still releasing its connection')
        self._sessions.pop(camera_id, None)

    def stop(self, camera_id):
        with self._camera_lock(camera_id):
            self._stop_locked(camera_id)

    def configure(self, camera_id, update):
        """Serialize configuration and idle probes with this camera's worker."""
        with self._camera_lock(camera_id):
            return update()

    def is_running(self, camera_id):
        with self._camera_lock(camera_id):
            session = self._sessions.get(camera_id)
            return session is not None and not session.done

    def monitoring(self, camera_id):
        """'active', 'paused' or 'inactive' (never started since the server started)."""
        with self._camera_lock(camera_id):
            return self._intent.get(camera_id, 'inactive')

    def activate(self, camera_id, resolve=None):
        """An operator started live monitoring. With ``resolve`` the worker starts now, without a viewer."""
        with self._camera_lock(camera_id):
            self._intent[camera_id] = 'active'
            if resolve is not None:
                self._ensure_locked(camera_id, None, None, resolve)

    def pause(self, camera_id):
        """An operator paused monitoring: stop the worker; viewers and status polls cannot restart it."""
        with self._camera_lock(camera_id):
            # Recorded before stopping, so a viewer waiting on this lock cannot revive the worker.
            self._intent[camera_id] = 'paused'
            self._stop_locked(camera_id)

    def forget(self, camera_id):
        """The camera was disabled or removed: stop its worker and drop its intent."""
        with self._camera_lock(camera_id):
            self._intent.pop(camera_id, None)
            self._stop_locked(camera_id)

    def _ensure_locked(self, camera_id, source_factory, config_key, resolve):
        if resolve is not None:
            source_factory, config_key = resolve()
        session = self._sessions.get(camera_id)
        if session is not None and (session.done or session.stop_requested or session.config_key != config_key):
            self._stop_locked(camera_id)
            session = None
            if resolve is not None:
                source_factory, config_key = resolve()
        if session is None:
            session = _LiveSession(source_factory, config_key)
            self._sessions[camera_id] = session
            session.thread.start()
        return session

    def subscribe(self, camera_id, source_factory=None, config_key=None, *, resolve=None, require_active=False):
        with self._camera_lock(camera_id):
            # A viewer of a camera that is not being monitored gets nothing and starts nothing.
            if require_active and self._intent.get(camera_id) != 'active':
                return
            # Flask can delay starting this generator after constructing a
            # response. Resolve the mode only now, under the same lock used by
            # configuration updates, so an old response cannot revive a worker.
            session = self._ensure_locked(camera_id, source_factory, config_key, resolve)
        yield from session.subscribe()
