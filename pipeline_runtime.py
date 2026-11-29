"""Source-frame metadata and timestamp validation shared by Eyecept streams."""
from dataclasses import dataclass
import math
import os


@dataclass(frozen=True)
class SourceFrame:
    pixels: object
    index: int  # 1-based source frame/capture sequence, not processed count
    timestamp: float  # seconds in this source's monotonic time domain
    session_id: str
    timestamp_origin: str
    dropped_before: int = 0


class VideoTimestampClock:
    """Validate decoder presentation times, estimating only invalid intervals.

    OpenCV/FFmpeg reports presentation time through CAP_PROP_POS_MSEC after a
    read. Zero is valid for the first frame. A duplicate/backwards/non-finite
    value is replaced using the nominal frame interval and explicitly marked.
    Estimated intervals cannot recover true variable-frame-rate timing.
    """
    def __init__(self, fps):
        self.fps = float(fps) if fps and math.isfinite(fps) and 1 <= fps <= 240 else 30.0
        self.fps_is_estimated = not (fps and math.isfinite(fps) and 1 <= fps <= 240)
        self.last = None
        self.last_index = None

    def resolve(self, index, position_ms):
        if index < 1 or (self.last_index is not None and index <= self.last_index):
            raise ValueError('source frame indexes must increase')
        try:
            pts = float(position_ms) / 1000.0
        except (TypeError, ValueError):
            pts = float('nan')
        valid = math.isfinite(pts) and pts >= 0 and (self.last is None or pts > self.last)
        if valid:
            timestamp, origin = pts, 'decoder_pts'
        elif self.last is None:
            timestamp, origin = (index - 1) / self.fps, 'estimated_fps'
        else:
            timestamp = self.last + (index - self.last_index) / self.fps
            origin = 'estimated_fps'
        self.last, self.last_index = timestamp, index
        return timestamp, origin


class MediaPipeTimestampClock:
    """MediaPipe VIDEO requires strictly increasing integral milliseconds."""
    def __init__(self):
        self.last = None

    def resolve(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid source timestamp')
        ms = int(round(seconds * 1000))
        if self.last is not None:
            ms = max(ms, self.last + 1)
        self.last = ms
        return ms


# Live analysis bridges at most this gap between two processed frames (ThreatLedger(2.5) in live mode).
LIVE_MAX_GAP_SECONDS = 2.5


class LiveEquivalentPacer:
    """Select recorded frames the way Eyecept's live camera worker selects camera frames.

    Live mode has no target analysis FPS. The capture thread keeps only the newest decoded
    camera frame (``LiveCapture``); whenever the worker finishes a frame it takes the newest
    frame captured by then, or waits for the next one if nothing newer exists yet. How many
    frames are analysed is therefore set by processing throughput, and every intermediate
    camera frame is dropped (``dropped_before``).

    For a recording this pacer keeps a virtual "worker free at" time in the video's own
    timeline: after a frame with source timestamp ``t`` is analysed in ``d`` seconds, the worker
    is free at ``max(free_at, t) + d``. The next frame analysed is the newest one whose timestamp
    is at or before that moment, else the next frame in the file. Frames are always analysed in
    chronological order and their source timestamps are never changed; skipped frames are
    decoded but never analysed. Nothing sleeps: when analysis is faster than the frame rate
    every frame is analysed, exactly as live would, and the replay simply finishes sooner.

    ``fixed_seconds`` replaces the measured processing time (deterministic tests, or emulating
    another machine's throughput). It never changes which models run or any threshold.

    ``machine`` (a ``SharedMachine``) is given to the pacers of several cameras replayed on one
    computer: each camera's worker takes its newest frame when it becomes free, but analysis
    runs one frame at a time, so a frame may wait for the other camera's analysis to finish.
    """

    def __init__(self, fixed_seconds=None, machine=None):
        if fixed_seconds is not None:
            fixed_seconds = float(fixed_seconds)
            if not math.isfinite(fixed_seconds) or fixed_seconds < 0:
                raise ValueError('fixed processing seconds must be a finite number >= 0')
        self.fixed_seconds = fixed_seconds
        self.machine = machine
        self.free_at = None
        self.analysed = 0
        self.skipped = 0
        self.busy_seconds = 0.0

    def superseded(self, next_timestamp):
        """True when a later source frame already exists at the moment the worker becomes free."""
        return self.free_at is not None and next_timestamp <= self.free_at

    def grab_time(self, timestamp):
        """When this worker takes the frame: as soon as it is free, or when the frame arrives."""
        return timestamp if self.free_at is None else max(self.free_at, timestamp)

    def finished(self, timestamp, measured_seconds, skipped_before=0):
        """Record one analysed frame; returns the processing time that was applied."""
        busy = self.fixed_seconds if self.fixed_seconds is not None else max(0.0, float(measured_seconds))
        start = self.grab_time(timestamp)
        if self.machine is not None:
            if self.machine.free_at is not None:
                start = max(start, self.machine.free_at)
            self.machine.free_at = start + busy
        self.free_at = start + busy
        self.analysed += 1
        self.skipped += int(skipped_before)
        self.busy_seconds += busy
        return busy


class SharedMachine:
    """The one computer that analyses several replayed cameras, one frame at a time."""
    def __init__(self):
        self.free_at = None


class PresentationVideoCapture:
    """Decode MP4 frames and their presentation timestamps using PyAV.

    ``read()`` returns every frame in order. ``read_newest(superseded)`` returns the newest frame
    that is not superseded (live-equivalent selection); frames it passes over are decoded but
    never converted to pixels. One decoded frame is held as lookahead.
    """
    def __init__(self, path):
        import av
        import media_crypto
        # Encrypted uploads are decoded straight from a decrypting file object: no plaintext copy is made.
        self._source = media_crypto.open_video_input(path)
        try:
            self.container = av.open(self._source)
        except BaseException:
            if not isinstance(self._source, str):
                self._source.close()
            raise
        self.stream = self.container.streams.video[0]
        self.frames = iter(self.container.decode(self.stream))
        self.fps = float(self.stream.average_rate) if self.stream.average_rate else 0.0
        self.position_ms = float('nan')
        self.first_pts_seconds = None
        self.opened = True
        self.decoded = 0          # source frames decoded so far (1-based index of the last one)
        self.source_index = 0     # 1-based source index of the frame last returned
        self._pending = None      # decoded lookahead frame, not yet returned
        self._pending_error = None
        self._last_estimate = None

    def _decode(self):
        """Next source frame as (raw, index, position_ms, estimated_seconds), or None at the end."""
        if self._pending_error is not None:
            return None
        try:
            raw = next(self.frames)
        except StopIteration:
            return None
        except Exception as exc:  # surface decoder errors on the following read, as before
            self._pending_error = exc
            return None
        self.decoded += 1
        if raw.pts is None or raw.time_base is None:
            position_ms = float('nan')
        else:
            seconds = float(raw.pts * raw.time_base)
            if self.first_pts_seconds is None:
                self.first_pts_seconds = seconds
            position_ms = (seconds - self.first_pts_seconds) * 1000.0
        # Selection only: an invalid or repeated PTS is placed one nominal frame later.
        estimate = position_ms / 1000.0
        nominal = 1.0 / (self.fps if 1 <= self.fps <= 240 else 30.0)
        if not math.isfinite(estimate) or (self._last_estimate is not None and estimate <= self._last_estimate):
            estimate = 0.0 if self._last_estimate is None else self._last_estimate + nominal
        self._last_estimate = estimate
        return raw, self.decoded, position_ms, estimate

    def read_newest(self, superseded):
        """Return (ok, pixels, skipped): the newest frame not superseded, and how many were passed over."""
        if not self.opened:
            return False, None, 0
        item, self._pending = self._pending or self._decode(), None
        if item is None:
            if self._pending_error is not None:
                error, self._pending_error = self._pending_error, None
                raise error
            return False, None, 0
        skipped = 0
        while True:
            following = self._decode()
            if following is None:
                break
            if superseded(following[3]):
                item = following
                skipped += 1
                continue
            self._pending = following
            break
        raw, self.source_index, self.position_ms, _ = item
        return True, raw.to_ndarray(format='bgr24'), skipped

    def read(self):
        ok, pixels, _ = self.read_newest(lambda _timestamp: False)
        return ok, pixels

    def get(self, property_id):
        import cv2
        if property_id == cv2.CAP_PROP_POS_MSEC:
            return self.position_ms
        if property_id == cv2.CAP_PROP_FPS:
            return self.fps
        return 0.0

    def isOpened(self):
        return self.opened

    def release(self):
        if self.opened:
            self.opened = False
            self._pending = None
            self.container.close()
            if not isinstance(self._source, str):
                self._source.close()


class FrameSequenceCapture:
    """Deterministic adapter for exercising the real pipeline with source frames."""
    def __init__(self, frames, fps=30.0):
        self.frames = iter(frames)
        self.fps = fps
        self.current_frame = None
        self.opened = True

    def read(self):
        if not self.opened:
            return False, None
        try:
            self.current_frame = next(self.frames)
        except StopIteration:
            return False, None
        return True, self.current_frame.pixels.copy()

    def get(self, property_id):
        import cv2
        if property_id == cv2.CAP_PROP_FPS:
            return self.fps
        if property_id == cv2.CAP_PROP_POS_MSEC and self.current_frame is not None:
            return self.current_frame.timestamp * 1000.0
        return 0.0

    def isOpened(self):
        return self.opened

    def release(self):
        self.opened = False

class PresentationWriter:
    """H.264 individual export with source presentation times, including variable-rate material."""
    def __init__(self, path, fps, size):
        import av
        from fractions import Fraction
        import media_crypto
        # With media encryption on, the MP4 is assembled in a ScratchFile (RAM on Linux) and encrypted into
        # ``path`` (the reserved placeholder) on release, so no plaintext recording is left on disk.
        self.path = path
        self.scratch = media_crypto.ScratchFile(os.path.basename(str(path))) if media_crypto.encrypting() else None
        try:
            self.container = av.open(self.scratch.path if self.scratch else path, 'w', format='mp4',
                                     options={'movflags': '+faststart'})
        except BaseException:
            if self.scratch is not None:
                self.scratch.close()
            raise
        try:
            self.clock = Fraction(1, 90000)
            self.stream = self.container.add_stream('libx264', rate=Fraction(fps).limit_denominator(1001))
            width, height = size
            self.stream.width, self.stream.height = width + width % 2, height + height % 2
            self.stream.pix_fmt = 'yuv420p'
            self.stream.codec_context.time_base = self.clock
            self.stream.options = {'preset': 'veryfast', 'crf': '18', 'bf': '0'}
            self.stream.codec_context.max_b_frames = 0
            self.pending = None
            self.nominal_duration = max(1, round(1 / fps / self.clock))
            self.first = None
            self.last = -1
        except BaseException:
            self.container.close()
            if self.scratch is not None:
                self.scratch.close()
            raise

    def isOpened(self):
        return self.container is not None

    def write(self, pixels, timestamp):
        import av
        import cv2
        if self.first is None:
            self.first = timestamp
        height, width = pixels.shape[:2]
        if width % 2 or height % 2:
            pixels = cv2.copyMakeBorder(pixels, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
        frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
        frame.pts = max(self.last + 1, round((timestamp-self.first) / self.clock))
        frame.time_base = self.clock
        self.last = frame.pts
        for packet in self.stream.encode(frame):
            self._next_packet(packet)

    def _next_packet(self, packet):
        if self.pending is not None:
            self.pending.duration = packet.pts - self.pending.pts
            self.container.mux(self.pending)
        self.pending = packet

    def release(self):
        if self.container is not None:
            try:
                for packet in self.stream.encode():
                    self._next_packet(packet)
                if self.pending is not None:
                    self.pending.duration = self.nominal_duration
                    self.container.mux(self.pending)
                    self.pending = None
            finally:
                self.container.close()
                self.container = None
                if self.scratch is not None:
                    import media_crypto
                    try:
                        if self.scratch.size():
                            media_crypto.seal_file(self.scratch.path, self.path, replace=True)
                    finally:
                        self.scratch.close()
                        self.scratch = None
