"""Run both Eyecept generators in source presentation order with one private Managed ReID gallery.

Both feeds are analysed live-equivalently (see pipeline_runtime.LiveEquivalentPacer): each
camera's worker takes the newest frame of its feed when it becomes free, and one shared machine
analyses one frame at a time, as two live cameras on one computer would."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import threading
import time
import uuid

import av
import cv2
import numpy as np

from pipeline_runtime import LiveEquivalentPacer, SharedMachine, SourceFrame, VideoTimestampClock
from threat_levels import DepartureRule

EXPORT_FPS = 20


class _DecodedFrame:
    """A decoded source frame whose pixels are converted only if it is actually read."""
    __slots__ = ('raw', 'index', 'timestamp', 'timestamp_origin', '_pixels')

    def __init__(self, raw, index, timestamp, timestamp_origin):
        self.raw, self.index, self.timestamp, self.timestamp_origin = raw, index, timestamp, timestamp_origin
        self._pixels = None

    @property
    def pixels(self):
        if self._pixels is None:
            self._pixels = self.raw.to_ndarray(format='bgr24')
        return self._pixels


class TimelineCapture:
    """Decoded lookahead. Reading ahead never runs a detector or changes identity state."""
    def __init__(self, path, session):
        import media_crypto
        # Encrypted uploads are decoded straight from a decrypting file object (no plaintext copy).
        self._source = media_crypto.open_video_input(path)
        try:
            self.container = av.open(self._source)
        except BaseException:
            if not isinstance(self._source, str):
                self._source.close()
            raise
        try:
            self.stream = self.container.streams.video[0]
            self.decoder = iter(self.container.decode(self.stream))
            self.clock = VideoTimestampClock(float(self.stream.average_rate or 0))
            self.session = session
            self.origin = None
            self.next_frame = self.current_frame = None
            self._following = None     # the frame after next_frame, decoded only to decide skipping
            self.skipped = 0           # source frames passed over since the last read
            self.last_end = 0.0
            self.index = 0
            self.open = True
            self.advance()
            if self.next_frame is None:
                raise ValueError('The MP4 has no decodable video frames')
        except BaseException:
            self.container.close()
            if not isinstance(self._source, str):
                self._source.close()
            raise

    def _decode(self):
        raw = next(self.decoder, None)
        if raw is None:
            return None
        seconds = float(raw.pts * raw.time_base) if raw.pts is not None and raw.time_base else None
        if self.origin is None and seconds is not None:
            self.origin = seconds
        self.index += 1
        stamp, origin = self.clock.resolve(self.index, (seconds-self.origin)*1000 if seconds is not None else None)
        duration = float(raw.duration*raw.time_base) if raw.duration and raw.time_base else 1/self.clock.fps
        self.last_end = stamp + duration
        return _DecodedFrame(raw, self.index, stamp, origin)

    def advance(self):
        self.next_frame, self._following = self._following or self._decode(), None

    def skip_superseded(self, superseded):
        """Live-equivalent selection: pass over next_frame while the frame after it is already available."""
        while self.next_frame is not None:
            if self._following is None:
                self._following = self._decode()
            if self._following is None or not superseded(self._following.timestamp):
                return
            self.next_frame, self._following = self._following, None
            self.skipped += 1

    def read(self):
        if self.next_frame is None:
            return False, None
        frame = self.next_frame
        self.current_frame = SourceFrame(frame.pixels, frame.index, frame.timestamp, self.session,
                                         frame.timestamp_origin, self.skipped)
        self.skipped = 0
        self.advance()
        return True, self.current_frame.pixels

    def get(self, key):
        return self.clock.fps if key == cv2.CAP_PROP_FPS else 0

    def isOpened(self):
        return self.open

    def release(self):
        if self.open:
            self.open = False
            self.container.close()
            if not isinstance(self._source, str):
                self._source.close()


def clock_label(seconds):
    minutes, second = divmod(max(0, seconds), 60)
    return f'{int(minutes):02d}:{second:05.2f}'


def compose(images, captured, ended, names, now, tile):
    width, height = tile
    screen = np.full((height + 38, width*2, 3), (26, 24, 22), np.uint8)
    for i, im in enumerate(images):
        left = width * i
        caption = f'{names[i]}   {clock_label(captured[i])}'
        if ended[i]:
            caption += '   |   Feed ended'
        cv2.putText(screen, caption, (left+12,26), cv2.FONT_HERSHEY_SIMPLEX, .62, (240,241,243), 1, cv2.LINE_AA)
        if ended[i] or im is None:
            message = 'Feed ended' if ended[i] else 'Awaiting first frame'
            cv2.putText(screen, message, (left + width//2 - 65, 38 + height//2), 0, .7, (197,199,203), 1, cv2.LINE_AA)
            continue
        h,w = im.shape[:2]
        scale = min(width/w, height/h)
        sw,sh = max(1,round(w*scale)),max(1,round(h*scale))
        x,y = left+(width-sw)//2,38+(height-sh)//2
        screen[y:y+sh,x:x+sw] = cv2.resize(im,(sw,sh),interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return screen


def render_pair(sources, folder, *, gate=lambda: None, preview=None, frame_report=None, model=None,
                departure_rule=DepartureRule(), fixed_processing_seconds=None):
    """Render one complete CFR movie. Source observations retain independent VFR timestamps.

    ``fixed_processing_seconds`` replaces the measured analysis time in frame selection (tests)."""
    import camera
    import operating_profile as profile
    if model is None:
        model = profile.HAND if profile.production() else 'yolo_single_conf025'
    profile.validate_selection(model, 'managed')
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    gallery = {'gallery': {}, 'next_id': 1, 'lock': threading.RLock(), 'mode': 'managed'}
    run_id = uuid.uuid4().hex
    captures, pipelines = [], []
    images, captured = [None,None], [0.,0.]
    partial, final = folder/'rendering.mp4', folder/'combined.mp4'
    if final.exists() or partial.exists():
        raise FileExistsError('Select an unused simulation directory')
    with ExitStack() as stack:
        identity_log = stack.enter_context((folder/'identity.jsonl').open('x',encoding='utf-8'))
        def diag(event, fields):
            identity_log.write(json.dumps({'event':event, **fields}, default=str)+'\n')
        token = camera.simulation_identity_log.set(diag)
        stack.callback(camera.simulation_identity_log.reset, token)
        names = [s['name'] for s in sources]
        for i, source in enumerate(sources):
            capture = TimelineCapture(source['path'],run_id)
            stack.callback(capture.release)
            captures.append(capture)
            cid = i + 1
            state_key = (cid,run_id)
            def forget(key=state_key):
                with camera.camera_states_lock:
                    camera.replay_camera_states.pop(key, None)
            stack.callback(forget)
            if source.get('roi'):
                camera.set_roi(*source['roi'],camera_id=cid,replay=True,session_id=run_id)
            config = dict(model=model, reid_mode='managed', session_id=run_id, video=str(source['path']),
                          original_filename='camera-'+str(cid)+'.mp4', head_arrows=True,
                          simulation_gallery=gallery, simulation_output=str(folder/('feed-'+str(cid))),
                          live_equivalent_frames=True, **departure_rule.settings())
            generator = camera.generate_frames(None,cid,frame_source=capture,debug_config_override=config)
            stack.callback(generator.close)
            pipelines.append(generator)
        width = max(480,min(1280,max(c.next_frame.pixels.shape[1] for c in captures)))
        height = max(270,min(720,max(c.next_frame.pixels.shape[0] for c in captures)))
        tile = (width + width%2, height + height%2)
        # With media encryption on, the side-by-side MP4 is assembled in a ScratchFile (RAM on Linux) and stored
        # encrypted when complete; otherwise it is written to the job folder as before.
        import media_crypto
        scratch = stack.enter_context(media_crypto.ScratchFile('combined.mp4')) if media_crypto.encrypting() else None
        output = stack.enter_context(av.open(scratch.path if scratch else str(partial),'w',format='mp4',
                                             options={'movflags':'+faststart'}))
        stream = output.add_stream('libx264',rate=EXPORT_FPS)
        stream.width,stream.height = tile[0]*2,tile[1]+38
        stream.pix_fmt = 'yuv420p'
        stream.options = {'preset':'veryfast','crf':'18'}
        tick = 0
        # One worker per camera, one machine analysing a frame at a time.
        machine = SharedMachine()
        pacers = [LiveEquivalentPacer(fixed_processing_seconds, machine) for _ in captures]
        while True:
            gate()
            now = tick/EXPORT_FPS
            while True:
                # Each feed's candidate is its newest frame when its worker is free; frames are
                # analysed in the order the workers take them, never before their source time.
                waiting = []
                for i, c in enumerate(captures):
                    c.skip_superseded(pacers[i].superseded)
                    if c.next_frame is not None:
                        waiting.append((pacers[i].grab_time(c.next_frame.timestamp), i))
                if not waiting:
                    break
                _,i = min(waiting)
                if captures[i].next_frame.timestamp > now + 1e-8:
                    break
                gate()
                started = time.perf_counter()
                try:
                    image,meta = next(pipelines[i])
                except StopIteration as exc:
                    raise RuntimeError('A camera pipeline stopped before its source ended') from exc
                pacers[i].finished(meta['timestamp'], time.perf_counter() - started, meta.get('dropped_before', 0))
                images[i],captured[i] = image,meta['timestamp']
                if frame_report:
                    frame_report(i,meta)
            ended = [c.next_frame is None and now+1e-8 >= c.last_end for c in captures]
            if all(ended):
                break
            gate()
            canvas = compose(images,captured,ended,names,now,tile)
            for packet in stream.encode(av.VideoFrame.from_ndarray(canvas,format='bgr24')):
                output.mux(packet)
            if preview and (tick%4 == 0):
                preview(canvas,now)
            tick += 1
        for packet in stream.encode():
            output.mux(packet)
        if scratch is not None:
            output.close()
            media_crypto.seal_file(scratch.path, final)
    if not final.exists():
        partial.replace(final)
    return final
