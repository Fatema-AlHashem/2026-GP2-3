"""Decode live frames and track capture health independently of inference."""

import http.client
import ipaddress
import logging
import os
import re
import socket
import threading
import time
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import cv2


# Private camera networks. 100.64.0.0/10 is the shared (CGNAT) range Tailscale assigns to tailnet devices: a phone
# keeps the same Tailscale address on any Wi-Fi, and the range is never routed on the public internet.
TAILSCALE_NETWORK = ipaddress.ip_network('100.64.0.0/10')
TAILSCALE_V6_NETWORK = ipaddress.ip_network('fd7a:115c:a1e0::/48')
LAN_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in
                     ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', 'fc00::/7')) + (TAILSCALE_NETWORK,)
# Tailscale's own service address (MagicDNS and the local client) is never a camera.
TAILSCALE_SERVICE = (ipaddress.ip_address('100.100.100.100'), ipaddress.ip_address('fd7a:115c:a1e0::53'))
DEFAULT_PORTS = {'http': 80, 'https': 443, 'rtsp': 554}
HOSTNAME = re.compile(r'(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*\.?')
SHORTHAND = re.compile(r'([A-Za-z0-9.-]+)(?::([0-9]{1,5}))?(/[^\s?#]*)?')
# Common stream paths of IP camera apps and cameras, tried in this order for an address without a path.
STREAM_PATHS = ('/video', '/stream.mjpg', '/mjpg/video.mjpg', '/video.mjpg', '/mjpeg', '/videostream.cgi',
                '/stream', '/')
HIDDEN = '****'
BROWSER_PREFIX = 'browser:'
BROWSER_SOURCE = re.compile(r'browser:([0-9a-f]{24}):([^\x00-\x1f\x7f]{1,120})')


def _setting(name, default, low, high):
    try:
        return min(high, max(low, float(os.getenv(name, default))))
    except ValueError:
        return float(default)


# Network camera timeouts (FFmpeg). A stalled read ends the connection; the capture reconnects in place.
OPEN_TIMEOUT_MS = int(_setting('EYECEPT_CAMERA_OPEN_TIMEOUT_MS', 4000, 1000, 30000))
READ_TIMEOUT_MS = int(_setting('EYECEPT_CAMERA_READ_TIMEOUT_MS', 4000, 1000, 30000))
# Connection health as the interface reports it.
SLOW_AFTER = 2.5          # seconds without a new frame while the connection is open: 'slow'
STALE_AFTER = 6.0         # ... longer: the picture is out of date (a read timeout is about to reconnect)
OFFLINE_AFTER = _setting('EYECEPT_CAMERA_OFFLINE_AFTER', 20, 5, 600)  # an outage this long is logged and recorded
# The interface shows a lost connection as 'offline' (PBI-15) as soon as a reconnection attempt fails (the camera refuses
# or is unreachable), or once the outage lasts this long. A dropped connection that reopens within it stays
# 'reconnecting', so a temporary hiccup is never shown as Offline. Late frames on an open connection are 'slow'.
OFFLINE_DISPLAY_AFTER = _setting('EYECEPT_CAMERA_OFFLINE_DISPLAY_S', 1.0, 0.0, 30)
BROWSER_SILENT_AFTER = 5.0   # a browser camera's computer that has not checked in for this long is 'offline' (was 10 s)
FROZEN_AFTER = 8.0        # identical decoded pictures for this long: the camera app is sending a frozen picture
RECONNECT_DELAYS = (0.5, 1.0, 2.0, 3.0, 5.0)  # between reconnection attempts; the last one repeats


def production():
    return os.getenv('EYECEPT_ENV', 'local').lower() == 'production'


def private_camera_address(address):
    """True for a private LAN address or a Tailscale (100.64.0.0/10) address."""
    return any(address in net for net in LAN_NETWORKS)


def camera_display(source):
    """The address as the interface shows it: passwords and query values are replaced by ****."""
    if not source:
        return source
    browser = BROWSER_SOURCE.fullmatch(source)
    if browser:
        return browser[2]
    if '://' not in source:
        return source if not any(c in source for c in '@?#') else ''
    try:
        url = urlsplit(source)
        host = url.netloc.rpartition('@')[2]
        if url.username is not None or url.password is not None:
            host = f'{HIDDEN}@{host}'
        query = '&'.join(f'{key}={HIDDEN}' if value else key
                         for key, value in parse_qsl(url.query, keep_blank_values=True))
        return urlunsplit((url.scheme, host, url.path, query, ''))
    except ValueError:
        return ''


def expand_shorthand(text):
    """'192.168.1.5:8080', '192.168.1.5' or 'camera.local:8080/stream' as a URL; None if it is not one.
    Without a path the historical default '/video' (IP Webcam) is used, so saved addresses keep their meaning."""
    match = SHORTHAND.fullmatch(text)
    if not match or '://' in text:
        return None
    host, port, path = match[1], match[2], match[3]
    port = int(port) if port else None
    if port is not None and not 1 <= port <= 65535:
        return None
    scheme = 'rtsp' if port in (554, 8554) else 'https' if port == 443 else 'http'
    if path is None:
        path = '/' if scheme == 'rtsp' else '/video'
    return f'{scheme}://{host}{f":{port}" if port else ""}{path}'


def _route_source(address, port):
    """The local address the kernel would send from to reach ``address`` (no packet is sent)."""
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as probe:
        probe.connect((str(address), port))
        return ipaddress.ip_address(probe.getsockname()[0].split('%')[0])


def check_camera_address(address, port, approved=False):
    """Refuse destinations a camera can never be; on the hosted server only Tailscale peers (devices or approved
    subnet routes) and public internet addresses are cameras. The server itself, the hosting provider's network,
    cloud metadata (link-local) and loopback services are refused."""
    if (getattr(address, 'ipv4_mapped', None) or address.is_link_local or address.is_multicast
            or address.is_unspecified or address.is_reserved or address in TAILSCALE_SERVICE):
        raise ValueError('This network destination is unavailable for cameras.')
    if address.is_loopback:
        if production():
            raise ValueError("The server's own addresses cannot be used as a camera.")
        return
    if not production():
        if address.is_global or private_camera_address(address):
            return
        raise ValueError('This network destination is unavailable for cameras.')
    try:
        via = _route_source(address, port)
    except OSError:
        raise ValueError(f'The server has no network route to {address}.') from None
    if via == address:
        raise ValueError("The server's own addresses cannot be used as a camera.")
    if via in TAILSCALE_NETWORK or via in TAILSCALE_V6_NETWORK or approved:
        return
    if address.is_global and not private_camera_address(address):
        return
    raise ValueError(f'The server cannot reach {address} on a local network. Connect that network to Tailscale '
                     'with a subnet router, or use the camera\'s Tailscale or public address.')


def camera_addresses(host, port):
    """Every address ``host`` resolves to (an IP literal is itself)."""
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    if not HOSTNAME.fullmatch(host):
        raise ValueError('Enter a valid camera host name or IP address.')
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise ValueError(f'The camera host name {host} could not be found.') from None
    return sorted({ipaddress.ip_address(info[4][0].split('%')[0]) for info in infos}, key=str)


def _checked_url(source):
    """Validate an HTTP(S)/RTSP camera URL; returns (url, addresses, port)."""
    url = urlsplit(source)
    # A password may be percent-encoded; the host part may not (no IPv6 zone identifiers).
    if (url.scheme not in DEFAULT_PORTS or not url.hostname or url.fragment or '#' in source
            or '%' in url.netloc.rpartition('@')[2] or '\\' in source
            or any(ord(c) < 33 or ord(c) > 126 for c in source)):
        raise ValueError('Enter an IP address and port, an HTTP(S)/RTSP stream URL, or a USB camera index.')
    port = url.port if url.port is not None else DEFAULT_PORTS[url.scheme]
    if port == 0:
        raise ValueError('Enter a camera port between 1 and 65535.')
    allowed = {u.strip() for u in os.getenv('EYECEPT_ALLOWED_CAMERA_URLS', '').split(',') if u.strip()}
    addresses = camera_addresses(url.hostname, port)
    for address in addresses:
        check_camera_address(address, port, approved=source in allowed)
    return url, addresses, port


class BrowserSource:
    """A webcam on a registered computer, streamed by its browser (hosted server)."""
    __slots__ = ('link',)

    def __init__(self, link):
        self.link = link

    def __eq__(self, other):
        return isinstance(other, BrowserSource) and other.link == self.link

    def __hash__(self):
        return hash(('browser', self.link))

    def __str__(self):
        return 'browser-camera'

    __repr__ = __str__


def browser_source(link, label):
    return f'{BROWSER_PREFIX}{link}:{label}'


def live_source(source, camera_type):
    """Resolve a stored USB index, browser camera, IP Webcam address, or explicit stream URL."""
    source = (source or '').strip()
    if camera_type == 'usb':
        browser = BROWSER_SOURCE.fullmatch(source)
        if browser:
            return BrowserSource(browser[1])
        if re.fullmatch(r'[0-9]{1,10}', source) and int(source) <= 2**31 - 1 and not production():
            return int(source)
    if camera_type == 'ip' and source and not any(c.isspace() for c in source):
        if '://' not in source:
            source = expand_shorthand(source) or ''
        if source:
            _checked_url(source)
            return source
    raise ValueError('Enter an IP address and port, an HTTP(S)/RTSP stream URL, or a USB camera index.')


def _stream_answers(address, port, scheme, host_header, path, timeout):
    """True when ``path`` answers with an image stream (redirects are never followed)."""
    connection_class = http.client.HTTPSConnection if scheme == 'https' else http.client.HTTPConnection
    kwargs = {'timeout': timeout}
    if scheme == 'https':
        import ssl
        kwargs['context'] = ssl._create_unverified_context()  # cameras use self-signed certificates
    connection = connection_class(str(address), port, **kwargs)
    try:
        connection.request('GET', path, headers={'Host': host_header, 'User-Agent': 'Eyecept'})
        response = connection.getresponse()
        kind = (response.getheader('Content-Type') or '').lower()
        return response.status == 200 and kind.startswith(('multipart/x-mixed-replace', 'image/jpeg', 'video/'))
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def normalize_camera_source(text, timeout=4.0, budget=12.0):
    """A new IP camera entry as it will be saved. Full URLs and short addresses are kept as typed (a short address
    means '/video', as before). For a short address without a path whose camera streams on another common path, that
    full URL is saved instead. Requests go to the checked address only, and redirects are not followed. Remote
    cameras behind Tailscale can take over a second to answer, so the search may take up to ``budget`` seconds."""
    deadline = time.monotonic() + budget
    text = (text or '').strip()
    url_text = expand_shorthand(text) if '://' not in text else None
    if not url_text:
        return text
    url, addresses, port = _checked_url(url_text)
    if url.scheme == 'rtsp' or SHORTHAND.fullmatch(text)[3] is not None:
        return text
    address = addresses[0]
    try:
        socket.create_connection((str(address), port), timeout=timeout).close()
    except OSError:
        return text  # not reachable now: saved as typed, like before
    for path in STREAM_PATHS:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            break
        if _stream_answers(address, port, url.scheme, url.netloc, path, min(3.0, remaining)):
            return text if path == '/video' else urlunsplit((url.scheme, url.netloc, path, '', ''))
    return text


class BrowserCapture:
    """The frames one registered browser sends for a live worker; read() waits for the next one."""

    def __init__(self, hub, link):
        self.hub = hub
        self.link = link
        self.condition = threading.Condition()
        self.frame = None
        self.frame_time = None
        self.received = None
        self.fresh = False
        self.stopped = False

    def offer(self, frame_time, frame):
        with self.condition:
            # Several uploads are in flight: keep only newer frames (a new browser tab may start earlier).
            if self.frame_time is not None and self.frame_time - 5000 < frame_time <= self.frame_time:
                return
            self.frame, self.frame_time, self.received, self.fresh = frame, frame_time, time.monotonic(), True
            self.condition.notify_all()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.fresh or self.stopped)
            if self.stopped:
                return False, None
            self.fresh = False
            return True, self.frame

    def interrupt(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()

    def release(self):
        self.interrupt()
        self.hub.closed(self)

    def isOpened(self):
        return not self.stopped


class BrowserFrames:
    """Frames pushed by registered browsers, handed to the live worker that is waiting for them. The browser opens
    its camera only while a worker waits here (an operator started monitoring)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.captures = {}
        self.seen = {}
        # link -> browser clock (ms) of the report that its camera ended (unplugged) or could not be opened; None when
        # the report carried no time. Present while the camera is lost.
        self.lost = {}

    def open(self, link):
        with self.lock:
            previous = self.captures.get(link)
            capture = self.captures[link] = BrowserCapture(self, link)
        if previous is not None:
            previous.interrupt()
        return capture

    def closed(self, capture):
        with self.lock:
            if self.captures.get(capture.link) is capture:
                del self.captures[capture.link]

    def wanted(self, link):
        with self.lock:
            return link in self.captures

    def touch(self, link):
        with self.lock:
            self.seen[link] = time.monotonic()

    def connected(self, link):
        """The registered browser checked in during the last BROWSER_SILENT_AFTER seconds (it checks in every second and
        with every frame, so this is about 5 missed check-ins: the camera computer lost its connection or closed Eyecept)."""
        with self.lock:
            return time.monotonic() - self.seen.get(link, -1e9) < BROWSER_SILENT_AFTER

    def report_device_lost(self, link, frame_time=None):
        """The registered browser says its camera stopped (unplugged, or it could not be opened): Offline at once,
        until a frame captured AFTER this report arrives (PBI-15). ``frame_time`` is the browser's clock at the report."""
        with self.lock:
            self.seen[link] = time.monotonic()
            self.lost[link] = frame_time

    def device_lost(self, link):
        with self.lock:
            return link in self.lost

    def push(self, link, frame_time, frame):
        with self.lock:
            self.seen[link] = time.monotonic()
            if link in self.lost:
                stopped_at = self.lost[link]
                if stopped_at is not None and frame_time <= stopped_at:
                    # Captured before the browser reported the camera stopped, but delivered late (it was still
                    # uploading): stale. It must not make the camera look online again, so it is not shown either.
                    return True
                del self.lost[link]
            capture = self.captures.get(link)
        if capture is None:
            return False
        capture.offer(frame_time, frame)
        return True


browser_frames = BrowserFrames()


def _read_frame(capture):
    ok, frame = capture.read()
    return frame if ok and frame is not None and frame.size else None


def _open_with_frame(source, on_open=None):
    if isinstance(source, BrowserSource):
        capture = browser_frames.open(source.link)
        if on_open is not None:
            on_open(capture)
        frame = _read_frame(capture)
        if frame is None:
            capture.release()
            return None, None
        return capture, frame
    if isinstance(source, int):
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if os.name == 'nt' else (cv2.CAP_ANY,)
        params = ()
    else:
        backends = (cv2.CAP_FFMPEG,)
        params = ([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                   cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS],)
    for backend in backends:
        capture = cv2.VideoCapture()
        frame = None
        try:
            if capture.open(source, backend, *params):
                frame = _read_frame(capture)
                if frame is not None:
                    return capture, frame
        except cv2.error:
            logging.getLogger(__name__).warning('Live capture backend %s failed', backend)
        finally:
            if frame is None:
                capture.release()
    return None, None


def probe_live_camera(source):
    if isinstance(source, BrowserSource):
        return browser_frames.connected(source.link)
    capture, frame = _open_with_frame(source)
    if capture is not None:
        capture.release()
    return frame is not None


class LiveCapture:
    """One reader owns the device and keeps only its latest decoded frame.

    A network or USB camera that stops delivering (a stalled read, a dropped connection, an unplugged device, a camera
    app that was paused) is reopened in place with a short back-off until it answers again or monitoring stops. The AI
    pipeline, its identities and its ROI therefore keep running through temporary interruptions, and recovery does not
    depend on an open browser page. Only one connection to the camera exists at a time: the old connection is released
    before a new one is opened. A browser camera is never reopened here; its frames simply resume.
    """

    def __init__(self, source, camera_id, report_health):
        self.source = source
        self.camera_id = camera_id
        self.report_health = report_health
        self.condition = threading.Condition()
        self.stopping = threading.Event()
        self.ended = False
        self.latest = None
        self.sequence = 0
        self.capture = None
        self.lost_since = None        # start of the current outage (monotonic); None while connected
        self.outage_failed = False    # a reconnection attempt in this outage failed (refused or unreachable)
        self.outage_voluntary = False  # this outage is Eyecept's own reconnect after a frozen picture
        self.reported_offline = False
        self.reconnects = 0
        self.interval = None          # smoothed seconds between frames
        self.frozen = False
        self._signature = None
        self._signature_since = 0.0
        self._signature_frames = 0
        self._frozen_retried = False
        self.thread = threading.Thread(target=self._run, name=f'camera-capture-{camera_id}', daemon=True)

    def _opened(self, capture):
        # A browser camera waits for its first frame; close() must be able to interrupt that wait.
        with self.condition:
            self.capture = capture
        if self.stopping.is_set():
            capture.interrupt()

    def _check_frozen(self, frame, now):
        """True once per episode in which the decoded picture stays identical for FROZEN_AFTER seconds (a real camera
        always shows sensor noise). The frames are still processed; the capture only tries one reconnection."""
        step_y, step_x = max(1, frame.shape[0] // 24), max(1, frame.shape[1] // 32)
        signature = hash(frame[::step_y, ::step_x].tobytes())
        if signature != self._signature:
            self._signature, self._signature_since, self._signature_frames = signature, now, 1
            self.frozen = self._frozen_retried = False
            return False
        self._signature_frames += 1
        if not self.frozen and now - self._signature_since >= FROZEN_AFTER and self._signature_frames >= 10:
            self.frozen = True
            if not self._frozen_retried:
                self._frozen_retried = True
                return True
        return False

    def _outage(self, failed=False, voluntary=False):
        now = time.monotonic()
        with self.condition:
            if self.lost_since is None:
                self.lost_since, self.outage_voluntary = now, voluntary
            self.outage_failed |= failed
            report = now - self.lost_since >= OFFLINE_AFTER and not self.reported_offline
            if report:
                self.reported_offline = True
        if report:
            logging.getLogger(__name__).warning('Camera %s unreachable for %.0f s; still reconnecting',
                                                self.camera_id, now - self.lost_since)
            self.report_health('offline')

    def _run(self):
        log = logging.getLogger(__name__)
        browser = isinstance(self.source, BrowserSource)
        capture = None
        attempt = 0
        try:
            while not self.stopping.is_set():
                started = time.perf_counter()
                capture, frame = _open_with_frame(self.source, self._opened)
                if frame is None:
                    capture = None
                    if browser:
                        break  # monitoring stopped, or another worker took over this browser camera
                    self._outage(failed=True)
                    if self.stopping.wait(RECONNECT_DELAYS[min(attempt, len(RECONNECT_DELAYS) - 1)]):
                        break
                    attempt += 1
                    continue
                connected_at = time.monotonic()
                with self.condition:
                    outage = None if self.lost_since is None else time.monotonic() - self.lost_since
                    if outage is not None:
                        self.reconnects += 1
                    self.lost_since, self.reported_offline, self.interval = None, False, None
                    self.outage_failed = self.outage_voluntary = False
                if outage is not None:
                    log.info('Camera %s reconnected after %.1f s', self.camera_id, outage)
                next_health_report = 0
                previous = None
                frozen_retry = False
                while frame is not None and not self.stopping.is_set():
                    captured_at = time.monotonic()
                    with self.condition:
                        self.sequence += 1
                        self.latest = (self.sequence, frame, captured_at, time.perf_counter() - started)
                        if previous is not None:
                            gap = captured_at - previous
                            self.interval = gap if self.interval is None else 0.8 * self.interval + 0.2 * gap
                        self.condition.notify_all()
                    previous = captured_at
                    if captured_at >= next_health_report:
                        self.report_health('online')
                        next_health_report = captured_at + 10
                    if not browser and self._check_frozen(frame, captured_at):
                        log.warning('Camera %s sends a frozen picture; reconnecting once', self.camera_id)
                        frozen_retry = True
                        break
                    started = time.perf_counter()
                    frame = _read_frame(capture)
                if browser or self.stopping.is_set():
                    break
                released, capture = capture, None
                released.release()  # the stalled connection is closed before the camera is opened again
                self._outage(voluntary=frozen_retry)
                if time.monotonic() - connected_at < 2.0:
                    # A camera that drops every connection at once is not hammered with new connections.
                    if self.stopping.wait(RECONNECT_DELAYS[min(attempt, len(RECONNECT_DELAYS) - 1)]):
                        break
                    attempt += 1
                else:
                    attempt = 0
        except Exception:
            log.exception('Live capture failed')
        finally:
            try:
                if capture is not None:
                    capture.release()
            finally:
                with self.condition:
                    self.ended = True
                    self.condition.notify_all()
                if not self.stopping.is_set():
                    self.report_health('offline')

    def start(self):
        self.thread.start()

    def close(self):
        self.stopping.set()
        with self.condition:
            capture = self.capture
        interrupt = getattr(capture, 'interrupt', None)
        if interrupt is not None:
            interrupt()
        # The reader releases its own native handle. A replacement must wait.
        self.thread.join()

    def wait_next(self, sequence):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != sequence or self.ended, timeout=0.5)
            return (self.latest if self.sequence != sequence else None), self.ended

    def status(self):
        """'online', 'slow' (frames arrive late or rarely), 'frozen' (the camera repeats one picture),
        'reconnecting' (a dropped connection is being reopened), 'offline' (the connection is lost: a reconnection
        attempt failed or the outage lasted OFFLINE_DISPLAY_AFTER; a browser camera that reported its device lost or
        stopped checking in; still retrying), or 'checking' (the first connection is being opened)."""
        with self.condition:
            if self.ended or self.stopping.is_set():
                return 'offline'
            now = time.monotonic()
            if isinstance(self.source, BrowserSource):
                if not browser_frames.connected(self.source.link) or browser_frames.device_lost(self.source.link):
                    return 'offline'
                if self.latest is None:
                    return 'checking'
                age = now - self.latest[2]
                return 'online' if age < SLOW_AFTER else 'slow' if age < STALE_AFTER else 'reconnecting'
            if self.lost_since is not None:
                lost_for = now - self.lost_since
                if self.outage_failed or lost_for >= OFFLINE_AFTER or (
                        not self.outage_voluntary and lost_for >= OFFLINE_DISPLAY_AFTER):
                    return 'offline'
                return 'reconnecting'
            if self.latest is None:
                return 'checking'
            age = now - self.latest[2]
            if age >= STALE_AFTER:
                return 'reconnecting'
            if self.frozen:
                return 'frozen'
            if age >= SLOW_AFTER or (self.interval is not None and self.interval > 0.75):  # under ~1.3 fps
                return 'slow'
            return 'online'
