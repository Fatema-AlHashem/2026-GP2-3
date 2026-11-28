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
    port = url.port or DEFAULT_PORTS[url.scheme]  # url.port raises ValueError when it is out of range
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
        """The registered browser checked in during the last 10 seconds."""
        with self.lock:
            return time.monotonic() - self.seen.get(link, -1e9) < 10

    def push(self, link, frame_time, frame):
        with self.lock:
            self.seen[link] = time.monotonic()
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
        params = ([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                   cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000],)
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
    """One reader owns the device and keeps only its latest decoded frame."""

    def __init__(self, source, camera_id, report_health):
        self.source = source
        self.report_health = report_health
        self.condition = threading.Condition()
        self.stopping = threading.Event()
        self.ended = False
        self.latest = None
        self.sequence = 0
        self.capture = None
        self.thread = threading.Thread(target=self._run, name=f'camera-capture-{camera_id}', daemon=True)

    def _opened(self, capture):
        # A browser camera waits for its first frame; close() must be able to interrupt that wait.
        with self.condition:
            self.capture = capture
        if self.stopping.is_set():
            capture.interrupt()

    def _run(self):
        capture = None
        try:
            started = time.perf_counter()
            next_health_report = 0
            capture, frame = _open_with_frame(self.source, self._opened)
            while frame is not None and not self.stopping.is_set():
                captured_at = time.monotonic()
                with self.condition:
                    self.sequence += 1
                    self.latest = (self.sequence, frame, captured_at, time.perf_counter() - started)
                    self.condition.notify_all()
                if captured_at >= next_health_report:
                    self.report_health('online')
                    next_health_report = captured_at + 10
                started = time.perf_counter()
                frame = _read_frame(capture)
        except Exception:
            logging.getLogger(__name__).exception('Live capture failed')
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
        with self.condition:
            if self.ended or self.stopping.is_set():
                return 'offline'
            if self.latest is None:
                if isinstance(self.source, BrowserSource) and not browser_frames.connected(self.source.link):
                    return 'offline'
                return 'checking'
            return 'online' if time.monotonic() - self.latest[2] < 6 else 'offline'
