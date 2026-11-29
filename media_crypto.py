"""Encryption at rest for Eyecept surveillance media and backups.

Algorithm and library
    AES-256-GCM from pyca/cryptography (OpenSSL). Nothing here is a new cipher or mode.

Envelope
    Every file gets its own random 256-bit file key. The file key is wrapped (AES-256-GCM) under a master key
    from the keyring, so master keys can be rotated by re-wrapping 48 bytes per file, without re-encrypting media.

Payload: the STREAM construction (Hoang, Reyhanitabar, Rogaway and Vizar, CRYPTO 2015), as used by age and by
    Tink's streaming AEAD. The plaintext is cut into fixed segments; segment i is sealed with
    nonce = prefix(7) || i (4 bytes) || last-flag (1 byte). Each segment is authenticated on its own, so a byte
    range can be decrypted without reading the whole file (video seeking), while modification, reordering,
    truncation or extension of any segment fails authentication.

Header (96 bytes, big-endian)
       0   8  magic b'EYECENC1'
       8  16  master key id (ASCII, NUL padded)
      24  12  wrap nonce
      36  48  file key wrapped under the master key (32-byte key + 16-byte tag)
      84   7  segment nonce prefix
      91   4  segment size (plaintext bytes per segment)
      95   1  reserved (0)
    The wrap is authenticated with AAD = header[0:24] + header[84:96] + b'|' + context. The context is the file's
    own name, so an encrypted file copied over, or renamed to, another evidence file fails authentication.

Keys never live next to the data. Sources, in order (``load_keyring``):
    1. EYECEPT_MEDIA_KEYRING = path of a keyring file (``*.dpapi`` on Windows is DPAPI-protected);
    2. the systemd credential ``eyecept-media-keys`` ($CREDENTIALS_DIRECTORY, decrypted by systemd into
       non-swappable memory only this service can read; see ops/media_keys.py);
    3. on Windows, %LOCALAPPDATA%\\Eyecept\\keys\\media-keys.dpapi (bound to the Windows account);
    4. when running as root on Linux, the sealed credential in /etc|/run/credstore.encrypted via systemd-creds.

Policy (EYECEPT_MEDIA_ENCRYPTION)
    required  new media is always encrypted; without a key nothing is written; unencrypted evidence is refused
              when read (EYECEPT_MEDIA_ALLOW_PLAINTEXT=1 permits it during a migration). Default in production.
    auto      encrypt when a keyring is available, otherwise store as before. Default elsewhere.
    off       store new media unencrypted (existing encrypted files remain readable with a key).
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import hmac
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

logger = logging.getLogger(__name__)

MAGIC = b'EYECENC1'
HEADER_SIZE = 96
TAG = 16
SEGMENT_SIZE = 64 * 1024
MIN_SEGMENT, MAX_SEGMENT = 4 * 1024, 16 * 1024 * 1024
KEYRING_FORMAT = 'eyecept-media-keyring'
CREDENTIAL_NAME = 'eyecept-media-keys'
CREDSTORES = ('/run/credstore.encrypted', '/etc/credstore.encrypted')
DPAPI_ENTROPY = b'eyecept-media-keyring-v1'
# Files up to this size are fully authenticated before the first byte is served (all alert evidence).
VERIFY_BEFORE_SERVING = 32 * 1024 * 1024


class MediaCryptoError(Exception):
    """Base class: every message is safe to show to an operator (no key material, no paths of keys)."""


class MediaKeyUnavailable(MediaCryptoError):
    """No keyring is loaded, or the file was encrypted with a key this server does not hold."""


class MediaIntegrityError(MediaCryptoError):
    """Authentication failed: wrong key, a renamed/swapped file, or a modified, truncated or damaged file."""


class MediaFormatError(MediaCryptoError):
    """Not an Eyecept encrypted file, or an unsupported version."""


class PlaintextMediaRefused(MediaCryptoError):
    """Policy 'required': an unencrypted evidence file was found where only encrypted files are accepted."""


def _aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:  # pragma: no cover - dependency is pinned in requirements and the lock file
        raise MediaKeyUnavailable('The cryptography library is not installed') from exc
    return AESGCM


def _invalid_tag():
    from cryptography.exceptions import InvalidTag
    return InvalidTag


# --------------------------------------------------------------------------------------------- keyring
class Keyring:
    """Master keys by id; one is active for new files. Older keys stay for decryption until retired."""

    def __init__(self, keys, active, source='memory', created=None):
        if active not in keys:
            raise MediaKeyUnavailable('The keyring has no active key')
        for kid, key in keys.items():
            if not (isinstance(kid, str) and 1 <= len(kid) <= 16 and kid.isascii() and kid.isalnum()):
                raise MediaFormatError('Invalid key id in keyring')
            if not (isinstance(key, bytes) and len(key) == 32):
                raise MediaFormatError('Keyring keys must be 256-bit')
        self.keys = dict(keys)
        self.active = active
        self.source = source
        self.created = dict(created or {})

    @staticmethod
    def new_key_id():
        return 'k' + time.strftime('%Y%m%d', time.gmtime()) + os.urandom(3).hex()

    @classmethod
    def generate(cls, source='generated'):
        kid = cls.new_key_id()
        return cls({kid: _aesgcm().generate_key(bit_length=256)}, kid, source,
                   {kid: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})

    def rotated(self):
        """A new keyring with a fresh active key; every existing key is kept for decryption."""
        kid = self.new_key_id()
        while kid in self.keys:
            kid = self.new_key_id()
        keys = dict(self.keys, **{kid: _aesgcm().generate_key(bit_length=256)})
        created = dict(self.created, **{kid: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        return Keyring(keys, kid, self.source, created)

    def without(self, kid):
        if kid == self.active:
            raise ValueError('The active key cannot be retired; rotate first')
        keys = {k: v for k, v in self.keys.items() if k != kid}
        return Keyring(keys, self.active, self.source, {k: v for k, v in self.created.items() if k != kid})

    def key(self, kid):
        try:
            return self.keys[kid]
        except KeyError:
            raise MediaKeyUnavailable(f'This file was encrypted with key {kid}, which is not loaded on this server') from None

    def fingerprint(self, kid):
        """Public, non-reversible identifier of a key (for status output and audit; reveals nothing)."""
        return hmac.new(self.key(kid), b'eyecept-key-fingerprint', hashlib.sha256).hexdigest()[:16]

    def describe(self):
        return {'source': self.source, 'active': self.active,
                'keys': [{'id': k, 'fingerprint': self.fingerprint(k), 'created': self.created.get(k)}
                         for k in sorted(self.keys)]}

    def dumps(self):
        return json.dumps({'format': KEYRING_FORMAT, 'version': 1, 'active': self.active,
                           'keys': {k: {'key': base64.b64encode(v).decode('ascii'), 'created': self.created.get(k)}
                                    for k, v in sorted(self.keys.items())}}, sort_keys=True).encode('ascii')

    @classmethod
    def loads(cls, data, source):
        try:
            doc = json.loads(data.decode('utf-8') if isinstance(data, (bytes, bytearray)) else data)
            if doc.get('format') != KEYRING_FORMAT or doc.get('version') != 1:
                raise MediaFormatError('Unsupported keyring format')
            keys, created = {}, {}
            for kid, entry in doc['keys'].items():
                keys[kid] = base64.b64decode(entry['key'], validate=True)
                created[kid] = entry.get('created')
            return cls(keys, doc['active'], source, created)
        except MediaCryptoError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError) as exc:
            raise MediaFormatError('The keyring is damaged or not an Eyecept keyring') from exc


# ------------------------------------------------------------------------------------------ DPAPI (Windows)
def _dpapi(data, protect):
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [('cbData', wintypes.DWORD), ('pbData', ctypes.POINTER(ctypes.c_char))]

    def blob(raw):
        buffer = ctypes.create_string_buffer(raw, len(raw))
        return Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer

    source, keep1 = blob(data)
    entropy, keep2 = blob(DPAPI_ENTROPY)
    out = Blob()
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # CRYPTPROTECT_UI_FORBIDDEN: never show a prompt; current-user scope.
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 0x1, ctypes.byref(out)):
        raise MediaKeyUnavailable('Windows could not open the protected keyring (wrong Windows account?)')
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def dpapi_protect(data):
    return _dpapi(data, True)


def dpapi_unprotect(data):
    return _dpapi(data, False)


def default_dpapi_path():
    base = os.environ.get('LOCALAPPDATA')
    return Path(base) / 'Eyecept' / 'keys' / 'media-keys.dpapi' if base else None


def read_keyring_file(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix.lower() == '.dpapi':
        if os.name != 'nt':
            raise MediaKeyUnavailable('DPAPI keyrings can only be opened on the Windows account that created them')
        return Keyring.loads(dpapi_unprotect(raw), f'dpapi:{path.name}')
    if os.name != 'nt' and path.stat().st_mode & 0o077:
        raise MediaKeyUnavailable('The keyring file is readable by other users; restrict it to the owner (chmod 600)')
    return Keyring.loads(raw, f'file:{path.name}')


def write_keyring_file(keyring, path):
    """Write a keyring: DPAPI-protected for *.dpapi, otherwise owner-only JSON. Never overwrites."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = keyring.dumps()
    if path.suffix.lower() == '.dpapi':
        data = dpapi_protect(data)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o600)
    with os.fdopen(fd, 'wb') as out:
        out.write(data)
    return path


def _systemd_creds_decrypt():
    for store in CREDSTORES:
        candidate = Path(store) / CREDENTIAL_NAME
        if candidate.is_file():
            result = subprocess.run(['systemd-creds', 'decrypt', f'--name={CREDENTIAL_NAME}', str(candidate), '-'],
                                    capture_output=True, timeout=30)
            if result.returncode != 0:
                raise MediaKeyUnavailable('systemd-creds could not unseal the media keyring')
            return Keyring.loads(result.stdout, f'credstore:{store}')
    return None


def load_keyring():
    """The keyring from the first available source, or None. Raises when a configured source is unusable."""
    explicit = os.environ.get('EYECEPT_MEDIA_KEYRING', '').strip()
    if explicit:
        try:
            return read_keyring_file(explicit)
        except FileNotFoundError:
            raise MediaKeyUnavailable('EYECEPT_MEDIA_KEYRING points to a missing keyring file') from None
    credentials = os.environ.get('CREDENTIALS_DIRECTORY', '').strip()
    if credentials and (Path(credentials) / CREDENTIAL_NAME).is_file():
        return Keyring.loads((Path(credentials) / CREDENTIAL_NAME).read_bytes(), f'systemd-credential:{CREDENTIAL_NAME}')
    if os.name == 'nt':
        default = default_dpapi_path()
        if default is not None and default.is_file():
            return read_keyring_file(default)
    elif hasattr(os, 'geteuid') and os.geteuid() == 0 and shutil.which('systemd-creds'):
        return _systemd_creds_decrypt()
    return None


# ------------------------------------------------------------------------------------------ policy / state
_lock = threading.Lock()
_state = {'loaded': False, 'keyring': None, 'error': None, 'warned': False}


def reset():
    """Forget the cached keyring (tests, key rotation)."""
    with _lock:
        _state.update(loaded=False, keyring=None, error=None, warned=False)


def production():
    return os.getenv('EYECEPT_ENV', 'local').strip().lower() == 'production'


def policy():
    value = os.getenv('EYECEPT_MEDIA_ENCRYPTION', '').strip().lower()
    if not value:
        return 'required' if production() else 'auto'
    if value not in ('required', 'auto', 'off'):
        raise MediaCryptoError('EYECEPT_MEDIA_ENCRYPTION must be required, auto or off')
    return value


def plaintext_allowed():
    if policy() != 'required':
        return True
    return os.getenv('EYECEPT_MEDIA_ALLOW_PLAINTEXT', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def get_keyring(required=False):
    with _lock:
        if not _state['loaded']:
            try:
                _state['keyring'] = load_keyring()
                _state['error'] = None if _state['keyring'] else 'No media keyring is configured'
            except MediaCryptoError as exc:
                _state['keyring'], _state['error'] = None, str(exc)
            except OSError as exc:
                _state['keyring'], _state['error'] = None, f'The media keyring could not be read ({exc.__class__.__name__})'
            _state['loaded'] = True
        ring, error = _state['keyring'], _state['error']
    if ring is None and required:
        raise MediaKeyUnavailable(error or 'No media keyring is configured')
    return ring


def use_keyring(keyring):
    """Install a keyring for this process (tests and maintenance tools)."""
    with _lock:
        _state.update(loaded=True, keyring=keyring, error=None if keyring else 'No media keyring is configured')


def encrypting():
    """True when new media must be written encrypted. Raises MediaKeyUnavailable when required but impossible."""
    mode = policy()
    if mode == 'off':
        return False
    ring = get_keyring(required=(mode == 'required'))
    if ring is None:
        with _lock:
            warn, _state['warned'] = not _state['warned'], True
        if warn:
            logger.warning('Media encryption: no keyring available; new evidence is stored unencrypted (policy auto)')
        return False
    return True


def status():
    mode = policy()
    ring = get_keyring()
    out = {'policy': mode, 'encrypting_new_media': bool(ring) and mode != 'off',
           'plaintext_evidence_allowed': plaintext_allowed(), 'algorithm': 'AES-256-GCM (STREAM, 64 KiB segments)'}
    if ring:
        out.update(ring.describe())
    else:
        out['error'] = _state['error']
    return out


def self_test(keyring=None):
    """Encrypt and decrypt a buffer in memory with the loaded keyring; raises on any failure."""
    ring = keyring or get_keyring(required=True)
    sample = os.urandom(3 * SEGMENT_SIZE + 123)
    sealed = encrypt_bytes(sample, 'self-test', keyring=ring)
    if decrypt_bytes(sealed, 'self-test', keyring=ring) != sample:
        raise MediaIntegrityError('Encryption self-test failed')
    return True


# ------------------------------------------------------------------------------------------ format
def _context(context):
    if isinstance(context, Path):
        context = context.name
    if not isinstance(context, str) or not context:
        raise ValueError('An encryption context (the file name) is required')
    return context.encode('utf-8')


def _nonce(prefix, index, last):
    if index >= 0xFFFFFFFF:
        raise OverflowError('File too large for the segment counter')
    return prefix + index.to_bytes(4, 'big') + (b'\x01' if last else b'\x00')


class EncryptingWriter(io.RawIOBase):
    """Write-only stream producing an EYECENC1 file on ``raw``. ``finish()`` (or close) seals the last segment."""

    def __init__(self, raw, context, keyring=None, segment_size=SEGMENT_SIZE):
        super().__init__()
        if not MIN_SEGMENT <= segment_size <= MAX_SEGMENT:
            raise ValueError('Unsupported segment size')
        ring = keyring or get_keyring(required=True)
        AESGCM = _aesgcm()
        kid = ring.active
        file_key = AESGCM.generate_key(bit_length=256)
        self._prefix = os.urandom(7)
        head = MAGIC + kid.encode('ascii').ljust(16, b'\x00')
        tail = self._prefix + segment_size.to_bytes(4, 'big') + b'\x00'
        wrap_nonce = os.urandom(12)
        wrapped = AESGCM(ring.key(kid)).encrypt(wrap_nonce, file_key, head + tail + b'|' + _context(context))
        raw.write(head + wrap_nonce + wrapped + tail)
        self._raw = raw
        self._aead = AESGCM(file_key)
        self._seg = segment_size
        self._buf = bytearray()
        self._index = 0
        self._finished = False
        self.plaintext_bytes = 0
        self.key_id = kid

    def writable(self):
        return True

    def _emit(self, chunk, last):
        self._raw.write(self._aead.encrypt(_nonce(self._prefix, self._index, last), bytes(chunk), None))
        self._index += 1

    def write(self, data):
        if self._finished:
            raise ValueError('write to a finished encrypted file')
        view = memoryview(data).cast('B')
        total, pos, seg = len(view), 0, self._seg
        while pos < total:
            if len(self._buf) == seg:
                # A full buffered segment is only known not to be the last once more data arrives.
                self._emit(self._buf, False)
                self._buf.clear()
            if not self._buf and total - pos > seg:
                self._emit(view[pos:pos + seg], False)
                pos += seg
                continue
            take = min(seg - len(self._buf), total - pos)
            self._buf += view[pos:pos + take]
            pos += take
        self.plaintext_bytes += total
        return total

    def finish(self):
        if not self._finished:
            self._emit(self._buf, True)
            self._buf.clear()
            self._finished = True

    def close(self):
        if not self.closed:
            try:
                self.finish()
            finally:
                super().close()


def _parse_header(header, context, keyring):
    if len(header) < HEADER_SIZE or header[:8] != MAGIC:
        raise MediaFormatError('Not an Eyecept encrypted file')
    try:
        kid = header[8:24].rstrip(b'\x00').decode('ascii')
    except UnicodeDecodeError:
        raise MediaIntegrityError('The encrypted file header is damaged') from None
    seg = int.from_bytes(header[91:95], 'big')
    if not kid.isalnum() or header[95] != 0 or not MIN_SEGMENT <= seg <= MAX_SEGMENT:
        raise MediaIntegrityError('The encrypted file header is damaged')
    ring = keyring or get_keyring(required=True)
    AESGCM = _aesgcm()
    try:
        file_key = AESGCM(ring.key(kid)).decrypt(header[24:36], header[36:84],
                                                  header[0:24] + header[84:96] + b'|' + _context(context))
    except _invalid_tag():
        raise MediaIntegrityError('Authentication failed: wrong key, a renamed or swapped file, '
                                  'or a modified file') from None
    return AESGCM(file_key), header[84:91], seg, kid


def _layout(total, seg):
    data = total - HEADER_SIZE
    if data < TAG:
        raise MediaIntegrityError('The encrypted file is truncated')
    count = -(-data // (seg + TAG))
    if data - (count - 1) * (seg + TAG) < TAG:
        raise MediaIntegrityError('The encrypted file is truncated or damaged')
    return count, data - TAG * count


class DecryptingReader(io.RawIOBase):
    """Seekable, read-only view of the plaintext of an EYECENC1 file. Every segment is authenticated before any
    of its bytes are returned, so unauthenticated plaintext is never released."""

    def __init__(self, source, context=None, keyring=None):
        super().__init__()
        if isinstance(source, (str, os.PathLike)):
            self._file = open(source, 'rb')
            context = context if context is not None else Path(source).name
        else:
            self._file = source
        try:
            header = self._file.read(HEADER_SIZE)
            self._aead, self._prefix, self._seg, self.key_id = _parse_header(header, context, keyring)
            total = os.fstat(self._file.fileno()).st_size if hasattr(self._file, 'fileno') else None
            if total is None:
                raise MediaFormatError('A seekable file is required')
            self._count, self.size = _layout(total, self._seg)
        except BaseException:
            self._file.close()
            raise
        self._pos = 0
        self._cached = (-1, b'')

    def readable(self):
        return True

    def seekable(self):
        return True

    def _segment(self, index):
        if self._cached[0] == index:
            return self._cached[1]
        last = index == self._count - 1
        self._file.seek(HEADER_SIZE + index * (self._seg + TAG))
        sealed = self._file.read(self._seg + TAG)
        if not last and len(sealed) != self._seg + TAG:
            raise MediaIntegrityError('The encrypted file is truncated')
        try:
            plain = self._aead.decrypt(_nonce(self._prefix, index, last), sealed, None)
        except _invalid_tag():
            raise MediaIntegrityError('Authentication failed: the encrypted file was modified or damaged') from None
        self._cached = (index, plain)
        return plain

    def readinto(self, buffer):
        view = memoryview(buffer).cast('B')
        written = 0
        while written < len(view) and self._pos < self.size:
            index, offset = divmod(self._pos, self._seg)
            plain = self._segment(index)
            n = min(len(view) - written, len(plain) - offset)
            view[written:written + n] = plain[offset:offset + n]
            written += n
            self._pos += n
        return written

    def readall(self):
        return self.read(max(0, self.size - self._pos))

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}.get(whence)
        if base is None:
            raise ValueError('invalid whence')
        target = base + offset
        if target < 0:
            raise ValueError('negative seek position')
        self._pos = target
        return target

    def tell(self):
        return self._pos

    def verify(self):
        """Authenticate every segment (raises MediaIntegrityError); keeps the current position."""
        for index in range(self._count):
            self._cached = (-1, b'')
            self._segment(index)
        return True

    def close(self):
        if not self.closed:
            try:
                self._file.close()
            finally:
                super().close()


def iter_decrypt_stream(stream, context, keyring=None, chunk=None):
    """Sequential decryption of a non-seekable stream (pipes, archives); yields authenticated plaintext."""
    header = _read_exact(stream, HEADER_SIZE)
    aead, prefix, seg, _ = _parse_header(header, context, keyring)
    size = seg + TAG
    current = _read_exact(stream, size, allow_short=True)
    index = 0
    while True:
        following = _read_exact(stream, size, allow_short=True) if len(current) == size else b''
        last = not following
        if len(current) < TAG or (not last and len(current) != size):
            raise MediaIntegrityError('The encrypted stream is truncated')
        try:
            yield aead.decrypt(_nonce(prefix, index, last), current, None)
        except _invalid_tag():
            raise MediaIntegrityError('Authentication failed: the encrypted stream was modified or damaged') from None
        if last:
            return
        current, index = following, index + 1


def _read_exact(stream, n, allow_short=False):
    parts, remaining = [], n
    while remaining:
        block = stream.read(remaining)
        if not block:
            break
        parts.append(block)
        remaining -= len(block)
    data = b''.join(parts)
    if len(data) < n and not allow_short:
        raise MediaIntegrityError('The encrypted stream is truncated')
    return data


def encrypt_bytes(data, context, keyring=None, segment_size=SEGMENT_SIZE):
    out = io.BytesIO()
    writer = EncryptingWriter(out, context, keyring, segment_size)
    writer.write(data)
    writer.finish()
    return out.getvalue()


def decrypt_bytes(data, context, keyring=None):
    return b''.join(iter_decrypt_stream(io.BytesIO(data), context, keyring))


def is_encrypted(path):
    try:
        with open(path, 'rb') as f:
            return f.read(8) == MAGIC
    except OSError:
        return False


# ------------------------------------------------------------------------------------------ files
@contextmanager
def encrypted_output(path, *, context=None, replace=False, keyring=None, fsync=False, segment_size=SEGMENT_SIZE):
    """Yield an EncryptingWriter; on success the encrypted file appears at ``path`` atomically.

    replace=False publishes with a hard link and fails if ``path`` exists (evidence is never overwritten);
    replace=True replaces it (migration, reserved placeholders). Nothing is left behind on failure.
    """
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.part', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as raw:
            writer = EncryptingWriter(raw, context if context is not None else path.name, keyring, segment_size)
            yield writer
            writer.finish()
            raw.flush()
            if fsync:
                os.fsync(raw.fileno())
        if replace:
            os.replace(temp, path)
        else:
            os.link(temp, path)
            os.unlink(temp)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def seal_file(source, destination, *, replace=False, keyring=None, fsync=False, context=None):
    """Encrypt the plaintext file ``source`` (a path, possibly a RAM file) into ``destination``."""
    with open(source, 'rb') as plain, encrypted_output(destination, replace=replace, keyring=keyring,
                                                        fsync=fsync, context=context) as writer:
        shutil.copyfileobj(plain, writer, 1024 * 1024)
        return writer.plaintext_bytes


def write_bytes(path, data, *, replace=True):
    """Store ``data`` at ``path``: encrypted when the policy says so, otherwise as before."""
    if encrypting():
        with encrypted_output(path, replace=replace) as writer:
            writer.write(data)
    elif replace:
        Path(path).write_bytes(data)
    else:
        with open(path, 'xb') as out:
            out.write(data)


def write_image(path, image, params=()):
    """Drop-in for cv2.imwrite: same encoder and parameters, the bytes are encrypted before they reach disk.

    Returns False (and logs) instead of writing plaintext when encryption is required but unavailable.
    """
    import cv2
    try:
        if not encrypting():
            return cv2.imwrite(str(path), image, list(params))
        ok, buffer = cv2.imencode(Path(path).suffix or '.jpg', image, list(params))
        if not ok:
            return False
        with encrypted_output(path, replace=True) as writer:
            writer.write(buffer.tobytes())
        return True
    except MediaKeyUnavailable as exc:
        logger.error('Evidence image %s not saved: %s', Path(path).name, exc)
    except OSError:
        logger.exception('Could not save evidence image %s', Path(path).name)
    return False


def open_media(path, *, evidence=True):
    """Readable, seekable binary handle of a stored file's original content (encrypted or not).

    Evidence that is unencrypted while the policy requires encryption is refused (PlaintextMediaRefused), so a
    file substituted on disk can never be shown as genuine evidence.
    """
    handle = open(path, 'rb')
    try:
        if handle.read(8) == MAGIC:
            handle.seek(0)
            return DecryptingReader(handle, Path(path).name)
        if evidence and not plaintext_allowed():
            raise PlaintextMediaRefused('This evidence file is not encrypted; an administrator must run the '
                                        'media encryption migration')
        handle.seek(0)
        return handle
    except BaseException:
        handle.close()
        raise


def read_media(path, *, evidence=True):
    with open_media(path, evidence=evidence) as handle:
        return handle.read()


def open_video_input(path):
    """What PyAV should open: the path itself for plaintext, a decrypting file object for encrypted media."""
    if is_encrypted(path):
        return DecryptingReader(path)
    return str(path)


class ScratchFile:
    """A private file for tools that need a real path (FFmpeg, OpenCV). On Linux it is an anonymous memfd: the
    plaintext stays in RAM (the server has no swap) and never reaches a disk. ``named=True`` is for tools that
    choose the container from the file extension (OpenCV's VideoWriter): a file in a private 0700 directory on
    the RAM-backed /dev/shm. Elsewhere (Windows) it is a file in a private temporary directory, removed on
    close."""

    def __init__(self, name='eyecept-media', named=False):
        self.fd = None
        self.directory = None
        if hasattr(os, 'memfd_create') and not named:
            self.fd = os.memfd_create(Path(name).name)
            self.path = f'/dev/fd/{self.fd}'
            self.pass_fds = (self.fd,)
            self.in_memory = True
            return
        ram = '/dev/shm' if os.name != 'nt' and os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK) else None
        self.directory = tempfile.mkdtemp(prefix='eyecept-scratch-', dir=ram)
        self.path = os.path.join(self.directory, Path(name).name)
        os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        self.pass_fds = ()
        self.in_memory = ram is not None

    def size(self):
        return os.fstat(self.fd).st_size if self.fd is not None else os.path.getsize(self.path)

    def open(self, mode='rb'):
        # Reopening the path gives an independent file offset (also for the memfd).
        return open(self.path, mode)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _PlainView:
    def __init__(self, path):
        self.path = str(path)
        self.pass_fds = ()

    def close(self):
        pass


@contextmanager
def plaintext_path(path, *, evidence=False):
    """A filesystem path holding the original content of ``path`` for path-only tools (ffprobe, OpenCV).

    Plaintext files are used in place. Encrypted files are decrypted into a ScratchFile (RAM on Linux) that is
    destroyed on exit. Use ``pass_fds`` of the yielded object when handing ``path`` to a subprocess.
    """
    if not is_encrypted(path):
        if evidence and not plaintext_allowed():
            raise PlaintextMediaRefused('This evidence file is not encrypted')
        yield _PlainView(path)
        return
    scratch = ScratchFile(Path(path).name)
    try:
        with DecryptingReader(path) as reader, scratch.open('wb') as out:
            shutil.copyfileobj(reader, out, 1024 * 1024)
        yield scratch
    finally:
        scratch.close()


def sha256_plaintext(path):
    """SHA-256 of a stored file's original content (decrypting when needed)."""
    digest = hashlib.sha256()
    with open_media(path, evidence=False) as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':  # pragma: no cover
    print(json.dumps(status(), indent=2, default=str))
    sys.exit(0)
