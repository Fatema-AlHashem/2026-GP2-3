"""Deliver stored media to authorized browsers.

Encrypted files are decrypted on the fly, in memory, segment by segment: nothing decrypted is written to disk,
byte ranges (video seeking) work, and every response forbids browser and proxy caching. Access control stays
with the calling route; this module only turns an already-authorized file into a response.
"""
import mimetypes
from pathlib import Path
import unicodedata
from urllib.parse import quote

from flask import Response, request, send_file
from werkzeug.exceptions import RequestedRangeNotSatisfiable
from werkzeug.wsgi import FileWrapper

import media_crypto

NO_STORE = 'private, no-store, max-age=0'


def _disposition(response, as_attachment, download_name):
    # Same Content-Disposition rules as werkzeug.utils.send_file.
    try:
        download_name.encode('ascii')
        names = {'filename': download_name}
    except UnicodeEncodeError:
        simple = unicodedata.normalize('NFKD', download_name).encode('ascii', 'ignore').decode('ascii')
        names = {'filename': simple, 'filename*': "UTF-8''" + quote(download_name, safe="!#$&+-.^_`|~")}
    response.headers.set('Content-Disposition', 'attachment' if as_attachment else 'inline', **names)


def no_store(response):
    response.headers['Cache-Control'] = NO_STORE
    response.headers['Pragma'] = 'no-cache'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response


def send_media(path, *, mimetype=None, as_attachment=False, download_name=None, evidence=True):
    """Response carrying the original bytes of ``path``.

    Raises media_crypto.MediaCryptoError subclasses (key unavailable, failed authentication, unencrypted
    evidence refused by policy) before any byte is sent, for the caller to report with ``media_problem``.
    """
    path = Path(path)
    download_name = download_name or path.name
    mimetype = mimetype or mimetypes.guess_type(download_name)[0] or 'application/octet-stream'
    handle = media_crypto.open_media(path, evidence=evidence)
    if not isinstance(handle, media_crypto.DecryptingReader):
        handle.close()
        return no_store(send_file(path, mimetype=mimetype, as_attachment=as_attachment,
                                  download_name=download_name, conditional=True))
    try:
        if handle.size <= media_crypto.VERIFY_BEFORE_SERVING:
            handle.verify()  # a modified file fails here, before any header or byte is sent
        response = Response(FileWrapper(handle, 64 * 1024), mimetype=mimetype, direct_passthrough=True)
        response.content_length = handle.size
        _disposition(response, as_attachment, download_name)
        response = response.make_conditional(request.environ, accept_ranges=True, complete_length=handle.size)
        response.headers['Accept-Ranges'] = 'bytes'  # seeking is supported (also on the first, non-range answer)
    except RequestedRangeNotSatisfiable:
        handle.close()
        raise
    except BaseException:
        handle.close()
        raise
    return no_store(response)


def media_problem(exc):
    """(HTTP status, operator-safe message) for a media_crypto error. Messages never include key material."""
    if isinstance(exc, media_crypto.MediaKeyUnavailable):
        return 503, ('This evidence is encrypted and the decryption key is not available on the server. '
                     'Contact your administrator.')
    if isinstance(exc, media_crypto.PlaintextMediaRefused):
        return 409, ('This evidence file is stored unencrypted and was not displayed. An administrator must '
                     'complete the media encryption migration.')
    if isinstance(exc, (media_crypto.MediaIntegrityError, media_crypto.MediaFormatError)):
        return 422, ('This evidence file failed its integrity check (it may have been modified or damaged) '
                     'and was not displayed.')
    return 500, 'The evidence could not be opened.'
