"""Names and atomically reserves paired annotated recordings."""
import ntpath
import os
import re


def safe_stem(filename):
    name = ntpath.basename((filename or '').replace('/', '\\'))
    stem = ntpath.splitext(name)[0]
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', stem).strip(' .')
    if not stem:
        stem = 'recording'
    if re.match(r'^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)', stem, re.I):
        stem = '_' + stem
    return stem[:160].rstrip(' .') or 'recording'


def remove_empty(path):
    """Remove only a placeholder created by the current unsuccessful attempt."""
    try:
        if os.path.isfile(path) and os.path.getsize(path) == 0:
            os.unlink(path)
    except OSError:
        pass


def reserve_pair(root, filename):
    """Atomically reserve <stem>__RunNN.mp4 and <stem>__RunNN.jsonl.

    Run numbers start at 01 and skip any number already used by either file,
    so an existing recording is never overwritten or renamed.
    """
    videos = os.path.join(root, 'videos', 'new')
    metadata = os.path.join(root, 'metadata', 'new')
    os.makedirs(videos, exist_ok=True)
    os.makedirs(metadata, exist_ok=True)
    stem = safe_stem(filename)
    number = 1
    while True:
        candidate = f'{stem}__Run{number:02d}'
        video = os.path.join(videos, candidate + '.mp4')
        sidecar = os.path.join(metadata, candidate + '.jsonl')
        try:
            fd = os.open(video, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            number += 1
            continue
        os.close(fd)
        try:
            fd = os.open(sidecar, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        except FileExistsError:
            remove_empty(video)
            number += 1
            continue
        except BaseException:
            remove_empty(video)
            raise
        return video, sidecar
