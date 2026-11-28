"""Bounds for local replay input, shared by single, paired and batch uploads."""
from pathlib import Path
import math

import cv2


GIB = 1024 ** 3
MAX_PIXELS = 4096 * 2304
MAX_SECONDS = 12 * 60 * 60


class UploadTooLarge(ValueError):
    pass


def copy_limited(stream, path, limit):
    total = 0
    # Only unlink a file created by this call, including on a disconnected upload.
    with Path(path).open('xb') as target:
        try:
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise UploadTooLarge('Video exceeds its size limit')
                target.write(chunk)
        except BaseException:
            target.close()
            Path(path).unlink(missing_ok=True)
            raise
    return total


def probe_mp4(path):
    with Path(path).open('rb') as source:
        header = source.read(12)
    if len(header) != 12 or header[4:8] != b'ftyp':
        raise ValueError('Choose an MP4 video file')
    capture = cv2.VideoCapture()
    try:
        capture.open(str(path))
        width, height, frames, fps = (capture.get(key) for key in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS))
        if (not capture.isOpened() or not all(math.isfinite(v) and v > 0 for v in (width, height, frames, fps))
                or width * height > MAX_PIXELS or max(width, height) > 8192 or fps > 240
                or frames / fps > MAX_SECONDS):
            raise ValueError('Unsupported video dimensions, duration or frame rate')
        ok, frame = capture.read()
        if not ok or frame is None or frame.shape[0] * frame.shape[1] > MAX_PIXELS:
            raise ValueError('Cannot decode the first video frame')
        return dict(width=int(frame.shape[1]), height=int(frame.shape[0]), total_frames=int(frames), fps=fps)
    except cv2.error:
        raise ValueError('Cannot decode the uploaded video') from None
    finally:
        capture.release()
