"""Record and prepare browser-playable alert evidence."""
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import threading

from model.evidence import regular_under


logger = logging.getLogger(__name__)
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
H264 = ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-threads', '2', '-pix_fmt', 'yuv420p']
PAD = 'pad=ceil(iw/2)*2:ceil(ih/2)*2'
MP4 = ['-movflags', '+faststart', '-f', 'mp4']
conversion_lock = threading.Lock()


class ClipError(ValueError):
    """No playable video could be prepared from the source."""


class ClipToolError(RuntimeError):
    """The server could not run the media tools or store their result."""


def run_tool(command, timeout):
    try:
        return subprocess.run(command, capture_output=True, text=True, encoding='utf-8',
                              errors='replace', timeout=timeout, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ClipToolError(f'Could not run {command[0]}') from exc


@lru_cache(maxsize=4)
def has_h264_encoder(executable):
    result = run_tool([executable, '-hide_banner', '-encoders'], timeout=5)
    return result.returncode == 0 and any('libx264' in line.split() for line in result.stdout.splitlines())


class AlertClipWriter:
    """Encode annotated frames once and publish the file only after finalization."""

    def __init__(self, filename, fps, size):
        self.path = Path(filename)
        width, height = size
        self.frame_shape = (height, width, 3)
        self.staged = None
        self.process = None
        self.fallback = None
        self.frames = 0
        self.failed = False
        try:
            with tempfile.NamedTemporaryFile(prefix=f'.{self.path.stem}.', suffix='.mp4',
                                             dir=self.path.parent, delete=False) as output:
                self.staged = Path(output.name)
            encoder = shutil.which('ffmpeg')
            if encoder and has_h264_encoder(encoder):
                self.process = subprocess.Popen(
                    [encoder, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                     '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{width}x{height}',
                     '-framerate', str(fps), '-i', 'pipe:0', '-an', '-filter_threads', '1',
                     '-vf', PAD, *H264, *MP4, str(self.staged)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, creationflags=NO_WINDOW,
                )
                return
        except (OSError, ClipToolError):
            logger.exception('Could not start the H.264 writer for %s', self.path)
        if self.staged is not None:
            import cv2

            logger.warning('Recording %s with the fallback encoder. FFmpeg with libx264 is required for H.264.', self.path)
            try:
                self.fallback = cv2.VideoWriter(str(self.staged), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            except cv2.error:
                logger.exception('Could not start the fallback writer for %s', self.path)

    def isOpened(self):
        return not self.failed and (self.process is not None or
                                    (self.fallback is not None and self.fallback.isOpened()))

    def write(self, frame):
        if self.failed or frame.shape != self.frame_shape:
            return
        try:
            if self.process is not None:
                data = memoryview(frame).cast('B') if frame.flags.c_contiguous else frame.tobytes()
                self.process.stdin.write(data)
            else:
                self.fallback.write(frame)
            self.frames += 1
        except OSError:
            self.failed = True
            logger.exception('Could not write alert video %s', self.path)

    def release(self):
        if self.staged is None:
            return
        staged, self.staged = self.staged, None
        if self.process is not None:
            try:
                self.process.stdin.close()
            except OSError:
                self.failed = True
            try:
                self.failed |= self.process.wait(timeout=10) != 0
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                self.failed = True
        elif self.fallback is not None:
            self.fallback.release()
        try:
            if not staged.stat().st_size:
                staged.unlink()
            elif self.frames and not self.failed:
                # Publish atomically and fail if an evidence file already occupies the destination.
                os.link(staged, self.path)
                staged.unlink()
            else:
                logger.error('Could not finalize %s. Recording data retained at %s', self.path, staged)
        except OSError:
            logger.exception('Could not publish %s. Recording data retained at %s', self.path, staged)


@lru_cache(maxsize=1024)
def probe_clip(path, version):
    result = run_tool(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-f', 'mov', '-show_entries',
                       'format=format_name:stream=codec_type,codec_name,codec_tag_string,pix_fmt,width,height,nb_frames',
                       '-of', 'json', str(path)], timeout=10)
    if result.returncode == 0:
        info = json.loads(result.stdout)
        video = next((stream for stream in info.get('streams', ()) if stream.get('codec_type') == 'video'), None)
        if video and video.get('width', 0) > 0 and video.get('height', 0) > 0:
            h264 = (video.get('codec_tag_string') == 'avc1' and video.get('codec_name') == 'h264'
                    and video.get('pix_fmt') in ('yuv420p', 'yuvj420p') and video.get('nb_frames') != '0')
            audio = next((stream for stream in info['streams'] if stream.get('codec_type') == 'audio'), None)
            mp4 = 'mp4' in info.get('format', {}).get('format_name', '').split(',')
            return mp4, h264, audio is None or audio.get('codec_name') == 'aac'
    logger.warning('Unreadable alert video %s: %s', path, result.stderr.strip()[:1000])
    raise ClipError('The clip is incomplete or unreadable.')


def legacy_reference(path, prefix, frame_number):
    """Read stream headers from a finalized clip from the same recording session."""
    candidates = []
    for sibling in path.parent.glob(f'{prefix}*_1.mp4'):
        frame = sibling.name.removeprefix(prefix).removesuffix('_1.mp4')
        if frame.isascii() and frame.isdecimal() and int(frame) < frame_number:
            candidates.append((int(frame), sibling))
    for _, sibling in sorted(candidates, reverse=True)[:5]:
        if not regular_under(path.parent, sibling):
            continue
        result = run_tool(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-f', 'mov',
                           '-select_streams', 'v:0', '-show_entries',
                           'stream=codec_tag_string,avg_frame_rate,extradata', '-show_data',
                           '-of', 'json', str(sibling)], timeout=10)
        if result.returncode != 0:
            continue
        streams = json.loads(result.stdout).get('streams', [])
        if streams and streams[0].get('codec_tag_string') == 'mp4v':
            stream = streams[0]
            rate = stream.get('avg_frame_rate', '')
            data = stream.get('extradata', '')
            if data and re.fullmatch(r'[1-9]\d*/[1-9]\d*', rate):
                header = b''.join(bytes.fromhex(line.split(': ', 1)[1].split('  ', 1)[0])
                                  for line in data.splitlines() if ': ' in line)
                if header.startswith(b'\x00\x00\x01\xb0'):
                    return header, rate
    raise ClipError('The recording is incomplete and a matching video header could not be found.')


@contextmanager
def legacy_video_input(path, directory):
    """Recover MPEG-4 frames from a legacy Eyecept clip interrupted before its index was written."""
    name = re.fullmatch(r'(roi_\d+_\d+_[0-9a-f]{8}_)(\d+)_1\.mp4', path.name)
    with path.open('rb') as source:
        prefix = source.read(48)
        # This is the layout of the interrupted OpenCV MP4 writer. The zero-sized
        # mdat extends to EOF, and the group start code identifies MPEG-4 video.
        if (not name or prefix[:8] != b'\x00\x00\x00\x1cftyp'
                or prefix[28:48] != b'\x00\x00\x00\x08free\x00\x00\x00\x00mdat\x00\x00\x01\xb3'):
            raise ClipError('The clip is incomplete or unreadable.')
        header, rate = legacy_reference(path, name[1], int(name[2]))
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.m4v', delete=False) as output:
            staged = Path(output.name)
            try:
                output.write(header)
                source.seek(44)
                shutil.copyfileobj(source, output)
                output.close()
                # The container timestamps are gone. Use the original constant rate
                # and one timestamp per decoded frame to keep FFmpeg from dropping frames.
                yield (['-f', 'm4v', '-framerate', rate, '-err_detect', 'explode', '-i', str(staged)],
                       ['-r', rate, '-vf', f'settb=expr=1/({rate}),setpts=N,{PAD}'])
            finally:
                output.close()
                staged.unlink(missing_ok=True)


def browser_clip(path):
    """Reuse compatible sources or one cached MP4 derivative per source version."""
    try:
        source_stat = path.stat()
        version = (source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
        if not source_stat.st_size:
            raise ClipError('The clip is empty.')
        key = hashlib.sha256(repr((path.name, version)).encode()).hexdigest()
        target = path.parent / '.browser-clips' / f'{key}.mp4'
        recovered = target.with_suffix('.recovered.mp4')
        for cached in (target, recovered):
            if regular_under(path.parent, cached):
                return cached
        try:
            mp4, h264, compatible_audio = probe_clip(path, version)
            media_input = nullcontext((['-f', 'mov', '-i', str(path)], [] if h264 else ['-vf', PAD]))
        except ClipError:
            target = recovered
            mp4, h264, compatible_audio = False, False, True
            media_input = legacy_video_input(path, target.parent)
        if mp4 and h264 and compatible_audio:
            return path

        with conversion_lock:
            if regular_under(path.parent, target):
                return target
            encoder = shutil.which('ffmpeg')
            if not encoder or (not h264 and not has_h264_encoder(encoder)):
                raise ClipToolError('FFmpeg with libx264 is required to prepare this clip')
            target.parent.mkdir(exist_ok=True)
            cache_stat = target.parent.lstat()
            if (not stat.S_ISDIR(cache_stat.st_mode)
                    or getattr(cache_stat, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ClipToolError('The clip cache directory is unavailable')
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.mp4', delete=False) as output:
                staged = Path(output.name)
            try:
                with media_input as (input_options, timing_and_filters):
                    result = run_tool(
                        [encoder, '-v', 'error', '-nostdin', '-y', '-protocol_whitelist', 'file',
                         '-fflags', '+discardcorrupt', '-threads', '2',
                         *input_options, '-map', '0:v:0', '-map', '0:a:0?', '-filter_threads', '1',
                         *timing_and_filters, *(['-c:v', 'copy'] if h264 else H264),
                         '-c:a', 'copy' if compatible_audio else 'aac',
                         '-abort_on', 'empty_output_stream', *MP4, str(staged)], timeout=120)
                if result.returncode != 0:
                    logger.warning('Could not convert alert video %s: %s', path, result.stderr.strip()[:1000])
                    raise ClipError('A playable MP4 could not be made from this clip.')
                try:
                    os.link(staged, target)
                except FileExistsError:
                    if not regular_under(path.parent, target):
                        raise  # Only accept a regular file published by a concurrent request.
                return target
            finally:
                staged.unlink(missing_ok=True)
    except OSError as exc:
        raise ClipToolError('Could not read or store the clip') from exc
