"""Aspect-preserving frame sizing and coordinate transforms.

This module is not connected to the camera pipeline until all downstream
coordinate consumers have been migrated and verified.
"""
from dataclasses import dataclass
import math

import cv2


@dataclass(frozen=True)
class FrameTransform:
    source_width: int
    source_height: int
    target_width: int
    target_height: int

    def __post_init__(self):
        if min(self.source_width, self.source_height, self.target_width, self.target_height) <= 0:
            raise ValueError('Frame dimensions must be positive')

    @property
    def scale_x(self):
        return self.target_width / self.source_width

    @property
    def scale_y(self):
        return self.target_height / self.source_height

    def source_to_target(self, x, y):
        return x * self.scale_x, y * self.scale_y

    def target_to_source(self, x, y):
        return x / self.scale_x, y / self.scale_y

    def map_box_to_source(self, box):
        x1, y1 = self.target_to_source(box[0], box[1])
        x2, y2 = self.target_to_source(box[2], box[3])
        return (max(0, min(self.source_width, x1)), max(0, min(self.source_height, y1)),
                max(0, min(self.source_width, x2)), max(0, min(self.source_height, y2)))


def resize_frame(frame, max_side=None):
    """Return (frame, transform), optionally reducing its longest side.

    No crop, padding, or upscaling occurs. Integer rounding can introduce a
    subpixel aspect-ratio difference, so the actual x/y scales are retained.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError('Expected a nonempty H×W×3 image')
    height, width = frame.shape[:2]
    if max_side is not None and (isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 1):
        raise ValueError('max_side must be a positive integer or None')
    factor = min(1.0, max_side / max(height, width)) if max_side is not None else 1.0
    target_width = max(1, math.floor(width * factor + 0.5))
    target_height = max(1, math.floor(height * factor + 0.5))
    transform = FrameTransform(width, height, target_width, target_height)
    if (width, height) == (target_width, target_height):
        return frame, transform
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA), transform
