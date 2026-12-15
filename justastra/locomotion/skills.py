"""Body-frame velocity primitives with measured signed travel and unwrapped yaw."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MotionSample:
    x: float
    y: float
    yaw: float
    height: float
    tilt: float
    contact: bool


def angle_delta(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


class Motion:
    def __init__(self, first):
        self.first = self.previous = first
        self.forward = self.left = self.angle = self.path = 0.0

    def update(self, s):
        p = self.previous
        dx, dy = s.x - p.x, s.y - p.y
        da = angle_delta(s.yaw, p.yaw)
        heading = p.yaw + da / 2
        self.forward += math.cos(heading) * dx + math.sin(heading) * dy
        self.left += -math.sin(heading) * dx + math.cos(heading) * dy
        self.angle += math.degrees(da)
        self.path += math.hypot(dx, dy)
        self.previous = s
