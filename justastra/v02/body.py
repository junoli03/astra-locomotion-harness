"""RGB-only rendering of calibrated robot motion geometry; never estimates clearance."""

import io
import math

import numpy as np
from PIL import Image, ImageDraw

from justastra.v02.geometry import rpy


def overlay(rgb, camera, odom, bounds, cfg):
    img = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    f = w / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2))
    mount = np.asarray(camera["position_relative_to_pelvis_m"])
    pitch = math.radians(camera["pitch_deg"])
    co, si = math.cos(pitch), math.sin(pitch)
    rotation = rpy(odom.roll, odom.pitch, 0.0)

    def project(x, y):
        bx, by, bz = rotation.T @ np.array([x, y, -odom.height]) - mount
        depth = co * bx + si * bz
        if depth <= 0.02:
            return None
        u, v = w / 2 - f * by / depth, h / 2 - f * (-si * bx + co * bz) / depth
        return (float(u), float(v)) if 0 <= u < w and 0 <= v < h else None

    (back, right), (front, left) = bounds
    margin = cfg["body_margin_m"]
    back -= margin
    right -= margin
    front += margin
    left += margin
    step = cfg["body_step_m"]
    turn = math.radians(cfg["body_turn_deg"])

    def line(points, color):
        prev = None
        for p in points:
            now = project(*p)
            if now is not None and prev is not None:
                draw.line((prev, now), fill=color, width=2)
            prev = now

    guide = np.linspace(0, cfg["body_guide_m"], 160)
    for y, color in [(0, "#64cfff"), (right, "#f9c467"), (left, "#f9c467")]:
        line([(x, y) for x in guide], color)
    for x in (front, front + step):
        line([(x, y) for y in np.linspace(right, left, 40)], "#f699ed")
    for x, y in [(front, left), (front, right), (back, left), (back, right)]:
        line(
            [
                (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))
                for a in np.linspace(-turn, turn, 60)
            ],
            "#ee99d4",
        )
    # At the typical head-camera height a 30 cm step is below the bottom ray.
    # The inset is explicitly separate from the image projection.
    draw.rectangle((6, h - 139, 164, h - 5), fill="#1b2631", outline="white")
    draw.text((12, h - 136), "BODY ONLY / UNKNOWN", fill="white")
    extent = max(abs(back), front + step, abs(right), left, 0.4)
    scale = 49 / extent

    def inset(x, y):
        return (86 - y * scale, h - 60 - x * scale)

    for x, y in [(front, left), (front, right), (back, left), (back, right)]:
        draw.line(
            [
                inset(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))
                for a in np.linspace(-turn, turn, 40)
            ],
            fill="#ed99d4",
        )
    for offset, color in [(step, "#ed99d4"), (0, "#f9c467")]:
        draw.line(
            [
                inset(x + offset, y)
                for x, y in [
                    (back, right),
                    (front, right),
                    (front, left),
                    (back, left),
                    (back, right),
                ]
            ],
            fill=color,
            width=2,
        )
    draw.line((inset(0, 0), inset(front + step, 0)), fill="#64cfff", width=2)
    draw.text((10, h - 22), f"{step:.2f}m  +/-{cfg['body_turn_deg']:.0f}deg", fill="white")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=91)
    return buf.getvalue()
