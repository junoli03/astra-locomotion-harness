"""Read same-frame instance masks only after the actor has submitted a visually verified finish."""

import math

import numpy as np


def evaluate(seg, labels, gaps, box):
    h, w = seg.shape
    x0, y0 = math.floor(box[0] * w), math.floor(box[1] * h)
    x1, y1 = math.ceil(box[2] * w), math.ceil(box[3] * h)
    instances = {}
    for name, dist in gaps.items():
        ids = [int(k) for k, v in labels.items() if v == name]
        mask = np.isin(seg, ids)
        y, x = np.where(mask)
        if not len(x):
            continue
        a, b, c, d = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
        intersection = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        union = (x1 - x0) * (y1 - y0) + (c - a) * (d - b) - intersection
        inside = int(mask[y0:y1, x0:x1].sum())
        instances[name] = dict(
            distance_m=float(dist), bbox_iou=intersection / union, pixels_inside_candidate=inside
        )
    passed = any(
        v["distance_m"] <= 1 and v["bbox_iou"] >= 0.30 and v["pixels_inside_candidate"] > 0
        for v in instances.values()
    )
    return passed, instances
