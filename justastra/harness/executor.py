"""Shared G1 posture check."""


def unstable(s, c):
    return s.tilt >= c["max_tilt_deg"] or s.height < c["min_height_m"]
