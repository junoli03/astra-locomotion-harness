"""Cumulative, selectable revisions of the direct Astra policy."""

import os

FEATURES = (
    "sweep",
    "layout",
    "route",
    "body",
    "floor",
    "sweep_guard",
    "escape",
    "range",
    "approach",
    "replan",
)


def configure(cfg, revision, *, finish_review=None):
    if revision not in range(120, 132):
        raise ValueError("Revision must be 120 through 131")
    cfg.update(
        version=f"Astra Locomotion r{revision}",
        spatial_revision=revision,
        features=list(FEATURES[: revision - 119]),
        body_awareness=revision >= 123,
        sweep_degrees=362.0,
        sweep_speed_rps=0.72,
        sweep_sectors=8,
        sweep_seconds=19.0,
        scan_contact_retries=2,
        max_scene_points=24,
        point_age=5,
        stop_margin_m=0.065,
        narrow_step_m=0.32,
        uncertain_step_m=0.24,
        recent_contact_step_m=0.25,
        guard_horizon_m=2.9,
        max_rechecks=2,
        max_replans=2,
        stall_window=5,
        stall_distance_m=0.23,
        anchor_angle_deg=16.0,
        guard_reaction_s=0.15,
        match_ratio=0.78,
        bearing_baseline_m=0.14,
        reference_age=5,
        max_visual_nudges=2,
    )
    if revision >= 130:
        cfg.update(
            confirmation_depth=True,
            depth_goal_m=0.85,
            depth_trigger_m=0.93,
            depth_step_m=0.22,
            depth_max_checks=4,
            depth_half_width_m=0.26,
            depth_ground_tolerance_m=0.075,
            depth_min_fraction=0.60,
            depth_bearing_deg=25.0,
            depth_standoff_m=0.12,
        )
        cfg["features"].append("confirmation_depth")
    if revision >= 131:
        cfg.update(depth_self_filter=True, depth_self_tolerance_m=0.001)
        cfg["features"].append("depth_self_filter")
    if finish_review is None:
        finish_review = os.environ.get("ASTRA_FINISH_REVIEW", "single")
    if finish_review not in ("single", "route", "route_final"):
        raise ValueError("Choose single, route or route_final for ASTRA_FINISH_REVIEW")
    cfg.pop("finish_review", None)
    cfg.pop("review_at_action_limit", None)
    if finish_review in ("route", "route_final"):
        cfg.update(finish_review="route", version=cfg["version"] + " + route review 147")
        cfg["features"].append("route_finish_review")
    if finish_review == "route_final":
        if revision < 130:
            raise ValueError("route_final requires confirmation depth (r130 or r131)")
        cfg.update(review_at_action_limit=True, version=cfg["version"] + "b")
        cfg["features"].append("review_at_action_limit")
    return cfg
