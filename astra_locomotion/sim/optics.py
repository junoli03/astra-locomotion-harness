"""Chest camera and mount validation."""

import math
from pathlib import Path

import numpy as np

from justastra.harness.record import file_hash, save

SOURCE = Path(__file__).resolve()
CHEST = (0.105, 0.0, 0.265)  # pelvis axes: forward, left, up. G1 12-DOF waist is fixed.
DIAGONAL = 120.0


def optics(width=640, height=480, diagonal=DIAGONAL):
    if width <= 0 or height <= 0 or not 0 < diagonal < 180:
        raise ValueError("Invalid camera geometry")
    focal = math.hypot(width, height) / (2 * math.tan(math.radians(diagonal) / 2))
    angles = [math.degrees(2 * math.atan(length / (2 * focal))) for length in (width, height)]
    return dict(
        diagonal_deg=diagonal,
        hfov_deg=angles[0],
        vfov_deg=angles[1],
        focal_px=focal,
        resolution=[width, height],
        position_relative_to_pelvis_m=list(CHEST),
        mount="G1 centre chest, rigid to pelvis via fixed waist",
        projection="rectilinear",
    )


def set_pitch(world, pitch):
    import torch
    from PIL import Image

    from astra_locomotion.sim.sensors import vector

    sensor = world.cameras.ego
    w, h = sensor.image_width, sensor.image_height
    if (w, h) != (640, 480) or pitch != -15:
        raise ValueError("Changed reference resolution or pitch")
    ref = optics(w, h)
    initial, ori = sensor.get_position_orientation(frame="parent")
    prior = vector(initial).copy()
    prior_focal = float(sensor.focal_length)
    sensor.focal_length = float(sensor.horizontal_aperture) * ref["focal_px"] / w
    sensor.set_position_orientation(torch.tensor(CHEST, dtype=torch.float32), ori, frame="parent")
    # Reuse the shared camera capture (16 renders, no physics), and original pitch checks.
    images, camera = calibrate(world, pitch)
    k = world.cameras.pinhole_intrinsics(sensor)
    measured = math.degrees(2 * math.atan(w / (2 * k[0, 0])))
    checks = camera["checks"]
    checks.update(
        chest_mount=bool(np.allclose(CHEST, camera["position_relative_to_pelvis_m"], atol=1e-5)),
        lens_changed=bool(abs(prior_focal - sensor.focal_length) > 1),
        hfov_matches=bool(abs(measured - ref["hfov_deg"]) < 0.01),
        wide_rgb=bool(images["ego"].shape == (h, w, 3) and np.std(images["ego"]) > 1),
    )
    if not all(checks.values()):
        raise RuntimeError(f"Unexpected chest RGB calibration {checks}")
    cam_pos, _ = sensor.get_position_orientation()
    camera.update(
        hfov_deg=measured,
        vfov_deg=ref["vfov_deg"],
        diagonal_deg=DIAGONAL,
        focal_px=float(k[0, 0]),
        intrinsic=k.tolist(),
        focal_length=float(sensor.focal_length),
        horizontal_aperture=float(sensor.horizontal_aperture),
        mount=ref["mount"],
        projection=ref["projection"],
        prior_position=prior.tolist(),
        prior_focal_length=prior_focal,
        primary_rgb="g1_ego",
        sensor_readback=True,
    )
    # Height is diagnostic only and never added to a model request.
    save(
        world.folder / "optics.json",
        dict(
            camera=camera,
            world_height_m_at_setup=float(vector(cam_pos)[2]),
            spec=ref,
            source=file_hash(SOURCE),
        ),
    )
    Image.fromarray(images["ego"]).save(world.folder / "first_wide.png")
    print("CHEST_LENS", camera, flush=True)
    return images, camera


def calibrate(world, pitch):
    import numpy as np
    import torch
    from omnigibson.utils.transform_utils import mat2quat, quat2mat

    from astra_locomotion.sim.sensors import pose, vector

    position_before = pose(world.robot)[0].copy()
    position, previous = world.cameras.ego.get_position_orientation(frame="parent")
    angle = math.radians(pitch)
    rotation = torch.tensor(
        np.column_stack(
            (
                [0, -1, 0],
                [-math.sin(angle), 0, math.cos(angle)],
                [-math.cos(angle), 0, -math.sin(angle)],
            )
        ),
        dtype=torch.float32,
    )
    world.cameras.ego.set_position_orientation(position, mat2quat(rotation), frame="parent")
    world.cameras.captures = 0
    images = world.cameras.capture()
    actual_position, actual_quaternion = world.cameras.ego.get_position_orientation(frame="parent")
    forward = -vector(quat2mat(actual_quaternion))[:, 2]
    measured = math.degrees(math.atan2(float(forward[2]), float(np.linalg.norm(forward[:2]))))
    checks = {
        "relative_pitch_matches": abs(measured - pitch) < 0.01,
        "camera_position_preserved": np.allclose(
            vector(position), vector(actual_position), atol=1e-6
        ),
        "robot_position_preserved": np.allclose(position_before, pose(world.robot)[0], atol=1e-6),
    }
    if not all(checks.values()):
        raise RuntimeError("Camera configuration check failed")
    return images, {
        "pitch_deg": pitch,
        "measured_parent_pitch_deg": measured,
        "position_relative_to_pelvis_m": vector(actual_position).tolist(),
        "parent_quaternion_xyzw": vector(actual_quaternion).tolist(),
        "previous_parent_quaternion_xyzw": vector(previous).tolist(),
        "checks": checks,
        "hfov_deg": 69,
        "resolution": [640, 480],
        "segmentation_backend": world.cameras.segmentation_backend,
        "sensor_modalities": sorted(world.cameras.ego.modalities),
        "mount": "fixed optical center on pelvis; simulated pre-adjusted camera, not actuated head",
        "first_capture_refresh_renders": 16,
    }
