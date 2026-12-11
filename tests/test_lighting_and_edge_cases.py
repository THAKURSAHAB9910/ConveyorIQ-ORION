"""Tests for global lighting shifts, uneven spacing, and featureless interior belt detection."""

from __future__ import annotations

import numpy as np
import cv2

from calibration import CalibrationManager
from core.config import (
    CalibrationConfig,
    ConveyorSectionConfig,
    CountingBoundaryConfig,
    PerceptionConfig,
    TrackingConfig,
    UncertaintyConfig,
)
from core.types import ConveyorMechanism, ConveyorState, ValidityState
from event_engine import EventCountingEngine
from measurement import PhysicalKinematicsEstimator
from metrology import IndependentConveyorSpeedEstimator
from perception import build_perceptor
from tracking import MetricMultiObjectTracker


def test_lighting_change_invariance_on_belt_speed_and_counting():
    """Verify belt phase correlation & object tracking survive a sudden -35% / +25% illumination step."""
    ppm = 300.0
    w, h = 720, 270
    cal_mgr = CalibrationManager(
        CalibrationConfig(
            image_points_px=[[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
            world_points_m=[[0.0, 0.0], [w / ppm, 0.0], [w / ppm, h / ppm], [0.0, h / ppm]],
        )
    )
    conv_cfg = ConveyorSectionConfig(
        mechanism=ConveyorMechanism.FLAT_BELT,
        width_m=h / ppm,
        belt_texture_rois_m=[[0.15, 0.08, 2.2, 0.82]],
        belt_strip_resolution_px_per_m=220.0,
    )
    est = IndependentConveyorSpeedEstimator(
        conv_cfg, UncertaintyConfig(), cal_mgr.geometry, "v1", cal_mgr.reprojection_rmse_m
    )
    perceptor = build_perceptor(
        PerceptionConfig(backend="classical_hybrid", min_object_area_px=250, contact_point_mode="centroid")
    )
    trk_cfg = TrackingConfig(min_hits=3, max_assoc_distance_m=0.35, velocity_window_s=0.35)
    tracker = MetricMultiObjectTracker(trk_cfg)
    kin = PhysicalKinematicsEstimator(trk_cfg, UncertaintyConfig())
    counter = EventCountingEngine(
        [CountingBoundaryConfig(s_position_m=1.2, hysteresis_m=0.05, min_track_travel_m=0.15, min_track_hits=3)]
    )

    rng = np.random.default_rng(19)
    belt_tex = rng.integers(85, 135, size=(h, w * 2, 3), dtype=np.uint8)
    for x in range(0, w * 2, 32):
        belt_tex[:, x : x + 2] = (65, 68, 72)

    dt = 1.0 / 30.0
    shift_px = 6  # 0.60 m/s
    belt_speeds = []
    # Two unequally spaced objects (gap ~0.25m then ~0.70m)
    obj1_x = 90.0
    obj2_x = 180.0

    for k in range(54):
        t = k * dt
        offset = (w - k * shift_px) % w
        frame = belt_tex[:, offset : offset + w].copy()

        if obj1_x < w - 35:
            cv2.rectangle(frame, (int(obj1_x) - 24, 65), (int(obj1_x) + 24, 125), (35, 130, 210), -1)
        if obj2_x < w - 35:
            cv2.rectangle(frame, (int(obj2_x) - 20, 145), (int(obj2_x) + 20, 200), (195, 155, 45), -1)
        obj1_x += shift_px
        obj2_x += shift_px

        # Sudden lighting drop at k=15..27, then brighten at k>=28
        if 15 <= k <= 27:
            frame = np.clip(frame.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
        elif k >= 28:
            frame = np.clip(frame.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)

        dets = perceptor.detect(frame, cal_mgr.geometry, None, conveyor_stopped=False)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        belt_m = est.estimate(gray, dt, t, [d.bbox_xyxy for d in dets])
        if k >= 4 and belt_m.uncertainty.validity == ValidityState.VALID:
            belt_speeds.append(belt_m.speed_mps)

        raw = tracker.step(dets, t, dt, belt_vel_xy=(0.60, 0.0))
        phys = kin.build_physical_tracks(raw, cal_mgr.geometry, belt_m, "v1", 0.001, 1.0, True, t)
        counter.update(phys, belt_m, t, "v1")

    assert len(belt_speeds) >= 25
    assert abs(float(np.mean(belt_speeds)) - 0.60) < 0.05
    assert counter.total_count == 2


def test_featureless_belt_interior_erosion_prevents_edge_lock():
    """Verify eroding belt_roi_polygon_px prevents LK from locking onto static outer belt border."""
    cal_cfg = CalibrationConfig(
        method="homography",
        image_points_px=[[80.0, 50.0], [640.0, 50.0], [640.0, 270.0], [80.0, 270.0]],
        world_points_m=[[0.0, 0.0], [1.8, 0.0], [1.8, 0.7], [0.0, 0.7]],
        belt_roi_px=[[80.0, 50.0], [640.0, 50.0], [640.0, 270.0], [80.0, 270.0]],
    )
    mgr = CalibrationManager(cal_cfg)
    conv_cfg = ConveyorSectionConfig(
        mechanism=ConveyorMechanism.FLAT_BELT,
        width_m=0.7,
        belt_texture_rois_m=[[0.15, 0.1, 1.65, 0.6]],
        belt_strip_resolution_px_per_m=220.0,
    )
    est = IndependentConveyorSpeedEstimator(conv_cfg, UncertaintyConfig(), mgr.geometry, "v1", 0.001)

    # Dark floor outside [80..640, 50..270] with crisp static contrast boundary, blank gray belt inside
    frame = np.full((320, 720), 25, dtype=np.uint8)
    frame[50:270, 80:640] = 110
    dt = 1.0 / 30.0
    for k in range(5):
        meas = est.estimate(frame, dt, k * dt, [], belt_roi_polygon_px=cal_cfg.belt_roi_px)
    assert meas.operating_state == ConveyorState.UNOBSERVABLE
    assert meas.uncertainty.validity == ValidityState.REFERENCE_LOST
