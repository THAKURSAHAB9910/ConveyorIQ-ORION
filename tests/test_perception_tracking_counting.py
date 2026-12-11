"""Tests for class-agnostic perception, watershed splitting, Metric ByteTrack, counting, and camera health."""

from __future__ import annotations

import cv2
import numpy as np

from calibration import CalibrationManager
from core.config import (
    CalibrationConfig,
    ConveyorSectionConfig,
    CountingBoundaryConfig,
    PerceptionConfig,
    TrackingConfig,
    UncertaintyConfig,
)
from core.types import ConveyorMechanism, ConveyorSpeedMeasurement, ConveyorState, CoordinateFrame, UncertaintyReport, ValidityState
from event_engine import EventCountingEngine
from measurement import PhysicalKinematicsEstimator
from perception import build_perceptor
from tracking import MetricMultiObjectTracker
from uncertainty import CalibrationHealthMonitor


def _dummy_belt_meas(ts: float, speed_mps: float = 0.5) -> ConveyorSpeedMeasurement:
    return ConveyorSpeedMeasurement(
        timestamp_s=ts,
        speed_mps=speed_mps,
        speed_magnitude_mps=abs(speed_mps),
        direction_unit_xy=(1.0, 0.0),
        mechanism=ConveyorMechanism.FLAT_BELT,
        operating_state=ConveyorState.RUNNING_NOMINAL,
        estimation_source="test",
        raw_displacement_m=speed_mps * 0.033,
        dt_s=0.033,
        inlier_ratio=1.0,
        snr=1.0,
        uncertainty=UncertaintyReport(
            coordinate_system=CoordinateFrame.CONVEYOR_CURVILINEAR,
            calibration_version="v1",
            timestamp_s=ts,
            std_position_m=0.005,
            std_velocity_mps=0.02,
            variance_velocity=0.0004,
            validity=ValidityState.VALID,
        ),
    )


def test_touching_objects_watershed_and_hysteresis_counting():
    ppm = 300.0
    cal_mgr = CalibrationManager(
        CalibrationConfig(
            image_points_px=[[0, 0], [900, 0], [900, 300], [0, 300]],
            world_points_m=[[0, 0], [3.0, 0], [3.0, 1.0], [0, 1.0]],
        )
    )
    perceptor = build_perceptor(
        PerceptionConfig(
            backend="classical_hybrid",
            min_object_area_px=350,
            enable_watershed_split=True,
            watershed_min_distance_px=14,
            contact_point_mode="centroid",
        )
    )
    trk_cfg = TrackingConfig(min_hits=3, max_assoc_distance_m=0.35, velocity_window_s=0.4)
    tracker = MetricMultiObjectTracker(trk_cfg)
    kin = PhysicalKinematicsEstimator(trk_cfg, UncertaintyConfig())
    counter = EventCountingEngine([CountingBoundaryConfig(s_position_m=1.5, hysteresis_m=0.04, min_track_travel_m=0.15, min_track_hits=3)])

    dt = 1.0 / 30.0
    belt_bg = np.full((300, 900, 3), (60, 62, 65), dtype=np.uint8)
    for k in range(45):
        t = k * dt
        frame = belt_bg.copy()
        # Move two closely spaced / touching differently colored packages across gate x=450px (1.5m)
        cx1 = int(120 + k * 14)
        cx2 = cx1 + 68
        if cx1 + 25 < 900:
            cv2.rectangle(frame, (max(0, cx1 - 28), 90), (min(899, cx1 + 28), 160), (40, 130, 210), -1)
        if cx2 + 25 < 900:
            cv2.rectangle(frame, (max(0, cx2 - 28), 115), (min(899, cx2 + 28), 185), (190, 160, 50), -1)

        dets = perceptor.detect(frame, cal_mgr.geometry, None, conveyor_stopped=False)
        raw_trks = tracker.step(dets, t, dt, belt_vel_xy=(1.4, 0.0))
        belt_m = _dummy_belt_meas(t, 1.4)
        phys_trks = kin.build_physical_tracks(
            raw_trks, cal_mgr.geometry, belt_m, "v1", 0.001, 1.0, True, t
        )
        counter.update(phys_trks, belt_m, t, "v1")

    # Expect both packages counted once each without double counting
    assert counter.total_count == 2


def test_camera_moved_detection_and_homography_recovery():
    h, w = 360, 640
    rng = np.random.default_rng(11)
    base = rng.integers(40, 180, size=(h, w), dtype=np.uint8)
    # Add crisp static landmarks outside central belt region (y < 90 or y > 270)
    for x in range(40, w - 40, 60):
        cv2.rectangle(base, (x, 20), (x + 16, 36), 240, -1)
        cv2.rectangle(base, (x, h - 40), (x + 16, h - 24), 240, -1)

    belt_mask = np.zeros((h, w), dtype=np.uint8)
    belt_mask[100:260, :] = 255

    mon = CalibrationHealthMonitor(UncertaintyConfig(camera_moved_shift_px=4.0))
    rep0, rec0 = mon.assess(base, belt_mask, 0.033, 0.0, "v1", True, 0.002)
    assert rep0.status == ValidityState.VALID
    assert rec0 is None

    # Shift entire camera image by (+9px, +4px)
    M_shift = np.float32([[1, 0, 9.0], [0, 1, 4.0]])
    shifted = cv2.warpAffine(base, M_shift, (w, h))
    rep1, rec1 = mon.assess(shifted, belt_mask, 0.033, 0.033, "v1", True, 0.002)
    assert rep1.camera_moved is True
    assert rep1.status == ValidityState.CAMERA_MOVED
    assert rec1 is not None
