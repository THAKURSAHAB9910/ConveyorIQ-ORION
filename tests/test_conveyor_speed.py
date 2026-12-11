"""Tests for independent conveyor speed measurement across running, stopped, and featureless belts."""

from __future__ import annotations

import numpy as np

from calibration import CalibrationManager
from core.config import CalibrationConfig, ConveyorSectionConfig, UncertaintyConfig
from core.types import ConveyorMechanism, ConveyorState, ValidityState
from metrology import IndependentConveyorSpeedEstimator


def _make_textured_belt(w: int = 800, h: int = 360, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(90, 150, size=(h, w), dtype=np.uint8)
    # Add deterministic weave + vertical seam lines so belt has rich multi-scale texture
    for x in range(0, w, 40):
        base[:, x : x + 2] = 75
    return base


def _setup_planar_estimator(px_per_m: float = 400.0):
    cal_cfg = CalibrationConfig(
        method="homography",
        image_points_px=[[0.0, 0.0], [800.0, 0.0], [800.0, 360.0], [0.0, 360.0]],
        world_points_m=[[0.0, 0.0], [800.0 / px_per_m, 0.0], [800.0 / px_per_m, 360.0 / px_per_m], [0.0, 360.0 / px_per_m]],
    )
    mgr = CalibrationManager(cal_cfg)
    conv_cfg = ConveyorSectionConfig(
        mechanism=ConveyorMechanism.FLAT_BELT,
        width_m=360.0 / px_per_m,
        belt_texture_rois_m=[[0.2, 0.1, 1.8, 0.8]],
        belt_strip_resolution_px_per_m=250.0,
    )
    est = IndependentConveyorSpeedEstimator(
        conv_cfg, UncertaintyConfig(), mgr.geometry, cal_cfg.calibration_version, mgr.reprojection_rmse_m
    )
    return est, px_per_m


def test_independent_belt_speed_with_independent_moving_object():
    est, ppm = _setup_planar_estimator(400.0)
    belt_pattern = _make_textured_belt(1600, 360)
    dt = 1.0 / 30.0
    true_belt_mps = 0.60  # 0.60 m/s -> 240 px/s -> 8 px/frame
    shift_px_per_frame = int(round(true_belt_mps * ppm * dt))

    speeds = []
    for k in range(15):
        # Decreasing slice offset shifts texture in +X (forward direction)
        offset = (800 - k * shift_px_per_frame) % 800
        frame = belt_pattern[:, offset : offset + 800].copy()
        # Overlay a stationary/jammed bright box right in the middle (tests object exclusion!)
        frame[110:240, 300:460] = 235
        meas = est.estimate(
            frame_gray_undist=frame,
            dt_s=dt,
            timestamp_s=k * dt,
            object_bboxes_xyxy=[(300.0, 110.0, 460.0, 240.0)],
        )
        if k >= 3:
            assert meas.uncertainty.validity == ValidityState.VALID
            assert meas.operating_state == ConveyorState.RUNNING_NOMINAL
            speeds.append(meas.speed_mps)

    mean_est = float(np.mean(speeds))
    assert abs(mean_est - true_belt_mps) < 0.03, f"Expected ~{true_belt_mps}, got {mean_est}"


def test_confirmed_stop_vs_featureless_belt():
    est, _ = _setup_planar_estimator(400.0)
    belt = _make_textured_belt(800, 360)
    dt = 1.0 / 30.0
    for k in range(6):
        meas = est.estimate(belt, dt, k * dt, [])
    assert meas.operating_state == ConveyorState.STOPPED_CONFIRMED
    assert meas.uncertainty.validity == ValidityState.VALID
    assert meas.speed_mps == 0.0

    # Now blank featureless surface -> must NOT falsely report STOPPED_CONFIRMED
    est_blank, _ = _setup_planar_estimator(400.0)
    blank = np.full((360, 800), 128, dtype=np.uint8)
    for k in range(4):
        meas_blank = est_blank.estimate(blank, dt, k * dt, [])
    assert meas_blank.operating_state == ConveyorState.UNOBSERVABLE
    assert meas_blank.uncertainty.validity == ValidityState.REFERENCE_LOST
