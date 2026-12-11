"""Tests for projective geometry, 3D pose, parallax scaling, and adaptive calibration."""

from __future__ import annotations

import math
import cv2
import numpy as np

from calibration import CalibrationManager
from core.config import CalibrationConfig
from core.types import ValidityState
from geometry import CurvilinearPath, PlanarCameraGeometry


def _synthetic_camera(height_m: float = 2.0, pitch_deg: float = 35.0):
    K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera above world (0.8, 0.3, height_m) tilted down toward conveyor
    angle = math.radians(180.0 - pitch_deg)
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)], [0.0, math.sin(angle), math.cos(angle)]],
        dtype=np.float64,
    )
    rvec, _ = cv2.Rodrigues(Rx)
    cam_pos = np.array([[0.8], [0.3], [height_m]], dtype=np.float64)
    tvec = -Rx @ cam_pos
    return K, rvec, tvec


def test_homography_and_jacobian_propagation():
    K, rvec, tvec = _synthetic_camera(height_m=2.2, pitch_deg=30.0)
    world_pts = np.array([[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [1.6, 0.6, 0.0], [0.0, 0.6, 0.0]], dtype=np.float64)
    img_pts, _ = cv2.projectPoints(world_pts, rvec, tvec, K, None)
    img_pts = img_pts.reshape(-1, 2)

    cfg = CalibrationConfig(
        method="homography",
        image_points_px=img_pts.tolist(),
        world_points_m=world_pts[:, :2].tolist(),
        max_reprojection_error_m=0.01,
    )
    mgr = CalibrationManager(cfg, camera_height_m=2.2)
    assert mgr.is_valid
    assert mgr.validity_state == ValidityState.VALID
    assert mgr.reprojection_rmse_m < 1e-4

    # Test round-trip and Jacobian covariance positive-definiteness
    mid_px = mgr.geometry.world_to_pixel((0.8, 0.3))
    mid_world = mgr.geometry.pixel_to_world(mid_px)
    assert abs(mid_world[0] - 0.8) < 1e-3
    assert abs(mid_world[1] - 0.3) < 1e-3

    cov = mgr.geometry.propagate_pixel_covariance(mid_px, pixel_std_px=2.0)
    assert cov.shape == (2, 2)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)


def test_pnp_pose_and_parallax_height_law():
    K, rvec, tvec = _synthetic_camera(height_m=2.0, pitch_deg=35.0)
    # 6 non-planar 3D points (belt + elevated frame corners)
    world_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.6, 0.0, 0.0],
            [1.6, 0.6, 0.0],
            [0.0, 0.6, 0.0],
            [0.2, 0.1, 0.25],
            [1.3, 0.5, 0.25],
        ],
        dtype=np.float64,
    )
    img_pts, _ = cv2.projectPoints(world_3d, rvec, tvec, K, None)
    img_pts = img_pts.reshape(-1, 2)

    cfg = CalibrationConfig(
        method="camera_pose_pnp",
        camera_matrix=K.tolist(),
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        image_points_px=img_pts.tolist(),
        world_points_m=world_3d.tolist(),
        max_reprojection_error_m=0.005,
        nominal_object_height_m=0.30,
    )
    mgr = CalibrationManager(cfg)
    assert mgr.is_valid
    assert mgr.geometry.has_full_pose
    assert mgr.reprojection_rmse_m < 1e-3

    # Verify Zc/(Zc-h) parallax factor: Zc=2.0, h=0.30 -> 2.0/1.7 = 1.17647
    factor = mgr.parallax_velocity_scale_factor()
    assert abs(factor - (2.0 / 1.7)) < 1e-3

    # Verify elevated point projected at true height recovers exact (X, Y)
    top_pt = np.array([[[0.9, 0.3, 0.30]]], dtype=np.float64)
    top_px, _ = cv2.projectPoints(top_pt, rvec, tvec, K, None)
    uv = (float(top_px[0, 0, 0]), float(top_px[0, 0, 1]))
    xy_corrected = mgr.geometry.pixel_to_world(uv, object_height_m=0.30)
    assert abs(xy_corrected[0] - 0.9) < 1e-3
    assert abs(xy_corrected[1] - 0.3) < 1e-3


def test_curvilinear_path_projection_for_curved_conveyor():
    # 90-degree turn: (0,0)->(1,0)->(1,1)
    path = CurvilinearPath.from_waypoints([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    s1, n1, t1 = path.world_to_sn((0.5, 0.1))
    assert abs(s1 - 0.5) < 1e-6
    assert abs(n1 - 0.1) < 1e-6
    assert abs(t1[0] - 1.0) < 1e-6

    s2, n2, t2 = path.world_to_sn((1.2, 0.6))
    assert abs(s2 - 1.6) < 1e-6
    assert abs(n2 - (-0.2)) < 1e-6
    assert abs(t2[1] - 1.0) < 1e-6


def test_degenerate_calibration_is_rejected():
    cfg = CalibrationConfig(
        method="homography",
        image_points_px=[[0, 0], [100, 0], [200, 0], [300, 0]],
        world_points_m=[[0, 0], [0.5, 0], [1.0, 0], [1.5, 0]],
    )
    mgr = CalibrationManager(cfg)
    assert not mgr.is_valid
    assert mgr.validity_state == ValidityState.CALIBRATION_INVALID
