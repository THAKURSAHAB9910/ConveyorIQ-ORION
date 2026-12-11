"""Adaptive Calibration Engine supporting homography, 3D PnP, checkerboard, and known-distance calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from core.config import CalibrationConfig
from core.types import ValidityState
from geometry.transforms import CurvilinearPath, PlanarCameraGeometry


@dataclass(slots=True)
class CalibrationRecord:
    version: str
    timestamp_utc: str
    method: str
    coordinate_system: str
    measurement_plane_z_m: float
    reprojection_rmse_m: float
    max_residual_m: float
    num_correspondences: int
    condition_number: float
    valid: bool
    notes: str = ""


class CalibrationManager:
    """Builds, validates, versions, and audits camera-to-conveyor geometric calibrations."""

    def __init__(self, config: CalibrationConfig, camera_height_m: Optional[float] = None) -> None:
        self.config = config
        self.camera_height_m = camera_height_m
        self.geometry: Optional[PlanarCameraGeometry] = None
        self.history: list[CalibrationRecord] = []
        self.is_valid: bool = False
        self.validity_state: ValidityState = ValidityState.CALIBRATION_INVALID
        self.invalidation_reason: str = "not_initialized"
        self.reprojection_rmse_m: float = float("nan")
        self.max_residual_m: float = float("nan")
        self.condition_number: float = float("inf")

        if len(config.image_points_px) >= 4 and len(config.world_points_m) >= 4:
            self.calibrate_from_config()

    def calibrate_from_config(self) -> CalibrationRecord:
        """Execute calibration procedure specified in config and store versioned history."""
        cfg = self.config
        img_pts = np.asarray(cfg.image_points_px, dtype=np.float64)
        wld_pts = np.asarray(cfg.world_points_m, dtype=np.float64)

        if len(img_pts) < 4 or len(wld_pts) != len(img_pts):
            return self._fail_record("Need >=4 matched image_points_px and world_points_m.")

        K = None if cfg.camera_matrix is None else np.asarray(cfg.camera_matrix, dtype=np.float64)
        D = None if cfg.dist_coeffs is None else np.asarray(cfg.dist_coeffs, dtype=np.float64)

        # Undistort calibration points if lens parameters are present
        if K is not None and D is not None:
            undist_pts = cv2.undistortPoints(img_pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        else:
            undist_pts = img_pts

        rvec = None if cfg.rvec is None else np.asarray(cfg.rvec, dtype=np.float64).reshape(3, 1)
        tvec = None if cfg.tvec is None else np.asarray(cfg.tvec, dtype=np.float64).reshape(3, 1)

        # 3D PnP if 3D world coordinates & K are supplied
        if cfg.method == "camera_pose_pnp" and wld_pts.shape[1] == 3 and K is not None:
            ok, rvec_est, tvec_est = cv2.solvePnP(
                wld_pts.astype(np.float64),
                undist_pts.astype(np.float64),
                K,
                None,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                return self._fail_record("solvePnP failed to converge.")
            rvec, tvec = rvec_est, tvec_est
            # Derive planar homography on Z = measurement_plane_z_m from [R[:,0], R[:,1], t + Z*R[:,2]]
            R, _ = cv2.Rodrigues(rvec)
            t_plane = tvec.ravel() + cfg.measurement_plane_z_m * R[:, 2]
            H_world_to_px = K @ np.column_stack([R[:, 0], R[:, 1], t_plane])
            H_px_to_world = np.linalg.inv(H_world_to_px)
            wld_2d = wld_pts[:, :2]
        else:
            wld_2d = wld_pts[:, :2]
            if not self._check_non_collinear(wld_2d) or not self._check_non_collinear(undist_pts):
                return self._fail_record("Calibration points are degenerate or near-collinear.")
            method_flag = cv2.RANSAC if len(undist_pts) >= 6 else 0
            H_px_to_world, _ = cv2.findHomography(undist_pts, wld_2d, method=method_flag, ransacReprojThreshold=0.05)
            if H_px_to_world is None or abs(np.linalg.det(H_px_to_world)) < 1e-12:
                return self._fail_record("Homography estimation returned singular matrix.")

        path = CurvilinearPath.from_waypoints(cfg.path_waypoints_m, cfg.forward_direction_xy)
        geom = PlanarCameraGeometry(
            homography_px_to_world=H_px_to_world,
            camera_matrix=K,
            dist_coeffs=D,
            rvec=rvec,
            tvec=tvec,
            measurement_plane_z_m=cfg.measurement_plane_z_m,
            path=path,
        )

        # Compute physical reprojection residuals in meters
        errs = []
        for idx, (uv, xy_true) in enumerate(zip(undist_pts, wld_2d)):
            z_pt = float(wld_pts[idx, 2] - cfg.measurement_plane_z_m) if wld_pts.shape[1] == 3 else 0.0
            xy_pred = geom.pixel_to_world((float(uv[0]), float(uv[1])), object_height_m=z_pt)
            errs.append(float(np.hypot(xy_pred[0] - xy_true[0], xy_pred[1] - xy_true[1])))

        rmse_m = float(np.sqrt(np.mean(np.square(errs))))
        max_err_m = float(np.max(errs))
        cond = float(np.linalg.cond(H_px_to_world))
        valid = rmse_m <= cfg.max_reprojection_error_m and np.isfinite(cond) and cond < 1e7

        self.geometry = geom
        self.reprojection_rmse_m = rmse_m
        self.max_residual_m = max_err_m
        self.condition_number = cond
        self.is_valid = valid
        self.validity_state = ValidityState.VALID if valid else ValidityState.CALIBRATION_INVALID
        self.invalidation_reason = "" if valid else (
            f"reprojection_rmse_m={rmse_m:.4f} exceeds max={cfg.max_reprojection_error_m:.4f}"
        )

        rec = CalibrationRecord(
            version=cfg.calibration_version,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            method=cfg.method,
            coordinate_system=cfg.coordinate_system_name,
            measurement_plane_z_m=cfg.measurement_plane_z_m,
            reprojection_rmse_m=rmse_m,
            max_residual_m=max_err_m,
            num_correspondences=len(img_pts),
            condition_number=cond,
            valid=valid,
            notes=self.invalidation_reason or "calibrated_ok",
        )
        self.history.append(rec)
        return rec

    def calibrate_from_checkerboard(
        self,
        image_bgr: np.ndarray,
        pattern_size: tuple[int, int],
        square_size_m: float,
        origin_offset_xy_m: tuple[float, float] = (0.0, 0.0),
    ) -> CalibrationRecord:
        """Detect a planar checkerboard on the conveyor plane and compute metric homography."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not ok or corners is None:
            return self._fail_record(f"Checkerboard {pattern_size} not detected in frame.")

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria).reshape(-1, 2)

        cols, rows = pattern_size
        ox, oy = origin_offset_xy_m
        world_pts = []
        for r in range(rows):
            for c in range(cols):
                world_pts.append([ox + c * square_size_m, oy + r * square_size_m])

        self.config.method = "checkerboard"
        self.config.image_points_px = refined.tolist()
        self.config.world_points_m = world_pts
        self.config.calibration_version = self._bump_version(self.config.calibration_version)
        return self.calibrate_from_config()

    def calibrate_from_known_rectangle(
        self,
        corners_px: list[list[float]],
        length_m: float,
        width_m: float,
    ) -> CalibrationRecord:
        """Quick 4-corner known-distance calibration (start-left, end-left, end-right, start-right)."""
        if len(corners_px) != 4:
            return self._fail_record("Known-rectangle calibration requires exactly 4 corners.")
        self.config.method = "known_distance_scale"
        self.config.image_points_px = corners_px
        self.config.world_points_m = [
            [0.0, 0.0],
            [float(length_m), 0.0],
            [float(length_m), float(width_m)],
            [0.0, float(width_m)],
        ]
        self.config.forward_direction_xy = (1.0, 0.0)
        self.config.calibration_version = self._bump_version(self.config.calibration_version)
        return self.calibrate_from_config()

    def apply_camera_motion_correction(self, delta_h_px: np.ndarray, reason: str) -> CalibrationRecord:
        """Adaptively update planar homography when rigid camera shift is estimated from static features."""
        if self.geometry is None:
            return self._fail_record("Cannot compensate camera motion without prior geometry.")
        # If image shifted by H_img_old_to_new, new pixels map back via inv(delta_h_px)
        new_H = self.geometry.H @ np.linalg.inv(delta_h_px)
        self.geometry = PlanarCameraGeometry(
            homography_px_to_world=new_H,
            camera_matrix=self.geometry.K,
            dist_coeffs=self.geometry.D,
            measurement_plane_z_m=self.geometry.plane_z_m,
            path=self.geometry.path,
        )
        self.config.calibration_version = self._bump_version(self.config.calibration_version)
        self.is_valid = True
        self.validity_state = ValidityState.VALID
        self.invalidation_reason = ""
        rec = CalibrationRecord(
            version=self.config.calibration_version,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            method="online_pose_recovery",
            coordinate_system=self.config.coordinate_system_name,
            measurement_plane_z_m=self.config.measurement_plane_z_m,
            reprojection_rmse_m=self.reprojection_rmse_m,
            max_residual_m=self.max_residual_m,
            num_correspondences=len(self.config.image_points_px),
            condition_number=float(np.linalg.cond(new_H)),
            valid=True,
            notes=reason,
        )
        self.history.append(rec)
        return rec

    def invalidate(self, state: ValidityState, reason: str) -> None:
        self.is_valid = False
        self.validity_state = state
        self.invalidation_reason = reason

    def parallax_velocity_scale_factor(self, object_height_m: Optional[float] = None) -> float:
        """
        Return velocity overestimation factor Zc / (Zc - h) if tracking elevated feature instead of Z=0.
        Returns 1.0 when measuring at ground-contact plane (h = 0) or camera height is unknown.
        """
        h = self.config.nominal_object_height_m if object_height_m is None else float(object_height_m)
        zc = None
        if self.geometry is not None and self.geometry.cam_center_world is not None:
            zc = abs(float(self.geometry.cam_center_world[2]) - self.geometry.plane_z_m)
        elif self.camera_height_m is not None:
            zc = float(self.camera_height_m)
        if zc is None or zc <= h + 1e-3 or h <= 0.0:
            return 1.0
        return zc / (zc - h)

    def save_history(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "version": r.version,
                "timestamp_utc": r.timestamp_utc,
                "method": r.method,
                "coordinate_system": r.coordinate_system,
                "measurement_plane_z_m": r.measurement_plane_z_m,
                "reprojection_rmse_m": r.reprojection_rmse_m,
                "max_residual_m": r.max_residual_m,
                "num_correspondences": r.num_correspondences,
                "condition_number": r.condition_number,
                "valid": r.valid,
                "notes": r.notes,
            }
            for r in self.history
        ]
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _fail_record(self, reason: str) -> CalibrationRecord:
        self.is_valid = False
        self.validity_state = ValidityState.CALIBRATION_INVALID
        self.invalidation_reason = reason
        rec = CalibrationRecord(
            version=self.config.calibration_version,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            method=self.config.method,
            coordinate_system=self.config.coordinate_system_name,
            measurement_plane_z_m=self.config.measurement_plane_z_m,
            reprojection_rmse_m=float("nan"),
            max_residual_m=float("nan"),
            num_correspondences=len(self.config.image_points_px),
            condition_number=float("inf"),
            valid=False,
            notes=reason,
        )
        self.history.append(rec)
        return rec

    @staticmethod
    def _check_non_collinear(pts: np.ndarray) -> bool:
        if len(pts) < 4:
            return False
        centered = pts - np.mean(pts, axis=0)
        svals = np.linalg.svd(centered, compute_uv=False)
        if len(svals) < 2 or svals[0] < 1e-9:
            return False
        return (svals[1] / svals[0]) > 1e-3

    @staticmethod
    def _bump_version(ver: str) -> str:
        if ver.startswith("v") and "." in ver:
            parts = ver[1:].split(".")
            if parts[-1].isdigit():
                parts[-1] = str(int(parts[-1]) + 1)
                return "v" + ".".join(parts)
        return ver + ".1"
