"""Projective geometry, undistortion, analytical Jacobian propagation, and curvilinear path transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np


@dataclass(slots=True)
class CurvilinearPath:
    """Piecewise-linear arc-length parameterized conveyor centerline in world meters."""

    waypoints_xy: np.ndarray        # (N, 2) float64
    segment_vecs: np.ndarray        # (N-1, 2) unit tangents
    segment_lengths: np.ndarray     # (N-1,) meters
    cum_arc_lengths: np.ndarray     # (N,) meters

    @classmethod
    def from_waypoints(
        cls,
        waypoints_m: list[list[float]] | np.ndarray,
        forward_dir_xy: tuple[float, float] = (1.0, 0.0),
    ) -> "CurvilinearPath":
        if waypoints_m is not None and len(waypoints_m) >= 2:
            pts = np.asarray(waypoints_m, dtype=np.float64)
        else:
            fx, fy = float(forward_dir_xy[0]), float(forward_dir_xy[1])
            norm = max(float(np.hypot(fx, fy)), 1e-9)
            ux, uy = fx / norm, fy / norm
            pts = np.array([[0.0, 0.0], [ux * 10.0, uy * 10.0]], dtype=np.float64)

        diffs = np.diff(pts, axis=0)
        lengths = np.linalg.norm(diffs, axis=1)
        valid = lengths > 1e-9
        if not np.all(valid):
            keep = [pts[0]]
            for i, ok in enumerate(valid):
                if ok:
                    keep.append(pts[i + 1])
            pts = np.asarray(keep, dtype=np.float64)
            if len(pts) < 2:
                pts = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
            diffs = np.diff(pts, axis=0)
            lengths = np.linalg.norm(diffs, axis=1)

        unit_vecs = diffs / lengths[:, None]
        cum = np.concatenate([[0.0], np.cumsum(lengths)])
        return cls(
            waypoints_xy=pts,
            segment_vecs=unit_vecs,
            segment_lengths=lengths,
            cum_arc_lengths=cum,
        )

    def world_to_sn(self, xy_m: tuple[float, float] | np.ndarray) -> tuple[float, float, tuple[float, float]]:
        """Project world (X, Y) onto centerline -> (s_m, n_m, local_tangent_xy)."""
        p = np.asarray(xy_m, dtype=np.float64)
        best_dist2 = float("inf")
        best_s = 0.0
        best_n = 0.0
        best_tan = (float(self.segment_vecs[0, 0]), float(self.segment_vecs[0, 1]))

        for i in range(len(self.segment_lengths)):
            a = self.waypoints_xy[i]
            t = self.segment_vecs[i]
            L = self.segment_lengths[i]
            rel = p - a
            proj = float(np.dot(rel, t))
            # Clamp inside segment except extend endpoints cleanly on first/last segment
            if i == 0 and proj < 0.0:
                clamped = proj
            elif i == len(self.segment_lengths) - 1 and proj > L:
                clamped = proj
            else:
                clamped = float(np.clip(proj, 0.0, L))

            closest = a + clamped * t
            err_vec = p - closest
            dist2 = float(np.dot(err_vec, err_vec))
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_s = float(self.cum_arc_lengths[i] + clamped)
                # Signed lateral offset via 2D cross product (t x rel)
                best_n = float(t[0] * rel[1] - t[1] * rel[0])
                best_tan = (float(t[0]), float(t[1]))

        return best_s, best_n, best_tan


class PlanarCameraGeometry:
    """Bidirectional coordinate transforms between raw pixels, undistorted pixels, plane (X,Y), and 3D rays."""

    def __init__(
        self,
        homography_px_to_world: np.ndarray,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        rvec: Optional[np.ndarray] = None,
        tvec: Optional[np.ndarray] = None,
        measurement_plane_z_m: float = 0.0,
        path: Optional[CurvilinearPath] = None,
    ) -> None:
        self.H = np.asarray(homography_px_to_world, dtype=np.float64).reshape(3, 3)
        self.H_inv = np.linalg.inv(self.H)
        self.K = None if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.D = None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).ravel()
        self.rvec = None if rvec is None else np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        self.tvec = None if tvec is None else np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        self.plane_z_m = float(measurement_plane_z_m)
        self.path = path or CurvilinearPath.from_waypoints([], (1.0, 0.0))

        self._map1: Optional[np.ndarray] = None
        self._map2: Optional[np.ndarray] = None
        self._map_size: Optional[tuple[int, int]] = None

        self.R: Optional[np.ndarray] = None
        self.K_inv: Optional[np.ndarray] = None
        self.cam_center_world: Optional[np.ndarray] = None
        if self.K is not None and self.rvec is not None and self.tvec is not None:
            self.R, _ = cv2.Rodrigues(self.rvec)
            self.K_inv = np.linalg.inv(self.K)
            self.cam_center_world = (-self.R.T @ self.tvec).ravel()

    @property
    def has_lens_model(self) -> bool:
        return self.K is not None and self.D is not None

    @property
    def has_full_pose(self) -> bool:
        return self.cam_center_world is not None and self.R is not None and self.K_inv is not None

    def undistort_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply precomputed lens undistortion LUT if intrinsics/distortion are configured."""
        if not self.has_lens_model:
            return frame
        h, w = frame.shape[:2]
        if self._map_size != (w, h):
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                self.K, self.D, None, self.K, (w, h), cv2.CV_32FC1
            )
            self._map_size = (w, h)
        return cv2.remap(frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)

    def raw_to_undistorted_points(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        if not self.has_lens_model or len(pts) == 0:
            return pts
        undist = cv2.undistortPoints(pts.reshape(-1, 1, 2), self.K, self.D, P=self.K)
        return undist.reshape(-1, 2)

    def pixel_to_world(
        self,
        uv_undist: tuple[float, float],
        object_height_m: float = 0.0,
    ) -> tuple[float, float]:
        """Project undistorted pixel onto Z = plane_z_m + object_height_m."""
        u, v = float(uv_undist[0]), float(uv_undist[1])
        if self.has_full_pose:
            ray_cam = self.K_inv @ np.array([u, v, 1.0], dtype=np.float64)
            ray_w = self.R.T @ ray_cam
            target_z = self.plane_z_m + float(object_height_m)
            dz = float(ray_w[2])
            if abs(dz) > 1e-8:
                t_hit = (target_z - float(self.cam_center_world[2])) / dz
                if t_hit > 0:
                    p = self.cam_center_world + t_hit * ray_w
                    return float(p[0]), float(p[1])

        denom = self.H[2, 0] * u + self.H[2, 1] * v + self.H[2, 2]
        if abs(denom) < 1e-10:
            denom = 1e-10 if denom >= 0 else -1e-10
        x = (self.H[0, 0] * u + self.H[0, 1] * v + self.H[0, 2]) / denom
        y = (self.H[1, 0] * u + self.H[1, 1] * v + self.H[1, 2]) / denom
        return float(x), float(y)

    def world_to_pixel(self, xy_m: tuple[float, float], z_m: Optional[float] = None) -> tuple[float, float]:
        """Project world (X, Y, z_m) back to undistorted pixels."""
        x, y = float(xy_m[0]), float(xy_m[1])
        if self.has_full_pose and z_m is not None:
            pts3d = np.array([[[x, y, float(z_m)]]], dtype=np.float64)
            proj, _ = cv2.projectPoints(pts3d, self.rvec, self.tvec, self.K, None)
            return float(proj[0, 0, 0]), float(proj[0, 0, 1])

        denom = self.H_inv[2, 0] * x + self.H_inv[2, 1] * y + self.H_inv[2, 2]
        if abs(denom) < 1e-10:
            denom = 1e-10 if denom >= 0 else -1e-10
        u = (self.H_inv[0, 0] * x + self.H_inv[0, 1] * y + self.H_inv[0, 2]) / denom
        v = (self.H_inv[1, 0] * x + self.H_inv[1, 1] * y + self.H_inv[1, 2]) / denom
        return float(u), float(v)

    def homography_jacobian(self, uv_undist: tuple[float, float]) -> np.ndarray:
        """Analytical 2x2 Jacobian d(X, Y)/d(u, v) at undistorted pixel (u, v)."""
        u, v = float(uv_undist[0]), float(uv_undist[1])
        x_num = self.H[0, 0] * u + self.H[0, 1] * v + self.H[0, 2]
        y_num = self.H[1, 0] * u + self.H[1, 1] * v + self.H[1, 2]
        w = self.H[2, 0] * u + self.H[2, 1] * v + self.H[2, 2]
        if abs(w) < 1e-10:
            w = 1e-10 if w >= 0 else -1e-10
        w2 = w * w
        dX_du = (self.H[0, 0] * w - x_num * self.H[2, 0]) / w2
        dX_dv = (self.H[0, 1] * w - x_num * self.H[2, 1]) / w2
        dY_du = (self.H[1, 0] * w - y_num * self.H[2, 0]) / w2
        dY_dv = (self.H[1, 1] * w - y_num * self.H[2, 1]) / w2
        return np.array([[dX_du, dX_dv], [dY_du, dY_dv]], dtype=np.float64)

    def propagate_pixel_covariance(
        self,
        uv_undist: tuple[float, float],
        pixel_std_px: float,
    ) -> np.ndarray:
        """Propagate isotropic pixel localization variance to 2x2 world covariance (m^2)."""
        J = self.homography_jacobian(uv_undist)
        cov_uv = (pixel_std_px ** 2) * np.eye(2, dtype=np.float64)
        return J @ cov_uv @ J.T

    def local_meters_per_pixel(self, uv_undist: tuple[float, float]) -> float:
        """Mean spatial resolution (meters/pixel) at pixel (u, v)."""
        J = self.homography_jacobian(uv_undist)
        # Singular values give principal m/px scales
        svals = np.linalg.svd(J, compute_uv=False)
        return float(np.mean(svals))

    def build_metric_rectifier(
        self,
        world_bounds_m: tuple[float, float, float, float],
        px_per_m: float = 250.0,
    ) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
        """
        Compute warp matrix M_px_to_rect such that cv2.warpPerspective(img, M, (W, H))
        produces a top-down metric image where X grows right and Y grows down.
        """
        x_min, y_min, x_max, y_max = world_bounds_m
        out_w = max(int(round((x_max - x_min) * px_per_m)), 16)
        out_h = max(int(round((y_max - y_min) * px_per_m)), 16)

        # World -> Rectified Pixel matrix A: u_rect = (X - x_min)*px_per_m, v_rect = (Y - y_min)*px_per_m
        A = np.array(
            [
                [px_per_m, 0.0, -x_min * px_per_m],
                [0.0, px_per_m, -y_min * px_per_m],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        M_px_to_rect = A @ self.H
        return M_px_to_rect, (out_w, out_h), A
