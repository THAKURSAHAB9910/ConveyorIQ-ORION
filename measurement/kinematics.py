"""Physical object kinematics, robust regression velocity, and covariance propagation."""

from __future__ import annotations

import math
from typing import Optional
import numpy as np

from core.config import TrackingConfig, UncertaintyConfig
from core.types import (
    ConveyorSpeedMeasurement,
    CoordinateFrame,
    PhysicalTrack,
    UncertaintyReport,
    ValidityState,
)
from geometry.transforms import PlanarCameraGeometry


def _huber_linear_slope(t: np.ndarray, y: np.ndarray, iters: int = 5) -> tuple[float, float]:
    """Robust IRLS linear regression y = a + b*t returning (slope b, slope std error)."""
    if len(t) < 2:
        return 0.0, float("nan")
    tc = t - np.mean(t)
    denom = float(np.sum(tc * tc))
    if denom < 1e-9:
        return 0.0, float("nan")

    w = np.ones_like(tc)
    b = float(np.sum(tc * (y - np.mean(y))) / denom)
    a = float(np.mean(y) - b * np.mean(t))
    for _ in range(iters):
        res = y - (a + b * t)
        scale = float(np.median(np.abs(res))) * 1.4826 + 1e-4
        delta = 1.345 * scale
        abs_r = np.abs(res)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        sw = float(np.sum(w))
        t_bar = float(np.sum(w * t) / sw)
        y_bar = float(np.sum(w * y) / sw)
        dt = t - t_bar
        w_denom = float(np.sum(w * dt * dt))
        if w_denom < 1e-9:
            break
        b = float(np.sum(w * dt * (y - y_bar)) / w_denom)
        a = y_bar - b * t_bar

    res = y - (a + b * t)
    dof = max(len(t) - 2, 1)
    s2 = float(np.sum(w * res * res) / dof)
    dt_w = t - float(np.sum(w * t) / max(float(np.sum(w)), 1e-9))
    var_b = s2 / max(float(np.sum(w * dt_w * dt_w)), 1e-9)
    return b, math.sqrt(max(var_b, 0.0))


class PhysicalKinematicsEstimator:
    """Converts Kalman tracks into calibrated physical velocities, accelerations, and uncertainty bounds."""

    def __init__(self, tracking_cfg: TrackingConfig, unc_cfg: UncertaintyConfig) -> None:
        self.trk_cfg = tracking_cfg
        self.unc_cfg = unc_cfg

    def build_physical_tracks(
        self,
        raw_tracks: list,
        geometry: Optional[PlanarCameraGeometry],
        conveyor_meas: ConveyorSpeedMeasurement,
        calibration_version: str,
        calibration_residual_m: float,
        camera_stability: float,
        calibration_valid: bool,
        timestamp_s: float,
    ) -> list[PhysicalTrack]:
        out: list[PhysicalTrack] = []
        belt_speed = conveyor_meas.speed_mps if np.isfinite(conveyor_meas.speed_mps) else 0.0

        for trk in raw_tracks:
            # Select observations inside configured sliding temporal window
            t_arr = np.asarray(trk.history_t, dtype=np.float64)
            xy_arr = np.asarray(trk.history_xy_m, dtype=np.float64)
            sn_arr = np.asarray(trk.history_sn_m, dtype=np.float64)
            in_win = t_arr >= (timestamp_s - self.trk_cfg.velocity_window_s)
            tw = t_arr[in_win]
            xyw = xy_arr[in_win]
            snw = sn_arr[in_win]

            kf_vx, kf_vy = float(trk.x[2]), float(trk.x[3])
            kf_var_v = float(trk.P[2, 2] + trk.P[3, 3])

            if len(tw) >= 4 and (tw[-1] - tw[0]) >= 0.08:
                vx, se_vx = _huber_linear_slope(tw, xyw[:, 0])
                vy, se_vy = _huber_linear_slope(tw, xyw[:, 1])
                vs, se_vs = _huber_linear_slope(tw, snw[:, 0])
                window_s = float(tw[-1] - tw[0])
                source = "huber_window_regression"
                reg_var = float(se_vx ** 2 + se_vy ** 2) if np.isfinite(se_vx) and np.isfinite(se_vy) else kf_var_v
            else:
                vx, vy = kf_vx, kf_vy
                vs = float(vx * conveyor_meas.direction_unit_xy[0] + vy * conveyor_meas.direction_unit_xy[1])
                window_s = float(tw[-1] - tw[0]) if len(tw) >= 2 else 0.0
                source = "kalman_state"
                reg_var = kf_var_v

            speed = math.hypot(vx, vy)
            heading = math.atan2(vy, vx) if speed > 1e-3 else math.atan2(
                conveyor_meas.direction_unit_xy[1], conveyor_meas.direction_unit_xy[0]
            )

            # Acceleration over two halves of window when enough samples exist
            accel = 0.0
            if len(tw) >= 8:
                mid = len(tw) // 2
                v1, _ = _huber_linear_slope(tw[:mid], snw[:mid, 0])
                v2, _ = _huber_linear_slope(tw[mid:], snw[mid:, 0])
                dt_mid = float(np.mean(tw[mid:]) - np.mean(tw[:mid]))
                if dt_mid > 0.05:
                    accel = (v2 - v1) / dt_mid

            # Propagate Jacobian pixel uncertainty + timestamp jitter
            cx = 0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2])
            cy = trk.bbox_xyxy[3]
            if geometry is not None:
                cov_xy = geometry.propagate_pixel_covariance((cx, cy), self.unc_cfg.pixel_loc_std_px)
                std_pos_m = math.sqrt(max(float(np.trace(cov_xy)) * 0.5, 1e-8))
            else:
                std_pos_m = float("nan")

            dt_mean = window_s / max(len(tw) - 1, 1) if len(tw) >= 2 else 0.033
            sigma_t_term = (speed * self.unc_cfg.timestamp_jitter_std_s / max(dt_mean, 1e-3)) ** 2
            prop_pos_term = (2.0 * (std_pos_m ** 2) / max(window_s ** 2, 0.04)) if np.isfinite(std_pos_m) else 0.0
            var_v = max(reg_var, prop_pos_term) + sigma_t_term
            std_v = math.sqrt(var_v) if np.isfinite(var_v) else float("nan")

            continuity = trk.hits / max(float(trk.age_frames), 1.0)
            vis_state = "visible" if trk.time_since_update == 0 else ("occluded" if trk.time_since_update <= 3 else "coast")

            # Explainable validity assignment (Section 8)
            reasons: list[str] = []
            if not calibration_valid:
                validity = ValidityState.CALIBRATION_INVALID
                reasons.append("calibration_invalid")
            elif camera_stability < 0.5:
                validity = ValidityState.CAMERA_MOVED
                reasons.append("camera_moved")
            elif trk.boundary_ambiguous:
                validity = ValidityState.TRACK_AMBIGUOUS
                reasons.append("watershed_or_touching_boundary_ambiguous")
            elif trk.hits < self.trk_cfg.min_hits or trk.time_since_update > 3:
                validity = ValidityState.LOW_CONFIDENCE
                reasons.append(f"short_or_coasting_track(hits={trk.hits},missed={trk.time_since_update})")
            elif np.isfinite(std_v) and std_v > self.unc_cfg.max_valid_vel_std_mps:
                validity = ValidityState.LOW_CONFIDENCE
                reasons.append(f"velocity_std_exceeds_threshold({std_v:.3f}>{self.unc_cfg.max_valid_vel_std_mps:.3f})")
            else:
                validity = ValidityState.VALID

            unc = UncertaintyReport(
                coordinate_system=CoordinateFrame.PLANE_METRIC,
                calibration_version=calibration_version,
                timestamp_s=timestamp_s,
                std_position_m=std_pos_m,
                std_velocity_mps=std_v,
                variance_velocity=var_v,
                temporal_window_s=window_s,
                calibration_residual_m=calibration_residual_m,
                feature_quality=trk.confidence,
                track_continuity=continuity,
                camera_stability=camera_stability,
                estimator_agreement=1.0,
                estimation_source=source,
                validity=validity,
                reasons=reasons,
            )

            rel_v = (vs - belt_speed) if np.isfinite(conveyor_meas.speed_mps) else float("nan")
            out.append(
                PhysicalTrack(
                    track_id=trk.track_id,
                    timestamp_s=timestamp_s,
                    bbox_xyxy=trk.bbox_xyxy,
                    world_xy_m=(float(trk.x[0]), float(trk.x[1])),
                    curvilinear_sn_m=trk.curvilinear_sn_m,
                    velocity_xy_mps=(vx, vy),
                    speed_mps=speed,
                    along_track_speed_mps=vs,
                    acceleration_mps2=accel,
                    relative_to_conveyor_mps=rel_v,
                    distance_travelled_m=trk.distance_travelled_m,
                    heading_rad=heading,
                    size_wh_m=trk.size_wh_m,
                    age_frames=trk.age_frames,
                    hits=trk.hits,
                    time_since_update_frames=trk.time_since_update,
                    visibility_state=vis_state,
                    semantic_label=trk.semantic_label,
                    track_confidence=trk.confidence,
                    boundary_ambiguous=trk.boundary_ambiguous,
                    uncertainty=unc,
                    history_t=list(trk.history_t),
                    history_xy_m=list(trk.history_xy_m),
                    history_sn_m=list(trk.history_sn_m),
                    crossing_times=dict(trk.crossing_times),
                )
            )
        return out
