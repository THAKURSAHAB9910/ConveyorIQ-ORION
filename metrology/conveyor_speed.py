"""Independent conveyor surface motion measurement engine (Phase Correlation + Multi-Feature LK Consensus)."""

from __future__ import annotations

from collections import deque
import math
from typing import Optional
import cv2
import numpy as np

from conveyor_models.adapters import RollerConveyorAdapter, build_conveyor_adapter
from core.config import ConveyorSectionConfig, UncertaintyConfig
from core.types import (
    ConveyorMechanism,
    ConveyorSpeedMeasurement,
    ConveyorState,
    CoordinateFrame,
    UncertaintyReport,
    ValidityState,
)
from geometry.transforms import PlanarCameraGeometry


class IndependentConveyorSpeedEstimator:
    """
    Measures physical conveyor speed independently of tracked objects by masking out
    object footprints and fusing rectified 2D phase correlation with sparse LK optical flow.
    """

    def __init__(
        self,
        conveyor_cfg: ConveyorSectionConfig,
        uncertainty_cfg: UncertaintyConfig,
        geometry: Optional[PlanarCameraGeometry],
        calibration_version: str = "uncalibrated",
        reprojection_rmse_m: float = float("nan"),
    ) -> None:
        self.cfg = conveyor_cfg
        self.unc_cfg = uncertainty_cfg
        self.geometry = geometry
        self.calibration_version = calibration_version
        self.reprojection_rmse_m = reprojection_rmse_m
        self.adapter = build_conveyor_adapter(conveyor_cfg)

        self._prev_gray_undist: Optional[np.ndarray] = None
        self._prev_rect_strips: list[Optional[np.ndarray]] = []
        self._speed_window: deque[float] = deque(maxlen=9)
        self._rect_matrices: list[tuple[np.ndarray, tuple[int, int], tuple[float, float, float, float]]] = []
        self._hann_windows: list[np.ndarray] = []
        self._belt_roi_mask_img: Optional[np.ndarray] = None

        if self.geometry is not None:
            self._init_rectified_strips()

    def update_geometry(
        self,
        geometry: PlanarCameraGeometry,
        calibration_version: str,
        reprojection_rmse_m: float,
    ) -> None:
        self.geometry = geometry
        self.calibration_version = calibration_version
        self.reprojection_rmse_m = reprojection_rmse_m
        self._prev_rect_strips.clear()
        self._rect_matrices.clear()
        self._hann_windows.clear()
        self._init_rectified_strips()

    def _init_rectified_strips(self) -> None:
        if self.geometry is None:
            return
        rois = self.cfg.belt_texture_rois_m
        if not rois:
            # Default ROI centered along calibrated path origin if explicit texture ROIs are omitted
            rois = [[0.15, 0.05, 1.35, max(self.cfg.width_m - 0.05, 0.25)]]
        px_per_m = self.cfg.belt_strip_resolution_px_per_m
        for bounds in rois:
            if len(bounds) != 4:
                continue
            b = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
            M, size_wh, _ = self.geometry.build_metric_rectifier(b, px_per_m=px_per_m)
            # Clamp strip size for real-time CPU efficiency
            w, h = size_wh
            if w > 512 or h > 256:
                scale = min(512.0 / max(w, 1), 256.0 / max(h, 1))
                S = np.diag([scale, scale, 1.0])
                M = S @ M
                w = max(int(round(w * scale)), 16)
                h = max(int(round(h * scale)), 16)
                eff_ppm = px_per_m * scale
            else:
                eff_ppm = px_per_m
            self._rect_matrices.append((M, (w, h), (eff_ppm, float(b[0]), float(b[1]), float(b[2]))))
            self._hann_windows.append(cv2.createHanningWindow((w, h), cv2.CV_32F))
            self._prev_rect_strips.append(None)

    def estimate(
        self,
        frame_gray_undist: np.ndarray,
        dt_s: float,
        timestamp_s: float,
        object_bboxes_xyxy: list[tuple[float, float, float, float]],
        belt_roi_polygon_px: Optional[list[list[float]]] = None,
        camera_stability: float = 1.0,
        calibration_valid: bool = True,
    ) -> ConveyorSpeedMeasurement:
        """Estimate independent physical conveyor speed excluding active object footprints."""
        forward_u = self._mean_forward_direction()

        if not calibration_valid or self.geometry is None:
            self._prev_gray_undist = frame_gray_undist
            return self._invalid_measurement(
                timestamp_s, dt_s, forward_u,
                ValidityState.CALIBRATION_INVALID, ConveyorState.UNKNOWN,
                "calibration_invalid", ["Calibration invalid or uninitialized"],
            )

        if dt_s <= 1e-4 or self._prev_gray_undist is None:
            self._capture_initial_strips(frame_gray_undist, object_bboxes_xyxy)
            self._prev_gray_undist = frame_gray_undist
            return self._invalid_measurement(
                timestamp_s, dt_s, forward_u,
                ValidityState.UNKNOWN, ConveyorState.UNKNOWN,
                "warmup_first_frame", ["Initial reference frame captured"],
            )

        # Build object exclusion mask (1 = exposed conveyor surface, 0 = occupied by object)
        h_img, w_img = frame_gray_undist.shape[:2]
        free_mask = np.full((h_img, w_img), 255, dtype=np.uint8)
        if belt_roi_polygon_px and len(belt_roi_polygon_px) >= 3:
            roi_mask = np.zeros((h_img, w_img), dtype=np.uint8)
            poly = np.asarray(belt_roi_polygon_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(roi_mask, [poly], 255)
            # Erode belt boundary so stationary frame/floor edge seams are never tracked as belt texture
            roi_mask = cv2.erode(roi_mask, np.ones((17, 17), dtype=np.uint8))
            free_mask = cv2.bitwise_and(free_mask, roi_mask)

        for x1, y1, x2, y2 in object_bboxes_xyxy:
            pad = 10
            ix1 = max(0, int(math.floor(x1)) - pad)
            iy1 = max(0, int(math.floor(y1)) - pad)
            ix2 = min(w_img, int(math.ceil(x2)) + pad)
            iy2 = min(h_img, int(math.ceil(y2)) + pad)
            if ix2 > ix1 and iy2 > iy1:
                free_mask[iy1:iy2, ix1:ix2] = 0

        # 1. Roller mechanism special branch when roller ROIs are explicitly configured
        roller_adj = None
        if isinstance(self.adapter, RollerConveyorAdapter) and self.cfg.roller_rois_px:
            ppm = self.cfg.belt_strip_resolution_px_per_m
            roller_adj = self.adapter.estimate_roller_tangential_speed(
                self._prev_gray_undist, frame_gray_undist, dt_s, px_per_m=ppm
            )

        # 2. Multi-region rectified phase correlation on exposed belt strips
        pc_speeds: list[float] = []
        pc_snrs: list[float] = []
        visible_ratios: list[float] = []
        texture_energies: list[float] = []

        for idx, (M, (sw, sh), meta) in enumerate(self._rect_matrices):
            eff_ppm = meta[0]
            rect_gray = cv2.warpPerspective(frame_gray_undist, M, (sw, sh), flags=cv2.INTER_LINEAR)
            rect_mask = cv2.warpPerspective(free_mask, M, (sw, sh), flags=cv2.INTER_NEAREST)

            vis_ratio = float(np.mean(rect_mask > 0))
            visible_ratios.append(vis_ratio)

            valid_pixels = rect_gray[rect_mask > 0]
            if len(valid_pixels) < 64 or vis_ratio < 0.15:
                self._prev_rect_strips[idx] = None
                continue

            # Measure texture richness via Sobel gradient std on unmasked belt pixels
            gx = cv2.Sobel(rect_gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(rect_gray, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = np.sqrt(gx * gx + gy * gy)
            tex_energy = float(np.mean(grad_mag[rect_mask > 0]))
            texture_energies.append(tex_energy)

            # Fill masked object regions with local unmasked mean to avoid artificial step edges in FFT
            mean_val = float(np.mean(valid_pixels))
            clean_rect = rect_gray.astype(np.float32)
            clean_rect[rect_mask == 0] = mean_val
            clean_rect -= mean_val

            prev_rect = self._prev_rect_strips[idx]
            self._prev_rect_strips[idx] = clean_rect
            if prev_rect is None or tex_energy < 5.5:
                continue

            shift, response = cv2.phaseCorrelate(prev_rect, clean_rect, window=self._hann_windows[idx])
            dx_px, dy_px = float(shift[0]), float(shift[1])
            dx_m = dx_px / eff_ppm
            dy_m = dy_px / eff_ppm
            v_vec = np.array([dx_m / dt_s, dy_m / dt_s], dtype=np.float64)
            v_along = float(np.dot(v_vec, forward_u))
            if abs(v_along) <= self.cfg.expected_max_speed_mps * 1.5 and float(response) >= 0.08:
                pc_speeds.append(v_along)
                pc_snrs.append(float(response))

        # 3. Sparse LK optical flow on exposed belt pixels (cross-validation & curved/oblique fallback)
        lk_speed, lk_inlier_ratio = self._estimate_sparse_lk(
            self._prev_gray_undist, frame_gray_undist, free_mask, dt_s, forward_u
        )

        self._prev_gray_undist = frame_gray_undist

        mean_vis = float(np.mean(visible_ratios)) if visible_ratios else 0.0
        mean_tex = float(np.mean(texture_energies)) if texture_energies else 0.0

        # Check roller mode if surface strips have low/no texture
        if roller_adj is not None and roller_adj.valid and not pc_speeds and lk_speed is None:
            return self._build_valid_measurement(
                timestamp_s, dt_s, roller_adj.effective_speed_mps, forward_u,
                roller_adj.estimation_source_tag, 0.85, 0.7, camera_stability, 1.0,
            )

        # Distinguish UNOBSERVABLE surface from CONFIRMED STOP
        if mean_vis < 0.15:
            return self._invalid_measurement(
                timestamp_s, dt_s, forward_u,
                ValidityState.REFERENCE_LOST, ConveyorState.UNOBSERVABLE,
                "surface_occluded", [f"Exposed belt area {mean_vis:.2f} < 0.15"],
            )

        if mean_tex < 5.5 and lk_speed is None and not pc_speeds:
            return self._invalid_measurement(
                timestamp_s, dt_s, forward_u,
                ValidityState.REFERENCE_LOST, ConveyorState.UNOBSERVABLE,
                "featureless_surface", [f"Belt texture gradient {mean_tex:.2f} too low to observe motion"],
            )

        # Fuse Phase Correlation & LK Optical Flow
        pc_med = float(np.median(pc_speeds)) if pc_speeds else None
        pc_snr = float(np.median(pc_snrs)) if pc_snrs else 0.0

        if pc_med is not None and lk_speed is not None:
            diff = abs(pc_med - lk_speed)
            agreement = float(math.exp(-diff / 0.15))
            raw_speed = 0.65 * pc_med + 0.35 * lk_speed if pc_snr >= 0.12 else 0.35 * pc_med + 0.65 * lk_speed
            source = "phase_corr+lk_consensus"
            feat_quality = min(1.0, 0.5 * min(pc_snr * 3.0, 1.0) + 0.5 * lk_inlier_ratio)
        elif pc_med is not None:
            raw_speed = pc_med
            agreement = 0.8
            source = "phase_correlation_rectified"
            feat_quality = min(1.0, pc_snr * 3.0)
        elif lk_speed is not None:
            raw_speed = lk_speed
            agreement = 0.8
            source = "lk_optical_flow"
            feat_quality = lk_inlier_ratio
        else:
            return self._invalid_measurement(
                timestamp_s, dt_s, forward_u,
                ValidityState.REFERENCE_LOST, ConveyorState.UNOBSERVABLE,
                "no_valid_motion_consensus", ["Neither phase correlation nor LK flow yielded reliable belt tracks"],
            )

        # Mechanism-level adjustment (e.g. incline compensation)
        adj = self.adapter.adjust_surface_speed(raw_speed)
        self._speed_window.append(adj.effective_speed_mps)
        smoothed_speed = float(np.median(self._speed_window))

        return self._build_valid_measurement(
            timestamp_s,
            dt_s,
            smoothed_speed,
            forward_u,
            source,
            inlier_ratio=max(lk_inlier_ratio, min(pc_snr * 2.5, 1.0)),
            snr=pc_snr,
            camera_stability=camera_stability,
            agreement=agreement,
            feat_quality=feat_quality,
        )

    def _capture_initial_strips(
        self,
        frame_gray: np.ndarray,
        object_bboxes_xyxy: list[tuple[float, float, float, float]],
    ) -> None:
        h_img, w_img = frame_gray.shape[:2]
        free_mask = np.full((h_img, w_img), 255, dtype=np.uint8)
        for x1, y1, x2, y2 in object_bboxes_xyxy:
            free_mask[max(0, int(y1) - 8):min(h_img, int(y2) + 8), max(0, int(x1) - 8):min(w_img, int(x2) + 8)] = 0
        for idx, (M, (sw, sh), _) in enumerate(self._rect_matrices):
            rg = cv2.warpPerspective(frame_gray, M, (sw, sh), flags=cv2.INTER_LINEAR)
            rm = cv2.warpPerspective(free_mask, M, (sw, sh), flags=cv2.INTER_NEAREST)
            valid_px = rg[rm > 0]
            if len(valid_px) >= 32:
                mv = float(np.mean(valid_px))
                cr = rg.astype(np.float32)
                cr[rm == 0] = mv
                cr -= mv
                self._prev_rect_strips[idx] = cr

    def _estimate_sparse_lk(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        free_mask: np.ndarray,
        dt_s: float,
        forward_u: np.ndarray,
    ) -> tuple[Optional[float], float]:
        if self.geometry is None:
            return None, 0.0
        ys, xs = np.where(free_mask > 0)
        if len(xs) < 64:
            return None, 0.0
        h_img, w_img = prev_gray.shape[:2]
        x0, y0 = max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4)
        x1, y1 = min(w_img, int(xs.max()) + 5), min(h_img, int(ys.max()) + 5)

        p_crop = prev_gray[y0:y1, x0:x1]
        c_crop = curr_gray[y0:y1, x0:x1]
        m_crop = free_mask[y0:y1, x0:x1]

        pts = cv2.goodFeaturesToTrack(
            p_crop, maxCorners=64, qualityLevel=0.05, minDistance=12, mask=m_crop
        )
        if pts is None or len(pts) < 8:
            return None, 0.0
        nxt, status, err = cv2.calcOpticalFlowPyrLK(
            p_crop, c_crop, pts, None, winSize=(15, 15), maxLevel=2
        )
        ok = (status.ravel() == 1) & (err.ravel() < 12.0)
        if np.sum(ok) < 5:
            return None, 0.0

        p0 = pts[ok].reshape(-1, 2) + np.array([x0, y0], dtype=np.float32)
        p1 = nxt[ok].reshape(-1, 2) + np.array([x0, y0], dtype=np.float32)
        speeds = []
        for (u0, v0), (u1, v1) in zip(p0, p1):
            w0 = self.geometry.pixel_to_world((float(u0), float(v0)))
            w1 = self.geometry.pixel_to_world((float(u1), float(v1)))
            v_world = np.array([(w1[0] - w0[0]) / dt_s, (w1[1] - w0[1]) / dt_s], dtype=np.float64)
            v_along = float(np.dot(v_world, forward_u))
            if abs(v_along) <= self.cfg.expected_max_speed_mps * 1.5:
                speeds.append(v_along)

        if len(speeds) < 4:
            return None, 0.0
        arr = np.asarray(speeds, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) + 1e-4
        inliers = np.abs(arr - med) <= max(2.5 * mad, 0.04)
        inlier_ratio = float(np.mean(inliers)) * (len(speeds) / max(len(pts), 1))
        return float(np.median(arr[inliers])) if np.any(inliers) else med, min(inlier_ratio * 2.0, 1.0)

    def _build_valid_measurement(
        self,
        timestamp_s: float,
        dt_s: float,
        speed_mps: float,
        forward_u: np.ndarray,
        source: str,
        inlier_ratio: float,
        snr: float,
        camera_stability: float,
        agreement: float,
        feat_quality: float = 0.8,
    ) -> ConveyorSpeedMeasurement:
        stop_th = self.cfg.stop_speed_threshold_mps
        if abs(speed_mps) < stop_th:
            op_state = ConveyorState.STOPPED_CONFIRMED
            speed_mps = 0.0
        elif speed_mps < -stop_th:
            op_state = ConveyorState.REVERSING
        else:
            op_state = ConveyorState.RUNNING_NOMINAL
            if len(self._speed_window) >= 4:
                dv = self._speed_window[-1] - self._speed_window[0]
                if dv > 0.08:
                    op_state = ConveyorState.ACCELERATING
                elif dv < -0.08:
                    op_state = ConveyorState.DECELERATING

        # Propagate displacement & dt uncertainty: sigma_v = sqrt((sigma_x/dt)^2 + (v * sigma_t / dt)^2)
        mean_m_per_px = 0.002
        if self.geometry is not None and self._rect_matrices:
            mean_m_per_px = 1.0 / self._rect_matrices[0][2][0]
        sigma_x = self.unc_cfg.pixel_loc_std_px * mean_m_per_px / max(math.sqrt(max(inlier_ratio * 10.0, 1.0)), 1.0)
        sigma_t = self.unc_cfg.timestamp_jitter_std_s
        sigma_v = math.sqrt((sigma_x / max(dt_s, 1e-3)) ** 2 + (speed_mps * sigma_t / max(dt_s, 1e-3)) ** 2)

        validity = ValidityState.VALID
        reasons: list[str] = []
        if feat_quality < self.unc_cfg.min_feature_quality:
            validity = ValidityState.LOW_CONFIDENCE
            reasons.append(f"low_feature_quality={feat_quality:.2f}")
        if sigma_v > self.unc_cfg.max_valid_vel_std_mps:
            validity = ValidityState.LOW_CONFIDENCE
            reasons.append(f"high_velocity_std={sigma_v:.3f}m/s")
        if camera_stability < 0.5:
            validity = ValidityState.CAMERA_MOVED
            reasons.append("camera_instability")

        unc = UncertaintyReport(
            coordinate_system=CoordinateFrame.CONVEYOR_CURVILINEAR,
            calibration_version=self.calibration_version,
            timestamp_s=timestamp_s,
            std_position_m=sigma_x,
            std_velocity_mps=sigma_v,
            variance_velocity=sigma_v ** 2,
            temporal_window_s=dt_s * max(len(self._speed_window), 1),
            calibration_residual_m=self.reprojection_rmse_m,
            feature_quality=feat_quality,
            track_continuity=inlier_ratio,
            camera_stability=camera_stability,
            estimator_agreement=agreement,
            estimation_source=source,
            validity=validity,
            reasons=reasons,
        )
        return ConveyorSpeedMeasurement(
            timestamp_s=timestamp_s,
            speed_mps=speed_mps,
            speed_magnitude_mps=abs(speed_mps),
            direction_unit_xy=(float(forward_u[0]), float(forward_u[1])),
            mechanism=self.cfg.mechanism,
            operating_state=op_state,
            estimation_source=source,
            raw_displacement_m=speed_mps * dt_s,
            dt_s=dt_s,
            inlier_ratio=inlier_ratio,
            snr=snr,
            uncertainty=unc,
            section_id=self.cfg.section_id,
        )

    def _invalid_measurement(
        self,
        timestamp_s: float,
        dt_s: float,
        forward_u: np.ndarray,
        validity: ValidityState,
        op_state: ConveyorState,
        source: str,
        reasons: list[str],
    ) -> ConveyorSpeedMeasurement:
        unc = UncertaintyReport(
            coordinate_system=CoordinateFrame.CONVEYOR_CURVILINEAR,
            calibration_version=self.calibration_version,
            timestamp_s=timestamp_s,
            std_position_m=float("nan"),
            std_velocity_mps=float("nan"),
            variance_velocity=float("nan"),
            calibration_residual_m=self.reprojection_rmse_m,
            feature_quality=0.0,
            estimation_source=source,
            validity=validity,
            reasons=reasons,
        )
        return ConveyorSpeedMeasurement(
            timestamp_s=timestamp_s,
            speed_mps=float("nan"),
            speed_magnitude_mps=float("nan"),
            direction_unit_xy=(float(forward_u[0]), float(forward_u[1])),
            mechanism=self.cfg.mechanism,
            operating_state=op_state,
            estimation_source=source,
            raw_displacement_m=float("nan"),
            dt_s=dt_s,
            inlier_ratio=0.0,
            snr=0.0,
            uncertainty=unc,
            section_id=self.cfg.section_id,
        )

    def _mean_forward_direction(self) -> np.ndarray:
        if self.geometry is not None and len(self.geometry.path.segment_vecs) > 0:
            v = np.mean(self.geometry.path.segment_vecs, axis=0)
            n = max(float(np.linalg.norm(v)), 1e-9)
            return v / n
        return np.array([1.0, 0.0], dtype=np.float64)
