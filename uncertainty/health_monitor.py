"""Online calibration health, camera-motion detection, and measurement assurance (Sections 8 & 9)."""

from __future__ import annotations

from collections import deque
import math
from typing import Optional
import cv2
import numpy as np

from core.config import UncertaintyConfig
from core.types import CalibrationHealthReport, ValidityState


class CalibrationHealthMonitor:
    """
    Continuously monitors static background anchors outside the conveyor ROI to separate
    normal belt motion from camera vibration, camera displacement, defocus, and timing jitter.
    """

    def __init__(self, unc_cfg: UncertaintyConfig, auto_recover_camera_shift: bool = True) -> None:
        self.cfg = unc_cfg
        self.auto_recover = auto_recover_camera_shift
        self._ref_gray: Optional[np.ndarray] = None
        self._ref_pts: Optional[np.ndarray] = None
        self._static_mask: Optional[np.ndarray] = None
        self._recent_shifts: deque[float] = deque(maxlen=15)
        self._dt_history: deque[float] = deque(maxlen=30)
        self.camera_stability: float = 1.0
        self.last_delta_homography: Optional[np.ndarray] = None

    def reset_reference(self, frame_gray_undist: np.ndarray, belt_roi_mask: Optional[np.ndarray]) -> None:
        h, w = frame_gray_undist.shape[:2]
        if belt_roi_mask is not None:
            # Exclude belt + 12px margin around belt edge so object overhangs never act as static anchors
            dilated_belt = cv2.dilate(belt_roi_mask, np.ones((25, 25), dtype=np.uint8))
            static_mask = cv2.bitwise_not(dilated_belt)
        else:
            static_mask = np.zeros((h, w), dtype=np.uint8)
            static_mask[: max(20, h // 8), :] = 255
            static_mask[h - max(20, h // 8) :, :] = 255

        pts = cv2.goodFeaturesToTrack(
            frame_gray_undist, maxCorners=80, qualityLevel=0.04, minDistance=16, mask=static_mask
        )
        self._ref_gray = frame_gray_undist.copy()
        self._ref_pts = pts
        self._static_mask = static_mask
        self.camera_stability = 1.0
        self.last_delta_homography = None

    def assess(
        self,
        frame_gray_undist: np.ndarray,
        belt_roi_mask: Optional[np.ndarray],
        dt_s: float,
        timestamp_s: float,
        calibration_version: str,
        calibration_valid: bool,
        homography_residual_m: float,
    ) -> tuple[CalibrationHealthReport, Optional[np.ndarray]]:
        """
        Inspect frame quality, timestamp regularity, and camera pose stability.
        Returns (CalibrationHealthReport, optional 3x3 recovery homography if camera shifted rigidly).
        """
        small_gray = cv2.resize(frame_gray_undist, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.Laplacian(small_gray, cv2.CV_64F).var())
        brightness = float(np.mean(small_gray))

        if dt_s > 0.0:
            self._dt_history.append(dt_s)
        jitter_ratio = 0.0
        if len(self._dt_history) >= 5:
            dt_arr = np.asarray(self._dt_history, dtype=np.float64)
            med_dt = max(float(np.median(dt_arr)), 1e-4)
            jitter_ratio = float(np.std(dt_arr) / med_dt)

        if self._ref_gray is None or self._ref_pts is None or len(self._ref_pts) < 6:
            self.reset_reference(frame_gray_undist, belt_roi_mask)

        shift_px = 0.0
        vis_ratio = 1.0
        recovery_H: Optional[np.ndarray] = None
        diagnostics: list[str] = []

        if self._ref_pts is not None and len(self._ref_pts) >= 6 and self._ref_gray is not None:
            nxt, status, err = cv2.calcOpticalFlowPyrLK(
                self._ref_gray, frame_gray_undist, self._ref_pts, None, winSize=(15, 15), maxLevel=3
            )
            ok = (status.ravel() == 1) & (err.ravel() < 12.0)
            vis_ratio = float(np.mean(ok))
            if np.sum(ok) >= 6:
                p0 = self._ref_pts[ok].reshape(-1, 2)
                p1 = nxt[ok].reshape(-1, 2)
                disp = np.linalg.norm(p1 - p0, axis=1)
                shift_px = float(np.median(disp))
                self._recent_shifts.append(shift_px)
                if shift_px >= self.cfg.camera_moved_shift_px:
                    H_delta, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 2.5)
                    if H_delta is not None and inliers is not None and float(np.mean(inliers)) >= 0.60:
                        recovery_H = H_delta
            else:
                diagnostics.append("static_reference_anchors_lost")

        vib_px = float(np.std(self._recent_shifts)) if len(self._recent_shifts) >= 4 else 0.0

        status_out = ValidityState.VALID
        action = "nominal"
        camera_moved = False

        if not calibration_valid:
            status_out = ValidityState.CALIBRATION_INVALID
            action = "run_calibration"
            diagnostics.append("base_calibration_invalid")
            self.camera_stability = 0.0
        elif shift_px >= self.cfg.camera_moved_shift_px:
            camera_moved = True
            status_out = ValidityState.CAMERA_MOVED
            self.camera_stability = max(0.0, 1.0 - shift_px / (self.cfg.camera_moved_shift_px * 2.0))
            action = "auto_recover_pose" if (recovery_H is not None and self.auto_recover) else "recalibrate_camera"
            diagnostics.append(f"camera_shift_detected={shift_px:.2f}px")
        elif vis_ratio < 0.30:
            status_out = ValidityState.REFERENCE_LOST
            self.camera_stability = 0.4
            action = "check_camera_occlusion_or_lighting"
            diagnostics.append(f"static_anchor_visibility={vis_ratio:.2f}")
        elif sharpness < self.cfg.min_sharpness_laplacian or brightness < 15.0 or brightness > 245.0:
            status_out = ValidityState.LOW_CONFIDENCE
            self.camera_stability = 0.65
            action = "check_focus_or_illumination"
            diagnostics.append(f"image_quality_degraded(sharpness={sharpness:.1f},brightness={brightness:.1f})")
        elif vib_px >= self.cfg.camera_vibration_warn_px:
            status_out = ValidityState.LOW_CONFIDENCE
            self.camera_stability = 0.75
            action = "inspect_camera_mount_vibration"
            diagnostics.append(f"camera_vibration_rms={vib_px:.2f}px")
        else:
            self.camera_stability = 1.0

        if jitter_ratio > 0.35:
            diagnostics.append(f"timestamp_jitter_ratio={jitter_ratio:.2f}")

        report = CalibrationHealthReport(
            timestamp_s=timestamp_s,
            calibration_version=calibration_version,
            camera_moved=camera_moved,
            camera_vibration_px=vib_px,
            homography_residual_m=homography_residual_m,
            reference_visible_ratio=vis_ratio,
            image_sharpness_score=sharpness,
            brightness_mean=brightness,
            timestamp_jitter_ratio=jitter_ratio,
            status=status_out,
            recommended_action=action,
            diagnostics=diagnostics,
        )
        return report, recovery_H
