"""Mechanism-specific conveyor metrology adapters (Section 4)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional
import cv2
import numpy as np

from core.config import ConveyorSectionConfig
from core.types import ConveyorMechanism


@dataclass(slots=True)
class MechanismAdjustment:
    effective_speed_mps: float
    estimation_source_tag: str
    valid: bool
    reason: str = ""
    roller_omega_rad_s: Optional[float] = None


class ConveyorMechanismAdapter:
    """Base adapter translating surface/rotational observations to effective material transport speed."""

    def __init__(self, config: ConveyorSectionConfig) -> None:
        self.config = config

    def adjust_surface_speed(
        self,
        planar_speed_mps: float,
        frame_gray: Optional[np.ndarray] = None,
        prev_gray: Optional[np.ndarray] = None,
        dt_s: float = 0.0,
    ) -> MechanismAdjustment:
        return MechanismAdjustment(
            effective_speed_mps=planar_speed_mps,
            estimation_source_tag=self.config.mechanism.value,
            valid=True,
        )


class InclinedBeltAdapter(ConveyorMechanismAdapter):
    """Accounts for conveyor incline/decline angle when plane homography is horizontal vs belt-aligned."""

    def adjust_surface_speed(
        self,
        planar_speed_mps: float,
        frame_gray: Optional[np.ndarray] = None,
        prev_gray: Optional[np.ndarray] = None,
        dt_s: float = 0.0,
    ) -> MechanismAdjustment:
        # If calibration plane is already on the inclined belt surface, cos(0) applies;
        # if horizontal projection was used, incline_deg compensates slant length.
        theta = math.radians(self.config.incline_deg)
        cos_t = max(math.cos(theta), 0.2)
        speed = planar_speed_mps / cos_t if abs(self.config.incline_deg) > 1e-3 else planar_speed_mps
        return MechanismAdjustment(
            effective_speed_mps=speed,
            estimation_source_tag=f"{self.config.mechanism.value}(incline={self.config.incline_deg:.1f}deg)",
            valid=True,
        )


class RollerConveyorAdapter(ConveyorMechanismAdapter):
    """
    Distinguishes roller rotational surface speed (v = omega * r) from object translation.
    Uses configured roller ROIs when belt surface is absent between rollers.
    """

    def __init__(self, config: ConveyorSectionConfig) -> None:
        super().__init__(config)
        self._prev_roller_pts: dict[int, np.ndarray] = {}

    def estimate_roller_tangential_speed(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        dt_s: float,
        px_per_m: float,
    ) -> Optional[MechanismAdjustment]:
        if dt_s <= 1e-4 or not self.config.roller_rois_px or self.config.roller_radius_m is None:
            return None

        r_m = float(self.config.roller_radius_m)
        tangential_speeds: list[float] = []
        omegas: list[float] = []

        for idx, roi in enumerate(self.config.roller_rois_px):
            if len(roi) != 4:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in roi]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(curr_gray.shape[1], x2), min(curr_gray.shape[0], y2)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue

            patch_prev = prev_gray[y1:y2, x1:x2]
            patch_curr = curr_gray[y1:y2, x1:x2]
            pts = cv2.goodFeaturesToTrack(patch_prev, maxCorners=24, qualityLevel=0.05, minDistance=4)
            if pts is None or len(pts) < 4:
                continue
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(patch_prev, patch_curr, pts, None, winSize=(11, 11), maxLevel=2)
            ok = status.ravel() == 1
            if np.sum(ok) < 3:
                continue
            disp_px = nxt[ok].reshape(-1, 2) - pts[ok].reshape(-1, 2)
            med_dx_px = float(np.median(disp_px[:, 0]))
            v_tangential = (med_dx_px / max(px_per_m, 1.0)) / dt_s
            omega = v_tangential / r_m
            tangential_speeds.append(v_tangential)
            omegas.append(omega)

        if not tangential_speeds:
            return MechanismAdjustment(
                effective_speed_mps=0.0,
                estimation_source_tag="roller_omega_x_r",
                valid=False,
                reason="roller_surface_features_unobservable",
            )

        v_med = float(np.median(tangential_speeds))
        w_med = float(np.median(omegas))
        return MechanismAdjustment(
            effective_speed_mps=v_med,
            estimation_source_tag="roller_omega_x_r",
            valid=True,
            roller_omega_rad_s=w_med,
        )


def build_conveyor_adapter(config: ConveyorSectionConfig) -> ConveyorMechanismAdapter:
    """Factory returning the appropriate mechanism adapter for a conveyor section."""
    if config.mechanism in (ConveyorMechanism.INCLINED_BELT, ConveyorMechanism.DECLINED_BELT):
        return InclinedBeltAdapter(config)
    if config.mechanism in (ConveyorMechanism.ROLLER, ConveyorMechanism.POWERED_ROLLER):
        return RollerConveyorAdapter(config)
    return ConveyorMechanismAdapter(config)
