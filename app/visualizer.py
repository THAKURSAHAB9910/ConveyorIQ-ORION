"""Operator and Engineering visual telemetry renderers (Section 16)."""

from __future__ import annotations

import math
from typing import Optional
import cv2
import numpy as np

from core.config import CountingBoundaryConfig
from core.types import (
    CalibrationHealthReport,
    ConveyorSpeedMeasurement,
    PhysicalTrack,
    ValidityState,
)
from geometry.transforms import PlanarCameraGeometry


def _validity_color(v: ValidityState) -> tuple[int, int, int]:
    if v == ValidityState.VALID:
        return (65, 200, 90)
    if v in (ValidityState.LOW_CONFIDENCE, ValidityState.TRACK_AMBIGUOUS):
        return (40, 190, 245)
    return (55, 65, 235)


class OrionVisualizer:
    """Renders Operator, Engineering, and Split diagnostic views."""

    def render(
        self,
        frame_bgr: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        boundaries: list[CountingBoundaryConfig],
        conveyor_meas: ConveyorSpeedMeasurement,
        tracks: list[PhysicalTrack],
        health: CalibrationHealthReport,
        total_count: int,
        throughput_per_min: float,
        fps: float,
        latency_ms: float,
        cpu_pct: float,
        mode: str = "split",
        belt_roi_px: Optional[list[list[float]]] = None,
    ) -> np.ndarray:
        if mode == "operator":
            return self._render_operator(
                frame_bgr, geometry, boundaries, conveyor_meas, tracks, health, total_count, throughput_per_min
            )
        if mode == "engineering":
            return self._render_engineering_feed(
                frame_bgr, geometry, boundaries, conveyor_meas, tracks, health,
                total_count, throughput_per_min, fps, latency_ms, cpu_pct, belt_roi_px
            )
        op = self._render_operator(
            frame_bgr, geometry, boundaries, conveyor_meas, tracks, health, total_count, throughput_per_min
        )
        panel = self._render_engineering_sidepanel(
            op.shape[0], geometry, conveyor_meas, tracks, health, fps, latency_ms, cpu_pct
        )
        return np.hstack([op, panel])

    def _draw_boundaries(
        self,
        canvas: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        boundaries: list[CountingBoundaryConfig],
    ) -> None:
        if geometry is None:
            return
        for bnd in boundaries:
            # Find world points along s = s_position_m across n in [-0.45, +0.45]
            n_min, n_max = bnd.n_range_m if bnd.n_range_m is not None else (-0.05, 0.75)
            # Sample along first path segment tangent
            t_vec = geometry.path.segment_vecs[0]
            n_vec = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
            p_base = geometry.path.waypoints_xy[0] + bnd.s_position_m * t_vec
            w0 = p_base + n_min * n_vec
            w1 = p_base + n_max * n_vec
            px0 = geometry.world_to_pixel((float(w0[0]), float(w0[1])))
            px1 = geometry.world_to_pixel((float(w1[0]), float(w1[1])))
            cv2.line(
                canvas,
                (int(round(px0[0])), int(round(px0[1]))),
                (int(round(px1[0])), int(round(px1[1]))),
                (0, 220, 255),
                2,
            )
            cv2.putText(
                canvas,
                bnd.boundary_id,
                (int(round(px0[0])), max(20, int(round(px0[1])) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

    def _render_operator(
        self,
        frame_bgr: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        boundaries: list[CountingBoundaryConfig],
        conveyor_meas: ConveyorSpeedMeasurement,
        tracks: list[PhysicalTrack],
        health: CalibrationHealthReport,
        total_count: int,
        throughput_per_min: float,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        self._draw_boundaries(canvas, geometry, boundaries)

        for trk in tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox_xyxy]
            col = _validity_color(trk.uncertainty.validity)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
            label = f"ID {trk.track_id} | {trk.along_track_speed_mps:.2f} m/s"
            if trk.uncertainty.validity != ValidityState.VALID:
                label += f" [{trk.uncertainty.validity.value}]"
            cv2.putText(canvas, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

        # Operator HUD header bar
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 66), (22, 24, 28), -1)
        belt_txt = (
            f"{conveyor_meas.speed_mps:.2f} m/s"
            if math.isfinite(conveyor_meas.speed_mps)
            else "UNOBSERVABLE"
        )
        v_col = _validity_color(conveyor_meas.uncertainty.validity)
        cv2.putText(
            canvas,
            f"ConveyorIQ ORION | Count: {total_count} | Throughput: {throughput_per_min:.1f}/min",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Conveyor: {belt_txt} ({conveyor_meas.operating_state.value}) | Health: {health.status.value}",
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            v_col,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _render_engineering_feed(
        self,
        frame_bgr: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        boundaries: list[CountingBoundaryConfig],
        conveyor_meas: ConveyorSpeedMeasurement,
        tracks: list[PhysicalTrack],
        health: CalibrationHealthReport,
        total_count: int,
        throughput_per_min: float,
        fps: float,
        latency_ms: float,
        cpu_pct: float,
        belt_roi_px: Optional[list[list[float]]],
    ) -> np.ndarray:
        canvas = self._render_operator(
            frame_bgr, geometry, boundaries, conveyor_meas, tracks, health, total_count, throughput_per_min
        )
        if belt_roi_px and len(belt_roi_px) >= 3:
            poly = np.asarray(belt_roi_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [poly], True, (180, 130, 50), 1)

        if geometry is not None:
            # Draw metric grid every 0.5m along X and 0.35m along Y
            for xm in [0.0, 0.5, 1.0, 1.5, 2.0]:
                p0 = geometry.world_to_pixel((xm, 0.0))
                p1 = geometry.world_to_pixel((xm, 0.7))
                cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (90, 90, 110), 1)

        for trk in tracks:
            # Trajectory tail & contact point
            pts = [geometry.world_to_pixel(xy) for xy in trk.history_xy_m[-15:]] if geometry else []
            for i in range(1, len(pts)):
                cv2.line(
                    canvas,
                    (int(pts[i - 1][0]), int(pts[i - 1][1])),
                    (int(pts[i][0]), int(pts[i][1])),
                    (255, 200, 60),
                    2,
                )
            if geometry:
                cp = geometry.world_to_pixel(trk.world_xy_m)
                cv2.circle(canvas, (int(cp[0]), int(cp[1])), 4, (0, 255, 255), -1)

        cv2.putText(
            canvas,
            f"Cal={health.calibration_version} RMSE={health.homography_residual_m:.4f}m | FPS={fps:.1f} Lat={latency_ms:.1f}ms CPU={cpu_pct:.0f}%",
            (14, canvas.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 220, 255),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _render_engineering_sidepanel(
        self,
        height_px: int,
        geometry: Optional[PlanarCameraGeometry],
        conveyor_meas: ConveyorSpeedMeasurement,
        tracks: list[PhysicalTrack],
        health: CalibrationHealthReport,
        fps: float,
        latency_ms: float,
        cpu_pct: float,
    ) -> np.ndarray:
        panel_w = 380
        panel = np.full((height_px, panel_w, 3), (26, 28, 34), dtype=np.uint8)
        y = 28

        def put(txt: str, col=(220, 225, 235), scale=0.47):
            nonlocal y
            cv2.putText(panel, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
            y += 22

        put("ENGINEERING METROLOGY VIEW", (100, 200, 255), 0.56)
        put(f"Cal Version: {health.calibration_version} | RMSE: {health.homography_residual_m:.4f} m")
        put(f"Cam Shift: {health.camera_moved} | Vib: {health.camera_vibration_px:.2f} px")
        put(f"Sharpness: {health.image_sharpness_score:.1f} | Bright: {health.brightness_mean:.1f}")
        put(f"FPS: {fps:.1f} | Latency: {latency_ms:.1f} ms | CPU: {cpu_pct:.1f}%")
        y += 6
        put("CONVEYOR ESTIMATOR", (100, 200, 255), 0.52)
        put(f"Mechanism: {conveyor_meas.mechanism.value}")
        put(f"Source: {conveyor_meas.estimation_source}")
        std_c = conveyor_meas.uncertainty.std_velocity_mps
        std_txt = f"+/-{std_c:.3f}" if math.isfinite(std_c) else "n/a"
        spd_txt = f"{conveyor_meas.speed_mps:.3f}" if math.isfinite(conveyor_meas.speed_mps) else "NaN"
        put(f"v_belt: {spd_txt} m/s ({std_txt}) | SNR: {conveyor_meas.snr:.2f}")
        put(f"State: {conveyor_meas.operating_state.value}", _validity_color(conveyor_meas.uncertainty.validity))
        y += 6
        put(f"ACTIVE TRACKS ({len(tracks)})", (100, 200, 255), 0.52)
        for trk in tracks[:6]:
            sv = trk.uncertainty.std_velocity_mps
            sv_s = f"{sv:.3f}" if math.isfinite(sv) else "nan"
            put(
                f"T{trk.track_id}: s={trk.curvilinear_sn_m[0]:.2f}m v={trk.along_track_speed_mps:.2f}+/-{sv_s} [{trk.uncertainty.validity.value[:6]}]",
                _validity_color(trk.uncertainty.validity),
                0.42,
            )

        # Mini top-down calibrated metric map at bottom of engineering panel
        map_y0 = max(y + 10, height_px - 180)
        if map_y0 + 150 <= height_px:
            cv2.rectangle(panel, (14, map_y0), (panel_w - 14, height_px - 14), (42, 46, 54), -1)
            cv2.putText(panel, "Top-Down Metric Plane (m)", (22, map_y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 190, 205), 1)
            mw = panel_w - 40
            mh = height_px - 14 - (map_y0 + 26)
            for trk in tracks:
                nx = int(np.clip(20 + (trk.world_xy_m[0] / 2.2) * mw, 20, panel_w - 20))
                ny = int(np.clip(map_y0 + 26 + (trk.world_xy_m[1] / 0.8) * mh, map_y0 + 26, height_px - 20))
                cv2.circle(panel, (nx, ny), 5, _validity_color(trk.uncertainty.validity), -1)
                cv2.putText(panel, f"{trk.track_id}", (nx + 6, ny + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1)

        return panel
