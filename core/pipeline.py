"""End-to-end ConveyorIQ ORION visual metrology pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Optional
import cv2
import numpy as np
import psutil

from app.visualizer import OrionVisualizer
from calibration.manager import CalibrationManager
from core.acquisition import VideoAcquisition
from core.config import SystemConfig
from core.types import ConveyorSpeedMeasurement, CountEvent, PhysicalTrack, ValidityState
from deployment.profiles import apply_deployment_profile
from diagnostics.provenance import ProvenanceLogger
from event_engine.counter import EventCountingEngine
from measurement.kinematics import PhysicalKinematicsEstimator
from metrology.conveyor_speed import IndependentConveyorSpeedEstimator
from perception.detector import build_perceptor
from tracking.metric_tracker import MetricMultiObjectTracker
from uncertainty.health_monitor import CalibrationHealthMonitor


@dataclass
class PipelineRunSummary:
    frames_processed: int
    total_count: int
    mean_fps: float
    mean_latency_ms: float
    p95_latency_ms: float
    peak_rss_mb: float
    mean_cpu_percent: float
    valid_belt_frames: int
    invalid_belt_frames: int
    camera_moved_events: int
    slip_events: int
    tracks_spawned: int
    id_switches_estimated: int
    mean_belt_speed_mps: Optional[float]
    throughput_per_min: float
    mean_spacing_m: Optional[float]
    output_dir: str


class ConveyorIQPipeline:
    """Orchestrates acquisition, calibration health, belt metrology, perception, tracking, and assurance."""

    def __init__(self, cfg: SystemConfig) -> None:
        self.cfg = cfg
        apply_deployment_profile(cfg)

        self.cal_mgr = CalibrationManager(cfg.calibration, camera_height_m=cfg.camera.camera_height_m)
        self.health_mon = CalibrationHealthMonitor(cfg.uncertainty, auto_recover_camera_shift=True)
        self.perceptor = build_perceptor(cfg.perception)
        self.belt_estimator = IndependentConveyorSpeedEstimator(
            cfg.conveyor,
            cfg.uncertainty,
            self.cal_mgr.geometry,
            cfg.calibration.calibration_version,
            self.cal_mgr.reprojection_rmse_m,
        )
        self.tracker = MetricMultiObjectTracker(cfg.tracking)
        self.kinematics = PhysicalKinematicsEstimator(cfg.tracking, cfg.uncertainty)
        self.counter = EventCountingEngine(cfg.counting_boundaries)
        self.visualizer = OrionVisualizer()
        self.logger = ProvenanceLogger(cfg.output_dir)

        self._belt_roi_mask: Optional[np.ndarray] = None
        self._active_belt_roi_px: Optional[list[list[float]]] = None
        self._proc = psutil.Process()

    def _get_belt_roi_mask(self, h: int, w: int) -> Optional[np.ndarray]:
        if self._belt_roi_mask is not None and self._belt_roi_mask.shape == (h, w):
            return self._belt_roi_mask
        poly_pts = self._active_belt_roi_px or self.cfg.calibration.belt_roi_px or self.cfg.calibration.image_points_px
        if len(poly_pts) < 3:
            return None
        mask = np.zeros((h, w), dtype=np.uint8)
        arr = np.asarray(poly_pts, dtype=np.float64)
        if self._active_belt_roi_px is None and self.cal_mgr.geometry is not None and self.cal_mgr.geometry.has_lens_model:
            arr = self.cal_mgr.geometry.raw_to_undistorted_points(arr)
        cv2.fillPoly(mask, [np.round(arr).astype(np.int32).reshape(-1, 1, 2)], 255)
        self._belt_roi_mask = mask
        return mask

    def run(
        self,
        max_frames: Optional[int] = None,
        save_video_path: Optional[str | Path] = None,
        display_window: bool = False,
    ) -> PipelineRunSummary:
        acq = VideoAcquisition(self.cfg.camera)
        latencies_ms: list[float] = []
        cpu_samples: list[float] = []
        peak_rss_mb = 0.0
        valid_belt = 0
        invalid_belt = 0
        cam_moved_count = 0
        slip_count = 0
        belt_speeds: list[float] = []
        writer: Optional[cv2.VideoWriter] = None
        last_ts = 0.0
        frames_done = 0

        self._proc.cpu_percent(interval=None)

        try:
            for pkt in acq.frames():
                if max_frames is not None and frames_done >= max_frames:
                    break
                t0 = time.perf_counter()
                last_ts = pkt.timestamp_s

                frame_u = (
                    self.cal_mgr.geometry.undistort_frame(pkt.image)
                    if self.cal_mgr.geometry is not None
                    else pkt.image
                )
                gray_u = cv2.cvtColor(frame_u, cv2.COLOR_BGR2GRAY)
                h, w = gray_u.shape[:2]
                roi_mask = self._get_belt_roi_mask(h, w)

                # 1. Online calibration health & camera pose stability check
                health, recovery_H = self.health_mon.assess(
                    gray_u,
                    roi_mask,
                    pkt.dt_s,
                    pkt.timestamp_s,
                    self.cfg.calibration.calibration_version,
                    self.cal_mgr.is_valid,
                    self.cal_mgr.reprojection_rmse_m,
                )
                extra_events: list[str] = []
                if health.camera_moved:
                    cam_moved_count += 1
                    extra_events.append("CAMERA_MOVED_DETECTED")
                    if recovery_H is not None:
                        self.cal_mgr.apply_camera_motion_correction(recovery_H, "auto_pose_recovery_from_static_anchors")
                        if self.cal_mgr.geometry is not None:
                            # Reproject belt ROI polygon into updated camera frame & invalidate cached mask
                            if self.cfg.calibration.world_points_m:
                                self._active_belt_roi_px = [
                                    list(self.cal_mgr.geometry.world_to_pixel((float(wp[0]), float(wp[1]))))
                                    for wp in self.cfg.calibration.world_points_m[:4]
                                ]
                            self._belt_roi_mask = None
                            roi_mask = self._get_belt_roi_mask(h, w)
                            self.belt_estimator.update_geometry(
                                self.cal_mgr.geometry,
                                self.cfg.calibration.calibration_version,
                                self.cal_mgr.reprojection_rmse_m,
                            )
                        if hasattr(self.perceptor, "reset_background"):
                            self.perceptor.reset_background()
                        self.health_mon.reset_reference(gray_u, roi_mask)
                        extra_events.append("CALIBRATION_AUTO_RECOVERED")
                    else:
                        if self.cfg.uncertainty.invalidate_on_unrecoverable_move:
                            self.cal_mgr.invalidate(ValidityState.CAMERA_MOVED, "camera_shifted_without_recoverable_homography")
                        else:
                            # Exploratory/panning mode: reset reference anchor frame so counting & belt speed continue with warning
                            self.health_mon.reset_reference(gray_u, roi_mask)

                # 2. General object perception (use previous conveyor stop state to gate MOG2 adaptation)
                prev_stopped = getattr(self, "_last_belt_stopped", False)
                dets = self.perceptor.detect(
                    frame_u,
                    self.cal_mgr.geometry,
                    roi_mask,
                    conveyor_stopped=prev_stopped,
                )
                obj_bboxes = [d.bbox_xyxy for d in dets]

                # 3. Independent conveyor speed estimation (masking out active objects!)
                belt_meas: ConveyorSpeedMeasurement = self.belt_estimator.estimate(
                    frame_gray_undist=gray_u,
                    dt_s=pkt.dt_s,
                    timestamp_s=pkt.timestamp_s,
                    object_bboxes_xyxy=obj_bboxes,
                    belt_roi_polygon_px=self._active_belt_roi_px or self.cfg.calibration.belt_roi_px or self.cfg.calibration.image_points_px,
                    camera_stability=self.health_mon.camera_stability,
                    calibration_valid=self.cal_mgr.is_valid,
                )
                self._last_belt_stopped = belt_meas.operating_state.value == "STOPPED_CONFIRMED"
                if belt_meas.uncertainty.validity == ValidityState.VALID and math.isfinite(belt_meas.speed_mps):
                    valid_belt += 1
                    belt_speeds.append(belt_meas.speed_mps)
                else:
                    invalid_belt += 1

                belt_vel_xy = None
                if math.isfinite(belt_meas.speed_mps):
                    belt_vel_xy = (
                        belt_meas.speed_mps * belt_meas.direction_unit_xy[0],
                        belt_meas.speed_mps * belt_meas.direction_unit_xy[1],
                    )

                # 4. World-plane Metric Multi-Object Tracking & Physical Kinematics
                raw_tracks = self.tracker.step(dets, pkt.timestamp_s, pkt.dt_s, belt_vel_xy=belt_vel_xy)
                phys_tracks: list[PhysicalTrack] = self.kinematics.build_physical_tracks(
                    raw_tracks,
                    self.cal_mgr.geometry,
                    belt_meas,
                    self.cfg.calibration.calibration_version,
                    self.cal_mgr.reprojection_rmse_m,
                    self.health_mon.camera_stability,
                    self.cal_mgr.is_valid,
                    pkt.timestamp_s,
                )
                for pt in phys_tracks:
                    if (
                        pt.uncertainty.validity == ValidityState.VALID
                        and belt_meas.uncertainty.validity == ValidityState.VALID
                        and math.isfinite(pt.relative_to_conveyor_mps)
                        and abs(pt.relative_to_conveyor_mps) > self.cfg.uncertainty.slip_threshold_mps
                    ):
                        slip_count += 1
                        extra_events.append(f"SLIP_DETECTED_T{pt.track_id}")

                # 5. Event-based boundary counting
                new_events: list[CountEvent] = self.counter.update(
                    phys_tracks, belt_meas, pkt.timestamp_s, self.cfg.calibration.calibration_version
                )

                # 6. Provenance logging
                self.logger.log_frame(pkt.frame_index, belt_meas, phys_tracks, health, new_events, extra_events)

                lat_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(lat_ms)
                frames_done += 1

                if frames_done % 10 == 0 or frames_done == 1:
                    cpu_samples.append(self._proc.cpu_percent(interval=None))
                    rss_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
                    peak_rss_mb = max(peak_rss_mb, rss_mb)

                # 7. Optional rendering
                if self.cfg.enable_overlay and (save_video_path is not None or display_window):
                    mean_lat = sum(latencies_ms[-30:]) / len(latencies_ms[-30:])
                    curr_fps = 1000.0 / max(mean_lat, 1e-3)
                    curr_cpu = cpu_samples[-1] if cpu_samples else 0.0
                    vis = self.visualizer.render(
                        frame_u,
                        self.cal_mgr.geometry,
                        self.cfg.counting_boundaries,
                        belt_meas,
                        phys_tracks,
                        health,
                        self.counter.total_count,
                        self.counter.throughput_per_min(pkt.timestamp_s),
                        curr_fps,
                        mean_lat,
                        curr_cpu,
                        mode=self.cfg.view_mode,
                        belt_roi_px=self.cfg.calibration.belt_roi_px or self.cfg.calibration.image_points_px,
                    )
                    if save_video_path is not None:
                        if writer is None:
                            Path(save_video_path).parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(
                                str(save_video_path), fourcc, self.cfg.camera.nominal_fps, (vis.shape[1], vis.shape[0])
                            )
                        writer.write(vis)
                    if display_window:
                        cv2.imshow("ConveyorIQ ORION", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
        finally:
            acq.close()
            if writer is not None:
                writer.release()
            if display_window:
                cv2.destroyAllWindows()
            self.cal_mgr.save_history(Path(self.cfg.output_dir) / "calibration_history.json")
            self.logger.close()

        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
        summary = PipelineRunSummary(
            frames_processed=frames_done,
            total_count=self.counter.total_count,
            mean_fps=1000.0 / max(mean_lat, 1e-3) if latencies_ms else 0.0,
            mean_latency_ms=mean_lat,
            p95_latency_ms=p95_lat,
            peak_rss_mb=peak_rss_mb,
            mean_cpu_percent=float(np.mean(cpu_samples)) if cpu_samples else 0.0,
            valid_belt_frames=valid_belt,
            invalid_belt_frames=invalid_belt,
            camera_moved_events=cam_moved_count,
            slip_events=slip_count,
            tracks_spawned=self.tracker.tracks_spawned,
            id_switches_estimated=self.tracker.id_switches,
            mean_belt_speed_mps=float(np.mean(belt_speeds)) if belt_speeds else None,
            throughput_per_min=self.counter.throughput_per_min(last_ts),
            mean_spacing_m=self.counter.mean_spacing_m(),
            output_dir=str(self.cfg.output_dir),
        )
        self.logger.write_summary(summary.__dict__)
        return summary
