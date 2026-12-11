"""Measurement provenance, structured audit logging, and diagnostic export (Section 11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.types import (
    CalibrationHealthReport,
    ConveyorSpeedMeasurement,
    CountEvent,
    PhysicalTrack,
)


class ProvenanceLogger:
    """Persists traceable measurement, health, and crossing-event audit logs as JSONL + summary JSON."""

    def __init__(self, output_dir: str | Path) -> None:
        self.out_dir = Path(output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._meas_fp = (self.out_dir / "measurements.jsonl").open("w", encoding="utf-8")
        self._events_fp = (self.out_dir / "count_events.jsonl").open("w", encoding="utf-8")
        self._health_fp = (self.out_dir / "calibration_health.jsonl").open("w", encoding="utf-8")

    def log_frame(
        self,
        frame_index: int,
        conveyor_meas: ConveyorSpeedMeasurement,
        tracks: list[PhysicalTrack],
        health: CalibrationHealthReport,
        new_events: list[CountEvent],
        extra_events: list[str] | None = None,
    ) -> None:
        conveyor_rec = {
            "frame_index": frame_index,
            "measurement_id": conveyor_meas.uncertainty.measurement_id,
            "entity_type": "conveyor",
            "entity_id": conveyor_meas.section_id,
            "timestamp_s": round(conveyor_meas.timestamp_s, 5),
            "speed_mps": None if conveyor_meas.speed_mps != conveyor_meas.speed_mps else round(conveyor_meas.speed_mps, 5),
            "units": "m/s",
            "operating_state": conveyor_meas.operating_state.value,
            "coordinate_system": conveyor_meas.uncertainty.coordinate_system.value,
            "calibration_version": conveyor_meas.uncertainty.calibration_version,
            "estimation_source": conveyor_meas.estimation_source,
            "std_velocity_mps": None if conveyor_meas.uncertainty.std_velocity_mps != conveyor_meas.uncertainty.std_velocity_mps else round(conveyor_meas.uncertainty.std_velocity_mps, 5),
            "validity": conveyor_meas.uncertainty.validity.value,
            "reasons": conveyor_meas.uncertainty.reasons,
            "diagnostic_events": extra_events or [],
        }
        self._meas_fp.write(json.dumps(conveyor_rec) + "\n")

        for trk in tracks:
            trk_rec = {
                "frame_index": frame_index,
                "measurement_id": trk.uncertainty.measurement_id,
                "entity_type": "object",
                "entity_id": trk.track_id,
                "timestamp_s": round(trk.timestamp_s, 5),
                "world_xy_m": [round(trk.world_xy_m[0], 4), round(trk.world_xy_m[1], 4)],
                "curvilinear_sn_m": [round(trk.curvilinear_sn_m[0], 4), round(trk.curvilinear_sn_m[1], 4)],
                "speed_mps": round(trk.speed_mps, 5),
                "along_track_speed_mps": round(trk.along_track_speed_mps, 5),
                "relative_to_conveyor_mps": None if trk.relative_to_conveyor_mps != trk.relative_to_conveyor_mps else round(trk.relative_to_conveyor_mps, 5),
                "units": "m/s",
                "coordinate_system": trk.uncertainty.coordinate_system.value,
                "calibration_version": trk.uncertainty.calibration_version,
                "estimation_source": trk.uncertainty.estimation_source,
                "std_velocity_mps": None if trk.uncertainty.std_velocity_mps != trk.uncertainty.std_velocity_mps else round(trk.uncertainty.std_velocity_mps, 5),
                "validity": trk.uncertainty.validity.value,
                "reasons": trk.uncertainty.reasons,
                "semantic_label": trk.semantic_label,
                "visibility_state": trk.visibility_state,
            }
            self._meas_fp.write(json.dumps(trk_rec) + "\n")

        for evt in new_events:
            evt_rec = {
                "event_id": evt.event_id,
                "boundary_id": evt.boundary_id,
                "lane_id": evt.lane_id,
                "track_id": evt.track_id,
                "timestamp_s": round(evt.timestamp_s, 5),
                "direction": evt.direction,
                "crossing_position_m": [round(evt.crossing_position_m[0], 4), round(evt.crossing_position_m[1], 4)],
                "object_speed_mps": round(evt.object_speed_mps, 5),
                "conveyor_speed_mps": None if evt.conveyor_speed_mps != evt.conveyor_speed_mps else round(evt.conveyor_speed_mps, 5),
                "inter_object_spacing_m": None if evt.inter_object_spacing_m is None else round(evt.inter_object_spacing_m, 4),
                "headway_s": None if evt.headway_s is None else round(evt.headway_s, 4),
                "semantic_label": evt.semantic_label,
                "validity": evt.validity.value,
                "calibration_version": evt.calibration_version,
                "measurement_id": evt.measurement_id,
            }
            self._events_fp.write(json.dumps(evt_rec) + "\n")

        health_rec = {
            "frame_index": frame_index,
            "timestamp_s": round(health.timestamp_s, 5),
            "calibration_version": health.calibration_version,
            "camera_moved": health.camera_moved,
            "camera_vibration_px": round(health.camera_vibration_px, 3),
            "homography_residual_m": None if health.homography_residual_m != health.homography_residual_m else round(health.homography_residual_m, 5),
            "reference_visible_ratio": round(health.reference_visible_ratio, 3),
            "image_sharpness_score": round(health.image_sharpness_score, 2),
            "brightness_mean": round(health.brightness_mean, 2),
            "timestamp_jitter_ratio": round(health.timestamp_jitter_ratio, 4),
            "status": health.status.value,
            "recommended_action": health.recommended_action,
            "diagnostics": health.diagnostics,
        }
        self._health_fp.write(json.dumps(health_rec) + "\n")

    def write_summary(self, summary: dict[str, Any]) -> Path:
        p = self.out_dir / "summary_report.json"
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return p

    def close(self) -> None:
        self._meas_fp.close()
        self._events_fp.close()
        self._health_fp.close()
