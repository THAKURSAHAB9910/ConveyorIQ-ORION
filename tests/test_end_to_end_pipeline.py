"""End-to-end integration test on the 3D-projected synthetic conveyor dataset."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from benchmarks.synthetic_conveyor import generate_synthetic_conveyor_dataset
from core.config import (
    CalibrationConfig,
    CameraConfig,
    ConveyorSectionConfig,
    CountingBoundaryConfig,
    PerceptionConfig,
    SystemConfig,
    TrackingConfig,
)
from core.pipeline import ConveyorIQPipeline


def test_end_to_end_pipeline_ramp_stop_restart(tmp_path: Path):
    ds = generate_synthetic_conveyor_dataset(
        out_dir=tmp_path / "synth",
        scenario_name="e2e_ramp_stop",
        duration_s=9.5,
        fps=30.0,
        pitch_deg=32.0,
        camera_height_m=2.0,
        belt_texture="ribbed",
        speed_profile="ramp_stop_restart",
        seed=5,
    )

    cfg = SystemConfig(
        profile_name="e2e_test",
        camera=CameraConfig(source=ds["video_path"], nominal_fps=30.0),
        calibration=CalibrationConfig(
            method="homography",
            image_points_px=ds["belt_corners_px"],
            world_points_m=ds["belt_corners_world_m"],
            belt_roi_px=ds["belt_corners_px"],
            max_reprojection_error_m=0.02,
        ),
        conveyor=ConveyorSectionConfig(
            width_m=0.7,
            belt_texture_rois_m=[[0.15, 0.08, 1.95, 0.62]],
            belt_strip_resolution_px_per_m=220.0,
        ),
        perception=PerceptionConfig(
            backend="classical_hybrid",
            min_object_area_px=180,
            contact_point_mode="bottom_center",
            enable_watershed_split=True,
        ),
        tracking=TrackingConfig(min_hits=4, max_assoc_distance_m=0.35),
        counting_boundaries=[
            CountingBoundaryConfig(
                boundary_id="gate_main",
                s_position_m=ds["gate_s_m"],
                hysteresis_m=0.06,
                min_track_travel_m=0.20,
                min_track_hits=4,
            )
        ],
        output_dir=str(tmp_path / "run_out"),
        enable_overlay=False,
    )

    pipe = ConveyorIQPipeline(cfg)
    summary = pipe.run()

    assert summary.frames_processed == int(9.5 * 30)
    # Compare count against ground truth
    assert abs(summary.total_count - ds["total_expected_count"]) <= 1
    assert summary.valid_belt_frames > 150
    assert (tmp_path / "run_out" / "measurements.jsonl").exists()
    assert (tmp_path / "run_out" / "count_events.jsonl").exists()
    assert (tmp_path / "run_out" / "calibration_health.jsonl").exists()
    assert (tmp_path / "run_out" / "summary_report.json").exists()

    # Check belt speed MAE against synthetic GT
    gt_speeds = [f["belt_speed_mps"] for f in ds["frames"]]
    meas_lines = (tmp_path / "run_out" / "measurements.jsonl").read_text(encoding="utf-8").splitlines()
    belt_recs = [json.loads(line) for line in meas_lines if '"entity_type": "conveyor"' in line]
    errs = []
    for rec in belt_recs:
        if rec["validity"] == "VALID" and rec["speed_mps"] is not None:
            idx = rec["frame_index"]
            errs.append(abs(rec["speed_mps"] - gt_speeds[idx]))
    mae = float(np.mean(errs))
    assert mae < 0.08, f"Belt speed MAE too high: {mae:.4f} m/s"
