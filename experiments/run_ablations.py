"""Reproducible laboratory ablation & benchmark suite for ConveyorIQ ORION (Sections 14 & 15)."""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

import argparse
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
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


def _evaluate_run(run_dir: Path, gt: dict) -> dict:
    meas_lines = (run_dir / "measurements.jsonl").read_text(encoding="utf-8").splitlines()
    belt_recs = [json.loads(l) for l in meas_lines if '"entity_type": "conveyor"' in l]
    obj_recs = [json.loads(l) for l in meas_lines if '"entity_type": "object"' in l]
    summary = json.loads((run_dir / "summary_report.json").read_text(encoding="utf-8"))

    gt_frames = gt["frames"]
    belt_errs = []
    for r in belt_recs:
        if r["validity"] == "VALID" and r["speed_mps"] is not None:
            gt_v = gt_frames[r["frame_index"]]["belt_speed_mps"]
            belt_errs.append(r["speed_mps"] - gt_v)

    # Match per-frame object speeds to nearest GT object by world s-coordinate
    obj_errs = []
    for r in obj_recs:
        if r["validity"] not in ("VALID", "TRACK_AMBIGUOUS"):
            continue
        f_idx = r["frame_index"]
        objs = gt_frames[f_idx]["objects"]
        if not objs:
            continue
        s_est = r["curvilinear_sn_m"][0]
        nearest = min(objs, key=lambda o: abs(o["s_m"] - s_est))
        if abs(nearest["s_m"] - s_est) < 0.22:
            obj_errs.append(r["along_track_speed_mps"] - nearest["speed_mps"])

    exp_cnt = gt["total_expected_count"]
    got_cnt = summary["total_count"]
    tp = min(exp_cnt, got_cnt)
    fp = max(0, got_cnt - exp_cnt)
    fn = max(0, exp_cnt - got_cnt)
    prec = tp / max(tp + fp, 1)
    rec_rate = tp / max(tp + fn, 1)

    return {
        "expected_count": exp_cnt,
        "measured_count": got_cnt,
        "count_precision": round(prec, 4),
        "count_recall": round(rec_rate, 4),
        "belt_speed_mae_mps": round(float(np.mean(np.abs(belt_errs))), 4) if belt_errs else None,
        "belt_speed_rmse_mps": round(float(np.sqrt(np.mean(np.square(belt_errs)))), 4) if belt_errs else None,
        "object_speed_mae_mps": round(float(np.mean(np.abs(obj_errs))), 4) if obj_errs else None,
        "object_speed_rmse_mps": round(float(np.sqrt(np.mean(np.square(obj_errs)))), 4) if obj_errs else None,
        "object_speed_bias_mps": round(float(np.mean(obj_errs)), 4) if obj_errs else None,
        "mean_fps": round(summary["mean_fps"], 2),
        "mean_latency_ms": round(summary["mean_latency_ms"], 2),
        "p95_latency_ms": round(summary["p95_latency_ms"], 2),
        "peak_rss_mb": round(summary["peak_rss_mb"], 1),
        "mean_cpu_percent": round(summary["mean_cpu_percent"], 1),
        "valid_belt_frames": summary["valid_belt_frames"],
        "invalid_belt_frames": summary["invalid_belt_frames"],
        "camera_moved_events": summary["camera_moved_events"],
        "tracks_spawned": summary.get("tracks_spawned"),
        "id_switches_estimated": summary.get("id_switches_estimated"),
    }


def _make_cfg(ds: dict, out_dir: Path, **overrides) -> SystemConfig:
    return SystemConfig(
        profile_name=ds["scenario"],
        camera=CameraConfig(source=ds["video_path"], nominal_fps=ds["fps"], camera_height_m=2.0),
        calibration=CalibrationConfig(
            method="homography",
            image_points_px=ds["belt_corners_px"],
            world_points_m=ds["belt_corners_world_m"],
            belt_roi_px=ds["belt_corners_px"],
            max_reprojection_error_m=0.025,
        ),
        conveyor=ConveyorSectionConfig(
            width_m=0.7,
            belt_texture_rois_m=[[0.15, 0.08, 1.95, 0.62]],
            belt_strip_resolution_px_per_m=220.0,
        ),
        perception=PerceptionConfig(
            backend=overrides.get("perception_backend", "classical_hybrid"),
            min_object_area_px=180,
            contact_point_mode=overrides.get("contact_point_mode", "bottom_center"),
            enable_watershed_split=True,
        ),
        tracking=TrackingConfig(
            algorithm=overrides.get("tracking_algorithm", "metric_bytetrack"),
            min_hits=4,
            max_assoc_distance_m=0.35,
            velocity_window_s=overrides.get("velocity_window_s", 0.45),
        ),
        counting_boundaries=[
            CountingBoundaryConfig(
                boundary_id="gate_main",
                s_position_m=ds["gate_s_m"],
                hysteresis_m=0.06,
                min_track_travel_m=0.18,
                min_track_hits=4,
            )
        ],
        output_dir=str(out_dir),
        enable_overlay=False,
    )


def _run_case(case_name: str, root: Path) -> dict:
    ds_dir = root / "datasets"
    if case_name == "scenario_featureless_belt":
        gt_f = ds_dir / "featureless_belt_gt.json"
        if gt_f.exists():
            ds = json.loads(gt_f.read_text(encoding="utf-8"))
        else:
            ds = generate_synthetic_conveyor_dataset(
                ds_dir, "featureless_belt", duration_s=4.0, fps=30.0,
                pitch_deg=32.0, camera_height_m=2.0, belt_texture="featureless", speed_profile="constant", seed=8
            )
        ov = {}
    elif case_name == "scenario_camera_bump":
        ds = generate_synthetic_conveyor_dataset(
            ds_dir, "camera_bump_midrun", duration_s=7.0, fps=30.0,
            pitch_deg=32.0, camera_height_m=2.0, belt_texture="ribbed", speed_profile="constant",
            camera_shake_at_s=3.0, seed=9
        )
        ov = {}
    else:
        ds_gt = ds_dir / "oblique_ramp_stop_gt.json"
        if ds_gt.exists():
            ds = json.loads(ds_gt.read_text(encoding="utf-8"))
        else:
            ds = generate_synthetic_conveyor_dataset(
                ds_dir, "oblique_ramp_stop", duration_s=9.5, fps=30.0,
                pitch_deg=32.0, camera_height_m=2.0, belt_texture="ribbed", speed_profile="ramp_stop_restart", seed=7
            )
        overrides_map = {
            "baseline_hybrid_bytetrack_bottom": {},
            "ablation_centroid_projection": {"contact_point_mode": "centroid"},
            "ablation_metric_sort": {"tracking_algorithm": "metric_sort"},
            "ablation_motion_watershed_only": {"perception_backend": "motion_watershed"},
            "ablation_short_vel_window": {"velocity_window_s": 0.12},
        }
        ov = overrides_map[case_name]

    out_dir = root / case_name
    cfg = _make_cfg(ds, out_dir, **ov)
    ConveyorIQPipeline(cfg).run()
    return _evaluate_run(out_dir, ds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    args = parser.parse_args()

    root = Path("runs/ablations")
    root.mkdir(parents=True, exist_ok=True)

    if args.case is not None:
        res = _run_case(args.case, root)
        (root / f"{args.case}_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    cases = [
        "baseline_hybrid_bytetrack_bottom",
        "ablation_centroid_projection",
        "ablation_metric_sort",
        "ablation_motion_watershed_only",
        "ablation_short_vel_window",
        "scenario_featureless_belt",
        "scenario_camera_bump",
    ]
    results = {}
    for c in cases:
        subprocess.run([sys.executable, "-m", "experiments.run_ablations", "--case", c], check=True)
        results[c] = json.loads((root / f"{c}_eval.json").read_text(encoding="utf-8"))

    report_path = root / "ablation_results.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
