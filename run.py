"""ConveyorIQ ORION — Main CLI Entrypoint, Benchmark Runner, and Demo Orchestrator."""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

import argparse
import json
from pathlib import Path
import sys

from benchmarks.synthetic_conveyor import generate_synthetic_conveyor_dataset
from core.config import (
    CalibrationConfig,
    CameraConfig,
    ConveyorSectionConfig,
    CountingBoundaryConfig,
    PerceptionConfig,
    SystemConfig,
    TrackingConfig,
    load_config,
)
from core.pipeline import ConveyorIQPipeline


def run_demo(out_root: Path, show_window: bool = False) -> int:
    """Generate a multi-package ramp-stop-restart synthetic video and run full metrology pipeline."""
    demo_dir = out_root / "demo_run"
    ds = generate_synthetic_conveyor_dataset(
        out_dir=demo_dir / "dataset",
        scenario_name="orion_demo_conveyor",
        duration_s=9.0,
        fps=30.0,
        pitch_deg=32.0,
        camera_height_m=2.0,
        belt_texture="ribbed",
        speed_profile="ramp_stop_restart",
        seed=7,
    )
    cfg = SystemConfig(
        profile_name="orion_demo_profile",
        camera=CameraConfig(source=ds["video_path"], nominal_fps=30.0, camera_height_m=2.0),
        calibration=CalibrationConfig(
            method="homography",
            calibration_version="v1.0.0",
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
            backend="classical_hybrid",
            min_object_area_px=350,
            contact_point_mode="bottom_center",
            enable_watershed_split=True,
        ),
        tracking=TrackingConfig(algorithm="metric_bytetrack", min_hits=4, max_assoc_distance_m=0.35),
        counting_boundaries=[
            CountingBoundaryConfig(
                boundary_id="gate_main",
                lane_id="lane_1",
                s_position_m=ds["gate_s_m"],
                hysteresis_m=0.06,
                min_track_travel_m=0.18,
                min_track_hits=4,
            )
        ],
        output_dir=str(demo_dir / "outputs"),
        enable_overlay=True,
        view_mode="split",
    )
    pipe = ConveyorIQPipeline(cfg)
    overlay_mp4 = demo_dir / "outputs" / "orion_demo_overlay.mp4"
    summary = pipe.run(save_video_path=overlay_mp4, display_window=show_window)
    print(json.dumps(
        {
            "demo_summary": summary.__dict__,
            "ground_truth_expected_count": ds["total_expected_count"],
            "overlay_video": str(overlay_mp4),
        },
        indent=2,
    ))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ConveyorIQ ORION — Industrial Visual Metrology Platform")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run pipeline from an installation YAML config")
    p_run.add_argument("--config", required=True, help="Path to YAML installation profile")
    p_run.add_argument("--source", default=None, help="Override camera source (path, RTSP URL, or cam index)")
    p_run.add_argument("--save-video", default=None, help="Optional annotated output video path")
    p_run.add_argument("--show", action="store_true", help="Open live OpenCV Operator/Engineering window")
    p_run.add_argument("--max-frames", type=int, default=None)

    p_demo = sub.add_parser("demo", help="Generate synthetic laboratory conveyor video and run full demonstration")
    p_demo.add_argument("--out", default="runs", help="Output directory")
    p_demo.add_argument("--show", action="store_true", help="Open live OpenCV window during demo")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_demo(Path(args.out), show_window=args.show)

    cfg = load_config(args.config)
    if args.source is not None:
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
    pipe = ConveyorIQPipeline(cfg)
    summary = pipe.run(max_frames=args.max_frames, save_video_path=args.save_video, display_window=args.show)
    print(json.dumps(summary.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
