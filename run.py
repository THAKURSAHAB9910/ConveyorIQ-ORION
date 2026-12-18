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


def _pick_four_corners(frame, title: str = "Click 4 Belt Corners (TL, TR, BR, BL) | ESC=auto") -> list[list[float]]:
    import cv2

    picked: list[list[float]] = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(picked) < 4:
            picked.append([float(x), float(y)])

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_click)
    while len(picked) < 4:
        vis = frame.copy()
        for idx, pt in enumerate(picked):
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 6, (0, 255, 0), -1)
            cv2.putText(vis, str(idx + 1), (int(pt[0]) + 8, int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(title, vis)
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyAllWindows()
    return picked


def run_quick(
    source: str,
    length_m: float = 1.2,
    width_m: float = 0.5,
    out_dir: str = "runs/quick_out",
    save_video: str | None = None,
    show_window: bool = True,
    max_frames: int | None = None,
    corners_json: str | None = None,
) -> int:
    """One-command runner for any new video: click 4 belt corners (or pass --corners-json) and run."""
    import cv2
    from core.config import UncertaintyConfig

    src: str | int = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    ok, frame0 = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    fps = fps if 1.0 <= fps <= 240.0 else 30.0
    cap.release()
    if not ok or frame0 is None:
        raise RuntimeError(f"Could not read frame from source: {source}")

    h, w = frame0.shape[:2]
    if corners_json:
        corners = json.loads(corners_json)
    else:
        corners = _pick_four_corners(frame0)
        if len(corners) != 4:
            # Fallback to central 80%x65% belt region if user pressed ESC
            corners = [
                [0.08 * w, 0.22 * h],
                [0.92 * w, 0.22 * h],
                [0.92 * w, 0.78 * h],
                [0.08 * w, 0.78 * h],
            ]

    area_scale = (w * h) / (960.0 * 540.0)
    min_area_px = max(250, int(round(1100 * area_scale)))

    cfg = SystemConfig(
        profile_name="quick_any_video",
        camera=CameraConfig(source=src, nominal_fps=fps),
        calibration=CalibrationConfig(
            method="homography",
            image_points_px=corners,
            world_points_m=[[0.0, 0.0], [length_m, 0.0], [length_m, width_m], [0.0, width_m]],
            belt_roi_px=corners,
            max_reprojection_error_m=0.04,
        ),
        conveyor=ConveyorSectionConfig(
            width_m=width_m,
            belt_texture_rois_m=[[0.10 * length_m, 0.15 * width_m, 0.90 * length_m, 0.85 * width_m]],
            belt_strip_resolution_px_per_m=240.0,
        ),
        perception=PerceptionConfig(
            backend="classical_hybrid",
            min_object_area_px=min_area_px,
            contact_point_mode="bottom_center",
            enable_watershed_split=True,
            watershed_min_distance_px=max(18, int(round(28 * (w / 1280.0)))),
        ),
        tracking=TrackingConfig(algorithm="metric_bytetrack", min_hits=3, max_assoc_distance_m=0.30),
        counting_boundaries=[
            CountingBoundaryConfig(
                boundary_id="gate_main",
                lane_id="lane_1",
                s_position_m=0.5 * length_m,
                n_range_m=[-0.15 * width_m, 1.15 * width_m],
                hysteresis_m=0.04,
                direction_mode="both",
                min_track_travel_m=0.12,
                min_track_hits=3,
            )
        ],
        uncertainty=UncertaintyConfig(
            camera_moved_shift_px=25.0,
            camera_vibration_warn_px=8.0,
            invalidate_on_unrecoverable_move=False,
        ),
        output_dir=out_dir,
        enable_overlay=True,
        view_mode="split",
    )
    out_video = save_video or str(Path(out_dir) / "annotated.mp4")
    summary = ConveyorIQPipeline(cfg).run(max_frames=max_frames, save_video_path=out_video, display_window=show_window)
    print(json.dumps({"summary": summary.__dict__, "annotated_video": out_video}, indent=2))
    return 0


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

    p_quick = sub.add_parser("quick", help="One-command run on any video (click 4 belt corners, no YAML needed)")
    p_quick.add_argument("--source", required=True, help="Video file path, RTSP URL, or webcam index (e.g. 0)")
    p_quick.add_argument("--length-m", type=float, default=1.2, help="Belt zone length in meters (default: 1.2)")
    p_quick.add_argument("--width-m", type=float, default=0.5, help="Belt width in meters (default: 0.5)")
    p_quick.add_argument("--out-dir", default="runs/quick_out", help="Output folder for logs & annotated.mp4")
    p_quick.add_argument("--save-video", default=None, help="Optional custom output video path")
    p_quick.add_argument("--no-show", action="store_true", help="Disable live popup window (headless)")
    p_quick.add_argument("--max-frames", type=int, default=None)
    p_quick.add_argument("--corners-json", default=None, help="Optional 4 corners [[u,v],...] to skip clicking")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_demo(Path(args.out), show_window=args.show)
    if args.cmd == "quick":
        return run_quick(
            source=args.source,
            length_m=args.length_m,
            width_m=args.width_m,
            out_dir=args.out_dir,
            save_video=args.save_video,
            show_window=not args.no_show,
            max_frames=args.max_frames,
            corners_json=args.corners_json,
        )

    cfg = load_config(args.config)
    if args.source is not None:
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
    pipe = ConveyorIQPipeline(cfg)
    summary = pipe.run(max_frames=args.max_frames, save_video_path=args.save_video, display_window=args.show)
    print(json.dumps(summary.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
