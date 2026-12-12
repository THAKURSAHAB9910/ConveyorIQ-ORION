# ConveyorIQ ORION — Guardex Task 1

**Self-Calibrating Industrial Visual Metrology & Measurement Assurance Platform**

ConveyorIQ ORION is a CPU-first visual metrology system for CCTV conveyor monitoring. It turns camera observations into traceable physical measurements (meters, m/s, unique boundary crossings) while continuously validating camera stability, calibration health, and measurement uncertainty.

---

## 1. Architecture Overview

```text
Video / RTSP / File (core/acquisition.py: monotonic or PTS timestamps)
  │
  ▼
Geometry & Adaptive Calibration (geometry/transforms.py, calibration/manager.py)
  ├─ Lens undistortion LUT + Planar Homography / 3D PnP / Checkerboard / Known-Rectangle
  ├─ Curvilinear (s, n) arc-length coordinates + Homography Jacobian covariance
  │
  ├──▶ Online Calibration Health (uncertainty/health_monitor.py)
  │      Static-anchor LK + RANSAC shift detection, vibration, blur, pose recovery
  │
  ├──▶ General Object Perception (perception/detector.py)
  │      Belt-state-gated MOG2 + LAB/luminance salience + Watershed split (+ ONNX option)
  │      Ground-contact point projection (reduces Zc/(Zc-h) parallax bias)
  │
  ├──▶ Independent Conveyor Speed (metrology/conveyor_speed.py, conveyor_models/adapters.py)
  │      Dilated object exclusion + Eroded interior belt ROI
  │      Rectified 2D Phase Correlation + Sparse LK consensus + Roller/Incline adapters
  │      Distinguishes STOPPED_CONFIRMED from UNOBSERVABLE / REFERENCE_LOST
  │
  ▼
World-Plane Metric Tracker & Kinematics (tracking/metric_tracker.py, measurement/kinematics.py)
  ├─ Metric ByteTrack / SORT Kalman filter in (X, Y, vx, vy) meters & m/s
  ├─ 0.45 s IRLS Huber regression velocity + propagated 1-sigma uncertainty
  │
  ▼
Event Counting & Provenance (event_engine/counter.py, diagnostics/provenance.py, app/visualizer.py)
  └─ Hysteresis boundary gates, JSONL audit logs, Operator & Engineering views
```

---

## 2. Installation (Windows CPU-Only)

Verified environment: `AMD64`, `Intel64 Family 6 Model 141 Stepping 1, GenuineIntel` (12 logical cores), Python `3.11.0`.

```powershell
git clone https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION.git
cd ConveyorIQ-ORION
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*Note on constrained-RAM Windows hosts:* Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `OPENCV_FFMPEG_THREADS=1` (already configured in [run.py](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/run.py) and [tests/conftest.py](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/tests/conftest.py)) to avoid multi-thread virtual memory spikes.

---

## 3. Execution

```powershell
# 1. Run unit & end-to-end verification tests
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run pipeline on an installation YAML profile
.\.venv\Scripts\python.exe run.py run --config configs\flat_belt_default.yaml --source path\to\video.mp4 --save-video runs\out.mp4

# 3. Generate synthetic demo & annotated split-view video
.\.venv\Scripts\python.exe run.py demo

# 4. Run reproducible ablation & stress-test suite
.\.venv\Scripts\python.exe -m experiments.run_ablations

# 5. Calibrate from checkerboard or 4 known conveyor corners
.\.venv\Scripts\python.exe scripts\calibrate_cli.py --image ref.png --mode rectangle --length-m 2.0 --width-m 0.6 --out-yaml configs\site_cal.yaml

# 6. Frame-by-frame diagnostic replay
.\.venv\Scripts\python.exe scripts\replay_diagnostics.py --video runs\out.mp4 --run-dir runs\flat_belt
```

---

## 4. Configuration

Installation profiles live in [configs/](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/configs/flat_belt_default.yaml) and validate against `SystemConfig` ([core/config.py](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/core/config.py)):
- `camera`: `source`, `nominal_fps`, `use_async_capture`, `camera_height_m`
- `calibration`: `method` (`homography`, `camera_pose_pnp`, `checkerboard`, `known_distance_scale`), `image_points_px`, `world_points_m`, `path_waypoints_m`, `max_reprojection_error_m`
- `conveyor`: `mechanism` (`flat_belt`, `inclined_belt`, `declined_belt`, `roller`, `powered_roller`, `chain`, `slat`, `modular`, `curved`, `multi_section`), `belt_texture_rois_m`, `roller_radius_m`, `roller_rois_px`
- `perception`: `backend` (`classical_hybrid`, `motion_watershed`, `onnx`), `contact_point_mode`, `enable_watershed_split`
- `tracking`: `algorithm` (`metric_bytetrack`, `metric_sort`), `velocity_window_s`, `use_conveyor_motion_prior`
- `counting_boundaries`: `s_position_m`, `n_range_m`, `hysteresis_m`, `direction_mode`, `min_track_travel_m`

---

## 5. Demo Outputs & Synthetic Video Simulations
![ConveyorIQ ORION Live Demo](assets/demo/demo_simulation.gif)

*Live animated replay (`640x278`, 10 s loop) showing Operator HUD (`Count`, `Throughput`, `Conveyor m/s`, `Health`) and Engineering Telemetry Panel (`Cal Version`, `FPS`, `SNR`, active tracks, and top-down metric plane).*

### Direct Demo Video Links
- **Final Annotated Conveyor Demo Video (Output MP4):**
  - GitHub Viewer: https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/final_demo_annotated.mp4
  - Direct MP4 Download: https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/final_demo_annotated.mp4
  - Demo Telemetry: [raw_demo_summary.json](assets/demo/raw_demo_summary.json) | [raw_demo_count_events.jsonl](assets/demo/raw_demo_count_events.jsonl) | [configs/raw_demo.yaml](configs/raw_demo.yaml)
- **Live Animated Preview (Inline GIF):** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/demo_simulation.gif
- **Synthetic Demo Video (Output MP4):**
  - GitHub Viewer: https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/orion_demo_overlay.mp4
  - Direct MP4 Download: https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/orion_demo_overlay.mp4
- **Synthetic Conveyor Input Video:**
  - GitHub Viewer: https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/orion_demo_conveyor.mp4
  - Direct MP4 Download: https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/orion_demo_conveyor.mp4
- **Still Split-View Keyframe:** [assets/demo/demo_preview.png](assets/demo/demo_preview.png)

### Synthetic Input Simulations (`benchmarks/synthetic_conveyor.py`)
All synthetic videos are 3D-projected oblique CCTV scenes (`960x540`, `30 FPS`, known camera pose `K, rvec, tvec` and per-frame ground truth):
- **Demo Simulation Input:** [orion_demo_conveyor.mp4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/orion_demo_conveyor.mp4) & [orion_demo_conveyor_gt.json](assets/demo/orion_demo_conveyor_gt.json)
- **Ramp / Stop / Restart Stress Test:** [oblique_ramp_stop.mp4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/simulations/oblique_ramp_stop.mp4) ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/simulations/oblique_ramp_stop.mp4)) & [oblique_ramp_stop_gt.json](assets/simulations/oblique_ramp_stop_gt.json)
- **Mid-Run Camera Bump Simulation:** [camera_bump_midrun.mp4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/simulations/camera_bump_midrun.mp4) ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/simulations/camera_bump_midrun.mp4)) & [camera_bump_midrun_gt.json](assets/simulations/camera_bump_midrun_gt.json)
- **Featureless Blank Belt Simulation:** [featureless_belt.mp4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/simulations/featureless_belt.mp4) ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/simulations/featureless_belt.mp4)) & [featureless_belt_gt.json](assets/simulations/featureless_belt_gt.json)

### Processed Demo Telemetry (`python run.py demo`)
- **Demo Summary Report:** [assets/demo/summary_report.json](assets/demo/summary_report.json)
- **Crossing Event Provenance Log:** [assets/demo/count_events.jsonl](assets/demo/count_events.jsonl)

---

## 6. Additional Technical Documents
- [Plan_of_Action.md](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/Plan_of_Action.md)
- [Task_Explanation.md](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/Task_Explanation.md)
- [Testing_and_Validation.md](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/Testing_and_Validation.md)
- [Demo_Guide.md](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/Demo_Guide.md)
- Detailed derivations & diagrams: [architecture.md](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/architecture.md) and [docs/](file:///d:/guardex%20vishesh1/ConveyorIQ-ORION/docs/physics_and_metrology.md)
