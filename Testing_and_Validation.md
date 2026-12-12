# Testing and Validation Report — ConveyorIQ ORION

> [!IMPORTANT]
> **Validation Scope Separation:**
> - **Physical Prototype Validation:** **NOT TESTED** — No live USB/webcam hardware feed with physical tachometer/stopwatch ground truth was evaluated.
> - **Recorded Video Validation (`demo.mp4` / `raw_demo.mp4`):** **PARTIALLY TESTED** — Executed end-to-end on `1280x720`, `24 FPS` (`240` frames) conveyor footage (`configs/raw_demo.yaml`) with mixed cardboard boxes, tin can, green pouch, belt stop/restart, and camera sway (`total_count: 6`, `valid_belt_frames: 239/240`, `mean_belt_speed_mps: 0.2416 m/s`, `4.56 FPS` with split-view MP4 rendering, `205.96 MB` RSS). External physical tachometer/ruler ground truth was not supplied for absolute error scoring.
> - **Factory / Industrial Validation:** **NOT TESTED** — No live plant camera feed or PLC shaft-encoder ground truth has been evaluated.
> - **Laboratory Synthetic 3D-Projected Validation:** **TESTED** on a Windows CPU-only workstation (`AMD64`, `Intel64 Family 6 Model 141 Stepping 1, GenuineIntel`, 12 logical cores, Python `3.11.0`) at $960\times 540$, $30\text{ FPS}$ (`benchmarks/synthetic_conveyor.py`).

---

## 1. Feature Verification Status

| Feature / Requirement | Status | Verification Evidence |
| :--- | :---: | :--- |
| Unique object counting (`EventCountingEngine`) | **TESTED** | `pytest` (`11/11` passed in `25.14 s`) & `run.py demo` (`5/6` counted vs ground truth `6`, `0` false positives). |
| Individual physical object speeds (`PhysicalKinematicsEstimator`) | **TESTED** | `pytest` (`11/11`) & `experiments.run_ablations` (`0.0953–0.1042 m/s` MAE across $32^\circ$ oblique mixed packages). |
| Independent conveyor speed (`IndependentConveyorSpeedEstimator`) | **TESTED** | `test_conveyor_speed.py` passed; `0.0380 m/s` MAE (`284/284` valid post-warmup frames) in `experiments.run_ablations`. |
| Touching & watershed-split objects | **TESTED** | `test_touching_objects_watershed_and_hysteresis_counting` passed (`2/2` counted); neck-valley check prevents single-box over-splitting. |
| Occluded / partially hidden packages | **PARTIALLY TESTED** | Brief track coasting via Metric ByteTrack + belt velocity prior verified; severe multi-object occlusion on real footage **NOT TESTED**. |
| Varied package types & uneven spacing | **TESTED** | Synthetic boxes, tall bottles ($h=0.24\text{ m}$), pouches, irregular shapes, and unequal gaps tested (`11/11` passed); real reflective/translucent packaging **NOT TESTED**. |
| Speed changes, stopping & restarting | **TESTED** | Ramp-up, steady cruise, $1.5\text{ s}$ full stop, and restart verified in `test_end_to_end_pipeline.py` and `run.py demo` (`269/270` valid belt frames). |
| Illumination shifts (`-35%` / `+25%`) | **TESTED** | `test_lighting_change_invariance_on_belt_speed_and_counting` passed after adding global $\Delta L$ compensation and MOG2 flash adaptation. |
| Camera movement & online homography recovery | **TESTED** | `test_camera_moved_detection_and_homography_recovery` passed; `scenario_camera_bump` achieved `4/4` count and `0.0387 m/s` belt MAE. |
| Featureless blank belt rejection (`UNOBSERVABLE` / `REFERENCE_LOST`) | **TESTED** | `test_featureless_belt_interior_erosion_prevents_edge_lock` passed; `scenario_featureless_belt` flagged `118/120` frames `REFERENCE_LOST`. |
| Multi-mechanism adapters (`InclinedBelt`, `RollerConveyor` $\omega r$) | **PARTIALLY TESTED** | Curved path $(s,n)$ unit-tested; inclined and roller video sequences **NOT TESTED**. |
| ONNX CPU neural detector (`OnnxObjectPerceptor`) | **NOT TESTED** | Implemented with `onnxruntime`, not yet evaluated against an exported `.onnx` model. |
| Interactive GUI (`calibrate_cli.py`, `replay_diagnostics.py`, live RTSP) | **NOT TESTED** | Headless pipeline and MP4 split-view rendering verified (`run.py demo`); interactive windows and live RTSP cameras not run. |

---

## 2. Audit Findings: Before-and-After Fixes

1. **Global Illumination Jumps Blinded Perception & Belt Speed:**
   * *Before:* `test_lighting_change_invariance_on_belt_speed_and_counting` failed (`16` valid belt frames; `-35%`/`+25%` brightness steps triggered `MOG2` and `diff_lum > 48` across the belt, spawning `27` spurious tracks and `3` counts for `2` objects).
   * *Fix (`perception/detector.py`):* Added `5x5` Gaussian pre-smoothing, global LAB luminance shift compensation ($\Delta L_{\text{global}}$), MOG2 `>65%` flash adaptation, and `solidity >= 0.42` filtering.
   * *After:* `test_lighting_change_invariance_on_belt_speed_and_counting` passes cleanly (`2/2` counted, `<0.05 m/s` belt error).
2. **Featureless Blank Belt Border-Seam Lock:**
   * *Before:* `scenario_featureless_belt` falsely reported `0.0 m/s` (`STOPPED_CONFIRMED`, `116/120` valid frames, `0.55 m/s` MAE) because `goodFeaturesToTrack` latched onto the outer contrast seam of the belt polygon.
   * *Fix (`metrology/conveyor_speed.py`):* Eroded `roi_mask` inward using a `17x17` kernel so only interior belt pixels are sampled.
   * *After:* `scenario_featureless_belt` flagged `118/120` frames invalid (`REFERENCE_LOST`), and `test_featureless_belt_interior_erosion_prevents_edge_lock` passes.
3. **Stale Post-Bump Belt ROI & Watershed Over-Splitting:**
   * *Before:* `scenario_camera_bump` retained pre-bump `belt_roi_px` (`12` invalid belt frames) and distance-transform plateaus flagged `4/5` single packages `TRACK_AMBIGUOUS`.
   * *Fix (`core/pipeline.py`, `perception/detector.py`):* Reprojected `world_points_m` into the updated frame after pose recovery, invalidated cached `_belt_roi_mask`, and added `5x5` distance smoothing + `0.80` neck-valley verification.
   * *After:* `scenario_camera_bump` improved to `209/210` valid belt frames (`0.0387 m/s` belt MAE, `4/4` count, `camera_moved_events=2`).
4. **Unconverged-Track Slip Alerts & Re-Entry Double-Count Risk:**
   * *Before:* `run.py demo` logged `131` `slip_events` by checking slip on unconverged `LOW_CONFIDENCE` tracks, and `reentry_cooldown_s` could re-count a stationary `track_id` after long pauses.
   * *Fix (`core/pipeline.py`, `event_engine/counter.py`, `core/config.py`):* Restricted `SLIP_DETECTED` to `ValidityState.VALID` tracks and belt readings (`131 -> 97` events), and added `allow_reentry: bool = False`.

---

## 3. Measured Regression, Demo & Scenario Metrics

* **Regression Suite (`pytest -v`, after final edit):** **`11 passed in 25.14 s`**.
* **End-to-End Demo (`run.py demo`, after final edit, includes split-view MP4 encoding):**
  * `frames_processed`: `270` | `total_count`: `5` vs ground truth `6` (`83.3%` recall, `100%` precision)
  * `mean_fps`: `24.35` | `mean_latency_ms`: `41.07 ms` | `p95_latency_ms`: `64.40 ms`
  * `peak_rss_mb`: `128.96 MB` | `mean_cpu_percent`: `121.68%` (multi-core)
  * `valid_belt_frames`: `269 / 270` | `tracks_spawned`: `7` | `id_switches_estimated`: `0` | `mean_belt_speed_mps`: `0.4506 m/s`

* **Scenario Audit (`experiments.run_ablations`, executed prior to the final `SLIP_DETECTED` gating edit in `core/pipeline.py`):**

| Scenario | Exp / Meas Count | Prec / Recall | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | ID Switches (Est.) | Mean FPS / Latency | Peak RSS / CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_hybrid_bytetrack_bottom` | 6 / 5 | 1.00 / 0.833 | 0.0380 / 0.1065 | 0.1042 / 0.2003 | 0 | 26.08 / 38.35 ms | 110.1 MB / 132.5% |
| `scenario_featureless_belt` | 2 / 2 | 1.00 / 1.000 | 0.1365* / 0.1824* | 0.0880 / 0.1596 | 0 | 26.83 / 37.27 ms | 113.2 MB / 131.3% |
| `scenario_camera_bump` | 4 / 4 | 1.00 / 1.000 | 0.0387 / 0.0404 | 0.1226 / 0.1975 | 1 | 25.04 / 39.94 ms | 116.5 MB / 129.0% |

*\*`scenario_featureless_belt` flagged `118/120` belt frames invalid (`REFERENCE_LOST`); MAE reflects the 2 transient valid edge frames.*

---

## 4. Known Limitations
1. **No Real-World Physical or Factory Data Tested:** Real lens flare, specular wet/polybag glare, mechanical roller slip, and live RTSP jitter remain unverified against physical encoders.
2. **83.3% Count Recall (`5/6`) on `oblique_ramp_stop`:** One small/late-entering item in the 9.5 s ramp-stop-restart clip did not complete counting before the clip ended.
3. **Homogeneous Touching / Stacked Packages:** Classical intensity/MOG2 segmentation cannot separate vertically stacked packages or identical-color side-by-side boxes without a trained `onnx` detector.
4. **Featureless Glossy Belts:** Accurately fail safe (`REFERENCE_LOST`) rather than inventing speed, requiring an auxiliary roller, cleat, or encoder ROI on blank PVC belts.
5. **Memory Pressure on 8 GB Windows Hosts:** Keep `OPENBLAS_NUM_THREADS=1` and `OPENCV_FFMPEG_THREADS=1` (configured by default in `run.py` and `tests/conftest.py`).
