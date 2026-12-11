# Algorithm Research & Decision Report (Section 14)

## 1. Geometric Calibration
- **Evaluated:** Known-distance rectangle, Planar Homography (DLT + RANSAC), Checkerboard sub-pixel calibration, and 3D Camera Pose (`solvePnP` with $K, D$).
- **Decision:** Adaptive multi-method `CalibrationManager` selecting planar homography for flat/curved bed planes and `solvePnP` when 3D non-planar fiducials + intrinsics are supplied, paired with precomputed `initUndistortRectifyMap` LUTs and `CurvilinearPath` $(s, n)$ arc-length projection.
- **Why:** Avoids forcing a single physical target on every factory site while exposing exact $\text{RMSE}_m$ and parallax scale factor $\frac{Z_c}{Z_c - h}$.

## 2. Independent Conveyor Speed Measurement
- **Evaluated:** Sparse Lucas-Kanade optical flow (`goodFeaturesToTrack` + `calcOpticalFlowPyrLK`), Rectified 2D Phase Correlation (`cv2.phaseCorrelate` on homography-warped belt strips), Roller angular estimator ($v = \omega r$), and dense Farneback optical flow.
- **Decision:** **Rectified 2D Phase Correlation + Sparse LK Consensus** with dilated object footprint exclusion and eroded interior belt-ROI masking (plus dedicated `RollerConveyorAdapter` when roller ROIs & radius are configured).
- **Why:** Dense Farneback flow exceeds CPU latency budgets; sparse LK alone drops out on low-corner weaves; phase correlation on rectified strips is sub-pixel accurate, illumination-invariant, and runs in $\sim 1\text{–}3\text{ ms}$. Fusing both provides explicit `estimator_agreement` and separates confirmed stops from unobservable blank surfaces via gradient energy and correlation SNR.

## 3. Object Discovery & Segmentation
- **Evaluated:** Motion-only MOG2 + Watershed (`motion_watershed`), Classical Hybrid (Conveyor-state-gated MOG2 + LAB/luminance salience + Distance-Transform Watershed), and ONNX Runtime CPU (`OnnxObjectPerceptor`).
- **Decision:** **Pluggable `BaseObjectPerceptor`** defaulting to `classical_hybrid` (with `onnx` + classical fallback for sites with trained custom models).
- **Why:** Measured laboratory ablations (`experiments/run_ablations.py`) showed `classical_hybrid` reduced conveyor-speed MAE from `0.0499 m/s` to `0.0374 m/s` and object-speed MAE from `0.1219 m/s` to `0.0953 m/s` compared to `motion_watershed` alone, because belt-appearance salience retains stationary items during conveyor stops without absorbing them into MOG2.

## 4. Multi-Object Tracking & Velocity Estimation
- **Evaluated:** Single-stage `metric_sort` vs. two-stage `metric_bytetrack` in calibrated world coordinates $(X, Y, v_x, v_y)$ with optional conveyor motion prior; short-window ($0.12\text{ s}$) vs. $0.45\text{ s}$ IRLS Huber regression.
- **Decision:** **World-Plane `metric_bytetrack`** (pure-NumPy Kuhn-Munkres Hungarian assignment) + **$0.45\text{ s}$ Huber windowed regression**.
- **Why:** Operating the Kalman filter in metric belt coordinates preserves linear constant-velocity physics under oblique perspective distortion. Ablations confirmed `0.45 s` Huber regression lowered object-speed MAE from `0.1089 m/s` (`0.12 s` window) to `0.0953 m/s`, and `metric_bytetrack` lowered object-speed RMSE vs. `metric_sort` (`0.1864` vs `0.1877 m/s`).

## 5. Measurement Uncertainty & Online Calibration Health
- **Evaluated:** Heuristic score smoothing vs. analytical homography Jacobian propagation ($\Sigma_{XY} = J_H \Sigma_{uv} J_H^T$) + temporal sampling variance + static-anchor RANSAC pose monitoring.
- **Decision:** **Explicit Covariance Propagation + 7-State Assurance Engine**.
- **Why:** Produces physically interpretable $1\sigma$ bounds (`std_velocity_mps`) that widen automatically in far-field foreshortened zones, during track coasting, or under timestamp jitter, and triggers `CAMERA_MOVED` recovery or invalidation when static anchors shift.
