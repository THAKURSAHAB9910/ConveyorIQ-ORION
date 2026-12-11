# Plan of Action — ConveyorIQ ORION

## 1. Core Engineering Strategy
Rather than building a fixed cardboard-box detector or pixel-space line counter, we built **ConveyorIQ ORION** as a calibrated, CPU-efficient visual metrology pipeline around four design pillars:

1. **Calibrated World-Plane & Curvilinear Geometry (`geometry/`, `calibration/`)**
   - *Why:* Pixel displacement varies non-linearly across oblique CCTV views, and naive 2D box centroids overestimate speed for tall objects by $\frac{Z_c}{Z_c - h}$.
   - *Approach:* Remove lens distortion via precomputed LUTs, support four site-adaptable calibration workflows (`homography`, `camera_pose_pnp`, `checkerboard`, `known_distance_scale`), project object **ground-contact points** (`bottom_center`) onto $Z = Z_{\text{plane}}$, and convert coordinates to arc-length $(s, n)$ so straight, inclined, and curved paths share one counting/kinematic interface.

2. **Independent Surface-Motion Belt Metrology (`metrology/`, `conveyor_models/`)**
   - *Why:* Averaging object speeds fails on empty belts, jams ($v_{\text{obj}} = 0$ while $v_{\text{belt}} > 0$), and rolling/slipping items.
   - *Approach:* Mask out dilated active object bounding boxes and erode the outer belt border seam, warp exposed belt sub-ROIs to a top-down metric strip, and fuse **2D Phase Correlation** with **Sparse Lucas-Kanade Optical Flow** using real frame timestamps ($\Delta t_k$). Explicitly check texture gradient energy and exposed area to distinguish `STOPPED_CONFIRMED` from `UNOBSERVABLE` / `REFERENCE_LOST`.

3. **Class-Agnostic Perception & Metric ByteTrack (`perception/`, `tracking/`, `measurement/`)**
   - *Why:* Pretrained COCO detectors miss arbitrary industrial pouches, parts, and custom packaging; pixel-space trackers break under perspective foreshortening and stops.
   - *Approach:* Default to a CPU-fast `classical_hybrid` perceptor (belt-stop-gated MOG2 + LAB/luminance salience + distance-transform watershed splitting for touching items), with an optional `onnx` CPU adapter. Track in calibrated world meters $(X, Y, v_x, v_y)$ via a two-stage Metric ByteTrack Kalman filter (pure-NumPy Hungarian assignment) and compute velocities with a $0.45\text{ s}$ IRLS Huber window.

4. **Assurance, Health Monitoring & Hysteresis Counting (`uncertainty/`, `event_engine/`, `diagnostics/`)**
   - *Why:* A smooth display number without validity checks misleads operators if a camera bumps or calibration fails.
   - *Approach:* Propagate pixel localization variance through the analytical homography Jacobian $J_H$ and timestamp jitter; monitor static background anchors outside the belt for camera shift (`CAMERA_MOVED` + automatic RANSAC homography recovery); enforce hysteresis gate crossings on confirmed trajectories; and log every measurement with its `calibration_version`, `estimation_source`, $\sigma_v$, and `ValidityState` to JSONL.
