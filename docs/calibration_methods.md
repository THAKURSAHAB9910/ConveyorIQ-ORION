# Adaptive Calibration Engine

ConveyorIQ ORION adapts its calibration workflow to installation constraints without forcing every factory site to use the same physical marker.

## Supported Calibration Procedures

| Method | Required Inputs | Physical Output | Best Suited Deployment |
| :--- | :--- | :--- | :--- |
| `homography` | $\ge 4$ non-collinear belt-plane correspondences | $H_{\text{px}\to\text{world}}$, residuals in m | General oblique CCTV on straight/curved beds |
| `camera_pose_pnp` | $K, D$ + $\ge 4$ 3D world points `(X,Y,Z)` | $(R, \mathbf{t})$ + derived plane $H$ | Elevated fixtures, height-aware parallax correction |
| `checkerboard` | Planar chessboard on conveyor bed | Sub-pixel corners + metric $H$ | Commissioning & repeatable laboratory setups |
| `known_distance_scale` | Belt width $W$, fiducial length $L$, 4 corners | Metric rectangular $H$ | Rapid field deployment without calibration board |

## Calibration Lifecycle & Governance
- **Validation:** Checks non-collinearity via singular-value ratio ($\sigma_2/\sigma_1 > 10^{-3}$), finite matrix condition number, and physical reprojection RMSE ($\text{RMSE}_m \le \tau_{\text{max}}$).
- **Versioning & History:** Every initial calibration and online recovery emits a `CalibrationRecord` persisted to `calibration_history.json` with UTC timestamp, method, coordinate frame, plane $Z$, residual metrics, and validity flag.
- **Online Drift & Pose Recovery:** `CalibrationHealthMonitor` tracks static anchors outside the conveyor ROI. If rigid camera displacement exceeds `camera_moved_shift_px` and RANSAC finds a high-inlier planar homography shift $\Delta H$, ORION can either automatically update $H \leftarrow H \Delta H^{-1}$ (bumping the calibration version) or immediately invalidate measurements with `CAMERA_MOVED`.
