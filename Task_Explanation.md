# Task Explanation — Guardex Task 1

## Problem Statement
Measure three quantities reliably from a real-time CCTV feed on a CPU-only machine:
1. **Unique object count** crossing a defined boundary.
2. **Physical speed of each tracked object** ($\text{m/s}$).
3. **Independent physical speed of the conveyor** ($\text{m/s}$), without assuming cardboard boxes, fixed camera angles, constant FPS, or a single flat belt.

## Engineering Reasoning

1. **Why Pixel Speed & Nominal FPS Fail:**
   Oblique CCTV cameras foreshorten distant belt regions, and video/RTSP streams drop frames or run Variable Frame Rate (VFR). Converting pixels/frame to $\text{m/s}$ requires: (a) projecting undistorted pixels through a calibrated belt-plane homography or 3D camera pose (`CalibrationManager`), and (b) differentiating over actual monotonic/PTS frame timestamps $\Delta t_k$.

2. **Why Tracking Box Centers Overestimates Speed on Tall Packages:**
   For a package of height $h$ viewed from camera height $Z_c$, projecting the top or 2D centroid onto $Z=0$ amplifies apparent velocity by $\frac{Z_c}{Z_c - h}$ (for $Z_c = 2.0\text{ m}, h = 0.30\text{ m}$, this creates $+17.6\%$ bias). Projecting the contour's **ground-contact base** (`bottom_center`) or solving 3D `solvePnP` eliminates this systematic bias.

3. **Why Conveyor Speed Must Be Measured Independently:**
   Objects may jam ($v_{\text{obj}} = 0$), slip on rollers, or be absent entirely. Our `IndependentConveyorSpeedEstimator` masks out detected objects, erodes the static belt-frame border, rectifies belt strips to metric top-down view, and fuses 2D phase correlation with sparse LK optical flow—while reporting `UNOBSERVABLE` / `REFERENCE_LOST` on featureless surfaces instead of hallucinating `0.0 m/s`.

4. **Generalizing Beyond Cardboard Boxes:**
   Object discovery (`ClassicalHybridPerceptor`) separates foreground discovery (conveyor-state-gated MOG2 + belt color/luminance salience + watershed separation for touching items) from semantic classification, allowing unknown shapes, pouches, bottles, and cans to be tracked and counted even without a custom trained neural detector (while supporting pluggable `onnx` models when available).

5. **Counting & Measurement Assurance:**
   A world-space Metric ByteTrack Kalman filter feeds a hysteresis counting gate in curvilinear arc-length coordinates $(s, n)$, preventing double-counts from detection jitter or brief belt reversals. Simultaneously, `CalibrationHealthMonitor` tracks static background anchors outside the belt to detect camera bumps, auto-recover planar pose where rigid RANSAC succeeds, or invalidate outputs (`CAMERA_MOVED` / `CALIBRATION_INVALID`).
