# Physics and Metrology of Visual Conveyor Measurement

## 1. Coordinate Frames & Physical Variables
ConveyorIQ ORION treats every observation as a traceable physical quantity anchored to an explicit coordinate system:

| Frame ID | Coordinates | Units | Role |
| :--- | :--- | :--- | :--- |
| `IMAGE_RAW` | $(u_{\text{raw}}, v_{\text{raw}})$ | pixels | Raw sensor coordinates including lens distortion |
| `IMAGE_UNDISTORTED` | $(u, v)$ | pixels | Ideal pinhole projection after `initUndistortRectifyMap` |
| `PLANE_METRIC` | $(X, Y)$ on $Z = Z_{\text{plane}}$ | meters | Calibrated belt/bed measurement plane |
| `CONVEYOR_CURVILINEAR` | $(s, n)$ | meters | Arc-length $s$ along centerline & lateral offset $n$ (supports curved & multi-segment belts) |
| `CAMERA_3D` | $(X_c, Y_c, Z_c)$ | meters | Full extrinsic camera frame when $(K, R, \mathbf{t})$ is known |

## 2. Physical Kinematics
For an object trajectory $\mathbf{p}(t) = [X(t), Y(t)]^T$ and curvilinear position $s(t)$:
- **Object velocity:** $\mathbf{v}_{\text{obj}}(t) = \frac{d\mathbf{p}}{dt}$, along-track speed $v_s(t) = \frac{ds}{dt}$.
- **Conveyor surface displacement:** $b(t)$ along $\hat{\mathbf{u}}_{\text{belt}}$ yields $v_{\text{conveyor}}(t) = \frac{db}{dt}$ measured **independently** from exposed conveyor surface pixels (excluding object footprints).
- **Relative slip velocity:**
  $$v_{\text{rel}}(t) = v_s(t) - v_{\text{conveyor}}(t)$$
  Sustained $|v_{\text{rel}}| > \tau_{\text{slip}}$ distinguishes roller/chute slip, belt accumulation, and downstream jams from normal rigid transport ($v_{\text{rel}} \approx 0$).
- **Acceleration, spacing, and headway:**
  - Acceleration $a_s = \frac{dv_s}{dt}$ estimated across split temporal windows when track duration permits.
  - Inter-object spacing $\Delta d_k = v_{\text{conveyor}} \cdot (t_k - t_{k-1})$ (or Euclidean separation when belt is stationary).
  - Headway $\Delta t_k = t_k - t_{k-1}$ at each physical counting gate.

## 3. Multi-Mechanism Transport Physics
- **Flat belt:** Planar surface motion equals transport speed ($v_{\text{eff}} = v_{\text{surface}}$).
- **Inclined / declined belt:** When calibrated on a horizontal reference plane rather than the tilted belt plane, true slant velocity scales by $v_{\text{eff}} = v_{\text{horiz}} / \cos\theta$.
- **Roller / powered roller:** Distinguishes roller tangential surface speed $v_{\text{roller}} = \omega \cdot r$ (valid only when roller radius $r$ and surface rotation inside `roller_rois_px` are observable) from object translation $v_{\text{obj}}$, because packages slip or coast across rollers.
- **Slat / chain / modular:** Exploits periodic pitch structure (`pattern_pitch_m`) on rectified surface strips.
- **Curved conveyor:** Maps local planar velocity $\mathbf{v}_{\text{surface}}(X,Y)$ onto the local path tangent $\hat{\mathbf{t}}(s)$ via `CurvilinearPath.world_to_sn`.

## 4. Time-Base & Sampling Rigor
Video files and RTSP streams exhibit Variable Frame Rate (VFR), decoder jitter, and dropped packets. Computing $v = \Delta x \cdot \text{FPS}_{\text{nominal}}$ introduces systematic scale bias whenever frames drop or VFR varies. ORION extracts monotonic capture timestamps (live streams) or validated PTS timestamps (recorded streams) and computes all kinematics over real elapsed $\Delta t_k = t_k - t_{k-1}$.
