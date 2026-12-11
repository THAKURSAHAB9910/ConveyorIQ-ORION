# Camera Geometry, Perspective Projection, and Parallax Analysis

## 1. Pinhole & Distortion Model
An undistorted 3D world point $\mathbf{P}_w = [X, Y, Z]^T$ projects to normalized image coordinates via intrinsics $K$ and extrinsics $(R, \mathbf{t})$:
$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K (R \mathbf{P}_w + \mathbf{t})$$
Real CCTV lenses exhibit radial $(k_1, k_2, k_3)$ and tangential $(p_1, p_2)$ distortion. ORION precomputes `cv2.initUndistortRectifyMap` lookup tables once at startup so per-frame undistortion runs in $O(1)$ remap pass on CPU.

## 2. When Planar Homography Is Valid vs. When 3D Pose Is Required
On a planar surface $Z = Z_{\text{plane}}$, the $3\times 4$ projection simplifies to an invertible $3\times 3$ homography $H$:
$$s \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} = H_{\text{px}\to\text{world}} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

**Planar homography is valid when:**
1. The measured feature (belt texture, roller top, or object ground-contact base) lies on $Z = Z_{\text{plane}}$.
2. Lens distortion has been removed prior to applying $H$.
3. Points are non-collinear and the camera does not undergo unmodeled 3D translation.

**Full 3D camera pose $(K, R, \mathbf{t})$ or height-aware correction is required when:**
1. Calibration targets occupy multiple elevations (non-planar fixtures), solved via `cv2.solvePnP`.
2. Ground-contact edges are occluded and elevated object surfaces ($Z = h > 0$) are tracked.

## 3. Derivation of the Object-Height Parallax Bias
Let the camera optical center sit at $\mathbf{C}_w = (X_c, Y_c, Z_c)$ with $Z_c > h$. An elevated point on top of a package of height $h$ moving parallel to the belt at $(X(t), Y(t), h)$ casts a ray that intersects the belt plane $Z = 0$ at:
$$X_{\text{proj}}(t) = X_c + \frac{Z_c}{Z_c - h}\bigl(X(t) - X_c\bigr)$$
Differentiating with respect to time yields:
$$\frac{dX_{\text{proj}}}{dt} = \frac{Z_c}{Z_c - h}\, \frac{dX}{dt}$$
Tracking a 2D bounding-box centroid or top face through a $Z=0$ homography **systematically overestimates physical speed** by $\frac{Z_c}{Z_c - h}$ (e.g., $+17.6\%$ for $Z_c = 2.0\text{ m}, h = 0.30\text{ m}$). ConveyorIQ ORION mitigates this by projecting the **ground-contact point** (`bottom_center` of the contour/box on $Z=0$) and exposing `CalibrationManager.parallax_velocity_scale_factor()` for elevated-surface audit.
