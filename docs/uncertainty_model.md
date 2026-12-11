# Measurement Uncertainty & Assurance Model

ConveyorIQ ORION refuses to confuse a smooth or visually stable display number with an accurate physical measurement.

## 1. Error Sources Modeled
1. **Pixel localization uncertainty ($\sigma_{\text{px}}$):** Propagated analytically through the homography Jacobian $J_H(u, v) = \frac{\partial (X, Y)}{\partial (u, v)}$:
   $$\Sigma_{XY}(u, v) = J_H(u, v)\, (\sigma_{\text{px}}^2 I_2)\, J_H(u, v)^T$$
   Far-field pixels automatically receive larger $\sigma_{\text{pos}}$ due to perspective foreshortening.
2. **Temporal sampling & timestamp jitter ($\sigma_t$):** For velocity $v = \Delta x / \Delta t$:
   $$\sigma_v^2 \approx \left(\frac{\sigma_{\Delta x}}{\Delta t}\right)^2 + \left(\frac{v\, \sigma_t}{\Delta t}\right)^2$$
3. **Regression residual variance:** For multi-frame object trajectories, IRLS Huber regression over the temporal window $[t - W, t]$ estimates slope standard error $\text{SE}(\hat{v})$, combined conservatively with propagated position/time variance.
4. **Calibration residual ($\text{RMSE}_m$) & Camera stability:** Included as provenance metadata and gating conditions.

## 2. Explicit Validity States
Measurements never emit fabricated "confidence percentages". Every belt and object velocity carries one of the 7 explicit assurance states:

- `VALID`: Calibration valid, camera anchors stable, texture/track continuity sufficient, $\sigma_v \le \sigma_{v,\max}$.
- `LOW_CONFIDENCE`: Short/coasting track, degraded focus/lighting, elevated camera vibration, or $\sigma_v > \sigma_{v,\max}$.
- `CALIBRATION_INVALID`: Degenerate correspondences or reprojection residual exceeds threshold.
- `CAMERA_MOVED`: Static background anchor displacement exceeds `camera_moved_shift_px`.
- `REFERENCE_LOST`: Exposed belt area $< 15\%$ (jammed/occluded) or featureless surface (gradient energy too low to observe motion).
- `TRACK_AMBIGUOUS`: Touching packages split via watershed or overlapping boundaries.
- `UNKNOWN`: Initial warmup frame before temporal displacement can be observed.
