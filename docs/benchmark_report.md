# ConveyorIQ ORION — Laboratory Benchmark & Ablation Report

> [!IMPORTANT]
> **Laboratory vs. Industrial Validation Boundary:** All metrics below were measured on our Windows CPU-only workstation (`AMD64`, `Intel64 Family 6 Model 141 Stepping 1, GenuineIntel`, 12 logical cores, Python 3.11.0) using our **3D-projected synthetic physics benchmark** (`benchmarks/synthetic_conveyor.py`) at $960\times 540$, $30\text{ FPS}$. **No physical prototype or factory footage has been evaluated yet.**

## 1. Automated Verification Suite (`pytest`)
All **11 unit and end-to-end tests** passed after our final code edit (`11 passed in 25.14 s`):
- Planar homography, 3D PnP extrinsics, $\frac{Z_c}{Z_c - h}$ parallax law, analytical Jacobian covariance, and curvilinear $(s, n)$ curved-path transforms (`4/4`).
- Degenerate collinear calibration rejection.
- Independent belt speed estimation with stationary occluding object exclusion & confirmed stop vs. blank surface (`2/2`).
- Touching-object watershed splitting & duplicate-free hysteresis counting.
- Static-anchor camera movement detection & rigid homography recovery.
- Illumination step invariance (`-35%` / `+25%`), uneven spacing, and inward ROI border erosion (`2/2`).
- End-to-end 9.5 s ramp-stop-restart synthetic pipeline (`1/1`).

## 2. End-to-End Demo (`run.py demo`, Post-Final Edit)
- **Frames:** `270` (`9.0 s` @ `30 FPS`, including split Operator/Engineering HUD video encoding)
- **Count:** `5` measured vs. `6` ground truth (`100%` precision, `83.3%` recall)
- **Throughput & Latency:** `24.35 FPS`, `41.07 ms` mean latency, `64.40 ms` p95 latency
- **Resources:** `128.96 MB` peak RSS, `121.68%` mean CPU%
- **Belt Validity & Tracking:** `269 / 270` valid belt frames, `0.4506 m/s` mean belt speed, `7` tracks spawned, `0` estimated ID switches, `97` valid-track slip alerts (`SLIP_DETECTED`)

## 3. Post-Fix Scenario Audit (`experiments.run_ablations`)

| Scenario | Exp / Meas Count | Prec / Recall | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | ID Switches | Mean FPS / Latency | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_hybrid_bytetrack_bottom` | 6 / 5 | 1.00 / 0.833 | 0.0380 / 0.1065 | 0.1042 / 0.2003 | 0 | 26.08 / 38.35 ms | 110.1 |
| `scenario_featureless_belt` | 2 / 2 | 1.00 / 1.000 | 0.1365* / 0.1824* | 0.0880 / 0.1596 | 0 | 26.83 / 37.27 ms | 113.2 |
| `scenario_camera_bump` | 4 / 4 | 1.00 / 1.000 | 0.0387 / 0.0404 | 0.1226 / 0.1975 | 1 | 25.04 / 39.94 ms | 116.5 |

*\*`scenario_featureless_belt` flagged `118/120` belt frames invalid (`REFERENCE_LOST`); MAE reflects the 2 transient valid edge frames.*

For full before/after audit details, see [Testing_and_Validation.md](../Testing_and_Validation.md).
