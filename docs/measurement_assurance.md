# Measurement Assurance & Provenance Governance

## Provenance Schema
Every measurement logged to `measurements.jsonl`, `count_events.jsonl`, and `calibration_health.jsonl` preserves:
- `measurement_id`: Unique 12-character hex identifier linking crossing events to instantaneous kinematic records.
- `entity_type` & `entity_id`: Distinguishes `conveyor` section measurements from individual `object` tracks.
- `coordinate_system`: Explicit `CoordinateFrame` (`PLANE_METRIC`, `CONVEYOR_CURVILINEAR`, etc.).
- `calibration_version`: Version tag cross-referenced in `calibration_history.json`.
- `estimation_source`: Exact algorithm producing the value (e.g., `phase_corr+lk_consensus`, `huber_window_regression`, `kalman_state`, `roller_omega_x_r`).
- `std_velocity_mps`: Propagated $1\sigma$ velocity uncertainty in meters/second.
- `validity` & `reasons`: Explicit `ValidityState` enum and machine-readable root-cause flags.

## Assurance Rules
1. **No Silent Corruption:** If `calibration_valid == False` or `camera_moved == True` (without successful pose recovery), speeds are flagged `CALIBRATION_INVALID` or `CAMERA_MOVED` and excluded from counting boundaries.
2. **Stop vs. Unobservable Separation:** A confirmed stop requires *both* sufficient exposed surface texture ($\nabla I$ energy $\ge 2.0$, exposed area $\ge 15\%$) and near-zero displacement. Featureless glossy belts report `REFERENCE_LOST` / `UNOBSERVABLE`, never `0.0 m/s`.
3. **Diagnostic Replay:** Engineers can inspect any historical frame alongside synchronized JSONL provenance via `scripts/replay_diagnostics.py`.
