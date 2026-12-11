# Deployment, Camera Setup, Calibration, and Validation Guide

## 1. Windows CPU Installation Guide
Tested on Windows 11/10 (AMD64, 12 logical cores, Python 3.11.0):
```powershell
cd ConveyorIQ-ORION
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```

## 2. Camera Setup Guidelines
- **Mounting:** Mount rigidly to building structure rather than vibrating conveyor frames when possible. Include stationary background anchors (side rails, floor markings) in the outer $15\text{–}25\%$ of the FOV so `CalibrationHealthMonitor` can distinguish camera movement from belt movement.
- **Shutter & Lighting:** Use global-shutter or fast exposure ($\le 1/250\text{ s}$ for $1\text{ m/s}$ belts) with DC/flicker-free LED lighting to minimize motion blur and 50/60 Hz banding.
- **Angle & Parallax:** Elevated oblique angles work well when objects do not heavily occlude one another's base; keep `contact_point_mode: bottom_center` or supply `camera_pose_pnp` extrinsics + nominal package height.

## 3. Calibration Guide
- **Checkerboard Mode:** Place a rigid checkerboard flat on the belt and run:
  ```powershell
  .\.venv\Scripts\python.exe scripts\calibrate_cli.py --image ref.png --mode checkerboard --cols 7 --rows 5 --square-m 0.05 --out-yaml configs\site_cal.yaml
  ```
- **Known-Rectangle Mode (No Board Required):** Measure a rectangle of length $L$ and width $W$ directly on the belt/roller bed and click the 4 corners:
  ```powershell
  .\.venv\Scripts\python.exe scripts\calibrate_cli.py --image ref.png --mode rectangle --length-m 2.0 --width-m 0.6 --out-yaml configs\site_cal.yaml
  ```

## 4. Ground-Truth Validation Guide (Laboratory vs. Industrial)
- **Laboratory Synthetic Validation:** Run `python -m experiments.run_ablations` to benchmark against exact 3D-projected physics ground truth.
- **Industrial Field Validation (Required Before Production Sign-Off):**
  1. Measure independent belt speed using a calibrated contact tachometer or shaft encoder across empty, loaded, accelerating, and stopped states.
  2. Manually verify physical item count over $\ge 200$ mixed items across target lighting shifts.
  3. Record optical-flow/phase-correlation residuals and verify `calibration_health.jsonl` does not emit spurious `CAMERA_MOVED` or `REFERENCE_LOST` alerts.
