# CCTV-Style Demo & Physical Recording Guide — ConveyorIQ ORION

## 1. CCTV-Style Camera Mounting & Scene Setup
- **Elevated Oblique CCTV Angle:** Mount a fixed webcam, IP camera, or phone on a rigid tripod/bracket $1.2\text{–}2.5\text{ m}$ above the belt at a $25^\circ\text{–}60^\circ$ oblique angle (never $< 15^\circ$ grazing where tall items hide downstream items).
- **Rigid Independent Mount:** Clamp the camera to a stationary frame/tripod **independent** of the vibrating conveyor bed.
- **Static Background Anchors:** Keep $15\text{–}25\%$ of the frame outer border showing stationary floor markings, conveyor side rails, or support brackets so `CalibrationHealthMonitor` can separate real belt motion from camera vibration or bumps.
- **Belt Texture & Lighting:** Use a visibly textured conveyor surface (ribbed/patterned belt, seam/cleat, or side roller ROIs) with steady flicker-free lighting and fast shutter ($\le 1/250\text{ s}$ for $0.5\text{–}1.5\text{ m/s}$ belts).

## 2. Calibration Before Recording
1. Place a flat checkerboard on the belt **or** mark 4 measured rectangular corners on the conveyor surface (e.g., $2.0\text{ m} \times 0.6\text{ m}$ tape marks visible in the camera frame).
2. Capture 1 empty-belt reference frame (`ref.png`) or record a 3-second empty-belt lead-in.
3. Run calibration:
   ```powershell
   .\.venv\Scripts\python.exe scripts\calibrate_cli.py --image ref.png --mode rectangle --length-m 2.0 --width-m 0.6 --out-yaml configs\site_cal.yaml
   ```
4. Verify `reprojection_rmse_m <= 0.025` in the JSON output and copy the `calibration:` block into your site YAML profile.

## 3. Recommended CCTV Demo Recording Script (60–90 Seconds)
Record a continuous single-take clip demonstrating all required Guardex Task 1 outputs and at least one challenging condition:
1. **0–5 s (Empty Belt Lead-In):** Run textured belt empty to confirm independent conveyor speed (`m/s`) and `RUNNING_NOMINAL`.
2. **5–25 s (Mixed Objects & Uneven Spacing):** Feed varied packages (cardboard box, bottle/can, polybag/pouch, irregular item) at uneven gaps, including **2 touching items**.
3. **25–40 s (Stop & Restart — Challenging Condition):** Stop the conveyor for $\ge 3\text{ s}$ with packages stationary on the belt (`STOPPED_CONFIRMED`, objects preserved without disappearing), then restart.
4. **40–55 s (Illumination Shift — Challenging Condition):** Toggle an overhead lamp or cast a shadow across the belt.
5. **55–70 s (Optional Camera Bump):** Lightly tap the tripod/mount to verify `CAMERA_MOVED` detection and online recovery/invalidation.
6. **Physical Ground Truth:** Measure true belt speed (stopwatch over known $1\text{–}2\text{ m}$ mark or tachometer) and manual item count for comparison against `summary_report.json` and `count_events.jsonl`.

## 4. Generating & Verifying the Final Demo Video
Run on a real CCTV recording (`view_mode: split` renders both Operator HUD and Engineering Metrology panel):
```powershell
.\.venv\Scripts\python.exe run.py run --config configs\site_profile.yaml --source demo_recording.mp4 --save-video runs\demo_overlay.mp4
.\.venv\Scripts\python.exe scripts\replay_diagnostics.py --video runs\demo_overlay.mp4 --run-dir runs\site_out
```
Or inspect the published synthetic split-view demo simulation directly in the repository:
- **Live Animated Simulation (GIF):** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/demo_simulation.gif
- **Output Video (Split View MP4):** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/orion_demo_overlay.mp4 ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/orion_demo_overlay.mp4))
- **Input Simulation Video:** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/orion_demo_conveyor.mp4 ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/orion_demo_conveyor.mp4))

Or regenerate locally via:
```powershell
.\.venv\Scripts\python.exe run.py demo
```

### Visual Output Checklist for Final Video
Confirm the rendered overlay visibly displays all three core outputs on screen:
- **Object Counting:** `Count: <N>` and `Throughput: <X>/min` in the top Operator HUD bar, plus the cyan calibrated counting boundary line (`gate_main`).
- **Individual Object Speeds:** Bounding box + `ID <k> | <v> m/s` label above each tracked package (color-coded by `ValidityState`) and world-plane velocity/uncertainty in the right-hand Engineering panel.
- **Independent Conveyor Speed:** `Conveyor: <v_belt> m/s (<ConveyorState>)` in the Operator HUD bar and `v_belt` + `SNR` + `Source` in the Engineering panel.
