# Phone Tabletop Demo Recording Guide — ConveyorIQ ORION

A simple step-by-step guide to record a real CCTV-style demo video in ~10 minutes using your phone and process it with **ConveyorIQ ORION**.

---

## Step 1 — Set Up a Simple Tabletop "Conveyor" (2 Minutes)
* **Moving surface:** Lay a long strip of textured paper, newspaper, patterned cloth, or cardboard (~1.2 m long) flat across a table so you can pull it smoothly across the tabletop. *(Avoid plain glossy white paper—pattern/grain lets phase correlation and optical flow measure belt speed accurately.)*
* **Calibration marks:** Place 4 small tape marks forming a measured rectangle on the strip zone (for example, `1.0 m` long × `0.35 m` wide) so you can click them during calibration.
* **Test objects (4–6 varied items):** Grab everyday objects that contrast with the strip—for example: a small cardboard box, a bottle cap/can, a colored pouch/wallet, a marker, and two small cans/boxes placed touching each other.
* **Lighting:** Turn on steady room/desk lighting without harsh glare directly on the strip.

---

## Step 2 — Position the Camera (CCTV Off-Angle)
* Prop your phone (or external USB webcam) on a stack of books / tripod about `50–80 cm` above the table, tilted down at a **25°–40° off-angle** *(do not shoot 4K—set phone video to **1080p or 720p at 30 FPS** in landscape mode)*.
* Make sure the moving strip runs left-to-right through the center of the frame, with **15–20% stationary tabletop visible on the outside edges** (this lets `CalibrationHealthMonitor` track static background anchors).
* Lock focus/exposure on your phone (press and hold on the strip) and keep the phone stand steady.

---

## Step 3 — Record a 35–45 Second Sequence
Hit **Record** on your phone and smoothly pull the strip across the table while feeding items through:
* **0–10 s (Steady + Varied Objects):** Feed 2–3 different objects spaced unevenly while pulling the strip at a steady pace.
* **10–20 s (Touching Objects):** Place 2 objects touching side-by-side / back-to-back on the moving strip.
* **20–30 s (Stop/Restart + Slip/Stall):**
  * Pull the strip, stop pulling completely for **3 seconds** (`STOPPED_CONFIRMED`), then start pulling again.
  * Hold one object stationary with a finger/stick for 2–3 seconds while the strip moves underneath it (tests stall/slip detection).
* **30–40 s (Lighting Change + Slight Camera Tap):** Briefly turn a desk lamp on/off (or cast a shadow), and gently nudge the phone stand once at the very end (`CAMERA_MOVED`).

---

## Step 4 — Copy the Video to Your PC
Transfer the recorded phone video to:
```text
runs/raw_demo.mp4
```

---

## Step 5 — Calibrate, Preview & Export the Annotated Video
Open Command Prompt (`cmd.exe`) or PowerShell in the `ConveyorIQ-ORION` folder:

1. **Calibrate from Frame 0 (click your 4 measured corners in order: Entry-Left, Exit-Left, Exit-Right, Entry-Right):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\calibrate_cli.py --image runs\raw_demo.mp4 --mode rectangle --length-m 1.0 --width-m 0.35 --out-yaml configs\phone_cal.yaml
   ```
   Copy the generated `calibration:` section from `configs\phone_cal.yaml` into `configs\tabletop_phone.yaml`.

2. **Preview live window (press `q` to stop):**
   ```powershell
   .\.venv\Scripts\python.exe run.py run --config configs\tabletop_phone.yaml --source runs\raw_demo.mp4 --show
   ```

3. **Render and save the final annotated split-view video:**
   ```powershell
   .\.venv\Scripts\python.exe run.py run --config configs\tabletop_phone.yaml --source runs\raw_demo.mp4 --save-video runs\final_demo_annotated.mp4
   ```

4. **Watch and verify that `Count`, `Conveyor: m/s`, and per-object `ID | m/s` overlays are clearly visible:**
   ```powershell
   start "" "runs\final_demo_annotated.mp4"
   ```

*(Alternatively, inspect the published split-view demos directly in the repository:)*
- **Final Annotated Demo Video (MP4):** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/final_demo_annotated.mp4 ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/final_demo_annotated.mp4))
- **Live Animated Preview (GIF):** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/demo_simulation.gif
- **Synthetic Output Video (MP4):** https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/blob/main/assets/demo/orion_demo_overlay.mp4 ([Direct MP4](https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION/raw/main/assets/demo/orion_demo_overlay.mp4))

---

## Step 6 — Upload for Guardex Task 1
* **Demo Video:** `assets/demo/final_demo_annotated.mp4` (or `runs/final_demo_annotated.mp4`)
* **Upload Your Code:** `ConveyorIQ-ORION_Guardex_Task1.zip`
* **GitHub Link:** `https://github.com/THAKURSAHAB9910/ConveyorIQ-ORION`
