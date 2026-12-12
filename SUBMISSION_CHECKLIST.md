# Final Submission Checklist — Guardex Task 1 (ConveyorIQ ORION)

## Deliverable Artifacts
- [x] Runnable source code in `ConveyorIQ-ORION/` (`core/`, `geometry/`, `calibration/`, `metrology/`, `conveyor_models/`, `perception/`, `tracking/`, `measurement/`, `uncertainty/`, `diagnostics/`, `event_engine/`, `deployment/`, `app/`, `scripts/`, `run.py`)
- [x] `requirements.txt` verified against active imports (no extra heavy dependencies; no external model weights required for default `classical_hybrid` profile)
- [x] `configs/` installation profiles (`flat_belt_default.yaml`, `roller_conveyor.yaml`, `curved_conveyor.yaml`)
- [x] `README.md` (overview, architecture, installation, execution, configuration)
- [x] `Plan_of_Action.md`
- [x] `Task_Explanation.md`
- [x] `Testing_and_Validation.md` (with `TESTED` / `PARTIALLY TESTED` / `NOT TESTED` markers and before/after evidence)
- [x] `Demo_Guide.md` (CCTV-style mounting, calibration, recording script, visual checklist)
- [x] Clean submission ZIP (`ConveyorIQ-ORION_Guardex_Task1.zip`) excluding `.venv`, `__pycache__`, `.pytest_cache`, `runs`, `.git`
- [x] Timestamped backup (`backups/ConveyorIQ-ORION_backup_<timestamp>.zip`) preserving the full working project

## Functional & Reproducibility Verification
- [x] `pytest -v` passes (`11 passed in 25.14 s`) after core code fixes
- [x] `run.py demo` & `configs/raw_demo.yaml` verify all 3 outputs (unique count, individual object speeds, independent conveyor speed) in `assets/demo/final_demo_annotated.mp4` and `assets/demo/orion_demo_overlay.mp4`
- [x] Watermark-free annotated demo video ready (`assets/demo/final_demo_annotated.mp4`)

## Candidate Pre-Submit Actions (Manual — Do Not Automate)
- [ ] Rewrite the two form-answer drafts in your own words
- [ ] Record/verify your physical CCTV-style demo video per `Demo_Guide.md` (if submitting live footage)
- [ ] Upload the clean submission ZIP and video manually to the Guardex submission form
