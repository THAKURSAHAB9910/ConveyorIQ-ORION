"""Frame-by-frame diagnostic replay & measurement provenance inspector (Section 11)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="ConveyorIQ ORION Frame-by-Frame Diagnostic Replay")
    parser.add_argument("--video", required=True, help="Annotated overlay or source video path")
    parser.add_argument("--run-dir", required=True, help="Output directory containing JSONL provenance logs")
    parser.add_argument("--frame", type=int, default=None, help="Inspect specific frame index headlessly")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    meas_by_frame: dict[int, list[dict]] = defaultdict(list)
    for line in (run_dir / "measurements.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        meas_by_frame[int(rec["frame_index"])].append(rec)

    health_by_frame: dict[int, dict] = {}
    for line in (run_dir / "calibration_health.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        health_by_frame[int(rec["frame_index"])] = rec

    if args.frame is not None:
        print(json.dumps({
            "frame_index": args.frame,
            "health": health_by_frame.get(args.frame),
            "measurements": meas_by_frame.get(args.frame, []),
        }, indent=2))
        return

    cap = cv2.VideoCapture(args.video)
    idx = 0
    paused = True
    while cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        print(f"\n--- Frame {idx} ---")
        print("Health:", json.dumps(health_by_frame.get(idx, {})))
        for m in meas_by_frame.get(idx, []):
            print(" ", json.dumps(m))
        cv2.imshow("ORION Diagnostic Replay (n=next, p=prev, space=play/pause, q=quit)", frame)
        key = cv2.waitKey(0 if paused else 33) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("p"):
            idx = max(0, idx - 1)
            continue
        idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
