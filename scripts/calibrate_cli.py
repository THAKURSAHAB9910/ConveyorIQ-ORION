"""Interactive / automated calibration CLI supporting checkerboard and known-rectangle modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import yaml

from calibration.manager import CalibrationManager
from core.config import CalibrationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="ConveyorIQ ORION Calibration Utility")
    parser.add_argument("--image", required=True, help="Path to reference frame image or video")
    parser.add_argument("--mode", choices=["checkerboard", "rectangle"], required=True)
    parser.add_argument("--out-yaml", required=True, help="Path to save calibrated YAML snippet")
    parser.add_argument("--cols", type=int, default=7, help="Checkerboard inner corners cols")
    parser.add_argument("--rows", type=int, default=5, help="Checkerboard inner corners rows")
    parser.add_argument("--square-m", type=float, default=0.05, help="Checkerboard square size in meters")
    parser.add_argument("--length-m", type=float, default=2.0, help="Known rectangle length in meters")
    parser.add_argument("--width-m", type=float, default=0.6, help="Known rectangle width in meters")
    parser.add_argument("--corners-json", default=None, help="JSON list of 4 [[u,v],...] corners for rectangle mode")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.image)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame from {args.image}")

    mgr = CalibrationManager(CalibrationConfig())
    if args.mode == "checkerboard":
        rec = mgr.calibrate_from_checkerboard(frame, (args.cols, args.rows), args.square_m)
    else:
        if args.corners_json:
            corners = json.loads(args.corners_json)
        else:
            picked: list[list[float]] = []

            def on_click(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN and len(picked) < 4:
                    picked.append([float(x), float(y)])

            clone = frame.copy()
            cv2.namedWindow("Click 4 Conveyor Corners (SL, EL, ER, SR)")
            cv2.setMouseCallback("Click 4 Conveyor Corners (SL, EL, ER, SR)", on_click)
            while len(picked) < 4:
                vis = clone.copy()
                for idx, pt in enumerate(picked):
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 5, (0, 255, 0), -1)
                    cv2.putText(vis, str(idx + 1), (int(pt[0]) + 6, int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Click 4 Conveyor Corners (SL, EL, ER, SR)", vis)
                if cv2.waitKey(20) & 0xFF == 27:
                    break
            cv2.destroyAllWindows()
            corners = picked
        rec = mgr.calibrate_from_known_rectangle(corners, args.length_m, args.width_m)

    out_p = Path(args.out_yaml)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        yaml.safe_dump({"calibration": mgr.config.model_dump(), "calibration_record": rec.__dict__}, sort_keys=False),
        encoding="utf-8",
    )
    print(json.dumps(rec.__dict__, indent=2))


if __name__ == "__main__":
    main()
