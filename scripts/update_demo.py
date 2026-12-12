"""One-command pipeline runner + GitHub Demo asset updater for ConveyorIQ ORION."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
from core.config import load_config
from core.pipeline import ConveyorIQPipeline


def build_gif(mp4_path: Path, gif_path: Path, width_px: int = 640, stride: int = 4) -> None:
    try:
        from PIL import Image
    except ImportError:
        print("Pillow not installed in this Python; skipping GIF generation.")
        return

    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            h_t = int(round(width_px * frame.shape[0] / frame.shape[1]))
            rgb = cv2.cvtColor(cv2.resize(frame, (width_px, h_t), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb).quantize(colors=96, method=Image.Quantize.MEDIANCUT))
        idx += 1
    cap.release()
    if frames:
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=166, loop=0, optimize=True)
        print(f"Updated GIF: {gif_path} ({gif_path.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ORION on a video and update assets/demo/ (+ optional git push)")
    parser.add_argument("--config", default="configs/raw_demo.yaml", help="YAML config profile")
    parser.add_argument("--source", required=True, help="Input video path")
    parser.add_argument("--preview-frame", type=int, default=60, help="Frame index for demo_preview.png")
    parser.add_argument("--push", action="store_true", help="Commit and push assets/demo/ to origin main")
    args = parser.parse_args()

    cfg = load_config(_ROOT / args.config)
    cfg.camera.source = args.source
    out_mp4 = _ROOT / "runs" / "final_demo_annotated.mp4"
    summary = ConveyorIQPipeline(cfg).run(save_video_path=out_mp4)
    print("Pipeline summary:", summary)

    demo_dir = _ROOT / "assets" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_mp4, demo_dir / "final_demo_annotated.mp4")

    out_dir = Path(cfg.output_dir)
    if (out_dir / "summary_report.json").exists():
        shutil.copy2(out_dir / "summary_report.json", demo_dir / "raw_demo_summary.json")
    if (out_dir / "count_events.jsonl").exists():
        shutil.copy2(out_dir / "count_events.jsonl", demo_dir / "raw_demo_count_events.jsonl")

    cap = cv2.VideoCapture(str(out_mp4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.preview_frame)
    ok, frame = cap.read()
    cap.release()
    if ok and frame is not None:
        cv2.imwrite(str(demo_dir / "demo_preview.png"), frame)

    build_gif(demo_dir / "final_demo_annotated.mp4", demo_dir / "demo_simulation.gif")

    if args.push:
        subprocess.run(["git", "add", "assets/demo/", args.config], cwd=_ROOT, check=True)
        subprocess.run(["git", "commit", "-m", "Update demo video, preview GIF, and telemetry"], cwd=_ROOT, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
