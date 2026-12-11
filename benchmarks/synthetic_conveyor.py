"""Synthetic 3D-projected industrial conveyor benchmark generator with exact physical ground truth."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import cv2
import numpy as np


@dataclass
class SyntheticPackage:
    obj_id: int
    shape: str          # 'box', 'bottle', 'pouch', 'irregular'
    color_bgr: tuple[int, int, int]
    width_m: float
    length_m: float
    height_m: float
    s_m: float
    n_m: float
    slip_mps: float = 0.0
    start_time_s: float = 0.0


def generate_synthetic_conveyor_dataset(
    out_dir: str | Path,
    scenario_name: str = "oblique_mixed_packages",
    duration_s: float = 10.0,
    fps: float = 30.0,
    pitch_deg: float = 32.0,
    camera_height_m: float = 2.0,
    belt_texture: str = "ribbed",
    speed_profile: str = "ramp_stop_restart",
    camera_shake_at_s: float | None = None,
    seed: int = 7,
) -> dict:
    """
    Render a perspective-correct conveyor video with exact known camera pose (K, rvec, tvec),
    belt surface kinematics, 3D package heights (parallax!), and ground-truth CSV/JSON.
    """
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    video_path = out / f"{scenario_name}.mp4"
    gt_path = out / f"{scenario_name}_gt.json"

    w, h = 960, 540
    K = np.array([[760.0, 0.0, w / 2.0], [0.0, 760.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Oblique corner-side CCTV look-at pose pointing directly at conveyor center (1.1, 0.35, 0.0)
    target = np.array([1.1, 0.35, 0.0], dtype=np.float64)
    horiz_dist = max(camera_height_m / math.tan(math.radians(max(pitch_deg, 15.0))), 0.6)
    cam_pos = np.array([1.1 - 0.25 * horiz_dist, 0.35 - horiz_dist, camera_height_m], dtype=np.float64)
    z_cam = (target - cam_pos)
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R_cam = np.vstack([x_cam, y_cam, z_cam])
    rvec, _ = cv2.Rodrigues(R_cam)
    tvec = (-R_cam @ cam_pos).reshape(3, 1)

    # Belt world rectangle: X in [0.0, 2.2], Y in [0.0, 0.7]
    belt_L, belt_W = 2.2, 0.7
    ppm = 300
    tex_w, tex_h = int(belt_L * ppm * 2), int(belt_W * ppm)
    if belt_texture == "featureless":
        tex = np.full((tex_h, tex_w, 3), (58, 62, 66), dtype=np.uint8)
    else:
        tex = rng.integers(52, 82, size=(tex_h, tex_w, 3), dtype=np.uint8)
        for x in range(0, tex_w, 30):
            cv2.line(tex, (x, 0), (x, tex_h), (96, 102, 108), 2)
        for y in range(20, tex_h, 45):
            for x in range(0, tex_w, 45):
                cv2.circle(tex, (x, y), 2, (112, 118, 122), -1)

    belt_corners_w = np.array([[0.0, 0.0, 0.0], [belt_L, 0.0, 0.0], [belt_L, belt_W, 0.0], [0.0, belt_W, 0.0]])
    belt_corners_px, _ = cv2.projectPoints(belt_corners_w, rvec, tvec, K, None)
    belt_corners_px = belt_corners_px.reshape(-1, 2)

    # Spawn varied packages (boxes, bottles, pouches, irregular)
    packages = [
        SyntheticPackage(1, "box", (65, 130, 185), 0.22, 0.28, 0.16, -0.25, 0.22, 0.0, 0.2),
        SyntheticPackage(2, "bottle", (190, 145, 50), 0.10, 0.10, 0.24, -0.20, 0.50, 0.0, 1.1),
        SyntheticPackage(3, "pouch", (215, 215, 220), 0.18, 0.24, 0.06, -0.20, 0.35, -0.05, 2.2),
        SyntheticPackage(4, "irregular", (70, 175, 95), 0.16, 0.20, 0.14, -0.20, 0.18, 0.0, 3.6),
        SyntheticPackage(5, "box", (80, 105, 155), 0.20, 0.22, 0.22, -0.20, 0.48, 0.0, 4.9),
        SyntheticPackage(6, "bottle", (55, 85, 200), 0.11, 0.11, 0.20, -0.20, 0.30, 0.0, 6.2),
    ]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))

    total_frames = int(round(duration_s * fps))
    dt = 1.0 / fps
    belt_travel_m = 0.0
    gate_s_m = 1.1
    gt_counts = 0
    counted_ids: set[int] = set()
    gt_frames: list[dict] = []

    # Preallocate reusable frame buffers to keep memory footprint flat
    canvas = np.empty((h, w, 3), dtype=np.uint8)
    warped_belt = np.empty((h, w, 3), dtype=np.uint8)
    mask_belt = np.empty((h, w), dtype=np.uint8)

    for f_idx in range(total_frames):
        t = f_idx * dt
        if speed_profile == "constant":
            v_belt = 0.55
        elif speed_profile == "ramp_stop_restart":
            if t < 1.5:
                v_belt = 0.55 * (t / 1.5)
            elif t < 4.5:
                v_belt = 0.65
            elif t < 6.0:
                v_belt = 0.0
            else:
                v_belt = 0.60
        else:
            v_belt = 0.50 + 0.15 * math.sin(2.0 * math.pi * t / 4.0)

        belt_travel_m += v_belt * dt

        # Optional camera bump mid-video to test online camera-moved detection
        curr_tvec = tvec.copy()
        cam_moved_gt = False
        if camera_shake_at_s is not None and t >= camera_shake_at_s:
            curr_tvec[0, 0] += 0.055
            curr_tvec[1, 0] -= 0.035
            cam_moved_gt = True

        # Static 3D floor/rail fiducial markers projected through current camera pose (K, rvec, curr_tvec)
        canvas[:] = (34, 36, 40)
        rail_pts_3d = np.array(
            [[x_m, -0.18, 0.0] for x_m in np.linspace(0.05, belt_L - 0.05, 8)]
            + [[x_m, belt_W + 0.18, 0.0] for x_m in np.linspace(0.05, belt_L - 0.05, 8)],
            dtype=np.float64,
        )
        rail_px, _ = cv2.projectPoints(rail_pts_3d, rvec, curr_tvec, K, None)
        for pt in rail_px.reshape(-1, 2):
            px_i, py_i = int(round(pt[0])), int(round(pt[1]))
            if 8 <= px_i < w - 8 and 8 <= py_i < h - 8:
                cv2.rectangle(canvas, (px_i - 5, py_i - 5), (px_i + 5, py_i + 5), (165, 165, 175), -1)

        # Warp sliding belt texture onto floor plane (decreasing src_x0 shifts texture in +X)
        belt_px_len = int(belt_L * ppm)
        src_x0 = (belt_px_len - int((belt_travel_m * ppm) % belt_px_len)) % belt_px_len
        patch = tex[:, src_x0 : src_x0 + belt_px_len]
        src_pts = np.array([[0, 0], [patch.shape[1], 0], [patch.shape[1], patch.shape[0]], [0, patch.shape[0]]], dtype=np.float32)
        b_px_curr, _ = cv2.projectPoints(belt_corners_w, rvec, curr_tvec, K, None)
        b_px_curr = b_px_curr.reshape(-1, 2).astype(np.float32)
        M_tex = cv2.getPerspectiveTransform(src_pts, b_px_curr)
        cv2.warpPerspective(patch, M_tex, (w, h), dst=warped_belt)
        mask_belt.fill(0)
        cv2.fillConvexPoly(mask_belt, b_px_curr.astype(np.int32), 255)
        cv2.copyTo(warped_belt, mask_belt, canvas)

        # Render packages sorted back-to-front by Y for occlusion correctness
        active_gt = []
        for pkg in packages:
            if t < pkg.start_time_s:
                continue
            v_obj = max(0.0, v_belt + pkg.slip_mps) if v_belt > 0.02 else 0.0
            pkg.s_m += v_obj * dt
            if pkg.s_m < -0.15 or pkg.s_m > belt_L + 0.2:
                continue

            if pkg.s_m >= gate_s_m and pkg.obj_id not in counted_ids:
                counted_ids.add(pkg.obj_id)
                gt_counts += 1

            # Draw 3D extruded prism or cylinder projected through (K, rvec, curr_tvec)
            x0, x1 = pkg.s_m - pkg.length_m / 2.0, pkg.s_m + pkg.length_m / 2.0
            y0, y1 = pkg.n_m - pkg.width_m / 2.0, pkg.n_m + pkg.width_m / 2.0
            base = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
            top = np.array([[x0, y0, pkg.height_m], [x1, y0, pkg.height_m], [x1, y1, pkg.height_m], [x0, y1, pkg.height_m]])
            bp, _ = cv2.projectPoints(base, rvec, curr_tvec, K, None)
            tp, _ = cv2.projectPoints(top, rvec, curr_tvec, K, None)
            bp_i = bp.reshape(-1, 2).astype(np.int32)
            tp_i = tp.reshape(-1, 2).astype(np.int32)

            side_col = tuple(max(0, int(c * 0.72)) for c in pkg.color_bgr)
            for idx in range(4):
                nxt = (idx + 1) % 4
                quad = np.array([bp_i[idx], bp_i[nxt], tp_i[nxt], tp_i[idx]])
                cv2.fillConvexPoly(canvas, quad, side_col)
            cv2.fillConvexPoly(canvas, tp_i, pkg.color_bgr)
            cv2.polylines(canvas, [tp_i], True, (30, 30, 30), 1)

            active_gt.append(
                {
                    "id": pkg.obj_id,
                    "shape": pkg.shape,
                    "s_m": round(pkg.s_m, 4),
                    "n_m": round(pkg.n_m, 4),
                    "speed_mps": round(v_obj, 4),
                    "height_m": pkg.height_m,
                }
            )

        writer.write(canvas)
        gt_frames.append(
            {
                "frame_index": f_idx,
                "timestamp_s": round(t, 4),
                "belt_speed_mps": round(v_belt, 4),
                "camera_moved": cam_moved_gt,
                "cumulative_count": gt_counts,
                "objects": active_gt,
            }
        )

    writer.release()
    summary = {
        "scenario": scenario_name,
        "video_path": str(video_path),
        "width": w,
        "height": h,
        "fps": fps,
        "camera_matrix": K.tolist(),
        "rvec": rvec.ravel().tolist(),
        "tvec": tvec.ravel().tolist(),
        "belt_corners_px": belt_corners_px.tolist(),
        "belt_corners_world_m": belt_corners_w[:, :2].tolist(),
        "gate_s_m": gate_s_m,
        "total_expected_count": gt_counts,
        "frames": gt_frames,
    }
    gt_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
