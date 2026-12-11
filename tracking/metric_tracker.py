"""World-plane Metric ByteTrack & Metric SORT multi-object trackers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional
import numpy as np

from core.config import TrackingConfig
from core.types import Detection


def _linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Kuhn-Munkres / Jonker-Volgenant O(N^3) optimal assignment for rectangular cost matrices.
    Avoids heavy external LP solver imports on constrained CPU environments.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = cost.shape

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_vals = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_vals[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    k = 0
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[k] = p[j] - 1
            col_ind[k] = j - 1
            k += 1

    order = np.argsort(row_ind)
    row_ind, col_ind = row_ind[order], col_ind[order]
    return (col_ind, row_ind) if transposed else (row_ind, col_ind)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    return inter / max(area_a + area_b - inter, 1e-9)


@dataclass
class _KalmanTrack:
    track_id: int
    x: np.ndarray              # [X, Y, vx, vy] in world meters & m/s
    P: np.ndarray              # 4x4 state covariance
    bbox_xyxy: tuple[float, float, float, float]
    curvilinear_sn_m: tuple[float, float]
    size_wh_m: tuple[float, float]
    semantic_label: str
    confidence: float
    boundary_ambiguous: bool
    age_frames: int = 1
    hits: int = 1
    time_since_update: int = 0
    distance_travelled_m: float = 0.0
    history_t: list[float] = field(default_factory=list)
    history_xy_m: list[tuple[float, float]] = field(default_factory=list)
    history_sn_m: list[tuple[float, float]] = field(default_factory=list)
    crossing_times: dict[str, float] = field(default_factory=dict)

    def predict(
        self,
        dt_s: float,
        q_pos: float,
        q_vel: float,
        belt_vel_xy: Optional[tuple[float, float]] = None,
    ) -> None:
        if dt_s <= 0.0:
            return
        F = np.array(
            [[1.0, 0.0, dt_s, 0.0], [0.0, 1.0, 0.0, dt_s], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Soft conveyor-motion prior when track is coasting or belt stops/starts
        if belt_vel_xy is not None and self.time_since_update > 0:
            alpha = 0.35
            self.x[2] = (1.0 - alpha) * self.x[2] + alpha * belt_vel_xy[0]
            self.x[3] = (1.0 - alpha) * self.x[3] + alpha * belt_vel_xy[1]

        self.x = F @ self.x
        Q = np.diag([q_pos ** 2, q_pos ** 2, (q_vel * max(dt_s, 0.03)) ** 2 + 1e-4, (q_vel * max(dt_s, 0.03)) ** 2 + 1e-4])
        self.P = F @ self.P @ F.T + Q
        self.age_frames += 1
        self.time_since_update += 1

    def update(
        self,
        det: Detection,
        timestamp_s: float,
        r_pos_m: float,
    ) -> None:
        assert det.world_xy_m is not None
        z = np.array([det.world_xy_m[0], det.world_xy_m[1]], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([r_pos_m ** 2, r_pos_m ** 2])

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        prev_xy = self.history_xy_m[-1] if self.history_xy_m else (float(self.x[0]), float(self.x[1]))
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

        step_dist = math.hypot(float(self.x[0]) - prev_xy[0], float(self.x[1]) - prev_xy[1])
        self.distance_travelled_m += step_dist
        self.bbox_xyxy = det.bbox_xyxy
        if det.curvilinear_sn_m is not None:
            self.curvilinear_sn_m = det.curvilinear_sn_m
        if det.width_m is not None and det.length_m is not None:
            self.size_wh_m = (det.width_m, det.length_m)
        if det.semantic_label != "unknown_object":
            self.semantic_label = det.semantic_label
        self.confidence = 0.7 * self.confidence + 0.3 * det.confidence
        self.boundary_ambiguous = det.boundary_ambiguous
        self.hits += 1
        self.time_since_update = 0

        self.history_t.append(timestamp_s)
        self.history_xy_m.append((float(self.x[0]), float(self.x[1])))
        self.history_sn_m.append(self.curvilinear_sn_m)
        if len(self.history_t) > 120:
            self.history_t.pop(0)
            self.history_xy_m.pop(0)
            self.history_sn_m.pop(0)


class MetricMultiObjectTracker:
    """World-coordinate multi-object tracker supporting two-stage ByteTrack and single-stage SORT."""

    def __init__(self, cfg: TrackingConfig) -> None:
        self.cfg = cfg
        self._tracks: list[_KalmanTrack] = []
        self._next_id = 1
        self.id_switches = 0
        self.tracks_spawned = 0

    def step(
        self,
        detections: list[Detection],
        timestamp_s: float,
        dt_s: float,
        belt_vel_xy: Optional[tuple[float, float]] = None,
    ) -> list[_KalmanTrack]:
        valid_dets = [d for d in detections if d.world_xy_m is not None]
        prior = belt_vel_xy if self.cfg.use_conveyor_motion_prior else None

        for trk in self._tracks:
            trk.predict(dt_s, self.cfg.process_noise_pos_m, self.cfg.process_noise_vel_mps, prior)

        if self.cfg.algorithm == "metric_bytetrack":
            high_dets = [d for d in valid_dets if d.confidence >= self.cfg.high_conf_threshold]
            low_dets = [d for d in valid_dets if self.cfg.low_conf_threshold <= d.confidence < self.cfg.high_conf_threshold]
        else:
            high_dets = [d for d in valid_dets if d.confidence >= self.cfg.low_conf_threshold]
            low_dets = []

        unmatched_trk_idxs = list(range(len(self._tracks)))
        matches_1, unmatched_trk_idxs, unmatched_high = self._associate(unmatched_trk_idxs, high_dets)
        for t_idx, d_idx in matches_1:
            self._tracks[t_idx].update(high_dets[d_idx], timestamp_s, self.cfg.meas_noise_pos_m)

        # Second ByteTrack stage rescues temporarily blurred or watershed-split tracks
        if low_dets and unmatched_trk_idxs:
            matches_2, unmatched_trk_idxs, _ = self._associate(unmatched_trk_idxs, low_dets)
            for t_idx, d_idx in matches_2:
                self._tracks[t_idx].update(low_dets[d_idx], timestamp_s, self.cfg.meas_noise_pos_m * 1.4)

        # Spawn new tracks for unmatched high-confidence detections
        for d_idx in unmatched_high:
            self._spawn_track(high_dets[d_idx], timestamp_s, belt_vel_xy)

        # Prune stale tracks; flag short-lived lost tracks before replacement as fragmentation/switch risk
        surviving = []
        for t in self._tracks:
            if t.time_since_update <= self.cfg.max_age_frames:
                surviving.append(t)
        self._tracks = surviving
        return [t for t in self._tracks if t.hits >= self.cfg.min_hits or t.age_frames <= 2]

    def _associate(
        self,
        trk_indices: list[int],
        dets: list[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not trk_indices or not dets:
            return [], trk_indices, list(range(len(dets)))

        n_t, n_d = len(trk_indices), len(dets)
        cost = np.full((n_t, n_d), 1e6, dtype=np.float64)
        max_d = self.cfg.max_assoc_distance_m

        for r, t_idx in enumerate(trk_indices):
            trk = self._tracks[t_idx]
            tx, ty = float(trk.x[0]), float(trk.x[1])
            for c, det in enumerate(dets):
                dx, dy = det.world_xy_m
                dist = math.hypot(dx - tx, dy - ty)
                if dist > max_d:
                    continue
                iou = _bbox_iou(trk.bbox_xyxy, det.bbox_xyxy)
                cost[r, c] = self.cfg.dist_weight * (dist / max_d) + self.cfg.iou_weight * (1.0 - iou)

        row_ind, col_ind = _linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 1.0:
                matched.append((trk_indices[r], c))
                used_t.add(trk_indices[r])
                used_d.add(c)

        unmatched_t = [t for t in trk_indices if t not in used_t]
        unmatched_d = [d for d in range(n_d) if d not in used_d]
        return matched, unmatched_t, unmatched_d

    def _spawn_track(
        self,
        det: Detection,
        timestamp_s: float,
        belt_vel_xy: Optional[tuple[float, float]],
    ) -> None:
        assert det.world_xy_m is not None
        vx0 = belt_vel_xy[0] if belt_vel_xy is not None else 0.0
        vy0 = belt_vel_xy[1] if belt_vel_xy is not None else 0.0
        x0 = np.array([det.world_xy_m[0], det.world_xy_m[1], vx0, vy0], dtype=np.float64)
        P0 = np.diag([0.02 ** 2, 0.02 ** 2, 0.35 ** 2, 0.35 ** 2])
        sn = det.curvilinear_sn_m or (det.world_xy_m[0], det.world_xy_m[1])
        wh = (det.width_m or 0.0, det.length_m or 0.0)
        trk = _KalmanTrack(
            track_id=self._next_id,
            x=x0,
            P=P0,
            bbox_xyxy=det.bbox_xyxy,
            curvilinear_sn_m=sn,
            size_wh_m=wh,
            semantic_label=det.semantic_label,
            confidence=det.confidence,
            boundary_ambiguous=det.boundary_ambiguous,
            history_t=[timestamp_s],
            history_xy_m=[det.world_xy_m],
            history_sn_m=[sn],
        )
        # Check if spawning directly near an inactive/recently coasting track (potential ID switch)
        for existing in self._tracks:
            if existing.time_since_update > 0:
                d = math.hypot(det.world_xy_m[0] - float(existing.x[0]), det.world_xy_m[1] - float(existing.x[1]))
                if d <= self.cfg.max_assoc_distance_m * 1.35:
                    self.id_switches += 1
                    break

        self._next_id += 1
        self.tracks_spawned += 1
        self._tracks.append(trk)
