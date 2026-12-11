"""Event-based physical boundary counting and material-flow analytics (Section 10)."""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Optional
import uuid

from core.config import CountingBoundaryConfig
from core.types import ConveyorSpeedMeasurement, CountEvent, PhysicalTrack, ValidityState


class EventCountingEngine:
    """
    Counts confirmed unique object trajectories crossing physical curvilinear boundaries
    with hysteresis bands, lane filtering, duplicate protection, and throughput analytics.
    """

    def __init__(self, boundaries: list[CountingBoundaryConfig]) -> None:
        self.boundaries = boundaries
        self.events: list[CountEvent] = []
        self.total_count: int = 0
        self.counts_by_boundary: dict[str, int] = defaultdict(int)
        self.counts_by_lane: dict[str, int] = defaultdict(int)
        self.counts_by_direction: dict[str, int] = defaultdict(int)

        # (boundary_id, track_id) -> last_zone ('before' | 'inside' | 'after')
        self._track_zone_state: dict[tuple[str, int], str] = {}
        # (boundary_id, track_id) -> last_counted_timestamp
        self._counted_timestamps: dict[tuple[str, int], float] = {}
        self._last_crossing_by_boundary: dict[str, tuple[float, tuple[float, float]]] = {}
        self._recent_event_times: deque[float] = deque()
        self._spacings_m: list[float] = []
        self._headways_s: list[float] = []

    def update(
        self,
        tracks: list[PhysicalTrack],
        conveyor_meas: ConveyorSpeedMeasurement,
        timestamp_s: float,
        calibration_version: str,
    ) -> list[CountEvent]:
        new_events: list[CountEvent] = []

        # Prune rolling 60s throughput window
        while self._recent_event_times and (timestamp_s - self._recent_event_times[0]) > 60.0:
            self._recent_event_times.popleft()

        for bnd in self.boundaries:
            s_gate = bnd.s_position_m
            hyst = bnd.hysteresis_m

            for trk in tracks:
                if trk.uncertainty.validity in (ValidityState.CALIBRATION_INVALID, ValidityState.CAMERA_MOVED):
                    continue
                if trk.hits < bnd.min_track_hits or trk.distance_travelled_m < bnd.min_track_travel_m:
                    continue

                s_curr, n_curr = trk.curvilinear_sn_m
                if bnd.n_range_m is not None:
                    n_min, n_max = bnd.n_range_m
                    if not (n_min <= n_curr <= n_max):
                        continue

                key = (bnd.boundary_id, trk.track_id)
                zone = self._classify_zone(s_curr, s_gate, hyst)
                prev_zone = self._track_zone_state.get(key)

                if prev_zone is None:
                    # Initialize from earliest history point in window if available so fast items don't skip
                    if len(trk.history_sn_m) >= 2:
                        s_init = trk.history_sn_m[0][0]
                        prev_zone = self._classify_zone(s_init, s_gate, hyst)
                    else:
                        prev_zone = zone
                    self._track_zone_state[key] = prev_zone

                crossed_dir: Optional[str] = None
                if prev_zone == "before" and zone == "after":
                    crossed_dir = "forward"
                elif prev_zone == "after" and zone == "before":
                    crossed_dir = "reverse"

                if zone != "inside":
                    self._track_zone_state[key] = zone

                if crossed_dir is None:
                    continue
                if bnd.direction_mode != "both" and crossed_dir != bnd.direction_mode:
                    continue

                last_t = self._counted_timestamps.get(key)
                if last_t is not None:
                    if not bnd.allow_reentry:
                        continue
                    if (timestamp_s - last_t) < bnd.reentry_cooldown_s:
                        continue

                # Valid unique crossing event!
                self._counted_timestamps[key] = timestamp_s
                spacing_m = None
                headway_s = None
                if bnd.boundary_id in self._last_crossing_by_boundary:
                    prev_t, prev_xy = self._last_crossing_by_boundary[bnd.boundary_id]
                    headway_s = max(0.0, timestamp_s - prev_t)
                    belt_v = conveyor_meas.speed_magnitude_mps
                    if math.isfinite(belt_v) and belt_v > 0.01:
                        spacing_m = belt_v * headway_s
                    else:
                        spacing_m = math.hypot(trk.world_xy_m[0] - prev_xy[0], trk.world_xy_m[1] - prev_xy[1])
                    self._spacings_m.append(spacing_m)
                    self._headways_s.append(headway_s)

                self._last_crossing_by_boundary[bnd.boundary_id] = (timestamp_s, trk.world_xy_m)
                evt = CountEvent(
                    event_id=uuid.uuid4().hex[:10],
                    boundary_id=bnd.boundary_id,
                    lane_id=bnd.lane_id,
                    track_id=trk.track_id,
                    timestamp_s=timestamp_s,
                    direction=crossed_dir,
                    crossing_position_m=trk.world_xy_m,
                    object_speed_mps=trk.along_track_speed_mps,
                    conveyor_speed_mps=conveyor_meas.speed_mps,
                    inter_object_spacing_m=spacing_m,
                    headway_s=headway_s,
                    semantic_label=trk.semantic_label,
                    validity=trk.uncertainty.validity,
                    calibration_version=calibration_version,
                    measurement_id=trk.uncertainty.measurement_id,
                )
                self.events.append(evt)
                new_events.append(evt)
                self.total_count += 1
                self.counts_by_boundary[bnd.boundary_id] += 1
                self.counts_by_lane[bnd.lane_id] += 1
                self.counts_by_direction[crossed_dir] += 1
                self._recent_event_times.append(timestamp_s)

        return new_events

    def throughput_per_min(self, timestamp_s: float) -> float:
        while self._recent_event_times and (timestamp_s - self._recent_event_times[0]) > 60.0:
            self._recent_event_times.popleft()
        if not self._recent_event_times:
            return 0.0
        span = max(timestamp_s - self._recent_event_times[0], 5.0)
        return float(len(self._recent_event_times)) * (60.0 / min(60.0, max(span, 5.0)))

    def mean_spacing_m(self) -> Optional[float]:
        return float(sum(self._spacings_m) / len(self._spacings_m)) if self._spacings_m else None

    def mean_headway_s(self) -> Optional[float]:
        return float(sum(self._headways_s) / len(self._headways_s)) if self._headways_s else None

    @staticmethod
    def _classify_zone(s_m: float, s_gate: float, hyst_m: float) -> str:
        if s_m < s_gate - hyst_m:
            return "before"
        if s_m > s_gate + hyst_m:
            return "after"
        return "inside"
