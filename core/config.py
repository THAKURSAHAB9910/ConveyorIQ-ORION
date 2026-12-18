"""Validated configuration schemas (installation profile, calibration, perception, counting, uncertainty)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional
import yaml
from pydantic import BaseModel, Field

from .types import ConveyorMechanism


class CameraConfig(BaseModel):
    source: str | int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    nominal_fps: float = Field(default=30.0, gt=0.0)
    queue_size: int = Field(default=4, ge=1, le=64)
    use_async_capture: bool = False
    camera_height_m: Optional[float] = Field(default=None, gt=0.0)
    mount_angle_deg: Optional[float] = None


class CalibrationConfig(BaseModel):
    method: Literal["homography", "camera_pose_pnp", "known_distance_scale", "checkerboard"] = "homography"
    calibration_version: str = "v1.0.0"
    calibration_date: str = "2026-12-12"
    coordinate_system_name: str = "conveyor_plane_meters"
    image_points_px: list[list[float]] = Field(default_factory=list)   # [[u, v], ...]
    world_points_m: list[list[float]] = Field(default_factory=list)    # [[X, Y], ...] or [[X, Y, Z], ...]
    camera_matrix: Optional[list[list[float]]] = None                  # 3x3 K
    dist_coeffs: Optional[list[float]] = None                          # [k1, k2, p1, p2, k3]
    rvec: Optional[list[float]] = None                                 # Rodrigues 3-vector
    tvec: Optional[list[float]] = None                                 # Translation 3-vector (m)
    measurement_plane_z_m: float = 0.0
    nominal_object_height_m: float = 0.0
    max_reprojection_error_m: float = Field(default=0.025, gt=0.0)
    belt_roi_px: list[list[float]] = Field(default_factory=list)       # Polygon in raw/undistorted image
    path_waypoints_m: list[list[float]] = Field(default_factory=list)  # Ordered centerline [(X,Y), ...]
    forward_direction_xy: tuple[float, float] = (1.0, 0.0)


class ConveyorSectionConfig(BaseModel):
    section_id: str = "main"
    mechanism: ConveyorMechanism = ConveyorMechanism.FLAT_BELT
    incline_deg: float = 0.0
    width_m: float = Field(default=0.6, gt=0.0)
    belt_texture_rois_m: list[list[float]] = Field(default_factory=list)  # [x_min, y_min, x_max, y_max]
    belt_strip_resolution_px_per_m: float = Field(default=250.0, gt=20.0)
    roller_radius_m: Optional[float] = Field(default=None, gt=0.0)
    roller_rois_px: list[list[float]] = Field(default_factory=list)       # [x1, y1, x2, y2]
    pattern_pitch_m: Optional[float] = Field(default=None, gt=0.0)        # Slat/cleat/chain pitch
    expected_max_speed_mps: float = Field(default=3.0, gt=0.0)
    stop_speed_threshold_mps: float = Field(default=0.015, ge=0.0)
    enable_reference_markers: bool = False
    reference_marker_pitch_m: Optional[float] = Field(default=None, gt=0.0)


class PerceptionConfig(BaseModel):
    backend: Literal["classical_hybrid", "onnx", "motion_watershed"] = "classical_hybrid"
    min_object_area_px: int = Field(default=400, ge=20)
    max_object_area_px: int = Field(default=250000, ge=100)
    min_object_area_m2: float = Field(default=0.002, ge=0.0)
    contact_point_mode: Literal["bottom_center", "centroid", "vanishing_base"] = "bottom_center"
    enable_watershed_split: bool = True
    watershed_min_distance_px: int = Field(default=18, ge=4)
    onnx_model_path: Optional[str] = None
    onnx_input_size: int = 416
    onnx_conf_threshold: float = 0.35
    onnx_iou_threshold: float = 0.45
    mog2_history: int = 300
    mog2_var_threshold: float = 24.0
    detect_shadows: bool = True
    shadow_suppress: bool = True


class TrackingConfig(BaseModel):
    algorithm: Literal["metric_bytetrack", "metric_sort"] = "metric_bytetrack"
    max_age_frames: int = Field(default=15, ge=1)
    min_hits: int = Field(default=3, ge=1)
    high_conf_threshold: float = 0.55
    low_conf_threshold: float = 0.2
    max_assoc_distance_m: float = Field(default=0.28, gt=0.01)
    iou_weight: float = 0.35
    dist_weight: float = 0.65
    use_conveyor_motion_prior: bool = True
    process_noise_pos_m: float = 0.015
    process_noise_vel_mps: float = 0.08
    meas_noise_pos_m: float = 0.018
    velocity_window_s: float = Field(default=0.45, gt=0.05)


class CountingBoundaryConfig(BaseModel):
    boundary_id: str = "gate_1"
    lane_id: str = "lane_1"
    s_position_m: float = 1.0
    n_range_m: Optional[tuple[float, float]] = None  # Lateral lane limits [n_min, n_max]
    hysteresis_m: float = Field(default=0.05, gt=0.0)
    direction_mode: Literal["forward", "reverse", "both"] = "forward"
    min_track_travel_m: float = Field(default=0.18, ge=0.0)
    min_track_hits: int = Field(default=4, ge=1)
    allow_reentry: bool = False
    reentry_cooldown_s: float = Field(default=1.0, ge=0.0)


class UncertaintyConfig(BaseModel):
    pixel_loc_std_px: float = Field(default=2.0, gt=0.0)
    timestamp_jitter_std_s: float = Field(default=0.002, ge=0.0)
    max_valid_vel_std_mps: float = Field(default=0.18, gt=0.0)
    min_feature_quality: float = Field(default=0.25, ge=0.0, le=1.0)
    camera_moved_shift_px: float = Field(default=4.5, gt=0.5)
    camera_vibration_warn_px: float = Field(default=2.0, gt=0.1)
    invalidate_on_unrecoverable_move: bool = True
    min_sharpness_laplacian: float = Field(default=15.0, ge=0.0)
    slip_threshold_mps: float = Field(default=0.12, gt=0.0)


class SystemConfig(BaseModel):
    profile_name: str = "default_industrial"
    deployment_hardware: Literal["cpu", "gpu", "edge"] = "cpu"
    num_threads: int = Field(default=4, ge=1, le=64)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    conveyor: ConveyorSectionConfig = Field(default_factory=ConveyorSectionConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    counting_boundaries: list[CountingBoundaryConfig] = Field(
        default_factory=lambda: [CountingBoundaryConfig()]
    )
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    output_dir: str = "runs/latest"
    enable_overlay: bool = True
    view_mode: Literal["operator", "engineering", "split"] = "split"


def load_config(path: str | Path) -> SystemConfig:
    """Load and validate an installation profile YAML/JSON file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return SystemConfig.model_validate(raw)
