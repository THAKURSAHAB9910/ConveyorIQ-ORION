"""Core data contracts, coordinate-frame definitions, and validity enums for ConveyorIQ ORION."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import uuid


class CoordinateFrame(str, Enum):
    """Explicit physical/image coordinate systems tracked across the metrology pipeline."""

    IMAGE_RAW = "IMAGE_RAW"
    IMAGE_UNDISTORTED = "IMAGE_UNDISTORTED"
    PLANE_METRIC = "PLANE_METRIC"          # (X, Y) in meters on Z = Z_plane
    CONVEYOR_CURVILINEAR = "CONVEYOR_CURVILINEAR"  # (s, n) along-path arc-length & lateral offset (m)
    CAMERA_3D = "CAMERA_3D"                # (Xc, Yc, Zc) in meters in camera frame


class ValidityState(str, Enum):
    """Explainable measurement validity states (Section 8)."""

    VALID = "VALID"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    CAMERA_MOVED = "CAMERA_MOVED"
    REFERENCE_LOST = "REFERENCE_LOST"
    TRACK_AMBIGUOUS = "TRACK_AMBIGUOUS"
    UNKNOWN = "UNKNOWN"


class ConveyorState(str, Enum):
    """Physical operating state of the conveyor mechanism."""

    RUNNING_NOMINAL = "RUNNING_NOMINAL"
    ACCELERATING = "ACCELERATING"
    DECELERATING = "DECELERATING"
    STOPPED_CONFIRMED = "STOPPED_CONFIRMED"
    REVERSING = "REVERSING"
    UNOBSERVABLE = "UNOBSERVABLE"
    JAM_SUSPECTED = "JAM_SUSPECTED"
    UNKNOWN = "UNKNOWN"


class ConveyorMechanism(str, Enum):
    """Supported industrial conveyor mechanisms."""

    FLAT_BELT = "flat_belt"
    INCLINED_BELT = "inclined_belt"
    DECLINED_BELT = "declined_belt"
    ROLLER = "roller"
    POWERED_ROLLER = "powered_roller"
    CHAIN = "chain"
    SLAT = "slat"
    MODULAR = "modular"
    CURVED = "curved"
    MULTI_SECTION = "multi_section"


@dataclass(slots=True)
class FramePacket:
    """Timestamp-preserving container for a single acquired video frame."""

    frame_index: int
    image: Any  # np.ndarray (H, W, 3) uint8 BGR
    timestamp_s: float  # Monotonic or PTS timestamp in seconds
    dt_s: float         # Elapsed seconds since previous frame (<= 0 on first frame)
    source_id: str = "default"
    width: int = 0
    height: int = 0
    dropped_before: int = 0
    timestamp_source: str = "monotonic"

    def __post_init__(self) -> None:
        if self.image is not None and (self.width == 0 or self.height == 0):
            self.height, self.width = self.image.shape[:2]


@dataclass(slots=True)
class UncertaintyReport:
    """Propagated uncertainty and provenance attached to every physical measurement."""

    measurement_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    coordinate_system: CoordinateFrame = CoordinateFrame.PLANE_METRIC
    calibration_version: str = "uncalibrated"
    timestamp_s: float = 0.0
    std_position_m: float = float("nan")
    std_velocity_mps: float = float("nan")
    variance_velocity: float = float("nan")
    temporal_window_s: float = 0.0
    calibration_residual_m: float = float("nan")
    feature_quality: float = 0.0
    track_continuity: float = 0.0
    camera_stability: float = 1.0
    estimator_agreement: float = 1.0
    estimation_source: str = "none"
    validity: ValidityState = ValidityState.UNKNOWN
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ConveyorSpeedMeasurement:
    """Independent physical speed estimate of the transport mechanism."""

    timestamp_s: float
    speed_mps: float               # Signed speed along conveyor axis (+ forward, - reverse)
    speed_magnitude_mps: float
    direction_unit_xy: tuple[float, float]
    mechanism: ConveyorMechanism
    operating_state: ConveyorState
    estimation_source: str         # e.g., 'phase_correlation', 'lk_optical_flow', 'roller_angular'
    raw_displacement_m: float
    dt_s: float
    inlier_ratio: float
    snr: float
    uncertainty: UncertaintyReport
    section_id: str = "main"


@dataclass(slots=True)
class Detection:
    """Class-agnostic or semantically tagged object instance in image & metric space."""

    bbox_xyxy: tuple[float, float, float, float]  # Undistorted pixel coords
    confidence: float
    contact_point_px: tuple[float, float]         # Estimated ground-contact point in undistorted px
    world_xy_m: Optional[tuple[float, float]] = None
    curvilinear_sn_m: Optional[tuple[float, float]] = None
    mask: Any = None                              # Optional local/ROI binary mask
    area_px: float = 0.0
    width_m: Optional[float] = None
    length_m: Optional[float] = None
    orientation_rad: Optional[float] = None
    semantic_label: str = "unknown_object"
    semantic_confidence: float = 0.0
    discovery_source: str = "unknown"             # 'motion', 'contour', 'detector', 'hybrid'
    boundary_ambiguous: bool = False


@dataclass(slots=True)
class PhysicalTrack:
    """Tracked physical object with calibrated trajectory, kinematics, and uncertainty."""

    track_id: int
    timestamp_s: float
    bbox_xyxy: tuple[float, float, float, float]
    world_xy_m: tuple[float, float]
    curvilinear_sn_m: tuple[float, float]
    velocity_xy_mps: tuple[float, float]
    speed_mps: float
    along_track_speed_mps: float
    acceleration_mps2: float
    relative_to_conveyor_mps: float
    distance_travelled_m: float
    heading_rad: float
    size_wh_m: tuple[float, float]
    age_frames: int
    hits: int
    time_since_update_frames: int
    visibility_state: str  # 'visible', 'occluded', 'coast'
    semantic_label: str
    track_confidence: float
    boundary_ambiguous: bool
    uncertainty: UncertaintyReport
    history_t: list[float] = field(default_factory=list)
    history_xy_m: list[tuple[float, float]] = field(default_factory=list)
    history_sn_m: list[tuple[float, float]] = field(default_factory=list)
    crossing_times: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class CountEvent:
    """Immutable audit record of a unique tracked object crossing a physical boundary."""

    event_id: str
    boundary_id: str
    lane_id: str
    track_id: int
    timestamp_s: float
    direction: str             # 'forward' | 'reverse'
    crossing_position_m: tuple[float, float]
    object_speed_mps: float
    conveyor_speed_mps: float
    inter_object_spacing_m: Optional[float]
    headway_s: Optional[float]
    semantic_label: str
    validity: ValidityState
    calibration_version: str
    measurement_id: str


@dataclass(slots=True)
class CalibrationHealthReport:
    """Online health assessment of camera pose, distortion, and geometric residuals."""

    timestamp_s: float
    calibration_version: str
    camera_moved: bool
    camera_vibration_px: float
    homography_residual_m: float
    reference_visible_ratio: float
    image_sharpness_score: float
    brightness_mean: float
    timestamp_jitter_ratio: float
    status: ValidityState
    recommended_action: str
    diagnostics: list[str] = field(default_factory=list)
