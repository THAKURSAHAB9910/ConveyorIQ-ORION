# ConveyorIQ ORION — System Architecture

ConveyorIQ ORION is organized into strictly decoupled metrology, perception, tracking, assurance, and diagnostic subsystems.

## 1. High-Level System Architecture

```mermaid
flowchart TD
    A["Camera / RTSP / Video File"] --> B["VideoAcquisition (core/acquisition.py)<br/>Timestamping & Bounded Queue"]
    B --> C["PlanarCameraGeometry (geometry/transforms.py)<br/>Undistortion LUT, Homography / 3D Ray, Curvilinear (s,n)"]
    C --> D["CalibrationHealthMonitor (uncertainty/health_monitor.py)<br/>Static Anchor Tracking, Blur/Exposure, Pose Recovery"]
    D --> E["BaseObjectPerceptor (perception/detector.py)<br/>Classical Hybrid / MOG2+Watershed / ONNX CPU"]
    C --> F["IndependentConveyorSpeedEstimator (metrology/conveyor_speed.py)<br/>Object Masking + Rectified PhaseCorr + Sparse LK + Mechanism Adapter"]
    E -->|Object BBoxes| F
    E -->|Detections X,Y| G["MetricMultiObjectTracker (tracking/metric_tracker.py)<br/>World-Plane Kalman + ByteTrack 2-Stage Hungarian"]
    F -->|Belt Velocity Prior| G
    G --> H["PhysicalKinematicsEstimator (measurement/kinematics.py)<br/>Huber Regression Velocity, Accel, Jacobian Error Propagation"]
    H --> I["EventCountingEngine (event_engine/counter.py)<br/>Hysteresis Gates, Lanes, Direction, Throughput & Spacing"]
    H --> J["ProvenanceLogger (diagnostics/provenance.py)<br/>JSONL Audit Logs & Calibration History"]
    I --> J
    D --> J
    H --> K["OrionVisualizer (app/visualizer.py)<br/>Operator View & Engineering View"]
    I --> K
```

## 2. Calibration Workflow

```mermaid
flowchart LR
    Start["Select Calibration Mode"] --> Mode{"Site Conditions"}
    Mode -->|"Checkerboard on Bed"| CB["Detect Sub-Pixel Corners"]
    Mode -->|"4 Known Belt Corners"| KD["Known Length x Width Rectangle"]
    Mode -->|"3D Fiducials + K,D"| PNP["solvePnP Extrinsics (R, t)"]
    Mode -->|"Manual/Auto Correspondences"| HOM["Planar Homography + RANSAC"]
    CB --> Val["Validate Non-Collinearity &<br/>Metric Reprojection RMSE"]
    KD --> Val
    PNP --> Val
    HOM --> Val
    Val -->|"RMSE <= max_err"| Store["Commit Versioned Record<br/>calibration_history.json"]
    Val -->|"Degenerate / High RMSE"| Inv["Mark CALIBRATION_INVALID<br/>Block Velocity Outputs"]
```

## 3. Measurement Data-Flow

```mermaid
flowchart LR
    Px["Undistorted Pixel (u,v)<br/>+ Pixel Std (sigma_px)"] --> Jac["Homography Jacobian J_H<br/>Sigma_XY = J_H Sigma_uv J_H^T"]
    Px --> World["World Plane (X,Y) &<br/>Curvilinear (s,n)"]
    World --> KF["World-Plane Kalman Track<br/>[X, Y, vx, vy]"]
    TS["Real Frame Timestamps<br/>t_k, dt_k"] --> KF
    KF --> Reg["Huber Window Regression<br/>v_obj +/- sigma_v"]
    Strip["Rectified Exposed Belt Strips<br/>(Objects Masked Out)"] --> Belt["Phase Correlation + Sparse LK<br/>v_belt +/- sigma_belt"]
    Reg --> Gate["Hysteresis Boundary Crossing<br/>Unique Track ID Events"]
    Belt --> Slip["Relative Velocity & Slip<br/>v_rel = v_obj - v_belt"]
```

## 4. Measurement Assurance State Machine

```mermaid
stateDiagram-v2
    [*] --> UNKNOWN: Startup / Warmup
    UNKNOWN --> CALIBRATION_INVALID: Degenerate or High RMSE
    UNKNOWN --> VALID: Calibration & Warmup OK
    VALID --> CAMERA_MOVED: Static Anchors Shift >= Threshold
    CAMERA_MOVED --> VALID: Auto Homography Recovery Succeeded
    CAMERA_MOVED --> CALIBRATION_INVALID: Unrecoverable Pose Shift
    VALID --> REFERENCE_LOST: Exposed Belt < 15% or Featureless Texture
    REFERENCE_LOST --> VALID: Surface Texture Restored
    VALID --> TRACK_AMBIGUOUS: Touching Objects / Watershed Split
    TRACK_AMBIGUOUS --> VALID: Separated Unambiguous Track
    VALID --> LOW_CONFIDENCE: Vibration / Blur / High sigma_v / Short Track
    LOW_CONFIDENCE --> VALID: Quality Restored
```
