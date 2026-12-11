# Known Limitations and Future Research Directions

## Known Limitations
1. **Featureless Glossy Monolithic Belts:** Without micro-texture, seams, cleats, or side encoder/roller ROIs, optical phase correlation and LK flow cannot observe belt motion (`REFERENCE_LOST`).
2. **Stacked / Multi-Layer Packages:** A 2D monocular camera without depth cannot separate packages stacked vertically directly on top of one another, and elevated items suffer $\frac{Z_c}{Z_c - h}$ parallax if their ground-contact base is occluded.
3. **Dense Side-by-Side Touching Homogeneous Objects:** Classical watershed splitting relies on contour waist geometry or intensity gradients; tightly abutted identical boxes with zero seam contrast may merge into one `TRACK_AMBIGUOUS` cluster unless a fine-tuned instance segmentation / ONNX detector is supplied.
4. **Heavy Occlusion on Low-Grazing Side Angles:** Shallow camera angles ($< 15^\circ$) allow tall foreground packages to completely hide smaller downstream items and expose fewer belt surface pixels.
5. **Laboratory vs. Factory Evidence Boundary:** All quantitative metrics reported in `benchmark_report.md` were measured on our synthetic 3D-projected physics testbed on this Windows CPU machine; live factory validation with independent shaft-encoder ground truth remains required for site commissioning.

## Future Research Directions
- **Monocular Depth + Plane Fusion:** Integrating lightweight monocular relative depth or dual-camera stereo to estimate per-object height $h_i$ automatically without manual nominal height configuration.
- **Hardware Shaft-Encoder Fusion:** Kalman-fusing visual surface flow with PLC quadrature encoder pulses so featureless belts remain observable while visual slip/jam detection stays active.
- **Open-Vocabulary / Domain-Adaptive Instance Segmentation:** Quantized INT8 OpenVINO instance segmentation (e.g., FastSAM/YOLO-seg nano) fine-tuned with active learning on `TRACK_AMBIGUOUS` frames.
