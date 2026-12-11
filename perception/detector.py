"""General class-agnostic object perception with touching-object watershed split and ONNX support."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Optional
import cv2
import numpy as np

from core.config import PerceptionConfig
from core.types import Detection
from geometry.transforms import PlanarCameraGeometry


class BaseObjectPerceptor(ABC):
    """Interface separating instance discovery from optional semantic classification."""

    @abstractmethod
    def detect(
        self,
        frame_bgr_undist: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        belt_roi_mask: Optional[np.ndarray],
        conveyor_stopped: bool = False,
    ) -> list[Detection]:
        raise NotImplementedError


class ClassicalHybridPerceptor(BaseObjectPerceptor):
    """
    Class-agnostic object discovery combining:
    1) Conveyor-state-gated MOG2 background modeling (freezes learning during stops),
    2) Belt-appearance / edge-energy foreground augmentation (catches stationary/low-contrast/reflective items),
    3) Distance-transform + Watershed splitting for touching objects,
    4) Metric footprint & ground-contact point projection.
    """

    def __init__(self, cfg: PerceptionConfig, use_appearance_aug: bool = True) -> None:
        self.cfg = cfg
        self.use_appearance_aug = use_appearance_aug
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history,
            varThreshold=cfg.mog2_var_threshold,
            detectShadows=cfg.detect_shadows,
        )
        self._belt_lab_ref: Optional[np.ndarray] = None
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    def detect(
        self,
        frame_bgr_undist: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        belt_roi_mask: Optional[np.ndarray],
        conveyor_stopped: bool = False,
    ) -> list[Detection]:
        h, w = frame_bgr_undist.shape[:2]
        roi_mask = belt_roi_mask if belt_roi_mask is not None else np.full((h, w), 255, dtype=np.uint8)

        # Crop processing to tight bounding box of belt ROI (+ upward margin for tall 3D objects on far edge)
        ys, xs = np.where(roi_mask > 0)
        if len(xs) == 0:
            return []
        rx0, ry0 = max(0, int(xs.min()) - 8), max(0, int(ys.min()) - 48)
        rx1, ry1 = min(w, int(xs.max()) + 9), min(h, int(ys.max()) + 8)
        roi_bgr = frame_bgr_undist[ry0:ry1, rx0:rx1]
        # Allow tall 3D object silhouettes to extend slightly above the Z=0 far belt edge,
        # while validating ground-contact points against the true Z=0 belt ROI mask.
        if belt_roi_mask is not None:
            padded_roi = cv2.dilate(roi_mask[ry0:ry1, rx0:rx1], np.ones((25, 9), dtype=np.uint8))
            roi_sub_mask = padded_roi
        else:
            roi_sub_mask = roi_mask[ry0:ry1, rx0:rx1]

        # Suppress high-frequency belt weave/grain before MOG2 & LAB salience
        roi_smooth = cv2.GaussianBlur(roi_bgr, (5, 5), 0.8)

        # Freeze background adaptation when conveyor is stopped so resting items aren't absorbed
        lr = 0.0 if conveyor_stopped else 0.008
        fg_mog = self.bg_sub.apply(roi_smooth, learningRate=lr)
        if self.cfg.shadow_suppress:
            fg_mask = np.where(fg_mog == 255, np.uint8(255), np.uint8(0))
        else:
            fg_mask = np.where(fg_mog > 0, np.uint8(255), np.uint8(0))

        # Detect global illumination step in MOG2 and adapt quickly if >65% of belt ROI flashes
        roi_active = roi_sub_mask > 0
        roi_px_count = max(int(np.count_nonzero(roi_active)), 1)
        mog_cov = float(np.count_nonzero((fg_mask > 0) & roi_active)) / roi_px_count
        if mog_cov > 0.65 and not conveyor_stopped:
            fg_mog = self.bg_sub.apply(roi_smooth, learningRate=0.35)
            fg_mask = np.where(fg_mog == 255, np.uint8(255), np.uint8(0))
            if self._belt_lab_ref is not None:
                lab_tmp = cv2.cvtColor(roi_smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
                med_lab = np.median(lab_tmp[roi_active], axis=0)
                self._belt_lab_ref[:] = med_lab

        # Appearance + luminance salience with global illumination offset compensation
        if self.use_appearance_aug:
            lab = cv2.cvtColor(roi_smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
            if self._belt_lab_ref is None or self._belt_lab_ref.shape != lab.shape:
                roi_px = lab[roi_active]
                med_lab = np.median(roi_px, axis=0) if len(roi_px) > 0 else np.array([128.0, 128.0, 128.0], dtype=np.float32)
                self._belt_lab_ref = np.broadcast_to(med_lab, lab.shape).copy()

            # Compensate global illumination shift delta_L so lamp/cloud changes don't trigger full-belt FG
            curr_l_med = float(np.median(lab[:, :, 0][roi_active]))
            ref_l_med = float(np.median(self._belt_lab_ref[:, :, 0][roi_active]))
            delta_l_global = curr_l_med - ref_l_med

            diff_chroma = np.linalg.norm(lab[:, :, 1:3] - self._belt_lab_ref[:, :, 1:3], axis=2)
            diff_lum = np.abs((lab[:, :, 0] - delta_l_global) - self._belt_lab_ref[:, :, 0])
            app_mask = ((diff_chroma > 13.0) | (diff_lum > 48.0) | ((diff_lum > 26.0) & (diff_chroma > 5.0))).astype(np.uint8) * 255

            if not conveyor_stopped:
                bg_update = (fg_mask == 0) & (app_mask == 0) & roi_active
                if np.any(bg_update):
                    alpha = 0.04 if abs(delta_l_global) > 12.0 else 0.02
                    self._belt_lab_ref[bg_update] = (
                        (1.0 - alpha) * self._belt_lab_ref[bg_update] + alpha * lab[bg_update]
                    )
            fg_mask = cv2.bitwise_or(fg_mask, app_mask)

        fg_mask = cv2.bitwise_and(fg_mask, roi_sub_mask)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._kernel_close)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        offset_xy = np.array([[[rx0, ry0]]], dtype=np.int32)
        detections: list[Detection] = []
        max_roi_blob_area = 0.65 * roi_px_count

        for cnt in contours:
            cnt = cnt + offset_xy
            area = float(cv2.contourArea(cnt))
            if area < self.cfg.min_object_area_px or area > min(self.cfg.max_object_area_px, max_roi_blob_area):
                continue

            if self.cfg.enable_watershed_split and area > self.cfg.min_object_area_px * 2.2:
                split_items = self._try_watershed_split(frame_bgr_undist, cnt)
            else:
                split_items = [(cnt, False)]

            for sub_cnt, ambiguous in split_items:
                sub_area = float(cv2.contourArea(sub_cnt))
                if sub_area < self.cfg.min_object_area_px:
                    continue
                det = self._contour_to_detection(
                    sub_cnt,
                    sub_area,
                    geometry=geometry,
                    source="classical_hybrid" if self.use_appearance_aug else "motion_watershed",
                    boundary_ambiguous=ambiguous,
                )
                if det is not None:
                    if belt_roi_mask is not None:
                        cx_i = int(np.clip(round(det.contact_point_px[0]), 0, w - 1))
                        cy_i = int(np.clip(round(det.contact_point_px[1]), 0, h - 1))
                        # Accept if contact point (or small neighborhood) lies on Z=0 belt
                        y_lo, y_hi = max(0, cy_i - 6), min(h, cy_i + 7)
                        x_lo, x_hi = max(0, cx_i - 6), min(w, cx_i + 7)
                        if not np.any(belt_roi_mask[y_lo:y_hi, x_lo:x_hi] > 0):
                            continue
                    detections.append(det)

        return detections

    def reset_background(self) -> None:
        """Reset background/appearance model after camera movement."""
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.mog2_history,
            varThreshold=self.cfg.mog2_var_threshold,
            detectShadows=self.cfg.detect_shadows,
        )
        self._belt_lab_ref = None

    def _try_watershed_split(
        self,
        frame_bgr: np.ndarray,
        cnt: np.ndarray,
    ) -> list[tuple[np.ndarray, bool]]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(frame_bgr.shape[1], x + bw + pad), min(frame_bgr.shape[0], y + bh + pad)
        local_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        shifted = cnt - np.array([[[x0, y0]]])
        cv2.drawContours(local_mask, [shifted], -1, 255, thickness=-1)

        dist_raw = cv2.distanceTransform(local_mask, cv2.DIST_L2, 5)
        # Smooth distance map so flat central ridges of single rectangles don't create spurious plateau peaks
        dist = cv2.GaussianBlur(dist_raw, (5, 5), 1.0)
        max_dist = float(np.max(dist))
        if max_dist < self.cfg.watershed_min_distance_px:
            return [(cnt, False)]

        k = max(3, int(self.cfg.watershed_min_distance_px) | 1)
        dilated = cv2.dilate(dist, np.ones((k, k), dtype=np.uint8))
        peaks = (dist == dilated) & (dist >= max(0.50 * max_dist, self.cfg.watershed_min_distance_px * 0.55))
        num_labels, markers = cv2.connectedComponents(peaks.astype(np.uint8))
        if num_labels <= 2:
            return [(cnt, False)]

        # Neck/waist verification: only split if distance profile dips <= 0.80 between peaks
        centroids = []
        for lbl in range(1, num_labels):
            py, px = np.where(markers == lbl)
            if len(px) > 0:
                centroids.append((float(np.mean(px)), float(np.mean(py)), float(dist[int(np.mean(py)), int(np.mean(px))])))
        has_true_neck = False
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                p1, p2 = centroids[i], centroids[j]
                ts = np.linspace(0.0, 1.0, 15)
                xs_line = np.clip(np.round(p1[0] + ts * (p2[0] - p1[0])).astype(int), 0, dist.shape[1] - 1)
                ys_line = np.clip(np.round(p1[1] + ts * (p2[1] - p1[1])).astype(int), 0, dist.shape[0] - 1)
                valley = float(np.min(dist[ys_line, xs_line]))
                if valley <= 0.80 * min(p1[2], p2[2]):
                    has_true_neck = True
                    break
            if has_true_neck:
                break
        if not has_true_neck:
            return [(cnt, False)]

        sure_bg = cv2.dilate(local_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        unknown = cv2.subtract(sure_bg, (peaks.astype(np.uint8) * 255))
        markers = markers + 1
        markers[unknown == 255] = 0

        patch = frame_bgr[y0:y1, x0:x1].copy()
        ws_markers = cv2.watershed(patch, markers)
        split_contours: list[tuple[np.ndarray, bool]] = []
        for lbl in range(2, num_labels + 1):
            part = (ws_markers == lbl).astype(np.uint8) * 255
            sub_cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not sub_cnts:
                continue
            largest = max(sub_cnts, key=cv2.contourArea)
            split_contours.append((largest + np.array([[[x0, y0]]]), True))

        return split_contours if len(split_contours) >= 2 else [(cnt, False)]

    def _contour_to_detection(
        self,
        cnt: np.ndarray,
        area_px: float,
        geometry: Optional[PlanarCameraGeometry],
        source: str,
        boundary_ambiguous: bool,
    ) -> Optional[Detection]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 6 or bh < 6:
            return None
        bbox = (float(x), float(y), float(x + bw), float(y + bh))

        # Ground-contact point selection minimizes height parallax bias Zc/(Zc - h)
        if self.cfg.contact_point_mode == "centroid":
            M = cv2.moments(cnt)
            if M["m00"] > 1e-5:
                cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            else:
                cx, cy = x + bw * 0.5, y + bh * 0.5
        else:
            # Bottom contact point from lowest contour band (robust to slanted sides)
            pts = cnt.reshape(-1, 2)
            y_max = float(np.max(pts[:, 1]))
            bottom_pts = pts[pts[:, 1] >= y_max - max(3.0, 0.08 * bh)]
            cx = float(np.mean(bottom_pts[:, 0]))
            cy = y_max

        contact_px = (float(cx), float(cy))
        world_xy = None
        curv_sn = None
        width_m = None
        length_m = None
        orientation_rad = None

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle_deg = rect
        solidity = area_px / max(float(bw * bh), 1.0)
        if solidity < 0.42:
            return None

        if geometry is not None:
            world_xy = geometry.pixel_to_world(contact_px, object_height_m=0.0)
            s_m, n_m, _ = geometry.path.world_to_sn(world_xy)
            curv_sn = (s_m, n_m)
            # Project rotated box corners to estimate physical width & length
            box_px = cv2.boxPoints(rect)
            box_w = np.array([geometry.pixel_to_world((float(p[0]), float(p[1]))) for p in box_px], dtype=np.float64)
            e1 = float(np.linalg.norm(box_w[1] - box_w[0]))
            e2 = float(np.linalg.norm(box_w[2] - box_w[1]))
            length_m, width_m = max(e1, e2), min(e1, e2)
            if length_m * width_m < self.cfg.min_object_area_m2:
                return None
            vec = box_w[1] - box_w[0] if e1 >= e2 else box_w[2] - box_w[1]
            orientation_rad = float(math.atan2(vec[1], vec[0]))

        # Non-blocking semantic tagger (never prevents unknown objects from being counted)
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        if solidity > 0.80 and aspect < 2.2:
            sem_label, sem_conf = "rectangular_package", 0.72
        elif aspect >= 2.2 and solidity > 0.65:
            sem_label, sem_conf = "elongated_container_or_bottle", 0.60
        elif solidity > 0.45:
            sem_label, sem_conf = "irregular_or_pouch", 0.55
        else:
            sem_label, sem_conf = "unknown_object", 0.40

        conf = min(0.95, 0.55 + 0.35 * min(solidity, 1.0) - (0.15 if boundary_ambiguous else 0.0))
        return Detection(
            bbox_xyxy=bbox,
            confidence=float(max(0.25, conf)),
            contact_point_px=contact_px,
            world_xy_m=world_xy,
            curvilinear_sn_m=curv_sn,
            area_px=area_px,
            width_m=width_m,
            length_m=length_m,
            orientation_rad=orientation_rad,
            semantic_label=sem_label,
            semantic_confidence=sem_conf,
            discovery_source=source,
            boundary_ambiguous=boundary_ambiguous,
        )


class OnnxObjectPerceptor(BaseObjectPerceptor):
    """
    ONNX Runtime CPU detector adapter (YOLOv8/YOLO11/custom ONNX export) with optional
    classical motion fallback so unseen industrial objects are never silently missed.
    """

    def __init__(self, cfg: PerceptionConfig, fallback: Optional[ClassicalHybridPerceptor] = None) -> None:
        self.cfg = cfg
        self.fallback = fallback
        self._session = None
        self._input_name = ""
        if cfg.onnx_model_path:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self._session = ort.InferenceSession(cfg.onnx_model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name

    def detect(
        self,
        frame_bgr_undist: np.ndarray,
        geometry: Optional[PlanarCameraGeometry],
        belt_roi_mask: Optional[np.ndarray],
        conveyor_stopped: bool = False,
    ) -> list[Detection]:
        if self._session is None:
            if self.fallback is not None:
                return self.fallback.detect(frame_bgr_undist, geometry, belt_roi_mask, conveyor_stopped)
            raise RuntimeError("OnnxObjectPerceptor initialized without onnx_model_path or fallback.")

        h, w = frame_bgr_undist.shape[:2]
        sz = self.cfg.onnx_input_size
        rgb = cv2.cvtColor(frame_bgr_undist, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        blob = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        preds = self._session.run(None, {self._input_name: blob})[0]
        # Expect standard [1, 4+C, N] or [1, N, 4+C]
        arr = np.squeeze(preds, axis=0)
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128:
            arr = arr.T  # -> (N, 4+C)

        boxes_xywh = []
        scores = []
        class_ids = []
        sx, sy = w / float(sz), h / float(sz)
        for row in arr:
            if len(row) < 5:
                continue
            cls_scores = row[4:]
            cid = int(np.argmax(cls_scores))
            conf = float(cls_scores[cid])
            if conf < self.cfg.onnx_conf_threshold:
                continue
            cx, cy, bw, bh = row[:4]
            x1 = (cx - bw * 0.5) * sx
            y1 = (cy - bh * 0.5) * sy
            boxes_xywh.append([x1, y1, bw * sx, bh * sy])
            scores.append(conf)
            class_ids.append(cid)

        dets: list[Detection] = []
        if boxes_xywh:
            idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.cfg.onnx_conf_threshold, self.cfg.onnx_iou_threshold)
            for idx in np.asarray(idxs).ravel():
                x1, y1, bw, bh = boxes_xywh[idx]
                x2, y2 = x1 + bw, y1 + bh
                contact_px = (float(x1 + 0.5 * bw), float(y2))
                if belt_roi_mask is not None:
                    cx_i = int(np.clip(round(contact_px[0]), 0, w - 1))
                    cy_i = int(np.clip(round(contact_px[1]), 0, h - 1))
                    if belt_roi_mask[cy_i, cx_i] == 0:
                        continue
                world_xy = geometry.pixel_to_world(contact_px) if geometry is not None else None
                curv_sn = geometry.path.world_to_sn(world_xy)[:2] if (geometry is not None and world_xy is not None) else None
                dets.append(
                    Detection(
                        bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                        confidence=float(scores[idx]),
                        contact_point_px=contact_px,
                        world_xy_m=world_xy,
                        curvilinear_sn_m=curv_sn,
                        area_px=float(bw * bh),
                        semantic_label=f"class_{class_ids[idx]}",
                        semantic_confidence=float(scores[idx]),
                        discovery_source="onnx_detector",
                    )
                )
        return dets


def build_perceptor(cfg: PerceptionConfig) -> BaseObjectPerceptor:
    if cfg.backend == "motion_watershed":
        return ClassicalHybridPerceptor(cfg, use_appearance_aug=False)
    if cfg.backend == "onnx":
        return OnnxObjectPerceptor(cfg, fallback=ClassicalHybridPerceptor(cfg, use_appearance_aug=True))
    return ClassicalHybridPerceptor(cfg, use_appearance_aug=True)
