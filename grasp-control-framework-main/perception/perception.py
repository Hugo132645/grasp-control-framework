from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import yaml


@dataclass
class Detection:
    label: str
    bbox: tuple
    mask: Optional[np.ndarray]
    confidence: float


class Detector:
    def __init__(self, backend="yolo", model_path=None, conf_threshold=0.4):
        self.backend = backend
        self.conf_threshold = conf_threshold
        self._model = None
        self._names = None
        self._load(model_path)

    def _load(self, model_path):
        if self.backend != "yolo":
            return
        try:
            from ultralytics import YOLO  # heavy import, kept lazy
        except ImportError:
            print("Detector ultralytics not installed, install it or use MockDetector")
            return
        try:
            self._model = YOLO(model_path or "yolov8n.pt")
            self._names = self._model.names
        except Exception as e:
            print(f"Detector failed to load YOLO weights, {e}")
            self._model = None

    def detect(self, frame_bgr) -> List[Detection]:
        if self._model is None:
            raise RuntimeError("Detector backend not loaded")
        results = self._model.predict(frame_bgr, conf=self.conf_threshold, verbose=False)
        out: List[Detection] = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            masks = None
            r_masks = getattr(r, "masks", None)
            if r_masks is not None and getattr(r_masks, "data", None) is not None:
                masks = r_masks.data.cpu().numpy().astype(bool)
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = (float(v) for v in xyxy[i])
                label = self._names[cls_ids[i]] if self._names else str(cls_ids[i])
                m = masks[i] if masks is not None and i < len(masks) else None
                out.append(Detection(label, (x1, y1, x2, y2), m, float(confs[i])))
        return out


class MockDetector:
    # canned detections for demos and tests without real vision
    def __init__(self, detections: Optional[Sequence[Detection]] = None):
        self._detections = list(detections) if detections else []

    def detect(self, frame_bgr) -> List[Detection]:
        return list(self._detections)

    def set_detections(self, detections: Sequence[Detection]):
        self._detections = list(detections)


def pick_target(detections, strategy="confidence", image_shape=None, preferred_label=None):
    if not detections:
        return None
    if strategy == "confidence":
        return max(detections, key=lambda d: d.confidence)
    if strategy == "largest":
        return max(detections, key=_bbox_area)
    if strategy == "center":
        if image_shape is None:
            raise ValueError("strategy center needs image shape")
        h, w = image_shape[0], image_shape[1]
        cx, cy = w / 2.0, h / 2.0
        return min(detections, key=lambda d: _sq_dist_to(d.bbox, cx, cy))
    if strategy == "label":
        if preferred_label is None:
            raise ValueError("strategy label needs preferred label")
        matches = [d for d in detections if d.label == preferred_label]
        pool = matches if matches else detections
        return max(pool, key=lambda d: d.confidence)
    raise ValueError(f"unknown strategy {strategy}")


def _bbox_area(det):
    x1, y1, x2, y2 = det.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _sq_dist_to(bbox, cx, cy):
    x1, y1, x2, y2 = bbox
    bx, by = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (bx - cx) ** 2 + (by - cy) ** 2


class HandLocator:
    # locates the robotic hand using mediapipe, the validator uses this to tell
    # a successful grasp from an object that simply moved or fell
    def __init__(self, max_hands=1, min_detection_confidence=0.5):
        self._hands = None
        try:
            import mediapipe as mp
        except ImportError:
            print("HandLocator mediapipe not installed, locator disabled")
            return
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
        )

    def locate(self, frame_bgr):
        if self._hands is None or frame_bgr is None:
            return None
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        lms = res.multi_hand_landmarks[0].landmark
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        return (min(xs), min(ys), max(xs), max(ys))

    def close(self):
        if self._hands is not None:
            self._hands.close()
            self._hands = None


_DEFAULT_OBJECT_GRASP_MAP = Path(__file__).parent.parent / "configs" / "object_grasp_map.yaml"


class ObjectToGraspMapper:
    def __init__(self, config_path=_DEFAULT_OBJECT_GRASP_MAP):
        with open(config_path) as f:
            data = yaml.safe_load(f)
        self._map = data["mapping"]
        self._default = data.get("default", "power")

    def grasp_for(self, label):
        return self._map.get(label, self._default)


def estimate_width_cm(detection, depth_frame=None, intrinsics=None,
                      px_per_cm=None, depth_scale=1.0):
    # depth path uses similar triangles with the camera focal length
    # rgb path uses a calibrated pixels per centimeter, assumes a fixed working distance
    x1, y1, x2, y2 = detection.bbox
    bbox_w_px = x2 - x1
    if bbox_w_px <= 0:
        return 0.0
    if depth_frame is not None and intrinsics is not None and "fx" in intrinsics:
        cx_px = int((x1 + x2) / 2)
        cy_px = int((y1 + y2) / 2)
        depth_m = _sample_depth_m(depth_frame, cx_px, cy_px, depth_scale)
        if depth_m > 0 and np.isfinite(depth_m):
            width_m = bbox_w_px * depth_m / float(intrinsics["fx"])
            return float(width_m * 100.0)
    if px_per_cm is None:
        raise ValueError("estimate width cm needs depth or px per cm")
    return float(bbox_w_px / px_per_cm)


def _sample_depth_m(depth_frame, cx, cy, depth_scale, window=5):
    # median of a small patch, robust to single pixel depth holes
    h, w = depth_frame.shape[:2]
    half = window // 2
    x0 = max(0, cx - half); xe = min(w, cx + half + 1)
    y0 = max(0, cy - half); ye = min(h, cy + half + 1)
    patch = np.asarray(depth_frame[y0:ye, x0:xe], dtype=np.float32)
    valid = patch[(patch > 0) & np.isfinite(patch)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid)) * float(depth_scale)
