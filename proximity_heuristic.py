"""
proximity_heuristic.py
======================
Heuristic depth / closeness estimator for grasp detection.

Instead of relying on a true depth sensor, this module approximates *how
close* the hand is to an object using four complementary 2-D cues derived
from MediaPipe hand landmarks and a YOLO bounding box:

  1. **Palm / landmark spread** – the pixel area of the hand bounding box.
     A larger spread in image space generally means the hand is closer to the
     camera (and therefore to nearby objects).

  2. **Fingertip-to-wrist scale** – the Euclidean pixel distance from the
     wrist landmark (0) to the middle-finger tip (12).  This scale is tracked
     over a short history; an increase over time implies the hand is moving
     toward the camera.

  3. **Object bounding-box size** – a larger object box likewise suggests the
     object is closer to the camera.

  4. **Hand-box vs object-box area ratio** – when the hand and the object
     occupy similar amounts of image space they are more likely at the same
     depth plane.

All four cues are individually mapped to [0, 1] via reference calibration
values (tuneable constants) and then blended into a single ``closeness_score``
∈ [0, 1].  A score above a configurable ``graspable_threshold`` (default 0.45)
is considered "close enough to grasp".

Usage::

    estimator = ProximityEstimator()
    score, info = estimator.estimate(hand_landmarks, frame_shape,
                                     object_box_xyxy)
    if score >= estimator.graspable_threshold:
        # hand is close enough
"""

from __future__ import annotations

import math
from collections import deque
from typing import List, Optional, Tuple, Dict, Any


# ---------------------------------------------------------------------------
# Tuneable reference constants
# ---------------------------------------------------------------------------

# Expected pixel distance from wrist to middle-fingertip when the hand is at
# a "reference" arm's-length distance (~60 cm from camera on a 640×480 frame).
# Increase this if your camera has a different resolution or FOV.
_REF_WRIST_TO_TIP_PX: float = 120.0

# Expected hand bounding-box pixel area at reference distance.
_REF_HAND_AREA_PX: float = 18_000.0   # ~134×134 px region

# Expected object (bottle) bounding-box pixel area at reference distance.
_REF_OBJ_AREA_PX: float = 12_000.0    # ~100×120 px region

# How many recent frames to keep for the fingertip-scale trend signal.
_SCALE_HISTORY_LEN: int = 15

# Weights for each cue in the blended score (must sum to 1.0).
_W_HAND_AREA: float    = 0.10
_W_SCALE_TREND: float  = 0.45
_W_OBJ_AREA: float     = 0.25
_W_AREA_RATIO: float   = 0.20


# ---------------------------------------------------------------------------
# MediaPipe landmark indices (same for both normalized & pixel variants)
# ---------------------------------------------------------------------------
_WRIST          = 0
_MIDDLE_TIP     = 12
_THUMB_TIP      = 4
_INDEX_TIP      = 8
_RING_TIP       = 16
_PINKY_TIP      = 20


class ProximityEstimator:
    """
    Heuristic hand-to-object proximity estimator.

    Parameters
    ----------
    graspable_threshold : float
        Minimum ``closeness_score`` required to consider the object graspable.
        Range [0, 1], default 0.45.
    ref_wrist_to_tip_px : float
        Pixel distance wrist→middle-tip at the calibration / reference depth.
    ref_hand_area_px : float
        Hand bounding-box area (px²) at the reference depth.
    ref_obj_area_px : float
        Object bounding-box area (px²) at the reference depth.
    scale_history_len : int
        Number of frames kept for the fingertip-scale trend computation.
    """

    def __init__(
        self,
        graspable_threshold: float = 0.6,
        ref_wrist_to_tip_px: float = _REF_WRIST_TO_TIP_PX,
        ref_hand_area_px: float = _REF_HAND_AREA_PX,
        ref_obj_area_px: float = _REF_OBJ_AREA_PX,
        scale_history_len: int = _SCALE_HISTORY_LEN,
    ) -> None:
        self.graspable_threshold = graspable_threshold
        self.ref_wrist_to_tip_px = ref_wrist_to_tip_px
        self.ref_hand_area_px = ref_hand_area_px
        self.ref_obj_area_px = ref_obj_area_px

        # Rolling history of wrist-to-tip distances (pixels)
        self._scale_history: deque[float] = deque(maxlen=scale_history_len)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate(
        self,
        hand_landmarks: Optional[List],   # list of landmarks with .x .y (normalised)
        frame_shape: Tuple[int, int, int], # (H, W, C)
        object_box_xyxy: Optional[Tuple[int, int, int, int]],  # pixel coords
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute a proximity / closeness score.

        Returns
        -------
        closeness_score : float
            Blended score ∈ [0, 1].  Higher → hand (and object) are closer
            to the camera and likely in the same depth plane.
        info : dict
            Breakdown of individual cue scores for debugging / visualisation.
        """
        h, w = frame_shape[:2]

        info: Dict[str, Any] = {
            "hand_area_score": 0.0,
            "scale_trend_score": 0.0,
            "obj_area_score": 0.0,
            "area_ratio_score": 0.0,
            "closeness_score": 0.0,
            "wrist_to_tip_px": None,
            "hand_bbox_area": None,
            "obj_bbox_area": None,
        }

        if hand_landmarks is None:
            return 0.0, info

        # ---- Cue 1: Hand bounding-box area --------------------------------
        hand_area = self._hand_bbox_area(hand_landmarks, w, h)
        info["hand_bbox_area"] = hand_area
        hand_area_score = self._sigmoid_score(hand_area, self.ref_hand_area_px)
        info["hand_area_score"] = hand_area_score

        # ---- Cue 2: Fingertip-to-wrist scale (+ trend) --------------------
        wrist_tip_dist = self._wrist_to_tip_px(hand_landmarks, w, h)
        info["wrist_to_tip_px"] = wrist_tip_dist
        self._scale_history.append(wrist_tip_dist)
        scale_trend_score = self._scale_trend_score(wrist_tip_dist)
        info["scale_trend_score"] = scale_trend_score

        # ---- Cue 3: Object bounding-box area ------------------------------
        obj_area = 0.0
        if object_box_xyxy is not None:
            x1, y1, x2, y2 = object_box_xyxy
            obj_area = float(max(0, x2 - x1) * max(0, y2 - y1))
        info["obj_bbox_area"] = obj_area
        obj_area_score = self._sigmoid_score(obj_area, self.ref_obj_area_px)
        info["obj_area_score"] = obj_area_score

        # ---- Cue 4: Hand / object area ratio ------------------------------
        area_ratio_score = self._area_ratio_score(hand_area, obj_area)
        info["area_ratio_score"] = area_ratio_score

        # ---- Blend ---------------------------------------------------------
        score = (
            _W_HAND_AREA   * hand_area_score
            + _W_SCALE_TREND * scale_trend_score
            + _W_OBJ_AREA    * obj_area_score
            + _W_AREA_RATIO  * area_ratio_score
        )
        score = max(0.0, min(1.0, score))
        info["closeness_score"] = score

        return score, info

    def is_graspable(
        self,
        hand_landmarks: Optional[List],
        frame_shape: Tuple[int, int, int],
        object_box_xyxy: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Convenience wrapper.  Returns ``(graspable, score, info)``.
        """
        score, info = self.estimate(hand_landmarks, frame_shape, object_box_xyxy)
        return score >= self.graspable_threshold, score, info

    def reset_history(self) -> None:
        """Clear the rolling scale history (e.g. when a new session starts)."""
        self._scale_history.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _hand_bbox_area(landmarks: List, w: int, h: int) -> float:
        """Pixel area of the axis-aligned bounding box around all landmarks."""
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    @staticmethod
    def _wrist_to_tip_px(landmarks: List, w: int, h: int) -> float:
        """Pixel distance from wrist (0) to middle-finger tip (12)."""
        wrist = landmarks[_WRIST]
        tip   = landmarks[_MIDDLE_TIP]
        dx = (tip.x - wrist.x) * w
        dy = (tip.y - wrist.y) * h
        return math.hypot(dx, dy)

    def _scale_trend_score(self, current_dist: float) -> float:
        """
        Compare the current wrist-to-tip distance against the rolling mean.
        If the hand is growing larger (moving closer) the score rises above 0.5.
        If it's shrinking (moving away) the score falls below 0.5.
        The absolute scale relative to the reference also anchors the score.
        """
        # Absolute component: how large relative to reference?
        abs_score = self._sigmoid_score(current_dist, self.ref_wrist_to_tip_px)

        if len(self._scale_history) < 3:
            return abs_score  # not enough history for trend

        # Trend component: slope of recent scale history (linear regression)
        n = len(self._scale_history)
        xs = list(range(n))
        ys = list(self._scale_history)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(xs, ys))
        den = sum((xi - mean_x) ** 2 for xi in xs) or 1e-9
        slope = num / den  # px per frame

        # Map slope to [0, 1]: positive slope (hand coming closer) → score > 0.5
        # ±5 px/frame as saturation points
        trend_score = 0.5 + max(-0.5, min(0.5, slope / 10.0))

        # Blend absolute and trend equally
        return 0.5 * abs_score + 0.5 * trend_score

    @staticmethod
    def _sigmoid_score(value: float, reference: float, steepness: float = 3.0) -> float:
        """
        Maps ``value / reference`` to [0, 1] using a soft sigmoid.
        At value == reference the score is ~0.73; at value == 0 it is ~0.05.
        ``steepness`` controls how sharply it saturates.
        """
        if reference <= 0:
            return 0.0
        ratio = value / reference
        # Shift so ratio=1 → ≈0.73, ratio=0.5 → ≈0.38, ratio=1.5 → ≈0.90
        return 1.0 / (1.0 + math.exp(-steepness * (ratio - 0.6)))

    @staticmethod
    def _area_ratio_score(hand_area: float, obj_area: float) -> float:
        """
        Score based on hand_area / obj_area ratio.
        When the hand and object are similar in size in the image they are
        likely at similar depths → score is higher.
        Saturates at ratio ∈ [0.3, 3.0] as a reasonable same-depth range.
        """
        if obj_area <= 0 or hand_area <= 0:
            return 0.0
        ratio = hand_area / obj_area
        # Score is highest when ratio is near 1 (same apparent size).
        # Use a bell-shaped score: 1 - |log(ratio)| / log(10)
        log_ratio = abs(math.log(ratio))  # 0 when ratio==1
        score = max(0.0, 1.0 - log_ratio / math.log(10.0))
        return score


# ---------------------------------------------------------------------------
# Quick standalone demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    class _FakeLandmark:
        def __init__(self, x, y, z=0.0):
            self.x, self.y, self.z = x, y, z

    # Simulate 21 landmarks spread across a 640×480 frame
    rng = np.random.default_rng(0)
    landmarks = [_FakeLandmark(rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)) for _ in range(21)]
    # Fix wrist and middle tip for a realistic scale
    landmarks[0]  = _FakeLandmark(0.50, 0.80)   # wrist
    landmarks[12] = _FakeLandmark(0.50, 0.45)   # middle tip  (~168 px apart on 480h)

    estimator = ProximityEstimator(graspable_threshold=0.45)
    obj_box = (200, 150, 340, 400)   # a bottle box in pixel coords

    for _ in range(20):
        score, info = estimator.estimate(landmarks, (480, 640, 3), obj_box)
        print(f"score={score:.3f}  hand_area={info['hand_area_score']:.2f}  "
              f"trend={info['scale_trend_score']:.2f}  "
              f"obj={info['obj_area_score']:.2f}  "
              f"ratio={info['area_ratio_score']:.2f}")
