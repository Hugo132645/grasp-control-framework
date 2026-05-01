from dataclasses import dataclass


@dataclass
class ValidationResult:
    success: bool
    reason: str  # ok, not lifted, dropped, slipped, occluded uncertain


# decision table for the after frame
# object still at original bbox, not lifted
# object moved and overlaps hand bbox, ok
# object moved and far from hand, slipped
# object not detected and hand visible, ok, likely occluded by the hand
# object not detected and no hand info, dropped
# object moved and no hand locator, ok, movement is the best signal
class SuccessValidator:
    def __init__(self, detector, hand_locator=None,
                 still_iou_threshold=0.2, hand_iou_threshold=0.05):
        self.detector = detector
        self.hand_locator = hand_locator
        self.still_iou_threshold = still_iou_threshold
        self.hand_iou_threshold = hand_iou_threshold

    def check(self, frame_before, frame_after, target_detection) -> ValidationResult:
        after_dets = self.detector.detect(frame_after)
        same_class = [d for d in after_dets if d.label == target_detection.label]
        hand_bbox = self.hand_locator.locate(frame_after) if self.hand_locator else None

        if same_class:
            for d in same_class:
                if _iou(d.bbox, target_detection.bbox) > self.still_iou_threshold:
                    return ValidationResult(False, "not_lifted")
            if hand_bbox is not None:
                in_grip = max(_iou(d.bbox, hand_bbox) for d in same_class)
                if in_grip > self.hand_iou_threshold:
                    return ValidationResult(True, "ok")
                return ValidationResult(False, "slipped")
            return ValidationResult(True, "ok")

        if hand_bbox is not None:
            return ValidationResult(True, "ok")
        return ValidationResult(False, "dropped")


# validator answers what happened, retry policy answers what to do, keep them split
def decide_next(result, attempt_idx):
    if result.success:
        return "done"
    if attempt_idx >= 2:
        return "give_up"
    if result.reason == "not_lifted":
        return "retry_wider"
    if result.reason == "dropped":
        return "retry_tighter"
    if result.reason == "occluded_uncertain":
        return "retry_relift"
    return "retry"


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
