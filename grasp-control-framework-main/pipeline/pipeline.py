from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from hand import POSE_CHANNELS, WRIST_NEUTRAL, WRIST_PITCH_NEUTRAL
from validation import SuccessValidator, decide_next
from perception import pick_target


# tunable per hand, the maximum aperture in centimeters when fingers are fully open,
# used to convert a desired aperture into a finger angle interpolation factor
MAX_APERTURE_CM = 12.0
DEFAULT_MARGIN_CM = 1.5

FINGER_CHANNELS = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")


@dataclass
class GraspAttempt:
    object_label: str
    grasp_name: str
    success: bool
    reason: str
    attempts: int = 1


def pre_grasp_pose(target_grasp, object_width_cm=0.0,
                   margin_cm=DEFAULT_MARGIN_CM, retry_extra_cm=0.0):
    # interpolate fingers between fully open at max aperture and the closed pose
    # at the grasp opening width, pick the factor that lands on the desired aperture
    grasp_opening = float(target_grasp.meta.get("opening_width_cm", 4.0))
    desired = max(grasp_opening, object_width_cm + margin_cm + retry_extra_cm)
    span = MAX_APERTURE_CM - grasp_opening
    if span <= 1e-6:
        t = 0.0
    else:
        t = (MAX_APERTURE_CM - desired) / span
    t = float(np.clip(t, 0.0, 1.0))

    pose = {ch: 0.0 for ch in POSE_CHANNELS}
    for ch in FINGER_CHANNELS:
        pose[ch] = float(target_grasp.pose.get(ch, 0.0)) * t
    pose["WRIST_ROLL"] = float(target_grasp.pose.get("WRIST_ROLL", WRIST_NEUTRAL))
    pose["WRIST_PITCH"] = float(target_grasp.pose.get("WRIST_PITCH", WRIST_PITCH_NEUTRAL))
    return pose


def default_lift_trigger():
    try:
        input("Lift the forearm, then press ENTER to validate ")
    except EOFError:
        pass


class GraspPipeline:
    def __init__(self, controller, executor, library, detector, mapper,
                 validator=None, hand_locator=None,
                 target_strategy="confidence",
                 lift_trigger: Optional[Callable[[], None]] = default_lift_trigger):
        self.controller = controller
        self.executor = executor
        self.library = library
        self.detector = detector
        self.mapper = mapper
        self.validator = validator or SuccessValidator(detector, hand_locator=hand_locator)
        self.target_strategy = target_strategy
        self.lift_trigger = lift_trigger or (lambda: None)

    def run(self, frame_grabber, max_retries=2, object_width_cm=0.0):
        retry_extra_cm = 0.0
        tighten_factor = 0.0
        last_label = ""
        last_grasp_name = ""

        for attempt in range(max_retries + 1):
            frame_before = frame_grabber()
            detections = self.detector.detect(frame_before)
            if not detections:
                return GraspAttempt("", "", False, "no_object_detected",
                                    attempts=attempt + 1)

            image_shape = getattr(frame_before, "shape", None)
            target = pick_target(detections, strategy=self.target_strategy,
                                 image_shape=image_shape)
            if target is None:
                return GraspAttempt("", "", False, "no_object_detected",
                                    attempts=attempt + 1)
            last_label = target.label
            grasp_name = self.mapper.grasp_for(target.label)
            last_grasp_name = grasp_name
            grasp = self.library.get(grasp_name)

            pre = pre_grasp_pose(grasp, object_width_cm=object_width_cm,
                                 retry_extra_cm=retry_extra_cm)
            self.controller.send_pose(pre)
            self.executor.execute_grasp(grasp_name, tighten_factor=tighten_factor)

            self.lift_trigger()

            frame_after = frame_grabber()
            result = self.validator.check(frame_before, frame_after, target)
            if result.success:
                return GraspAttempt(target.label, grasp_name, True, "ok",
                                    attempts=attempt + 1)

            action = decide_next(result, attempt)
            if action == "give_up":
                return GraspAttempt(target.label, grasp_name, False, result.reason,
                                    attempts=attempt + 1)
            if action == "retry_wider":
                retry_extra_cm += 1.0
                tighten_factor = 0.0
            elif action == "retry_tighter":
                tighten_factor = min(0.4, tighten_factor + 0.15)
                retry_extra_cm = 0.0

        return GraspAttempt(last_label, last_grasp_name, False, "max_retries",
                            attempts=max_retries + 1)
