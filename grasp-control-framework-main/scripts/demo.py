import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from hand import HandController
from grasps import GraspLibrary, GraspExecutor
from perception import (
    Detector, MockDetector, ObjectToGraspMapper, Detection, HandLocator,
)
from pipeline import GraspPipeline


def cmd_servo(args):
    controller = HandController(port=args.port, dry_run=args.dry_run)
    library = GraspLibrary()
    executor = GraspExecutor(controller, library)
    print(f"Available grasps, {library.names()}")
    print(f"Executing {args.grasp} over {args.duration} seconds")
    executor.execute_grasp(args.grasp, duration_s=args.duration)
    controller.close()


def cmd_pipeline(args):
    controller = HandController(port=args.port, dry_run=args.dry_run)
    library = GraspLibrary()
    executor = GraspExecutor(controller, library)
    mapper = ObjectToGraspMapper()

    cap = None
    hand_locator = None

    if args.mock:
        detector = MockDetector([Detection("bottle", (280, 200, 360, 460), None, 0.95)])
        after_det = Detection("bottle", (420, 60, 500, 320), None, 0.9)
        state = {"first": True}
        def grab():
            if state["first"]:
                state["first"] = False
            else:
                detector.set_detections([after_det])
            return np.zeros((480, 640, 3), dtype=np.uint8)
        lift_trigger = lambda: None
        max_retries = 0
    else:
        import cv2
        det = Detector()
        if det._model is None:
            print("YOLO unavailable, falling back to MockDetector")
            detector = MockDetector([Detection("bottle", (200, 150, 320, 450), None, 0.9)])
        else:
            detector = det
        hand_locator = HandLocator()
        cap = cv2.VideoCapture(0)
        grab = lambda: cap.read()[1]
        lift_trigger = None
        max_retries = 2

    pipeline = GraspPipeline(
        controller, executor, library, detector, mapper,
        hand_locator=hand_locator,
        target_strategy="largest",
        lift_trigger=lift_trigger,
    )
    try:
        attempt = pipeline.run(grab, object_width_cm=6.5, max_retries=max_retries)
    finally:
        if cap is not None:
            cap.release()
        if hand_locator is not None:
            hand_locator.close()
        controller.close()

    status = "successful" if attempt.success else "failed"
    print(f"grasp {status}, label={attempt.object_label}, "
          f"grasp_name={attempt.grasp_name}, reason={attempt.reason}, "
          f"attempts={attempt.attempts}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("servo", help="execute one named grasp without vision")
    s1.add_argument("grasp")
    s1.add_argument("--port", default="COM5")
    s1.add_argument("--duration", type=float, default=1.0)
    s1.add_argument("--dry-run", action="store_true")
    s1.set_defaults(fn=cmd_servo)

    s2 = sub.add_parser("pipeline", help="run the full grasp pipeline")
    s2.add_argument("--mock", action="store_true")
    s2.add_argument("--port", default="COM5")
    s2.add_argument("--dry-run", action="store_true", default=True)
    s2.set_defaults(fn=cmd_pipeline)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
