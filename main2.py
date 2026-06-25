"""
main2.py — Grasp Detection with GraspIdentifier integration.

Uses GraspIdentifier's richer hand analysis (palm angle, per-fingertip
distances, hand openness) instead of the simpler constraints in main.py.
"""
import cv2
import numpy as np
from object_detection import ObjectDetector
from grasp_validation import GraspValidator
from grasp_identifier import GraspIdentifier
from hand_landmarks import GraspPoseEvaluator
import time
from typing import Tuple, Optional, List, Dict, Any
import os
from CONST import CV_PATH
from CONST import MIRRORED_CAMERA


class GraspDetectionApp:
    def __init__(self) -> None:
        # Object detector and validator (for geometric object checks)
        self.detector = ObjectDetector(
            model_path=os.path.join(CV_PATH, "models", "yolo11l.pt")
        )
        self.validator = GraspValidator()

        # Hand landmark detector (synchronous API)
        self.hand_evaluator = GraspPoseEvaluator()

        # Grasp identifier — richer hand-based grasp analysis
        self.grasp_identifier = GraspIdentifier()
        # Share the hand_evaluator so we don't run two hand detectors
        self.grasp_identifier.hand_evaluator = self.hand_evaluator

        # Performance monitoring
        self.fps = 0
        self.frame_times = []
        self.max_frame_history = 30

    def process_frame_objects(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Detect objects and run geometric grasp validation."""
        boxes, grasp_info = self.detector.detect(frame)

        results = []
        for i, box in enumerate(boxes):
            if int(box.cls[0]) == 39:  # Bottle class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                box_area = (x2 - x1) * (y2 - y1)

                matching_grasp = None
                if i < len(grasp_info):
                    g_center = grasp_info[i]["center_point"]
                    if abs(g_center[0] - box_center[0]) < 10 and abs(g_center[1] - box_center[1]) < 10:
                        matching_grasp = grasp_info[i]

                if not matching_grasp:
                    for info in grasp_info:
                        if abs(info["center_point"][0] - box_center[0]) < 5 and abs(info["center_point"][1] - box_center[1]) < 5:
                            matching_grasp = info
                            break

                if matching_grasp:
                    validation_result = self.validator.validate_grasp(box, matching_grasp)
                    results.append({
                        "box": box,
                        "grasp_info": matching_grasp,
                        "validation": validation_result,
                        "area": box_area,
                        "center": box_center,
                    })

        return frame, results

    def annotate_frame(self, frame: np.ndarray, results: list, grasp_analysis: Optional[Dict] = None) -> np.ndarray:
        """Annotate frame with object detection results and grasp analysis details."""
        annotated = frame.copy()

        for result in results:
            box = result["box"]
            grasp_info = result["grasp_info"]
            validation = result["validation"]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if validation["is_graspable"]:
                color = (0, 255, 0)  # Green
            else:
                color = (0, 0, 255)  # Red

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Center point
            center_x, center_y = grasp_info["center_point"]
            cv2.circle(annotated, (center_x, center_y), 5, (255, 0, 0), -1)

            # Grip width
            grip_width = grasp_info["grip_width"]
            cv2.line(
                annotated,
                (int(center_x - grip_width / 2), center_y),
                (int(center_x + grip_width / 2), center_y),
                (255, 255, 0), 2,
            )

            # Approach vectors (only if graspable)
            if validation["is_graspable"]:
                for vector in grasp_info["approach_vectors"]:
                    if vector["confidence"] > 0.5:
                        end_x = int(center_x + 50 * vector["vector"][0])
                        end_y = int(center_y + 50 * vector["vector"][1])
                        cv2.arrowedLine(annotated, (center_x, center_y), (end_x, end_y), (0, 255, 255), 2)

            # Label
            confidence = f"{validation['confidence']:.2f}"
            label = f"Grasp: {validation['is_graspable']}"
            if validation['is_graspable']:
                label += f" ({confidence})"
            cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Reason if not graspable
            if not validation["is_graspable"] and validation.get("reason"):
                cv2.putText(annotated, validation["reason"][:30], (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # --- Draw grasp analysis details (from GraspIdentifier) ---
        if grasp_analysis and "error" not in grasp_analysis:
            y_offset = 110
            checks = [
                ("Distance", grasp_analysis.get("distance_check"), f"{grasp_analysis.get('center_distance', 0):.0f}px"),
                ("Fingers", grasp_analysis.get("fingers_check"), None),
                ("Angle", grasp_analysis.get("angle_check"), f"{grasp_analysis.get('palm_angle', 0):.0f}deg" if grasp_analysis.get("palm_angle") else "N/A"),
                ("Openness", grasp_analysis.get("openness_check"), f"{grasp_analysis.get('hand_openness', 0):.1f}%"),
            ]
            for name, passed, detail in checks:
                check_color = (0, 255, 0) if passed else (0, 0, 255)
                icon = "OK" if passed else "X"
                text = f"[{icon}] {name}"
                if detail:
                    text += f": {detail}"
                cv2.putText(annotated, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, check_color, 1)
                y_offset += 22

        return annotated

    def update_fps(self, frame_time: float) -> None:
        self.frame_times.append(frame_time)
        if len(self.frame_times) > self.max_frame_history:
            self.frame_times.pop(0)
        if self.frame_times:
            self.fps = len(self.frame_times) / sum(self.frame_times)
        else:
            self.fps = 0

    def run(self) -> None:
        print("Starting grasp detection (v2 — with GraspIdentifier)... Press 'q' to quit")

        try:
            self.hand_evaluator.start_camera()

            while self.hand_evaluator.cap.isOpened():
                start_time = time.time()

                ret, frame = self.hand_evaluator.cap.read()

                if MIRRORED_CAMERA:
                    frame = cv2.flip(frame, 1)

                if not ret:
                    print("Failed to grab frame")
                    break

                # --- Hand Landmark Detection (synchronous) ---
                latest_hand_result = self.hand_evaluator.process_frame(frame)

                # --- Object Detection & Geometric Validation ---
                try:
                    _, object_results = self.process_frame_objects(frame)
                except Exception as e:
                    print(f"Object detection error: {str(e)}")
                    object_results = []

                # --- GraspIdentifier Analysis ---
                # Uses richer checks: palm angle, fingertip distances, hand openness
                grasp_analysis = None
                can_grasp_hand = False

                if latest_hand_result and latest_hand_result.hand_landmarks:
                    can_grasp_hand, grasp_analysis = self.grasp_identifier.identify_grasp(frame)
                    grasp_pose = self.hand_evaluator.get_grasp_pose(latest_hand_result)
                else:
                    grasp_pose = None
                    grasp_analysis = {"error": "No hand detected"}

                # --- Apply hand-based constraints to object validation ---
                for result in object_results:
                    if not result["validation"]["is_graspable"]:
                        continue  # Already invalid from geometric check

                    if grasp_pose is None:
                        result["validation"]["is_graspable"] = False
                        result["validation"]["reason"] = "No hand detected"
                    elif not can_grasp_hand:
                        result["validation"]["is_graspable"] = False
                        # Pick the most relevant failure reason
                        if grasp_analysis and "error" not in grasp_analysis:
                            if not grasp_analysis.get("openness_check"):
                                result["validation"]["reason"] = "Hand not open"
                            elif not grasp_analysis.get("distance_check"):
                                result["validation"]["reason"] = "Hand too far"
                            elif not grasp_analysis.get("fingers_check"):
                                result["validation"]["reason"] = "Fingers misaligned"
                            elif not grasp_analysis.get("angle_check"):
                                result["validation"]["reason"] = "Bad palm angle"
                            else:
                                result["validation"]["reason"] = "Grasp not ready"
                        else:
                            result["validation"]["reason"] = "Hand check failed"

                # --- Annotation ---
                annotated_frame = frame.copy()

                # Draw hand landmarks
                if latest_hand_result:
                    annotated_frame = self.hand_evaluator.draw_landmarks(
                        annotated_frame, latest_hand_result
                    )
                    # Draw hand center & fingertips from GraspIdentifier
                    if latest_hand_result.hand_landmarks:
                        box = self.grasp_identifier.retrieve_bottle_box(frame)
                        self.grasp_identifier.draw_landmarks(
                            annotated_frame,
                            latest_hand_result.hand_landmarks[0],
                            box,
                        )

                # Draw object annotations
                annotated_frame = self.annotate_frame(annotated_frame, object_results, grasp_analysis)

                # --- HUD ---
                frame_time = time.time() - start_time
                self.update_fps(frame_time)

                cv2.putText(annotated_frame, f"FPS: {self.fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if grasp_pose:
                    cv2.putText(annotated_frame, f"Hand: {grasp_pose}", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

                # Can-grasp indicator
                if can_grasp_hand:
                    cv2.putText(annotated_frame, "GRASP READY", (10, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("Grasp Detection v2", annotated_frame)

                # --- Controls ---
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    save_path = f"grasp_detection_{timestamp}.jpg"
                    cv2.imwrite(save_path, annotated_frame)
                    print(f"Saved frame to {save_path}")

        finally:
            if self.hand_evaluator.cap and self.hand_evaluator.cap.isOpened():
                self.hand_evaluator.cap.release()
            cv2.destroyAllWindows()
            print("Application closed")


def main() -> None:
    try:
        app = GraspDetectionApp()
        app.run()
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
