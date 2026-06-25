import mediapipe as mp
import cv2
from mediapipe.framework.formats import landmark_pb2
from CONST import CAMERA_TYPE
from CONST import MIRRORED_CAMERA


class HandResult:
    """Standardized result object to maintain API compatibility."""
    def __init__(self, hand_landmarks=None, hand_world_landmarks=None, handedness=None):
        self.hand_landmarks = hand_landmarks or []
        self.hand_world_landmarks = hand_world_landmarks or []
        self.handedness = handedness or []


class GraspPoseEvaluator:
    def __init__(self):
        # MediaPipe setup — synchronous API (same as extreme_smoothing_improved.py)
        self.mp_hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            model_complexity=1,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # Initialize variables
        self.cap = None
        self.latest_result = None

    def start_camera(self):
        self.cap = cv2.VideoCapture(CAMERA_TYPE)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise ValueError('Could not open camera')

    def process_frame(self, frame):
        """
        Process a BGR frame and return a HandResult.
        Converts BGR→RGB internally. Call this every frame.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.mp_hands.process(frame_rgb)

        if result.multi_hand_landmarks:
            # Convert to list-of-list format matching the old Tasks API
            hand_landmarks = [list(h.landmark) for h in result.multi_hand_landmarks]
            hand_world_landmarks = []
            if result.multi_hand_world_landmarks:
                hand_world_landmarks = [list(h.landmark) for h in result.multi_hand_world_landmarks]

            # Convert handedness to match old format: list of [obj with .category_name]
            handedness = []
            if result.multi_handedness:
                for h in result.multi_handedness:
                    handedness.append(h.classification)

            self.latest_result = HandResult(hand_landmarks, hand_world_landmarks, handedness)
        else:
            self.latest_result = None

        return self.latest_result

    def draw_landmarks(self, image, detection_result):
        FONT_SIZE = 1
        FONT_THICKNESS = 1
        HANDEDNESS_TEXT_COLOR = (88, 205, 54)
        MARGIN = 10

        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                # Convert landmarks to proto format
                hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                hand_landmarks_proto.landmark.extend(
                    [
                        landmark_pb2.NormalizedLandmark(
                            x=landmark.x, y=landmark.y, z=landmark.z
                        )
                        for landmark in hand_landmarks
                    ]
                )

                # Draw landmarks
                self.mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks_proto,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                    mp.solutions.drawing_styles.get_default_hand_connections_style(),
                )

                # Draw handedness label
                if detection_result.handedness:
                    height, width, _ = image.shape
                    x_coordinates = [landmark.x for landmark in hand_landmarks]
                    y_coordinates = [landmark.y for landmark in hand_landmarks]
                    text_x = int(min(x_coordinates) * width)
                    text_y = int(min(y_coordinates) * height) - MARGIN

                    pose = self.get_grasp_pose(detection_result)

                    detected = detection_result.handedness[idx][0].label
                    # MediaPipe handedness is inverted when the frame is mirrored
                    if MIRRORED_CAMERA:
                        handedness = 'Left' if detected == 'Right' else 'Right'
                    else:
                        handedness = detected
                    cv2.putText(
                        image,
                        f'{pose, handedness}',
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_DUPLEX,
                        FONT_SIZE,
                        HANDEDNESS_TEXT_COLOR,
                        FONT_THICKNESS,
                        cv2.LINE_AA,
                    )
        return image

    def calculate_distance(self, point1, point2):
        return (
            (point1.x - point2.x) ** 2
            + (point1.y - point2.y) ** 2
            + (point1.z - point2.z) ** 2
        ) ** 0.5

    def print_grasp_pose(self, detection_result):
        """Kept for API compatibility. Use get_grasp_pose instead."""
        return self.get_grasp_pose(detection_result)

    def get_grasp_pose(self, detection_result):
        """Return the grasp pose string without printing."""
        if detection_result.hand_world_landmarks:
            for hand_landmarks in detection_result.hand_world_landmarks:
                hand_openness = self.calculate_hand_openness_world(hand_landmarks)
                if hand_openness < 45:
                    return 'Fist'
                elif hand_openness < 70:
                    return 'Pinch'
                elif hand_openness < 90:
                    return 'Gripper'
                else:
                    return 'Open hand'
        return None

    def calculate_hand_openness_world(self, hand_world_landmarks):
        # Calculate the geometric center of the hand
        center_x = sum(landmark.x for landmark in hand_world_landmarks) / len(
            hand_world_landmarks
        )
        center_y = sum(landmark.y for landmark in hand_world_landmarks) / len(
            hand_world_landmarks
        )
        center_z = sum(landmark.z for landmark in hand_world_landmarks) / len(
            hand_world_landmarks
        )
        center = landmark_pb2.Landmark(x=center_x, y=center_y, z=center_z)

        # Calculate the distance between the geometric center and each fingertip in world coordinates
        fingertip_indices = [4, 8, 12, 16, 20]
        fingertip_landmarks = [hand_world_landmarks[idx] for idx in fingertip_indices]
        distances = [
            self.calculate_distance(center, fingertip)
            for fingertip in fingertip_landmarks
        ]

        # Calculate the hand openness
        hand_openness = sum(distances) / len(distances)
        percentage_openness = min(1.0, hand_openness / 0.07) * 100  # 0.07 HYP
        return percentage_openness

    def track_hands(self):
        """Standalone hand tracking loop for testing."""
        while self.cap.isOpened():
            ret, frame = self.cap.read()

            if MIRRORED_CAMERA:
                frame = cv2.flip(frame, 1)
            if not ret:
                break

            result = self.process_frame(frame)

            if result:
                frame = self.draw_landmarks(frame, result)

            cv2.imshow('Hand Tracking', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    evaluator = GraspPoseEvaluator()
    evaluator.start_camera()
    evaluator.track_hands()
