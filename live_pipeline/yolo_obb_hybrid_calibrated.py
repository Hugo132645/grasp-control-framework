"""
Simple hybrid hand controller.

It does 3 things:
1. follows my real hand when MediaPipe can see it
2. guesses a grasp when my fingers are hidden
3. sends 7 servo values to the old Arduino script

Keys:
o = save open hand
f = save closed fist
w = save calibration
p = open robot hand
c = close / use grasp guess
a = toggle auto close
r = reset calibration
q = quit
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    import serial
except ImportError:
    serial = None


# Change these if your Arduino max values are different.
SERVO_LIMITS = {
    "thumb": 100,
    "index": 110,
    "middle": 90,
    "ring": 110,
    "pinky": 100,
    "wrist_roll": 180,
    "wrist_pitch": 180,
}

OPEN_POSE = {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist_roll": 135, "wrist_pitch": 90}
PINCH_POSE = {"thumb": 85, "index": 100, "middle": 30, "ring": 10, "pinky": 10, "wrist_roll": 135, "wrist_pitch": 90}
TRIPOD_POSE = {"thumb": 90, "index": 100, "middle": 80, "ring": 20, "pinky": 20, "wrist_roll": 135, "wrist_pitch": 90}
POWER_POSE = {"thumb": 100, "index": 110, "middle": 90, "ring": 110, "pinky": 100, "wrist_roll": 135, "wrist_pitch": 90}
HOOK_POSE = {"thumb": 15, "index": 105, "middle": 90, "ring": 105, "pinky": 95, "wrist_roll": 135, "wrist_pitch": 90}

FINGER_KEYS = ["thumb", "index", "middle", "ring", "pinky", "wrist_roll", "wrist_pitch"]

CALIB_FILE = "hybrid_hand_calib.json"
FINGERS_ONLY = ["thumb", "index", "middle", "ring", "pinky"]


class HandCalib:
    def __init__(self, path=CALIB_FILE):
        self.path = path
        self.open_pose = None
        self.fist_pose = None
        self.load()

    def ready(self):
        return self.open_pose is not None and self.fist_pose is not None

    def load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.open_pose = data.get("open")
            self.fist_pose = data.get("fist")
            print("Loaded hand calibration")
        except Exception as e:
            print("Could not load calibration:", e)

    def save(self):
        if not self.ready():
            print("Need open and fist first")
            return False
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"open": self.open_pose, "fist": self.fist_pose}, f, indent=2)
        print("Saved hand calibration")
        return True

    def reset(self):
        self.open_pose = None
        self.fist_pose = None
        if os.path.exists(self.path):
            os.remove(self.path)
        print("Calibration reset")

    def map_pose(self, raw_pose):
        # If not calibrated yet, just use the raw values.
        if not self.ready():
            return normalize_pose(raw_pose)

        out = raw_pose.copy()
        for k in FINGERS_ONLY:
            a = float(self.open_pose[k])
            b = float(self.fist_pose[k])
            x = float(raw_pose[k])

            if abs(b - a) < 1e-6:
                t = 0.0
            else:
                t = (x - a) / (b - a)

            t = float(np.clip(t, 0.0, 1.0))
            out[k] = int(round(t * SERVO_LIMITS[k]))

        return normalize_pose(out)



@dataclass
class ObjectDetection:
    xyxy: Tuple[int, int, int, int]
    class_name: str
    confidence: float
    center: Tuple[int, int]


@dataclass
class GraspDetection:
    points: np.ndarray
    center: Tuple[int, int]
    angle_deg: float
    width_px: float
    height_px: float
    confidence: float


@dataclass
class HandState:
    detected: bool
    palm_center: Optional[Tuple[int, int]]
    hand_bbox: Optional[Tuple[int, int, int, int]]
    pinch_distance: float
    closed_score: float


class SmoothServoCommand:
    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self.prev = None

    def __call__(self, target: dict) -> dict:
        if self.prev is None:
            self.prev = {k: float(target[k]) for k in FINGER_KEYS}
            return {k: int(round(self.prev[k])) for k in FINGER_KEYS}

        out = {}
        for k in FINGER_KEYS:
            value = self.alpha * float(target[k]) + (1.0 - self.alpha) * self.prev[k]
            self.prev[k] = value
            out[k] = int(round(value))
        return out


def clamp_servo(v: int, key: Optional[str] = None) -> int:
    hi = SERVO_LIMITS.get(key, 180) if key is not None else 180
    return int(max(0, min(hi, v)))


def normalize_pose(pose: dict) -> dict:
    out = {}
    for k in FINGER_KEYS:
        out[k] = clamp_servo(int(round(float(pose.get(k, OPEN_POSE[k])))), k)
    return out


def pose_to_serial_string(pose: dict) -> str:
    pose = normalize_pose(pose)
    vals = [pose[k] for k in FINGER_KEYS]
    return "<{},{},{},{},{},{},{}>\n".format(*vals)


class ArduinoHand:
    def __init__(self, port: str, baud: int, dry_run: bool = False):
        self.dry_run = dry_run
        self.ser = None
        self.last_send = 0.0

        if dry_run:
            print("[DRY RUN] Serial disabled.")
            return

        if serial is None:
            print("[WARN] pyserial not installed. Running dry.")
            self.dry_run = True
            return

        try:
            self.ser = serial.Serial(port, baudrate=baud, timeout=0.02)
            time.sleep(2.0)
            print(f"[SERIAL] Connected to {port} at {baud}")
        except Exception as e:
            print(f"[WARN] Could not open serial port {port}: {e}")
            print("[WARN] Running dry.")
            self.dry_run = True

    def send_pose(self, pose: dict, min_interval: float = 0.035):
        now = time.time()
        if now - self.last_send < min_interval:
            return

        msg = pose_to_serial_string(pose)
        self.last_send = now

        if self.dry_run or self.ser is None:
            print("[SERVO]", msg.strip())
            return

        try:
            self.ser.write(msg.encode("ascii"))
        except Exception as e:
            print("[SERIAL ERROR]", e)

    def unlock_previous_arduino(self):
# old Arduino needs this before moving
        if self.dry_run or self.ser is None:
            print("[SERVO] <CALIB_DONE>")
            return
        try:
            self.ser.write(b"<CALIB_DONE>\n")
            time.sleep(0.05)
            print("[SERIAL] Sent <CALIB_DONE> unlock message")
        except Exception as e:
            print("[SERIAL ERROR]", e)

    def close(self):
        if self.ser is not None:
            self.ser.close()


def load_models(object_model_path: str, grasp_model_path: str):
    if YOLO is None:
        raise ImportError("ultralytics is not installed. Run: pip install ultralytics")
    return YOLO(object_model_path), YOLO(grasp_model_path)


def detect_objects(model, frame, conf: float, device: str, imgsz: int) -> List[ObjectDetection]:
    results = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)
    output = []

    if not results:
        return output

    r = results[0]
    names = r.names

    if r.boxes is None:
        return output

    for box in r.boxes:
        xyxy = box.xyxy[0].detach().cpu().numpy().astype(int)
        cls_id = int(box.cls[0].item()) if box.cls is not None else -1
        score = float(box.conf[0].item()) if box.conf is not None else 0.0

        x1, y1, x2, y2 = xyxy.tolist()
        class_name = names.get(cls_id, str(cls_id))
        center = ((x1 + x2) // 2, (y1 + y2) // 2)

        output.append(ObjectDetection((x1, y1, x2, y2), class_name, score, center))

    return output


def detect_grasps_obb(model, frame, conf: float, device: str, imgsz: int, top_k: int) -> List[GraspDetection]:
    results = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)
    output = []

    if not results:
        return output

    r = results[0]

    if getattr(r, "obb", None) is None:
        return output

    obb = r.obb
    if obb is None or obb.xyxyxyxy is None:
        return output

    pts_all = obb.xyxyxyxy.detach().cpu().numpy()
    confs = obb.conf.detach().cpu().numpy() if obb.conf is not None else np.ones(len(pts_all))

    for pts, score in zip(pts_all, confs):
        pts = pts.reshape(4, 2).astype(np.float32)
        center = tuple(np.mean(pts, axis=0).astype(int).tolist())

        side01 = np.linalg.norm(pts[1] - pts[0])
        side12 = np.linalg.norm(pts[2] - pts[1])
        width_px = float(max(side01, side12))
        height_px = float(min(side01, side12))

        if side01 >= side12:
            vec = pts[1] - pts[0]
        else:
            vec = pts[2] - pts[1]

        angle_deg = math.degrees(math.atan2(float(vec[1]), float(vec[0])))

        output.append(
            GraspDetection(
                points=pts,
                center=center,
                angle_deg=angle_deg,
                width_px=width_px,
                height_px=height_px,
                confidence=float(score),
            )
        )

    output.sort(key=lambda g: g.confidence, reverse=True)
    return output[:top_k]


def choose_best_object(objects: List[ObjectDetection], allowed_classes: Optional[List[str]] = None) -> Optional[ObjectDetection]:
    if not objects:
        return None

    if allowed_classes:
        allowed = [x.lower().strip() for x in allowed_classes]
        filtered = [o for o in objects if any(a in o.class_name.lower() for a in allowed)]
        if filtered:
            objects = filtered

    return max(objects, key=lambda o: o.confidence)


def choose_best_grasp_for_object(grasps: List[GraspDetection], obj: Optional[ObjectDetection]) -> Optional[GraspDetection]:
    if not grasps:
        return None

    if obj is None:
        return grasps[0]

    x1, y1, x2, y2 = obj.xyxy
    candidates = []

    for g in grasps:
        cx, cy = g.center
        inside = (x1 <= cx <= x2 and y1 <= cy <= y2)
        dist = math.sqrt((cx - obj.center[0]) ** 2 + (cy - obj.center[1]) ** 2)
        norm = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) + 1e-6
        center_score = 1.0 - min(1.0, dist / norm)
        score = g.confidence + 0.35 * center_score + (0.25 if inside else 0.0)
        candidates.append((score, g))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def init_mediapipe_hands():
    if mp is None:
        raise ImportError("mediapipe is not installed.")
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        model_complexity=1,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )



# hand angle stuff

def _np2(lm, w: int, h: int) -> np.ndarray:
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def _angle_3pt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
# angle at the middle point
    ba = a - b
    bc = c - b
    nba = np.linalg.norm(ba)
    nbc = np.linalg.norm(bc)
    if nba < 1e-6 or nbc < 1e-6:
        return 180.0
    cosv = float(np.clip(np.dot(ba, bc) / (nba * nbc), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def _finger_curl_from_landmarks(pts: np.ndarray, ids: Tuple[int, int, int, int]) -> float:
# 0 open, 1 closed
    mcp, pip, dip, tip = ids
    pip_angle = _angle_3pt(pts[mcp], pts[pip], pts[dip])
    dip_angle = _angle_3pt(pts[pip], pts[dip], pts[tip])

    # straight ~= 180; curled often 60-120. Convert bend to 0..1.
    joint_curl = np.clip(((180.0 - pip_angle) + 0.7 * (180.0 - dip_angle)) / 150.0, 0.0, 1.0)

    palm_center = np.mean(pts[[0, 5, 9, 13, 17]], axis=0)
    palm_width = np.linalg.norm(pts[5] - pts[17]) + 1e-6
    tip_dist = np.linalg.norm(pts[tip] - palm_center) / palm_width

    # tip close to palm => closed. This catches occluded-looking curls better.
    dist_curl = np.clip((1.65 - tip_dist) / 1.10, 0.0, 1.0)

    return float(np.clip(0.65 * joint_curl + 0.35 * dist_curl, 0.0, 1.0))


def mediapipe_pose_estimate(mp_result, frame_w: int, frame_h: int, calib: HandCalib, wrist_neutral: int = 135) -> Tuple[dict, float, dict]:
    # Reads your real hand.
    # raw_pose is before calibration.
    # pose is after calibration.
    if mp_result is None or mp_result.multi_hand_landmarks is None:
        return OPEN_POSE.copy(), 0.0, OPEN_POSE.copy()

    lms = mp_result.multi_hand_landmarks[0].landmark
    pts = np.array([_np2(lm, frame_w, frame_h) for lm in lms], dtype=np.float32)

    hand_w = np.max(pts[:, 0]) - np.min(pts[:, 0])
    hand_h = np.max(pts[:, 1]) - np.min(pts[:, 1])
    hand_size = max(hand_w, hand_h)
    size_conf = float(np.clip((hand_size - 70.0) / 170.0, 0.0, 1.0))

    # Four fingers: joint curl + tip-to-palm distance.
    curls = {
        "index": _finger_curl_from_landmarks(pts, (5, 6, 7, 8)),
        "middle": _finger_curl_from_landmarks(pts, (9, 10, 11, 12)),
        "ring": _finger_curl_from_landmarks(pts, (13, 14, 15, 16)),
        "pinky": _finger_curl_from_landmarks(pts, (17, 18, 19, 20)),
    }

    # Thumb is different: use thumb tip distance to index/middle + thumb joint angle.
    palm_width = np.linalg.norm(pts[5] - pts[17]) + 1e-6
    thumb_index = np.linalg.norm(pts[4] - pts[8]) / palm_width
    thumb_middle = np.linalg.norm(pts[4] - pts[12]) / palm_width
    thumb_joint = _angle_3pt(pts[2], pts[3], pts[4])
    thumb_joint_curl = np.clip((170.0 - thumb_joint) / 95.0, 0.0, 1.0)
    thumb_dist_curl = np.clip((1.15 - min(thumb_index, thumb_middle)) / 0.85, 0.0, 1.0)
    curls["thumb"] = float(np.clip(0.45 * thumb_joint_curl + 0.55 * thumb_dist_curl, 0.0, 1.0))

    raw_pose = OPEN_POSE.copy()
    for finger in ["thumb", "index", "middle", "ring", "pinky"]:
        raw_pose[finger] = int(round(curls[finger] * SERVO_LIMITS[finger]))

    pose = raw_pose.copy()

    # Simple wrist roll from index MCP -> pinky MCP line.
    dx, dy = pts[17] - pts[5]
    roll = math.degrees(math.atan2(float(dy), float(dx)))
    pose["wrist_roll"] = int(np.clip(wrist_neutral + roll * 0.45, 0, 180))
    pose["wrist_pitch"] = 90
    raw_pose["wrist_roll"] = pose["wrist_roll"]
    raw_pose["wrist_pitch"] = pose["wrist_pitch"]

    pose = calib.map_pose(raw_pose)

    # Confidence becomes lower when the palm landmarks collapse or hand is small.
    landmark_spread_ok = 1.0 if palm_width > 25 else 0.3
    return normalize_pose(pose), float(np.clip(size_conf * landmark_spread_ok, 0.0, 1.0)), normalize_pose(raw_pose)


def blend_pose(a: dict, b: dict, b_weight: float) -> dict:
# mix two poses
    b_weight = float(np.clip(b_weight, 0.0, 1.0))
    out = {}
    for k in FINGER_KEYS:
        out[k] = int(round((1.0 - b_weight) * float(a[k]) + b_weight * float(b[k])))
    return normalize_pose(out)


def inferred_grasp_pose(obj: Optional[ObjectDetection], grasp: Optional[GraspDetection], hand: HandState) -> Tuple[dict, str]:
# guess the hand pose when tracking is bad
    if obj is None:
        return OPEN_POSE.copy(), "open/no-object"

    grasp_type = object_grasp_type(obj.class_name, grasp)
    pose = command_for_grasp_type(grasp_type)

    # Scale closure by object/grasp width: smaller objects need less full-hand closure.
    if grasp is not None:
        if grasp.width_px < 65:
            scale = 0.78
        elif grasp.width_px < 120:
            scale = 0.90
        else:
            scale = 1.00
        for k in ["thumb", "index", "middle", "ring", "pinky"]:
            pose[k] = int(round(pose[k] * scale))
        pose["wrist_roll"] = int(np.clip(135 + grasp.angle_deg * 0.45, 0, 180))

    # If the user's hand visibly closes near the object, tighten the inferred command.
    if hand.detected:
        tighten = int(round(12 * hand.closed_score))
        for k in ["thumb", "index", "middle", "ring", "pinky"]:
            pose[k] = clamp_servo(pose[k] + tighten, k)

    return normalize_pose(pose), grasp_type

def get_hand_state(mp_result, frame_w: int, frame_h: int) -> HandState:
    if mp_result is None or mp_result.multi_hand_landmarks is None:
        return HandState(False, None, None, 999.0, 0.0)

    lms = mp_result.multi_hand_landmarks[0].landmark
    pts = np.array([(lm.x * frame_w, lm.y * frame_h) for lm in lms], dtype=np.float32)

    x1, y1 = np.min(pts, axis=0).astype(int)
    x2, y2 = np.max(pts, axis=0).astype(int)

    palm_ids = [0, 5, 9, 13, 17]
    palm_center = np.mean(pts[palm_ids], axis=0).astype(int)
    palm_center = (int(palm_center[0]), int(palm_center[1]))

    thumb_tip = pts[4]
    index_tip = pts[8]
    index_mcp = pts[5]
    pinky_mcp = pts[17]

    palm_width = np.linalg.norm(index_mcp - pinky_mcp) + 1e-6
    pinch_distance = float(np.linalg.norm(thumb_tip - index_tip) / palm_width)

    wrist = pts[0]
    tips = pts[[8, 12, 16, 20]]
    mcp = pts[[5, 9, 13, 17]]
    tip_to_wrist = np.mean(np.linalg.norm(tips - wrist, axis=1))
    mcp_to_wrist = np.mean(np.linalg.norm(mcp - wrist, axis=1)) + 1e-6
    closed_score = 1.0 - min(1.0, (tip_to_wrist / (mcp_to_wrist * 2.2)))
    closed_score = max(0.0, min(1.0, closed_score))

    return HandState(
        detected=True,
        palm_center=palm_center,
        hand_bbox=(x1, y1, x2, y2),
        pinch_distance=pinch_distance,
        closed_score=closed_score,
    )


def bbox_contains_point(bbox: Tuple[int, int, int, int], pt: Tuple[int, int], margin: int = 25) -> bool:
    x1, y1, x2, y2 = bbox
    x, y = pt
    return (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin)


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter + 1e-6)


def object_grasp_type(obj_name: str, grasp: Optional[GraspDetection]) -> str:
    name = (obj_name or "").lower()
    if "bottle" in name or "cup" in name or "mug" in name:
        return "power"
    if "phone" in name or "remote" in name or "spoon" in name or "fork" in name or "knife" in name:
        return "pinch"
    if "apple" in name or "orange" in name or "ball" in name:
        return "power"
    if "book" in name or "box" in name:
        return "hook"
    if grasp and grasp.width_px < 90:
        return "pinch"
    return "power"


def command_for_grasp_type(grasp_type: str) -> dict:
    if grasp_type == "pinch":
        return PINCH_POSE.copy()
    if grasp_type == "tripod":
        return TRIPOD_POSE.copy()
    if grasp_type == "hook":
        return HOOK_POSE.copy()
    return POWER_POSE.copy()


def tighten_pose(pose: dict, amount: int = 6) -> dict:
    out = pose.copy()
    for k in ["thumb", "index", "middle", "ring", "pinky"]:
        out[k] = clamp_servo(out[k] + amount, k)
    return out


class GraspStateMachine:
    def __init__(self):
        self.state = "SEARCH"
        self.grip_pose = OPEN_POSE.copy()
        self.last_obj_center = None
        self.grasp_start_time = None
        self.slip_counter = 0

    def update(self, obj: Optional[ObjectDetection], grasp: Optional[GraspDetection], hand: HandState, auto_close: bool):
        if obj is None or grasp is None:
            self.state = "SEARCH"
            self.grip_pose = OPEN_POSE.copy()
            self.last_obj_center = None
            self.slip_counter = 0
            return self.state, self.grip_pose, "No object/grasp target."

        grasp_type = object_grasp_type(obj.class_name, grasp)
        target_pose = command_for_grasp_type(grasp_type)

        hand_near_object = False
        hand_overlaps_object = False

        if hand.detected and hand.palm_center is not None and hand.hand_bbox is not None:
            hand_near_object = bbox_contains_point(obj.xyxy, hand.palm_center, margin=60)
            hand_overlaps_object = bbox_iou(hand.hand_bbox, obj.xyxy) > 0.05

        object_motion_down = False
        if self.last_obj_center is not None:
            dy = obj.center[1] - self.last_obj_center[1]
            object_motion_down = dy > 8
        self.last_obj_center = obj.center

        visually_grabbed = hand.detected and (hand_near_object or hand_overlaps_object) and hand.closed_score > 0.25

        if self.state == "SEARCH":
            self.grip_pose = OPEN_POSE.copy()
            if hand_near_object or auto_close:
                self.state = "PREGRASP"
            return self.state, self.grip_pose, f"Target {obj.class_name}; recommended {grasp_type}."

        if self.state == "PREGRASP":
            self.grip_pose = OPEN_POSE.copy()
            self.grip_pose["wrist_roll"] = int(np.clip(90 + grasp.angle_deg * 0.5, 20, 160))
            if auto_close or hand_near_object or hand_overlaps_object:
                self.state = "CLOSING"
            return self.state, self.grip_pose, "Pregrasp: aligning wrist/open hand."

        if self.state == "CLOSING":
            self.grip_pose = target_pose.copy()
            self.grip_pose["wrist_roll"] = int(np.clip(90 + grasp.angle_deg * 0.5, 20, 160))
            self.grasp_start_time = self.grasp_start_time or time.time()

            if visually_grabbed or (time.time() - self.grasp_start_time > 0.8):
                self.state = "HOLDING"
                self.slip_counter = 0

            return self.state, self.grip_pose, "Closing grip."

        if self.state == "HOLDING":
            slipping = False
            if object_motion_down:
                slipping = True
            if hand.detected and hand.hand_bbox is not None:
                if not bbox_contains_point(hand.hand_bbox, obj.center, margin=35):
                    slipping = True

            if slipping:
                self.slip_counter += 1
            else:
                self.slip_counter = max(0, self.slip_counter - 1)

            if self.slip_counter >= 2:
                self.state = "ADJUSTING"
                self.grip_pose = tighten_pose(self.grip_pose, amount=8)
                return self.state, self.grip_pose, "Slip/fall detected: tightening grip."

            return self.state, self.grip_pose, "Holding object."

        if self.state == "ADJUSTING":
            self.grip_pose = tighten_pose(self.grip_pose, amount=4)
            if self.slip_counter <= 0:
                self.state = "HOLDING"
            else:
                self.slip_counter -= 1
            return self.state, self.grip_pose, "Adjusting grip pressure."

        return self.state, self.grip_pose, "Unknown state."


def draw_object(frame, obj: Optional[ObjectDetection]):
    if obj is None:
        return
    x1, y1, x2, y2 = obj.xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 220, 50), 2)
    cv2.circle(frame, obj.center, 5, (50, 220, 50), -1)
    cv2.putText(frame, f"{obj.class_name} {obj.confidence:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 220, 50), 2)


def draw_grasp(frame, grasp: Optional[GraspDetection]):
    if grasp is None:
        return
    pts = grasp.points.astype(int)
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 60, 255), thickness=2)
    cx, cy = grasp.center
    angle = math.radians(grasp.angle_deg)
    length = 60
    dx = int(math.cos(angle) * length)
    dy = int(math.sin(angle) * length)
    cv2.line(frame, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 0, 255), 3)
    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
    cv2.putText(frame, f"grasp {grasp.confidence:.2f}", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)


def draw_hand(frame, hand: HandState):
    if not hand.detected:
        return
    if hand.hand_bbox is not None:
        x1, y1, x2, y2 = hand.hand_bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
    if hand.palm_center is not None:
        cv2.circle(frame, hand.palm_center, 6, (255, 180, 0), -1)


def draw_panel(frame, state: str, pose: dict, msg: str, dry_run: bool, calib_ready: bool):
    x, y = 10, 10
    panel_w, panel_h = 610, 190
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    color = (0, 255, 0)
    if state in ("SEARCH", "PREGRASP"):
        color = (0, 200, 255)
    elif state in ("ADJUSTING",):
        color = (0, 0, 255)

    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), color, 2)
    lines = [
        f"YOLO-OBB Robotic Grasp Controller {'[DRY]' if dry_run else '[SERIAL]'}",
        f"State: {state}",
        f"Msg: {msg[:52]}",
        f"Servos: T {pose['thumb']} I {pose['index']} M {pose['middle']} R {pose['ring']} P {pose['pinky']}",
        f"Wrist: roll {pose['wrist_roll']} pitch {pose['wrist_pitch']}",
        f"Calib: {'READY' if calib_ready else 'NOT READY'}",
        "Keys: o=open calib | f=fist calib | w=save | p=open robot | c=close | q=quit",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x + 10, y + 24 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color if i == 0 else (245, 245, 245), 2 if i == 0 else 1)


def parse_args():
    p = argparse.ArgumentParser(description="YOLO-OBB grasp detection + robotic hand grip controller")
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--object-model", type=str, default="yolo11n.pt")
    p.add_argument("--grasp-model", type=str, default="yolo11n-obb.pt")
    p.add_argument("--device", type=str, default="0", help="0 for CUDA GPU, cpu for CPU")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--object-conf", type=float, default=0.35)
    p.add_argument("--grasp-conf", type=float, default=0.25)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--allowed-objects", type=str, default="", help="comma list, e.g. bottle,cup,phone")
    p.add_argument("--serial-port", type=str, default="COM4")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--auto-close", action="store_true", help="Automatically close when target is detected")
    p.add_argument("--hybrid-control", action="store_true", default=True, help="Mirror your hand when reliable; infer object grasp when landmarks are hidden/unreliable")
    p.add_argument("--yolo-only", action="store_true", help="Disable hand mirroring and use only object/grasp inferred poses")
    p.add_argument("--unlock-arduino", action="store_true", default=True, help="Send <CALIB_DONE> for compatibility with the previous hand_control.ino")
    p.add_argument("--send-every", type=int, default=2, help="Send servo command every N frames")
    p.add_argument("--mirror", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    allowed = [x.strip() for x in args.allowed_objects.split(",") if x.strip()] or None
    object_model, grasp_model = load_models(args.object_model, args.grasp_model)
    hands = init_mediapipe_hands()
    calib = HandCalib()
    arduino = ArduinoHand(args.serial_port, args.baud, dry_run=args.dry_run)
    if args.unlock_arduino:
        arduino.unlock_previous_arduino()
    smoother = SmoothServoCommand(alpha=0.30)
    sm = GraspStateMachine()

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print("Could not open camera", args.camera_index)
        return

    frame_idx = 0
    auto_close = bool(args.auto_close)
    manual_open = False

    print("Keys: o=open calibration, f=fist calibration, w=save, p=open robot, c=close, a=auto, r=reset calib, q=quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_result = hands.process(rgb)
            hand = get_hand_state(mp_result, w, h)

            objects = detect_objects(object_model, frame, args.object_conf, args.device, args.imgsz)
            obj = choose_best_object(objects, allowed_classes=allowed)

            grasps = detect_grasps_obb(grasp_model, frame, args.grasp_conf, args.device, args.imgsz, args.top_k)
            grasp = choose_best_grasp_for_object(grasps, obj)

            # Base YOLO/grasp state machine pose.
            state, yolo_pose, msg = sm.update(obj, grasp, hand, auto_close=auto_close)

            # Real-time MediaPipe mirroring pose.
            mp_pose, mp_conf, raw_mp_pose = mediapipe_pose_estimate(mp_result, w, h, calib)

            # Inferred grasp pose is used when fingers are hidden by the object,
            # or when the object/grasp system says closing should happen.
            guess_pose, grasp_type = inferred_grasp_pose(obj, grasp, hand)

            if args.yolo_only:
                pose = yolo_pose
                msg = msg + f" | yolo-only {grasp_type}"
            elif args.hybrid_control:
                # When MediaPipe landmarks are confident, mostly mirror the user's real hand.
                # When the hand overlaps the object or landmarks become weak, blend toward the
                # inferred object grasp so the robot still closes correctly.
                hand_object_overlap = (
                    hand.detected and obj is not None and hand.hand_bbox is not None
                    and (bbox_iou(hand.hand_bbox, obj.xyxy) > 0.05 or bbox_contains_point(obj.xyxy, hand.palm_center or obj.center, margin=60))
                )
                infer_weight = 1.0 - mp_conf
                if hand_object_overlap or state in ("CLOSING", "HOLDING", "ADJUSTING"):
                    infer_weight = max(infer_weight, 0.55)

                pose = blend_pose(mp_pose, guess_pose, infer_weight)
                state = "HYBRID_" + state
                msg = f"mirror conf={mp_conf:.2f}, infer={infer_weight:.2f}, grasp={grasp_type}"
            else:
                pose = mp_pose
                state = "MIRROR"
                msg = f"real-time hand mirror, conf={mp_conf:.2f}"

            if manual_open:
                pose = OPEN_POSE.copy()
                state = "MANUAL_OPEN"
                msg = "Manual open."

            smooth_pose = smoother(normalize_pose(pose))

            if frame_idx % max(1, args.send_every) == 0:
                arduino.send_pose(smooth_pose)

            draw_object(frame, obj)
            draw_grasp(frame, grasp)
            draw_hand(frame, hand)
            draw_panel(frame, state, smooth_pose, msg, arduino.dry_run, calib.ready())

            cv2.imshow("YOLO-OBB Robotic Grasp Controller", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            elif key == ord("a"):
                auto_close = not auto_close
                manual_open = False
                print("Auto close:", auto_close)
            elif key == ord("o"):
                if mp_conf > 0.15:
                    calib.open_pose = raw_mp_pose.copy()
                    print("Open hand saved")
                else:
                    print("Show your open hand clearly first")

            elif key == ord("f"):
                if mp_conf > 0.15:
                    calib.fist_pose = raw_mp_pose.copy()
                    print("Closed fist saved")
                else:
                    print("Show your closed fist clearly first")

            elif key == ord("w"):
                if calib.save():
                    arduino.unlock_previous_arduino()

            elif key == ord("r"):
                calib.reset()

            elif key == ord("p"):
                manual_open = True
                sm.state = "SEARCH"
                sm.grip_pose = OPEN_POSE.copy()
                arduino.send_pose(OPEN_POSE)
                print("Robot opened")

            elif key == ord("c"):
                manual_open = False
                auto_close = True
                print("Closing enabled")

            frame_idx += 1

    finally:
        cap.release()
        hands.close()
        arduino.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
