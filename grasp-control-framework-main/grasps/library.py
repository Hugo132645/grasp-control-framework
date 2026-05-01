import time
from pathlib import Path

import numpy as np
import yaml

from hand import POSE_CHANNELS, WRIST_NEUTRAL, WRIST_PITCH_NEUTRAL, SERVO_MAX

POSES_DIR = Path(__file__).parent / "poses"
FINGER_CHANNELS = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")


class Grasp:
    def __init__(self, name, pose, meta=None):
        self.name = name
        self.pose = pose
        self.meta = meta or {}

    def as_list(self):
        return [self.pose[ch] for ch in POSE_CHANNELS]


class GraspLibrary:
    def __init__(self, poses_dir=POSES_DIR):
        self.poses_dir = Path(poses_dir)
        self._grasps = {}
        self._load_all()

    def _load_all(self):
        if not self.poses_dir.exists():
            print(f"GraspLibrary {self.poses_dir} missing")
            return
        for path in self.poses_dir.glob("*.yaml"):
            with open(path) as f:
                data = yaml.safe_load(f)
            self._validate(data, path)
            self._grasps[data["name"]] = Grasp(
                name=data["name"],
                pose=data["pose"],
                meta=data.get("meta", {}),
            )

    def _validate(self, data, path):
        if "name" not in data or "pose" not in data:
            raise ValueError(f"{path} missing name or pose")
        missing = [ch for ch in POSE_CHANNELS if ch not in data["pose"]]
        if missing:
            raise ValueError(f"{path} pose missing channels {missing}")

    def get(self, name):
        if name not in self._grasps:
            raise KeyError(f"unknown grasp {name}, have {list(self._grasps)}")
        return self._grasps[name]

    def names(self):
        return sorted(self._grasps.keys())


def _linear(start, end, t):
    return start + (end - start) * t


def _cosine(start, end, t):
    s = 0.5 * (1 - np.cos(np.pi * t))
    return start + (end - start) * s


def _min_jerk(start, end, t):
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    return start + (end - start) * s


# min jerk is the default, zero velocity and acceleration at both endpoints,
# the kindest curve for cheap servos
CURVES = {"linear": _linear, "cosine": _cosine, "min_jerk": _min_jerk}


def interpolate(start, end, steps, curve="min_jerk"):
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    fn = CURVES[curve]
    for i in range(1, steps + 1):
        t = i / steps
        yield fn(start, end, t)


class GraspExecutor:
    def __init__(self, controller, library, rate_hz=50.0):
        self.controller = controller
        self.library = library
        self.rate_hz = rate_hz

    def execute_grasp(self, name, duration_s=1.0, curve="min_jerk", tighten_factor=0.0):
        grasp = self.library.get(name)
        target = np.array(grasp.as_list(), dtype=np.float32)
        if tighten_factor > 0.0:
            target = self._tighten(target, tighten_factor)
        start = self._current_pose_or_neutral()

        steps = max(1, int(duration_s * self.rate_hz))
        dt = duration_s / steps
        for pose in interpolate(start, target, steps, curve=curve):
            self.controller.send_pose(pose.tolist())
            time.sleep(dt)

    @staticmethod
    def _tighten(target, factor):
        # bias each finger toward fully closed by a fraction of the remaining range
        # used by retry tighter when a soft grasp slipped, wrist channels untouched
        factor = float(np.clip(factor, 0.0, 0.95))
        out = target.copy()
        for i, ch in enumerate(POSE_CHANNELS):
            if ch in FINGER_CHANNELS:
                out[i] = target[i] + (SERVO_MAX - target[i]) * factor
        return out

    def _current_pose_or_neutral(self):
        last = self.controller.last_pose
        if last is not None:
            return np.array(last, dtype=np.float32)
        neutral = [0.0, 0.0, 0.0, 0.0, 0.0, WRIST_NEUTRAL, WRIST_PITCH_NEUTRAL]
        return np.array(neutral, dtype=np.float32)
