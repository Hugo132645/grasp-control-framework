import time
import numpy as np

try:
    import serial
    from serial import SerialException
except ImportError:
    serial = None

    class SerialException(Exception):
        pass


FINGER_NAMES = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
POSE_CHANNELS = FINGER_NAMES + ["WRIST_ROLL", "WRIST_PITCH"]

SERVO_MIN = 0.0
SERVO_MAX = 180.0

SERVO_RANGES = {
    "THUMB":  (0.0, 140.0),
    "INDEX":  (0.0, 180.0),
    "MIDDLE": (0.0, 180.0),
    "RING":   (0.0, 120.0),
    "PINKY":  (0.0, 175.0),
}

# wrist degrees of freedom imposed by hardware
# roll, twist like a screw, symmetric
# pitch, palm forward and back, asymmetric, less travel backward
# yaw, lateral tilt, NOT supported, the operator must rotate the whole forearm
WRIST_NEUTRAL = 135.0
WRIST_LEFT = 180.0
WRIST_RIGHT = 0.0

WRIST_PITCH_NEUTRAL = 90.0
WRIST_PITCH_FORWARD_MIN = 30.0
WRIST_PITCH_BACKWARD_MAX = 120.0

FRAME_START = "<"
FRAME_END = ">"
DEFAULT_BAUD = 115200


class HandController:
    def __init__(self, port="COM5", baud=DEFAULT_BAUD, dry_run=False):
        self.port = port
        self.baud = baud
        self.dry_run = dry_run
        self.ser = None
        self._last_pose = None
        self._connect()

    def _connect(self):
        if self.dry_run:
            print("HandController dry run, no serial")
            return
        if serial is None:
            print("HandController pyserial not installed")
            return
        try:
            self.ser = serial.Serial(self.port, baudrate=self.baud, timeout=0.01)
            time.sleep(2.0)  # wait for microcontroller reset
            print(f"HandController connected to {self.port}")
        except SerialException as e:
            print(f"HandController could not open {self.port}, {e}")
            self.ser = None

    def send_pose(self, pose):
        if isinstance(pose, dict):
            vals = [pose[ch] for ch in POSE_CHANNELS]
        else:
            vals = list(pose)
        if len(vals) != len(POSE_CHANNELS):
            raise ValueError(f"expected {len(POSE_CHANNELS)} channels, got {len(vals)}")
        vals = [self._clamp(ch, v) for ch, v in zip(POSE_CHANNELS, vals)]
        frame = FRAME_START + ",".join(str(int(v)) for v in vals) + FRAME_END + "\n"
        self._last_pose = vals

        if self.ser is not None:
            try:
                self.ser.write(frame.encode("ascii"))
            except Exception as e:
                print("HandController send error", e)
        elif self.dry_run:
            print("DRY", frame.strip())

    @staticmethod
    def _clamp(channel, value):
        if channel == "WRIST_PITCH":
            return float(np.clip(value, WRIST_PITCH_FORWARD_MIN, WRIST_PITCH_BACKWARD_MAX))
        return float(np.clip(value, SERVO_MIN, SERVO_MAX))

    @property
    def last_pose(self):
        return list(self._last_pose) if self._last_pose is not None else None

    def close(self):
        if self.ser is not None:
            self.ser.close()
            self.ser = None
