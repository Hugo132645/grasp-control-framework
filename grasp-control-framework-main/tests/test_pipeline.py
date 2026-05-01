from grasps import Grasp
from pipeline import pre_grasp_pose
from hand import POSE_CHANNELS


def _grasp(opening_cm=6.5, finger_close=130.0):
    pose = {ch: finger_close for ch in ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")}
    pose["WRIST_ROLL"] = 135.0
    pose["WRIST_PITCH"] = 90.0
    return Grasp("test", pose, meta={"opening_width_cm": opening_cm})


def test_no_object_keeps_grasp_aperture():
    g = _grasp(opening_cm=6.5)
    p = pre_grasp_pose(g, object_width_cm=0.0)
    assert abs(p["THUMB"] - 130.0) < 1e-6


def test_wide_object_opens_more_than_narrow():
    g = _grasp(opening_cm=4.0)
    narrow = pre_grasp_pose(g, object_width_cm=2.0)
    wide = pre_grasp_pose(g, object_width_cm=8.0)
    assert wide["THUMB"] < narrow["THUMB"]


def test_retry_extra_widens_aperture():
    g = _grasp(opening_cm=4.0)
    base = pre_grasp_pose(g, object_width_cm=4.0)
    wider = pre_grasp_pose(g, object_width_cm=4.0, retry_extra_cm=2.0)
    assert wider["THUMB"] <= base["THUMB"]


def test_wrist_passes_through_and_all_channels_present():
    g = _grasp()
    p = pre_grasp_pose(g, object_width_cm=4.0)
    assert p["WRIST_ROLL"] == 135.0
    assert p["WRIST_PITCH"] == 90.0
    for ch in POSE_CHANNELS:
        assert ch in p
