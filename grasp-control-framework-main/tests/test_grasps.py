import numpy as np

from grasps import GraspLibrary, interpolate, CURVES
from hand import POSE_CHANNELS


def test_load_builtin_grasps():
    lib = GraspLibrary()
    names = lib.names()
    assert "pinch" in names
    assert "cylindrical" in names


def test_every_grasp_has_all_channels():
    lib = GraspLibrary()
    for name in lib.names():
        g = lib.get(name)
        for ch in POSE_CHANNELS:
            assert ch in g.pose


def test_unknown_grasp_raises():
    lib = GraspLibrary()
    try:
        lib.get("does_not_exist")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_interpolation_endpoints():
    start = np.array([0.0, 0.0])
    end = np.array([100.0, 50.0])
    poses = list(interpolate(start, end, steps=10, curve="linear"))
    assert len(poses) == 10
    np.testing.assert_allclose(poses[-1], end)


def test_all_curves_reach_target():
    start = np.zeros(7)
    end = np.array([140, 180, 180, 120, 175, 135, 90], dtype=np.float32)
    for name in CURVES:
        poses = list(interpolate(start, end, steps=20, curve=name))
        np.testing.assert_allclose(poses[-1], end, atol=1e-4)


def test_min_jerk_smooth_at_start():
    start = np.array([0.0])
    end = np.array([100.0])
    poses = list(interpolate(start, end, steps=100, curve="min_jerk"))
    assert poses[5][0] < 50 * 0.1
