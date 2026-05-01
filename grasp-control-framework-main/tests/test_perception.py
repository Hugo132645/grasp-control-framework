import numpy as np

from perception import (
    Detection, MockDetector, ObjectToGraspMapper,
    pick_target, estimate_width_cm,
)


def _det(label, bbox, conf=0.9):
    return Detection(label, bbox, None, conf)


def test_mock_returns_canned_detections():
    m = MockDetector([_det("bottle", (0, 0, 10, 20))])
    out = m.detect(None)
    assert len(out) == 1 and out[0].label == "bottle"


def test_mock_empty_by_default():
    assert MockDetector().detect(None) == []


def test_mock_set_detections_replaces_queue():
    m = MockDetector()
    m.set_detections([_det("pen", (1, 2, 3, 4), 0.5)])
    assert m.detect(None)[0].label == "pen"


def test_object_mapping_known_objects():
    m = ObjectToGraspMapper()
    assert m.grasp_for("bottle") == "cylindrical"
    assert m.grasp_for("pen") == "tripod"
    assert m.grasp_for("key") == "lateral"


def test_object_mapping_unknown_falls_back_to_default():
    assert ObjectToGraspMapper().grasp_for("spaceship") == "power"


def test_pick_target_confidence():
    a = _det("a", (0, 0, 10, 10), 0.5)
    b = _det("b", (0, 0, 10, 10), 0.9)
    assert pick_target([a, b], "confidence") is b


def test_pick_target_largest():
    small = _det("a", (0, 0, 10, 10), 0.9)
    big = _det("b", (0, 0, 100, 100), 0.5)
    assert pick_target([small, big], "largest") is big


def test_pick_target_center():
    near = _det("a", (300, 200, 340, 280), 0.5)
    far = _det("b", (0, 0, 40, 40), 0.9)
    assert pick_target([near, far], "center", image_shape=(480, 640)) is near


def test_pick_target_label_match_and_fallback():
    bottle = _det("bottle", (0, 0, 10, 10), 0.5)
    cup = _det("cup", (0, 0, 10, 10), 0.9)
    assert pick_target([bottle, cup], "label", preferred_label="bottle") is bottle
    assert pick_target([bottle, cup], "label", preferred_label="missing") is cup


def test_pick_target_empty():
    assert pick_target([], "confidence") is None


def test_width_rgb_only():
    w = estimate_width_cm(_det("bottle", (100, 100, 200, 400)), px_per_cm=20.0)
    assert abs(w - 5.0) < 1e-6


def test_width_depth_path_metric_correct():
    depth = np.full((480, 640), 0.5, dtype=np.float32)
    intr = {"fx": 600.0}
    w = estimate_width_cm(_det("bottle", (100, 100, 200, 400)),
                          depth_frame=depth, intrinsics=intr)
    assert abs(w - 100 * 0.5 / 600 * 100.0) < 1e-3


def test_width_depth_falls_back_when_invalid():
    depth = np.zeros((480, 640), dtype=np.float32)
    intr = {"fx": 600.0}
    w = estimate_width_cm(_det("bottle", (100, 100, 200, 400)),
                          depth_frame=depth, intrinsics=intr, px_per_cm=20.0)
    assert abs(w - 5.0) < 1e-6


def test_width_depth_scale_millimeters():
    depth = np.full((480, 640), 500.0, dtype=np.float32)
    intr = {"fx": 600.0}
    w = estimate_width_cm(_det("bottle", (100, 100, 200, 400)),
                          depth_frame=depth, intrinsics=intr, depth_scale=0.001)
    assert abs(w - 100 * 0.5 / 600 * 100.0) < 1e-3


def test_width_zero_bbox_returns_zero():
    assert estimate_width_cm(_det("bottle", (100, 100, 100, 400)), px_per_cm=20.0) == 0.0


def test_width_missing_inputs_raises():
    try:
        estimate_width_cm(_det("bottle", (100, 100, 200, 400)))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
