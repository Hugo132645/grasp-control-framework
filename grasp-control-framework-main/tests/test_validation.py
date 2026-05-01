from perception import Detection, MockDetector
from validation import SuccessValidator


def _d(label, bbox, conf=0.9):
    return Detection(label, bbox, None, conf)


class _FixedHand:
    def __init__(self, bbox):
        self.bbox = bbox

    def locate(self, frame):
        return self.bbox


def test_not_lifted_when_object_at_original_bbox():
    target = _d("bottle", (100, 100, 200, 400))
    after = MockDetector([_d("bottle", (102, 101, 201, 399))])
    r = SuccessValidator(detector=after).check(None, None, target)
    assert not r.success and r.reason == "not_lifted"


def test_in_grip_when_object_overlaps_hand():
    target = _d("bottle", (100, 100, 200, 400))
    after = MockDetector([_d("bottle", (300, 50, 380, 200))])
    hand = _FixedHand((290, 40, 400, 220))
    r = SuccessValidator(detector=after, hand_locator=hand).check(None, None, target)
    assert r.success and r.reason == "ok"


def test_slipped_when_object_moved_but_not_in_hand():
    target = _d("bottle", (100, 100, 200, 400))
    after = MockDetector([_d("bottle", (300, 300, 380, 460))])
    hand = _FixedHand((0, 0, 50, 50))
    r = SuccessValidator(detector=after, hand_locator=hand).check(None, None, target)
    assert not r.success and r.reason == "slipped"


def test_dropped_when_no_object_no_hand():
    target = _d("bottle", (100, 100, 200, 400))
    r = SuccessValidator(detector=MockDetector([])).check(None, None, target)
    assert not r.success and r.reason == "dropped"


def test_success_when_object_gone_but_hand_visible():
    target = _d("bottle", (100, 100, 200, 400))
    hand = _FixedHand((50, 50, 250, 450))
    r = SuccessValidator(detector=MockDetector([]), hand_locator=hand).check(None, None, target)
    assert r.success


def test_movement_alone_counts_as_success_without_hand_locator():
    target = _d("bottle", (100, 100, 200, 400))
    after = MockDetector([_d("bottle", (400, 50, 480, 200))])
    r = SuccessValidator(detector=after).check(None, None, target)
    assert r.success and r.reason == "ok"
