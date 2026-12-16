import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from core import ViolationLog, bike_plate, class_role, rider_bike  # noqa: E402

IMG = np.zeros((40, 80, 3), np.uint8)


def rows(tmp):
    with open(tmp / "violations.csv") as f:
        return list(csv.DictReader(f))


def see(log, vid, t, text="PB10AB1234", conf=0.9):
    return log.observe(vid, t, t, IMG, IMG, text, conf)


def test_class_names():
    assert class_role("Without Helmet") == class_role("no_helmet") == "no_helmet"
    assert class_role("With Helmet") == "helmet"
    assert class_role("License_Plate") == "plate"
    assert class_role("person") is None


def test_matching():
    bikes = {1: (100, 200, 200, 400), 2: (400, 200, 500, 400)}
    assert rider_bike((130, 120, 170, 160), bikes) == 1
    assert rider_bike((700, 120, 740, 160), bikes) is None
    assert bike_plate(bikes[1], [((130, 340, 170, 370), 0.8)]) is not None
    assert bike_plate(bikes[2], [((130, 340, 170, 370), 0.8)]) is None


def test_confirm_cooldown_and_plate_dedupe(tmp_path):
    log = ViolationLog(tmp_path, cooldown=10)
    assert see(log, 1, 0.0) is None and see(log, 1, 0.1) is None
    assert see(log, 1, 0.2)["plate_text"] == "PB10AB1234"
    for t in (1, 2, 3):
        assert see(log, 1, t) is None                      # same id
        assert see(log, 2, t, "PB10AB1235") is None        # new id, similar plate
    assert len(rows(tmp_path)) == 1
    for t in (30.0, 30.1, 30.2):
        see(log, 1, t)
    assert len(rows(tmp_path)) == 2                        # cooldown expired


def test_unreadable_logged_when_vehicle_leaves(tmp_path):
    log = ViolationLog(tmp_path)
    for t in (0.0, 0.1, 0.2):
        log.observe(5, t, t, IMG)
    assert log.flush(5.0)[0]["plate_text"] == "UNREADABLE"


def test_one_off_detection_ignored(tmp_path):
    log = ViolationLog(tmp_path)
    see(log, 9, 0.0)
    assert log.flush(5.0, everything=True) == []
    assert not (tmp_path / "violations.csv").exists()


def test_indian_plate_fix():
    from core import fix_indian_plate
    assert fix_indian_plate("PB1OAB1234") == "PB10AB1234"
    assert fix_indian_plate("ABC123") == "ABC123"
