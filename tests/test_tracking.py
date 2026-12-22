import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from detector import ObjectDetector
from tracker import ObjectTracker, TrackedObject
from utils import color_for_id, draw_tracks


def test_color_for_id_is_deterministic():
    assert color_for_id(3) == color_for_id(3)
    assert color_for_id(1) != color_for_id(2)


def test_draw_tracks_modifies_frame():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    tracks = [TrackedObject(track_id=1, bbox=(20, 30, 100, 120), label="person")]
    out = draw_tracks(frame, tracks, fps=24.5)
    assert out.shape == (200, 200, 3)
    assert out.sum() > 0


def test_detector_filters_by_confidence(monkeypatch):
    box_high = MagicMock()
    box_high.conf = [0.85]
    box_high.xyxy = [np.array([10.0, 20.0, 50.0, 80.0])]
    box_high.cls = [0]

    box_low = MagicMock()
    box_low.conf = [0.20]
    box_low.xyxy = [np.array([0.0, 0.0, 10.0, 10.0])]
    box_low.cls = [0]

    mock_result = MagicMock()
    mock_result.boxes = [box_high, box_low]

    mock_model = MagicMock()
    mock_model.names = {0: "person"}
    mock_model.return_value = [mock_result]

    fake_ultralytics = SimpleNamespace(YOLO=MagicMock(return_value=mock_model))
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    detector = ObjectDetector(conf_threshold=0.5)
    detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

    assert len(detections) == 1
    bbox, conf, label = detections[0]
    assert bbox == [10.0, 20.0, 40.0, 60.0]
    assert conf == 0.85
    assert label == "person"


def test_tracker_assigns_persistent_ids():
    tracker = ObjectTracker(n_init=2, iou_threshold=0.3)
    det_frame1 = [([10.0, 10.0, 50.0, 80.0], 0.9, "person")]
    det_frame2 = [([14.0, 12.0, 50.0, 80.0], 0.9, "person")]

    # First frame is tentative until n_init=2 hits
    assert tracker.update(det_frame1) == []
    tracks = tracker.update(det_frame2)
    assert len(tracks) == 1
    assert tracks[0].label == "person"
    first_id = tracks[0].track_id

    det_frame3 = [([18.0, 14.0, 50.0, 80.0], 0.9, "person")]
    tracks3 = tracker.update(det_frame3)
    assert len(tracks3) == 1
    assert tracks3[0].track_id == first_id
