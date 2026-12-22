from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackedObject:
    track_id: int
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    label: str


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter == 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class _Track:
    _next_id = 1

    def __init__(self, bbox: np.ndarray, label: str) -> None:
        self.track_id = _Track._next_id
        _Track._next_id += 1
        self.bbox = bbox.astype(float)
        self.velocity = np.zeros(4, dtype=float)
        self.label = label
        self.hits = 1
        self.time_since_update = 0

    def predict(self) -> np.ndarray:
        self.bbox = self.bbox + self.velocity
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox: np.ndarray, label: str) -> None:
        new_box = bbox.astype(float)
        self.velocity = 0.5 * self.velocity + 0.5 * (new_box - self.bbox)
        self.bbox = new_box
        self.label = label
        self.hits += 1
        self.time_since_update = 0


class ObjectTracker:
    """SORT-style multi-object tracker using IoU + Hungarian assignment."""

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 2,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age = max_age
        self.n_init = n_init
        self.iou_threshold = iou_threshold
        self._tracks: list[_Track] = []

    def update(self, detections: list[tuple[list[float], float, str]], frame=None) -> list[TrackedObject]:
        # Convert ([x, y, w, h], conf, label) to [x1, y1, x2, y2]
        det_boxes = []
        det_labels = []
        for (x, y, w, h), _conf, label in detections:
            det_boxes.append(np.array([x, y, x + w, y + h], dtype=float))
            det_labels.append(label)

        predicted = [t.predict() for t in self._tracks]

        matched_dets: set[int] = set()

        if predicted and det_boxes:
            iou_matrix = np.zeros((len(predicted), len(det_boxes)), dtype=float)
            for ti, t_box in enumerate(predicted):
                for di, d_box in enumerate(det_boxes):
                    iou_matrix[ti, di] = _iou(t_box, d_box)

            row_idx, col_idx = linear_sum_assignment(-iou_matrix)
            for ti, di in zip(row_idx, col_idx):
                if iou_matrix[ti, di] >= self.iou_threshold:
                    self._tracks[ti].update(det_boxes[di], det_labels[di])
                    matched_dets.add(di)

        for di, d_box in enumerate(det_boxes):
            if di not in matched_dets:
                self._tracks.append(_Track(d_box, det_labels[di]))

        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]

        results: list[TrackedObject] = []
        for t in self._tracks:
            if t.time_since_update == 0 and t.hits >= self.n_init:
                x1, y1, x2, y2 = map(int, t.bbox)
                results.append(TrackedObject(track_id=t.track_id, bbox=(x1, y1, x2, y2), label=t.label))

        return results
