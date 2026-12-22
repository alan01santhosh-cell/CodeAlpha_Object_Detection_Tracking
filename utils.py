import cv2
from tracker import TrackedObject


def color_for_id(track_id: int) -> tuple[int, int, int]:
    # Deterministic BGR color per track ID
    return (
        (track_id * 53 + 60) % 255,
        (track_id * 97 + 110) % 255,
        (track_id * 151 + 40) % 255,
    )


def draw_tracks(frame, tracks: list[TrackedObject], fps: float | None = None):
    for obj in tracks:
        x1, y1, x2, y2 = obj.bbox
        color = color_for_id(obj.track_id)
        text = f"{obj.label} #{obj.track_id}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tag_top = max(0, y1 - th - 8)
        cv2.rectangle(frame, (x1, tag_top), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            frame,
            text,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return frame
