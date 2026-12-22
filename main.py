import argparse
import time

import cv2
from detector import ObjectDetector
from tracker import ObjectTracker
from utils import draw_tracks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time object detection and tracking")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or path to a video file",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO weights file (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional output video path (e.g. output.mp4)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening a display window",
    )
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def run(args: argparse.Namespace) -> None:
    detector = ObjectDetector(model_path=args.model, conf_threshold=args.conf)
    tracker = ObjectTracker()
    cap = open_source(args.source)

    writer = None
    if args.save:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))

    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detections = detector.detect(frame)
            tracks = tracker.update(detections, frame)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            annotated = draw_tracks(frame, tracks, fps=fps)

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Object Detection & Tracking", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    run(parse_args())
