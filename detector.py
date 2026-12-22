class ObjectDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame) -> list[tuple[list[float], float, str]]:
        """Run inference on a BGR frame and return ([x, y, w, h], conf, class_name)."""
        results = self.model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.conf_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w = x2 - x1
            h = y2 - y1
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            detections.append(([x1, y1, w, h], conf, cls_name))

        return detections
