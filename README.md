# Object Detection and Tracking

Real-time object detection and multi-object tracking using YOLOv8, SORT, and OpenCV.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run with default webcam:

```bash
python main.py
```

Run on a video file and save the annotated output:

```bash
python main.py --source sample.mp4 --save output.mp4
```

Press `q` to quit the preview window.

## Tests

```bash
pytest
```
