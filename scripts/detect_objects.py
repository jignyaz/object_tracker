"""General multi-class object detection demo using the exported NCNN YOLO11n model.

Unlike `src/perception/detector.py` (which filters strictly to `person` for
drone owner-following), this script detects all 80 COCO classes.

Usage:
    python scripts/detect_objects.py
    python scripts/detect_objects.py --source 0 --conf 0.4
    python scripts/detect_objects.py --source path/to/video.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.perception.camera import LatestFrameGrabber

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("detect_objects")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all-class NCNN object detection on webcam or video."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolo11n_ncnn_model",
        help="Path to NCNN model directory (default: models/yolo11n_ncnn_model).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam index (e.g. 0) or path to video file (default: 0).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Inference image size (default: 416).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Confidence threshold (default: 0.40).",
    )
    return parser.parse_args()


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    """Generate a deterministic BGR color for a given class ID."""
    return (
        (37 * class_id + 80) % 255,
        (17 * class_id + 140) % 255,
        (93 * class_id + 60) % 255,
    )


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(
            f"NCNN model not found at '{args.model}'. Run 'python scripts/export_ncnn.py' first."
        )

    source: int | str = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(str(args.model), task="detect")
    names: dict[int, str] = model.names or {}

    last_frame_id = -1
    logger.info("Starting all-class NCNN detection (source=%s). Press 'q' to quit.", source)

    with LatestFrameGrabber(backend="opencv", source=source) as cam:
        while True:
            packet = cam.read_latest()
            if packet is None or packet.frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = packet.frame_id

            t0 = time.monotonic()
            results = model.predict(
                source=packet.frame,
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
            )
            dt = max(1e-6, time.monotonic() - t0)
            fps = 1.0 / dt

            vis = packet.frame.copy()
            count = 0
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy()
                count = len(xyxy_arr)

                for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    cid = int(cls_id)
                    label = names.get(cid, str(cid))
                    color = _color_for_class(cid)
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    cv2.rectangle(vis, p1, p2, color, 2)
                    cv2.putText(
                        vis,
                        f"{label} {conf:.2f}",
                        (p1[0], max(15, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

            cv2.putText(
                vis,
                f"NCNN FPS: {fps:.1f} | Objects: {count}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("NCNN All-Class Object Detection", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
