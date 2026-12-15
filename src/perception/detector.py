"""YOLO11n NCNN person detector wrapper."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Detection:
    """Single detected person bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.y1 + self.y2)


class PersonDetector:
    """Runs YOLO11n (NCNN) inference filtered strictly to COCO class 0 (person)."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n_ncnn_model",
        imgsz: int = 416,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        target_classes: list[int] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed in the active Python environment."
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model path '{self.model_path}' not found. "
                "Run 'python scripts/export_ncnn.py' first."
            )

        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes if target_classes is not None else [0]

        logger.info("Loading YOLO NCNN model from %s (imgsz=%d)", self.model_path, self.imgsz)
        self._model = YOLO(str(self.model_path), task="detect")

    @classmethod
    def from_config(
        cls, config_path: str | Path = "config/settings.yaml"
    ) -> PersonDetector:
        """Instantiate PersonDetector from settings.yaml."""
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh)

        p_cfg = cfg["perception"]
        return cls(
            model_path=p_cfg["model_path"],
            imgsz=int(p_cfg.get("imgsz", 416)),
            conf_threshold=float(p_cfg.get("conf_threshold", 0.45)),
            iou_threshold=float(p_cfg.get("iou_threshold", 0.45)),
            target_classes=[int(c) for c in p_cfg.get("target_classes", [0])],
        )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run person detection on a BGR frame and return Detection objects."""
        results = self._model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()

        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                )
            )
        return detections


def _smoke_test() -> None:
    """Open camera from settings.yaml and preview live NCNN person detections."""
    from .camera import LatestFrameGrabber

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    detector = PersonDetector.from_config("config/settings.yaml")
    last_frame_id = -1

    with LatestFrameGrabber.from_config("config/settings.yaml") as cam:
        logger.info("Press 'q' in the preview window to quit.")
        while True:
            packet = cam.read_latest()
            if packet is None or packet.frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = packet.frame_id

            t0 = time.monotonic()
            detections = detector.detect(packet.frame)
            dt = max(1e-6, time.monotonic() - t0)
            fps = 1.0 / dt

            vis = packet.frame.copy()
            for det in detections:
                p1 = (int(det.x1), int(det.y1))
                p2 = (int(det.x2), int(det.y2))
                cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
                cv2.putText(
                    vis,
                    f"person {det.confidence:.2f}",
                    (p1[0], max(15, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            cv2.putText(
                vis,
                f"NCNN FPS: {fps:.1f} | Persons: {len(detections)}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Stage 2 - NCNN Person Detection", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    _smoke_test()
