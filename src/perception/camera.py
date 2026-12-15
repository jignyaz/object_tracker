"""Thread-safe low-latency camera grabber that drops stale frames."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FramePacket:
    """Container for the latest captured BGR frame and its metadata."""

    frame: np.ndarray
    timestamp_monotonic: float
    frame_id: int


class LatestFrameGrabber:
    """Background frame grabber that always keeps only the newest frame.

    Supports:
    - ``opencv``: USB webcam index (e.g. ``0``) or video file path on Windows/Linux.
    - ``v4l2``: Linux V4L2 USB camera capture.
    - ``picamera2``: Raspberry Pi 5 CSI camera via ``Picamera2``.
    """

    def __init__(
        self,
        backend: str = "opencv",
        source: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        loop_video: bool = True,
    ) -> None:
        self.backend = backend.lower()
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.loop_video = loop_video

        self._cap: cv2.VideoCapture | None = None
        self._picam2: Any = None
        self._is_video_file = isinstance(source, str) and Path(source).is_file()

        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._frame_counter = 0
        self._running = False
        self._thread: threading.Thread | None = None

    @classmethod
    def from_config(
        cls, config_path: str | Path = "config/settings.yaml"
    ) -> LatestFrameGrabber:
        """Create a LatestFrameGrabber from the active profile in settings.yaml."""
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh)

        mode = cfg["mode"]
        cam_cfg = cfg["profiles"][mode]["camera"]
        return cls(
            backend=str(cam_cfg.get("backend", "opencv")),
            source=cam_cfg.get("source", 0),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=int(cam_cfg.get("fps", 30)),
        )

    def start(self) -> LatestFrameGrabber:
        """Open the camera/video source and start the background capture thread."""
        if self._running:
            return self

        self._open_source()
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="LatestFrameGrabber",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Camera started (backend=%s, source=%s, %dx%d @ %dfps)",
            self.backend,
            self.source,
            self.width,
            self.height,
            self.fps,
        )
        return self

    def _open_source(self) -> None:
        if self.backend == "picamera2":
            try:
                from picamera2 import Picamera2
            except ImportError as exc:
                raise RuntimeError(
                    "picamera2 backend requested, but 'picamera2' is not installed."
                ) from exc

            picam2 = Picamera2()
            config = picam2.create_preview_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            picam2.configure(config)
            picam2.start()
            self._picam2 = picam2
            return

        if self.backend == "v4l2":
            cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        elif self.backend == "opencv":
            cap = cv2.VideoCapture(self.source)
        else:
            raise ValueError(f"Unsupported camera backend: {self.backend}")

        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera source '{self.source}' with backend '{self.backend}'."
            )

        if not self._is_video_file:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap

    def _capture_loop(self) -> None:
        frame_interval = 1.0 / max(1, self.fps)

        while self._running:
            t_start = time.monotonic()
            frame = self._grab_raw_frame()
            if frame is None:
                if self._is_video_file and self.loop_video and self._cap is not None:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.005)
                continue

            now = time.monotonic()
            with self._lock:
                self._frame_counter += 1
                self._latest = FramePacket(
                    frame=frame,
                    timestamp_monotonic=now,
                    frame_id=self._frame_counter,
                )

            if self._is_video_file:
                elapsed = time.monotonic() - t_start
                remaining = frame_interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)

    def _grab_raw_frame(self) -> np.ndarray | None:
        if self._picam2 is not None:
            rgb = self._picam2.capture_array()
            if rgb is None:
                return None
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if self._cap is not None:
            ok, frame = self._cap.read()
            return frame if ok else None

        return None

    def read_latest(self) -> FramePacket | None:
        """Return the most recent FramePacket (or None if no frame arrived yet)."""
        with self._lock:
            return self._latest

    def stop(self) -> None:
        """Stop the capture thread and release camera resources."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        if self._picam2 is not None:
            self._picam2.stop()
            self._picam2 = None

        logger.info("Camera stopped.")

    def __enter__(self) -> LatestFrameGrabber:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()
