"""Lightweight stdlib MJPEG HTTP server for remote Wi-Fi debug viewing."""

from __future__ import annotations

import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_INDEX_HTML = b"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Object Tracker - Live Debug Stream</title>
  <style>
    body { background: #111; color: #eee; font-family: sans-serif; text-align: center; margin: 20px; }
    img { max-width: 95vw; max-height: 85vh; border: 2px solid #333; border-radius: 6px; }
  </style>
</head>
<body>
  <h2>Autonomous Owner-Following Drone - Debug Stream</h2>
  <img src="/stream.mjpg" alt="MJPEG Stream" />
</body>
</html>
"""


class MjpegStreamServer:
    """Serves latest annotated frames over HTTP as multipart/x-mixed-replace MJPEG."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        jpeg_quality: int = 75,
    ) -> None:
        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._running = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> MjpegStreamServer:
        """Start the MJPEG HTTP server in a background daemon thread."""
        if self._running:
            return self

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(_INDEX_HTML)))
                    self.end_headers()
                    self.wfile.write(_INDEX_HTML)
                    return

                if self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.end_headers()
                    last_seq = -1
                    try:
                        while parent._running:
                            with parent._cond:
                                while (
                                    parent._running
                                    and parent._frame_seq == last_seq
                                ):
                                    parent._cond.wait(timeout=0.5)
                                if not parent._running:
                                    break
                                jpg = parent._latest_jpeg
                                last_seq = parent._frame_seq

                            if jpg is None:
                                continue

                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(404, "Not Found")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Silence per-request HTTP stderr spam
                return

        self._running = True
        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="MjpegStreamServer",
            daemon=True,
        )
        self._thread.start()
        logger.info("MJPEG debug stream available at http://%s:%d/", self.host, self.port)
        return self

    def update_frame(self, frame: np.ndarray) -> None:
        """Encode `frame` (BGR) as JPEG and notify connected stream clients."""
        if not self._running:
            return
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        with self._cond:
            self._latest_jpeg = buf.tobytes()
            self._frame_seq += 1
            self._cond.notify_all()

    def stop(self) -> None:
        """Shut down the HTTP server cleanly."""
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("MJPEG debug stream stopped.")
