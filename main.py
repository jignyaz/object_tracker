"""Main entrypoint for the Autonomous Owner-Following FPV Drone pipeline."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.control.flight_controller import FollowController
from src.perception.camera import LatestFrameGrabber
from src.telemetry.mavlink_client import MavlinkClient
from src.tracking.owner_tracker import OwnerTracker
from src.utils.mjpeg_server import MjpegStreamServer
from src.utils.visualizer import draw_hud

logger = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the autonomous owner-following FPV drone pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/settings.yaml"),
        help="Path to settings.yaml (default: config/settings.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run vision, tracking, and PID control without connecting to a flight controller.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display a local OpenCV preview window (for laptop testing).",
    )
    return parser.parse_args()


async def run_pipeline(
    config_path: Path,
    dry_run: bool = False,
    show_window: bool = False,
) -> None:
    """Execute the full perception -> tracking -> control -> telemetry loop."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    mode = cfg["mode"]
    profile = cfg["profiles"][mode]
    debug_cfg = profile.get("debug", {})
    log_level = str(debug_cfg.get("log_level", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("Starting pipeline (mode=%s, dry_run=%s, show=%s)", mode, dry_run, show_window)

    tracker = OwnerTracker.from_config(config_path)
    controller = FollowController.from_config(config_path)
    cam = LatestFrameGrabber.from_config(config_path)

    mjpeg_server: MjpegStreamServer | None = None
    if bool(debug_cfg.get("mjpeg_enabled", False)):
        mjpeg_server = MjpegStreamServer(
            host=str(debug_cfg.get("mjpeg_host", "127.0.0.1")),
            port=int(debug_cfg.get("mjpeg_port", 8080)),
        )
        mjpeg_server.start()

    mavlink: MavlinkClient | None = None
    if not dry_run:
        mavlink = MavlinkClient.from_config(config_path)
        await mavlink.connect()
        await mavlink.start_offboard()

    window_name = "Object Tracker - Owner Following (click to lock, 'r' reset, 'q' quit)"
    if show_window:
        cv2.namedWindow(window_name)

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN:
                tracker.enroll_by_point(float(x), float(y))

        cv2.setMouseCallback(window_name, on_mouse)

    command_rate_hz = float(cfg["control"]["failsafe"].get("command_rate_hz", 20.0))
    min_loop_dt = 1.0 / max(1.0, command_rate_hz)

    cam.start()
    last_frame_id = -1
    prev_t = time.monotonic()

    try:
        while True:
            loop_start = time.monotonic()
            packet = cam.read_latest()
            if packet is None or packet.frame_id == last_frame_id:
                await asyncio.sleep(0.005)
                continue
            last_frame_id = packet.frame_id

            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now

            tracking_result = tracker.update(packet.frame)
            h, w = packet.frame.shape[:2]
            cmd, errors = controller.compute_command(tracking_result, w, h, dt)

            if mavlink is not None and mavlink.offboard_active:
                if cmd.failsafe_active or cmd.reason != "TRACKING":
                    await mavlink.hold_position()
                else:
                    await mavlink.set_body_velocity(
                        cmd.vx, cmd.vy, cmd.vz, cmd.yaw_rate
                    )

            fps = 1.0 / max(1e-6, time.monotonic() - loop_start)
            if mjpeg_server is not None or show_window:
                vis = draw_hud(
                    packet.frame,
                    tracking_result,
                    cmd,
                    errors,
                    fps=fps,
                    dry_run=dry_run,
                    center_zone_radius_norm=tracker.center_zone_radius_norm,
                )
                if mjpeg_server is not None:
                    mjpeg_server.update_frame(vis)
                if show_window:
                    cv2.imshow(window_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("r"):
                        tracker.reset_enrollment()
                        controller.reset()

            elapsed = time.monotonic() - loop_start
            if elapsed < min_loop_dt:
                await asyncio.sleep(min_loop_dt - elapsed)
            else:
                await asyncio.sleep(0)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        if mavlink is not None:
            await mavlink.disconnect()
        cam.stop()
        if mjpeg_server is not None:
            mjpeg_server.stop()
        if show_window:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_pipeline(
            config_path=args.config,
            dry_run=args.dry_run,
            show_window=args.show,
        )
    )


if __name__ == "__main__":
    main()
