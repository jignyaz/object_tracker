"""HUD overlay drawing helpers for local preview and MJPEG debug streaming."""

from __future__ import annotations

import cv2
import numpy as np

from src.control.flight_controller import ControlErrors, VelocityCommand
from src.tracking.owner_tracker import TrackingResult


def draw_hud(
    frame: np.ndarray,
    tracking_result: TrackingResult,
    command: VelocityCommand,
    errors: ControlErrors | None,
    fps: float,
    dry_run: bool = False,
    center_zone_radius_norm: float = 0.20,
) -> np.ndarray:
    """Return a copy of `frame` annotated with tracks, owner lock, and commands."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Center enrollment zone circle
    if tracking_result.state in ("SEARCHING", "ENROLLING"):
        radius = int(center_zone_radius_norm * min(w, h))
        cv2.circle(vis, (w // 2, h // 2), radius, (255, 255, 0), 2)

    # Tracked person bounding boxes
    for tr in tracking_result.tracks:
        p1 = (int(tr.x1), int(tr.y1))
        p2 = (int(tr.x2), int(tr.y2))
        color = (0, 255, 0) if tr.is_owner else (0, 165, 255)
        tag = f"OWNER ID:{tr.track_id}" if tr.is_owner else f"ID:{tr.track_id}"
        cv2.rectangle(vis, p1, p2, color, 3 if tr.is_owner else 2)
        cv2.putText(
            vis,
            f"{tag} ({tr.confidence:.2f})",
            (p1[0], max(18, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    # Top status banner
    mode_tag = "[DRY-RUN] " if dry_run else ""
    state_str = tracking_result.state
    if tracking_result.state == "ENROLLING":
        state_str += f" {int(tracking_result.enrollment_progress * 100)}%"
    elif tracking_result.state == "OCCLUDED":
        state_str += f" ({tracking_result.time_since_owner_seen_s:.1f}s)"

    cv2.putText(
        vis,
        f"{mode_tag}{state_str} | FPS: {fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )

    # Velocity command & failsafe line
    cmd_color = (0, 0, 255) if command.failsafe_active else (255, 255, 255)
    cv2.putText(
        vis,
        f"{command.reason} | vx={command.vx:+.2f} vz={command.vz:+.2f} yaw={command.yaw_rate:+.1f}dps",
        (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        cmd_color,
        2,
    )

    if errors is not None:
        cv2.putText(
            vis,
            f"err_x={errors.err_x:+.2f} err_y={errors.err_y:+.2f} err_dist={errors.err_dist:+.2f}",
            (10, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (200, 255, 200),
            1,
        )

    return vis
