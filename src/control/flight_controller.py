"""Error computation, multi-axis PID flight control, and target-loss failsafe."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.tracking.owner_tracker import TrackedPerson, TrackingResult

from .pid import PIDController, PIDGains

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ControlErrors:
    """Normalized visual tracking errors relative to frame center and target scale."""

    err_x: float
    err_y: float
    err_dist: float


@dataclass(slots=True)
class VelocityCommand:
    """Body-frame velocity (m/s, NED) and yaw rate (deg/s) setpoint."""

    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0
    failsafe_active: bool = False
    reason: str = "NO_OWNER"


class FollowController:
    """Computes safe body-velocity commands from owner tracking results."""

    def __init__(
        self,
        target_bbox_height_ratio: float = 0.45,
        deadband: float = 0.05,
        yaw_gains: PIDGains | None = None,
        vx_gains: PIDGains | None = None,
        vz_gains: PIDGains | None = None,
        max_vx_mps: float = 3.0,
        max_vz_mps: float = 1.0,
        max_yaw_rate_dps: float = 45.0,
        target_loss_timeout_s: float = 2.0,
    ) -> None:
        self.target_bbox_height_ratio = target_bbox_height_ratio
        self.target_loss_timeout_s = target_loss_timeout_s

        self._yaw_pid = PIDController(
            gains=yaw_gains or PIDGains(kp=45.0, ki=0.0, kd=5.0),
            output_limit=max_yaw_rate_dps,
            deadband=deadband,
        )
        self._vx_pid = PIDController(
            gains=vx_gains or PIDGains(kp=2.5, ki=0.0, kd=0.3),
            output_limit=max_vx_mps,
            deadband=deadband,
        )
        self._vz_pid = PIDController(
            gains=vz_gains or PIDGains(kp=1.5, ki=0.0, kd=0.2),
            output_limit=max_vz_mps,
            deadband=deadband,
        )

    @classmethod
    def from_config(
        cls, config_path: str | Path = "config/settings.yaml"
    ) -> FollowController:
        """Instantiate FollowController from settings.yaml."""
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh)

        c_cfg = cfg["control"]
        pid_cfg = c_cfg["pid"]
        lim_cfg = c_cfg["limits"]
        fs_cfg = c_cfg["failsafe"]

        return cls(
            target_bbox_height_ratio=float(c_cfg.get("target_bbox_height_ratio", 0.45)),
            deadband=float(c_cfg.get("deadband", 0.05)),
            yaw_gains=PIDGains(**pid_cfg["yaw"]),
            vx_gains=PIDGains(**pid_cfg["forward_vx"]),
            vz_gains=PIDGains(**pid_cfg["vertical_vz"]),
            max_vx_mps=float(lim_cfg["max_vx_mps"]),
            max_vz_mps=float(lim_cfg["max_vz_mps"]),
            max_yaw_rate_dps=float(lim_cfg["max_yaw_rate_dps"]),
            target_loss_timeout_s=float(fs_cfg.get("target_loss_timeout_s", 2.0)),
        )

    def reset(self) -> None:
        """Reset all axis PID controllers."""
        self._yaw_pid.reset()
        self._vx_pid.reset()
        self._vz_pid.reset()

    def compute_errors(
        self,
        owner: TrackedPerson,
        frame_width: int,
        frame_height: int,
    ) -> ControlErrors:
        """Compute normalized horizontal, vertical, and distance errors."""
        half_w = max(1.0, frame_width * 0.5)
        half_h = max(1.0, frame_height * 0.5)

        # Positive err_x -> owner is right of center -> yaw right (CW)
        err_x = (owner.center_x - half_w) / half_w
        # Positive err_y -> owner is below center -> descend (+vz in NED)
        err_y = (owner.center_y - half_h) / half_h
        # Positive err_dist -> owner bbox is smaller than target -> move forward (+vx)
        bbox_ratio = owner.height / max(1.0, float(frame_height))
        err_dist = self.target_bbox_height_ratio - bbox_ratio

        return ControlErrors(err_x=err_x, err_y=err_y, err_dist=err_dist)

    def compute_command(
        self,
        tracking_result: TrackingResult,
        frame_width: int,
        frame_height: int,
        dt: float,
    ) -> tuple[VelocityCommand, ControlErrors | None]:
        """Compute safe velocity command and enforce the 2.0s target-loss failsafe."""
        if tracking_result.owner is not None:
            errors = self.compute_errors(tracking_result.owner, frame_width, frame_height)
            yaw_rate = self._yaw_pid.update(errors.err_x, dt)
            vx = self._vx_pid.update(errors.err_dist, dt)
            vz = self._vz_pid.update(errors.err_y, dt)
            return (
                VelocityCommand(
                    vx=vx,
                    vy=0.0,
                    vz=vz,
                    yaw_rate=yaw_rate,
                    failsafe_active=False,
                    reason="TRACKING",
                ),
                errors,
            )

        if tracking_result.state == "OCCLUDED":
            self.reset()
            if tracking_result.time_since_owner_seen_s > self.target_loss_timeout_s:
                return (
                    VelocityCommand(
                        vx=0.0,
                        vy=0.0,
                        vz=0.0,
                        yaw_rate=0.0,
                        failsafe_active=True,
                        reason="FAILSAFE_TARGET_LOST",
                    ),
                    None,
                )
            return (
                VelocityCommand(
                    vx=0.0,
                    vy=0.0,
                    vz=0.0,
                    yaw_rate=0.0,
                    failsafe_active=False,
                    reason="OCCLUDED_HOLD",
                ),
                None,
            )

        self.reset()
        return (
            VelocityCommand(
                vx=0.0,
                vy=0.0,
                vz=0.0,
                yaw_rate=0.0,
                failsafe_active=False,
                reason="NO_OWNER",
            ),
            None,
        )


def _smoke_test() -> None:
    """Dry-run Stage 4 preview: webcam -> BoT-SORT -> PID velocity commands (no drone)."""
    from src.perception.camera import LatestFrameGrabber
    from src.tracking.owner_tracker import OwnerTracker

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    tracker = OwnerTracker.from_config("config/settings.yaml")
    controller = FollowController.from_config("config/settings.yaml")

    window_name = "Stage 4 - Dry-Run PID Controller (click person to lock, 'r' reset, 'q' quit)"
    cv2.namedWindow(window_name)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            tracker.enroll_by_point(float(x), float(y))

    cv2.setMouseCallback(window_name, on_mouse)

    last_frame_id = -1
    prev_t = time.monotonic()

    with LatestFrameGrabber.from_config("config/settings.yaml") as cam:
        while True:
            packet = cam.read_latest()
            if packet is None or packet.frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = packet.frame_id

            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now

            res = tracker.update(packet.frame)
            h, w = packet.frame.shape[:2]
            cmd, errs = controller.compute_command(res, w, h, dt)

            vis = packet.frame.copy()
            if res.state in ("SEARCHING", "ENROLLING"):
                radius = int(tracker.center_zone_radius_norm * min(w, h))
                cv2.circle(vis, (w // 2, h // 2), radius, (255, 255, 0), 2)

            for tr in res.tracks:
                p1, p2 = (int(tr.x1), int(tr.y1)), (int(tr.x2), int(tr.y2))
                color = (0, 255, 0) if tr.is_owner else (0, 165, 255)
                tag = f"OWNER ID:{tr.track_id}" if tr.is_owner else f"ID:{tr.track_id}"
                cv2.rectangle(vis, p1, p2, color, 3 if tr.is_owner else 2)
                cv2.putText(
                    vis,
                    tag,
                    (p1[0], max(18, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            cmd_color = (0, 0, 255) if cmd.failsafe_active else (0, 255, 255)
            cv2.putText(
                vis,
                f"{cmd.reason} | vx={cmd.vx:+.2f} vz={cmd.vz:+.2f} yaw={cmd.yaw_rate:+.1f}dps",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                cmd_color,
                2,
            )
            if errs is not None:
                cv2.putText(
                    vis,
                    f"err_x={errs.err_x:+.2f} err_y={errs.err_y:+.2f} err_dist={errs.err_dist:+.2f}",
                    (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow(window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                tracker.reset_enrollment()
                controller.reset()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    _smoke_test()
