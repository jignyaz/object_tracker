"""Async MAVSDK client wrapper for SITL and Raspberry Pi 5 UART flight control."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from mavsdk import System
    from mavsdk.offboard import OffboardError, VelocityBodyYawspeed
except ImportError as exc:  # pragma: no cover - environment dependent
    System = None  # type: ignore[assignment,misc]
    OffboardError = Exception  # type: ignore[assignment,misc]
    VelocityBodyYawspeed = None  # type: ignore[assignment,misc]
    _MAVSDK_IMPORT_ERROR: ImportError | None = exc
else:
    _MAVSDK_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VelocityLimits:
    """Hard safety envelope for body-frame velocity and yaw-rate commands."""

    max_vx_mps: float = 3.0
    max_vy_mps: float = 1.5
    max_vz_mps: float = 1.0
    max_yaw_rate_dps: float = 45.0


@dataclass(slots=True)
class TelemetrySnapshot:
    """Latest attitude, altitude, and vehicle state streamed from the FC."""

    connected: bool = False
    armed: bool = False
    in_air: bool = False
    flight_mode: str = "UNKNOWN"
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    relative_altitude_m: float = 0.0
    absolute_altitude_m: float = 0.0
    last_update_monotonic: float = 0.0


def _clamp(value: float, limit: float, name: str) -> float:
    """Sanitize non-finite values and clamp symmetrically to [-limit, +limit]."""
    if not math.isfinite(value):
        logger.warning("Non-finite %s=%s received; substituting 0.0", name, value)
        return 0.0
    return max(-limit, min(limit, value))


class MavlinkClient:
    """Async MAVSDK wrapper supporting SITL UDP and Pi 5 UART links."""

    def __init__(
        self,
        connection_url: str,
        heartbeat_timeout_s: float = 15.0,
        limits: VelocityLimits | None = None,
    ) -> None:
        if _MAVSDK_IMPORT_ERROR is not None:
            raise RuntimeError(
                "mavsdk is not installed in the active Python environment."
            ) from _MAVSDK_IMPORT_ERROR

        self.connection_url = connection_url
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.limits = limits or VelocityLimits()

        self._drone: System = System()
        self._telemetry = TelemetrySnapshot()
        self._telemetry_tasks: list[asyncio.Task[None]] = []
        self._offboard_active = False

    @classmethod
    def from_config(cls, config_path: str | Path = "config/settings.yaml") -> MavlinkClient:
        """Instantiate MavlinkClient from the active profile in settings.yaml."""
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh)

        mode = cfg["mode"]
        profile = cfg["profiles"][mode]
        tel_cfg = profile["telemetry"]
        lim_cfg = cfg["control"]["limits"]

        limits = VelocityLimits(
            max_vx_mps=float(lim_cfg["max_vx_mps"]),
            max_vy_mps=float(lim_cfg["max_vy_mps"]),
            max_vz_mps=float(lim_cfg["max_vz_mps"]),
            max_yaw_rate_dps=float(lim_cfg["max_yaw_rate_dps"]),
        )
        return cls(
            connection_url=str(tel_cfg["connection_url"]),
            heartbeat_timeout_s=float(tel_cfg.get("heartbeat_timeout_s", 15.0)),
            limits=limits,
        )

    @property
    def telemetry(self) -> TelemetrySnapshot:
        """Return the latest telemetry snapshot."""
        return self._telemetry

    @property
    def is_connected(self) -> bool:
        return self._telemetry.connected

    @property
    def offboard_active(self) -> bool:
        return self._offboard_active

    async def connect(self) -> None:
        """Connect to the flight controller, verify heartbeat, and start telemetry streams."""
        logger.info("Connecting to MAVLink endpoint: %s", self.connection_url)
        await self._drone.connect(system_address=self.connection_url)

        await asyncio.wait_for(
            self._wait_for_heartbeat(),
            timeout=self.heartbeat_timeout_s,
        )
        self._telemetry.connected = True
        self._telemetry.last_update_monotonic = time.monotonic()
        logger.info("Heartbeat verified on %s", self.connection_url)

        self._start_telemetry_streams()

    async def _wait_for_heartbeat(self) -> None:
        async for state in self._drone.core.connection_state():
            if state.is_connected:
                return

    def _start_telemetry_streams(self) -> None:
        self._stop_telemetry_streams()
        self._telemetry_tasks = [
            asyncio.create_task(self._stream_attitude(), name="mavsdk_attitude"),
            asyncio.create_task(self._stream_position(), name="mavsdk_position"),
            asyncio.create_task(self._stream_vehicle_state(), name="mavsdk_state"),
        ]

    def _stop_telemetry_streams(self) -> None:
        for task in self._telemetry_tasks:
            task.cancel()
        self._telemetry_tasks.clear()

    async def _stream_attitude(self) -> None:
        try:
            async for euler in self._drone.telemetry.attitude_euler():
                self._telemetry.roll_deg = euler.roll_deg
                self._telemetry.pitch_deg = euler.pitch_deg
                self._telemetry.yaw_deg = euler.yaw_deg
                self._telemetry.last_update_monotonic = time.monotonic()
        except asyncio.CancelledError:
            return

    async def _stream_position(self) -> None:
        try:
            async for pos in self._drone.telemetry.position():
                self._telemetry.relative_altitude_m = pos.relative_altitude_m
                self._telemetry.absolute_altitude_m = pos.absolute_altitude_m
                self._telemetry.last_update_monotonic = time.monotonic()
        except asyncio.CancelledError:
            return

    async def _stream_vehicle_state(self) -> None:
        async def watch_armed() -> None:
            async for armed in self._drone.telemetry.armed():
                self._telemetry.armed = armed

        async def watch_in_air() -> None:
            async for in_air in self._drone.telemetry.in_air():
                self._telemetry.in_air = in_air

        async def watch_mode() -> None:
            async for mode in self._drone.telemetry.flight_mode():
                self._telemetry.flight_mode = str(mode)

        try:
            await asyncio.gather(watch_armed(), watch_in_air(), watch_mode())
        except asyncio.CancelledError:
            return

    async def start_offboard(self) -> bool:
        """Send a zero-velocity initial setpoint and enter MAVSDK offboard mode."""
        if self._offboard_active:
            return True

        zero = VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0)
        await self._drone.offboard.set_velocity_body(zero)
        try:
            await self._drone.offboard.start()
        except OffboardError as exc:
            logger.error("Failed to start offboard mode: %s", exc)
            self._offboard_active = False
            return False

        self._offboard_active = True
        logger.info("Offboard velocity control started.")
        return True

    async def stop_offboard(self) -> None:
        """Command zero velocity and exit offboard mode if active."""
        if not self._offboard_active:
            return
        try:
            await self.hold_position()
            await self._drone.offboard.stop()
            logger.info("Offboard velocity control stopped.")
        except OffboardError as exc:
            logger.warning("Error stopping offboard mode: %s", exc)
        finally:
            self._offboard_active = False

    async def set_body_velocity(
        self,
        vx: float,
        vy: float,
        vz: float,
        yaw_rate: float,
    ) -> None:
        """Send clamped body-frame velocity (m/s, NED) and yaw rate (deg/s).

        Args:
            vx: Forward (+) / Backward (-) velocity in m/s.
            vy: Right (+) / Left (-) velocity in m/s.
            vz: Down (+) / Up (-) velocity in m/s (NED convention).
            yaw_rate: Clockwise (+) / Counter-clockwise (-) yaw rate in deg/s.
        """
        safe_vx = _clamp(vx, self.limits.max_vx_mps, "vx")
        safe_vy = _clamp(vy, self.limits.max_vy_mps, "vy")
        safe_vz = _clamp(vz, self.limits.max_vz_mps, "vz")
        safe_yaw = _clamp(yaw_rate, self.limits.max_yaw_rate_dps, "yaw_rate")

        setpoint = VelocityBodyYawspeed(safe_vx, safe_vy, safe_vz, safe_yaw)
        await self._drone.offboard.set_velocity_body(setpoint)

    async def hold_position(self) -> None:
        """Command 0 m/s body velocity and 0 deg/s yaw rate to hover in place."""
        await self._drone.offboard.set_velocity_body(
            VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0)
        )

    async def disconnect(self) -> None:
        """Safely stop offboard (if active) and cancel telemetry tasks."""
        await self.stop_offboard()
        self._stop_telemetry_streams()
        self._telemetry.connected = False
        logger.info("MavlinkClient disconnected.")


async def _smoke_test() -> None:
    """Connect to the configured endpoint and print live telemetry for 5 seconds."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    client = MavlinkClient.from_config("config/settings.yaml")
    try:
        await client.connect()
        for _ in range(5):
            await asyncio.sleep(1.0)
            t = client.telemetry
            logger.info(
                "Mode=%s Armed=%s InAir=%s | R=%.1f P=%.1f Y=%.1f | RelAlt=%.2fm",
                t.flight_mode,
                t.armed,
                t.in_air,
                t.roll_deg,
                t.pitch_deg,
                t.yaw_deg,
                t.relative_altitude_m,
            )
    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(_smoke_test())
