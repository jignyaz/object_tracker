"""Clamped PID controller with error deadband and anti-windup."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class PIDGains:
    """Proportional, integral, and derivative gains."""

    kp: float
    ki: float = 0.0
    kd: float = 0.0


class PIDController:
    """Single-axis PID controller with deadband, integral anti-windup, and output clamp."""

    def __init__(
        self,
        gains: PIDGains,
        output_limit: float,
        deadband: float = 0.0,
        integral_limit: float | None = None,
    ) -> None:
        self.gains = gains
        self.output_limit = abs(float(output_limit))
        self.deadband = abs(float(deadband))
        self.integral_limit = (
            abs(float(integral_limit))
            if integral_limit is not None
            else self.output_limit
        )

        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        """Reset accumulated integral and derivative history."""
        self._integral = 0.0
        self._prev_error = None

    def update(self, error: float, dt: float) -> float:
        """Compute clamped PID output for `error` over elapsed time `dt` seconds."""
        if not math.isfinite(error) or not math.isfinite(dt) or dt <= 0.0:
            return 0.0

        if abs(error) <= self.deadband:
            self._prev_error = 0.0
            return 0.0

        # Proportional
        p_term = self.gains.kp * error

        # Integral with anti-windup clamp
        self._integral += error * dt
        if self.gains.ki > 0.0:
            max_i = self.integral_limit / self.gains.ki
            self._integral = max(-max_i, min(max_i, self._integral))
        i_term = self.gains.ki * self._integral

        # Derivative
        if self._prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - self._prev_error) / dt
        self._prev_error = error
        d_term = self.gains.kd * derivative

        raw_output = p_term + i_term + d_term
        return max(-self.output_limit, min(self.output_limit, raw_output))
