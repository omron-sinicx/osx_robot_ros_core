"""Interface for an autonomous policy run from the SpaceMouse control loop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotState:
    """Measured robot state handed to the policy."""
    stamp: float            # ROS time [s]
    joints: np.ndarray      # (6,) joint positions [rad]
    pose: np.ndarray        # (7,) tool0 in base_link: position [m], quaternion xyzw
    wrench: np.ndarray      # (6,) F/T sensor reading: force [N], torque [Nm]
    target: np.ndarray | None = None  # (7,) commanded tool0 target in base_link; set only for act()


class Policy:
    """Proposes Cartesian motion; the control loop applies every motion and safety limit.

    The loop calls act() once per period_s and spreads the returned delta evenly over the
    control ticks of that period.
    """

    period_s = 0.05
    # True for a policy whose deltas rotate: its steps run at limits.policy_max_linear_velocity.
    uses_rotation = False

    def reset(self, state: RobotState) -> None:
        """Start a new episode; called each time the operator engages the policy."""

    def act(self, state: RobotState) -> np.ndarray | None:
        """Return the (6,) delta for one period: base_link translation [m], rotation vector [rad].

        The rotation vector turns the commanded orientation in base_link (left-multiplied) about
        tool0. state.target is the commanded tool0 target at this call: the pose the delta is
        applied to.

        Return None when no new action is available yet. The loop then holds: it keeps the
        current target while the previous action is still valid (see action_deadline), and
        otherwise re-anchors the target to the measured pose.
        """
        raise NotImplementedError

    def action_deadline(self) -> float | None:
        """time.monotonic() time after which the last returned action must not be executed.

        The loop checks it before every step and drops the rest of the action once it has
        passed. None means actions do not expire.
        """
        return None

    def deactivate(self, reason: str = "released") -> None:
        """Cancel pending work on release, homing, tare or fault; must not block."""

    def close(self) -> None:
        """Release models and subscriptions."""
