"""SpaceMouse teleoperation loop under the FZI Cartesian compliance controller.

SpaceMouse Compact buttons (fixed mapping):
  LEFT held          run the policy; release stops it (ignored when no policy is loaded)
  RIGHT tap          zero the F/T sensor, re-anchor the target and clear a fault
  LEFT + RIGHT held  move to the home pose

scripts/spacemouse_control_fdcc.py runs this loop for plain teleoperation. A project
that has a policy calls run_controller() with a function that loads it.
"""

from __future__ import annotations

import time
import enum

import numpy as np
import rospy
import yaml

from osx_ur5e import go_home
from osx_ur5e.action_limits import DeltaActionLimiter
from osx_ur5e.keyboard import ExitKeys
from osx_ur5e.payload import apply_payload, payload_settings
from osx_ur5e.policy import Policy, RobotState
from osx_ur5e.spacemouse import RightTap, SpaceMouse
from osx_ur5e.target_tracker import TargetTracker, PolicyTargetManager, limit_norm, rotate, rotation_error


class Mode(enum.Enum):
    TELEOP = "teleop"
    BUTTON_WAIT = "button_wait"     # a button gesture is still ambiguous: hold still
    POLICY = "policy"
    HOMING = "homing"
    FAULT = "fault"


def configure_controller(arm, mode, stiffness, p_gains, d_gains, error_scale, iterations):
    """Apply the `controller` config block to the compliance controller."""
    arm.set_control_mode(mode)
    arm.update_selection_matrix(np.ones(6))
    arm.update_stiffness(np.asarray(stiffness, dtype=float))
    arm.update_pd_gains(p_gains, d_gains)
    arm.set_solver_parameters(error_scale=error_scale, iterations=iterations)


def optional_limit(limits, key, ceiling):
    """A finite positive optional `limits` value no larger than ceiling, or None when absent."""
    value = limits.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 < value <= ceiling:
        raise ValueError(f"limits.{key} must be a finite number in (0, {ceiling}]")
    return float(value)


def rotation_matrix(rotation_vector):
    """Rodrigues: 3x3 rotation matrix of a rotation vector [rad]."""
    v = np.asarray(rotation_vector, dtype=float)
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def teleop_pivot(cfg):
    """teleop.rotation_pivot_tool0_m as an array [m, tool0 frame], or None when absent.

    Requires teleop.enable_rotation and limits.max_orientation_deviation_deg; the pivot must be
    0.05 to 1 m from tool0.
    """
    value = cfg["teleop"].get("rotation_pivot_tool0_m")
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in value) or
            not 0.05 <= np.linalg.norm(value) <= 1.0):
        raise ValueError("teleop.rotation_pivot_tool0_m must be three finite numbers [m], 0.05 to 1 m from tool0")
    if cfg["teleop"]["enable_rotation"] is not True or cfg["limits"].get("max_orientation_deviation_deg") is None:
        raise ValueError("teleop.rotation_pivot_tool0_m requires teleop.enable_rotation: true and "
                         "limits.max_orientation_deviation_deg")
    return np.asarray(value, dtype=float)


def make_tracker(limits, dt):
    """Build the TargetTracker from the `limits` config block."""
    linear_velocity = limits["max_linear_velocity"]
    angular_velocity = np.deg2rad(limits["max_angular_velocity_deg"])
    limiter = DeltaActionLimiter(
        max_delta_translation=linear_velocity * dt,
        max_delta_rotation=angular_velocity * dt,
        max_linear_velocity=linear_velocity,
        max_linear_acceleration=limits["max_linear_acceleration"],
        max_angular_velocity=angular_velocity,
        max_angular_acceleration=np.deg2rad(limits["max_angular_acceleration_deg"]))
    workspace = limits["workspace"]
    bound_deg = optional_limit(limits, "max_orientation_deviation_deg", 180.0)
    return TargetTracker(
        limiter, dt,
        workspace_min=[workspace[axis][0] for axis in "xyz"],
        workspace_max=[workspace[axis][1] for axis in "xyz"],
        max_tracking_error=limits["max_tracking_error"],
        max_orientation_deviation=None if bound_deg is None else np.deg2rad(bound_deg))


def select_home(cfg, home_config=None, pose=None, default_config=None):
    """Return cfg with home.joints replaced by a named pose, as scripts/go_home.py reads them.

    home_config is a YAML file with home.joints and a poses section; pose is 'home' or a
    name from that section. With neither given, cfg is returned unchanged.
    """
    if home_config is None and pose is None:
        return cfg
    path = home_config or default_config
    name = pose or "home"
    joints = go_home.target_joints(yaml.safe_load(path.read_text()), name)
    print(f"Home selected for this launch: {name} ({path}); LEFT+RIGHT hold returns Home; "
          "startup does not move Home.", flush=True)
    return dict(cfg, home=dict(cfg["home"], joints=joints.tolist()))


def valid_pose(pose):
    try:
        p = np.asarray(pose, dtype=float)
        return p.shape == (7,) and bool(np.isfinite(p).all()) and np.linalg.norm(p[3:]) > 1e-8
    except (TypeError, ValueError):
        return False


def valid_state(state):
    try:
        w = np.asarray(state.wrench, dtype=float)
        return valid_pose(state.pose) and w.shape == (6,) and bool(np.isfinite(w).all())
    except (AttributeError, TypeError, ValueError):
        return False


class SpaceMouseController:
    """Each tick: read the mouse and robot, pick a mode from the buttons, command one limited step.

    on_publish(controller, target) is an optional observer called after every target sent to
    the arm. It can read last_state, last_delta, last_reason, mode, tracker and
    target_management to record diagnostics; it must not block.
    """

    # Chord presses arrive as separate HID reports: wait this long before a solo LEFT starts the policy.
    policy_button_grace_s = 0.2

    def __init__(self, cfg, arm, mouse, policy: Policy | None = None, clock=rospy.get_time, on_publish=None):
        self.arm = arm
        self.mouse = mouse
        self.policy = policy
        self.clock = clock
        self.on_publish = on_publish

        self.rate_hz = cfg["control"]["rate_hz"]
        self.dt = 1.0 / self.rate_hz
        limits = cfg["limits"]
        # Policy-only overrides; teleoperation and homing always keep both limits.
        self.policy_tracking_cap_enabled = limits.get("policy_tracking_cap_enabled", True)
        self.policy_acceleration_limit_enabled = limits.get("policy_acceleration_limit_enabled", True)
        if type(self.policy_tracking_cap_enabled) is not bool or type(self.policy_acceleration_limit_enabled) is not bool:
            raise ValueError("limits.policy_tracking_cap_enabled / policy_acceleration_limit_enabled must be true or false")
        self.tracker = make_tracker(limits, self.dt)
        # Translation speed cap [m/s per axis] for the steps of a rotating policy (Policy.uses_rotation);
        # None keeps max_linear_velocity, which a translation-only policy always uses.
        cap = optional_limit(limits, "policy_max_linear_velocity", 0.25)
        self.policy_linear_velocity = cap if getattr(policy, "uses_rotation", False) is True else None

        options = PolicyTargetManager.validate(cfg.get("policy_target_management"))
        if options is not None and not self.policy_acceleration_limit_enabled:
            raise ValueError("policy_target_management requires acceleration limiting")
        self.target_management = PolicyTargetManager(options) if options is not None else None

        teleop = cfg["teleop"]
        self.teleop_lead = np.array(3 * [teleop["max_lead"]] + 3 * [np.deg2rad(teleop["max_lead_angle_deg"])])
        if not teleop["enable_rotation"]:
            self.teleop_lead[3:] = 0.0
        self.teleop_pivot = teleop_pivot(cfg)

        # Set on the arm in run(), immediately before the F/T zero; None leaves the controller's payload.
        self.payload = payload_settings(cfg)
        self.payload_result = None

        self.max_force = cfg["safety"]["max_force"]
        self.max_torque = cfg["safety"]["max_torque"]

        home = cfg["home"]
        self.home_pose = np.asarray(arm.end_effector(joint_angles=home["joints"]), dtype=float)
        self.home_linear_speed = home["max_linear_speed"]
        self.home_angular_speed = np.deg2rad(home["max_angular_speed_deg"])
        self.home_position_tolerance = home["position_tolerance"]
        self.home_orientation_tolerance = np.deg2rad(home["orientation_tolerance_deg"])
        if not self.tracker.in_workspace(self.home_pose[:3]):
            rospy.logwarn(f"Home position {self.home_pose[:3].round(3)} is outside the workspace box")
        if limits.get("max_orientation_deviation_deg") is not None:
            # The orientation bound is measured from the Home orientation of this launch.
            self.tracker.orientation_reference = self.home_pose[3:].copy()

        self.policy_ticks = max(1, round(policy.period_s * self.rate_hz)) if policy else 1
        self.right_tap = RightTap()
        self._policy_press_since = None
        self._home_chord = False
        # How often a policy step was withheld, and why. Counters only; no IO on the tick.
        self.hold_counts = dict(held_valid_target=0, no_source_measured=0, expired_measured=0, post_step_expired=0)
        self._last_published = None
        # Diagnostics of the current tick for on_publish.
        self.last_state = None
        self.last_delta = None
        self.last_reason = "normal"
        self.tick_started_s = None
        self.mode = Mode.TELEOP
        self._reset_mode_state()

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------

    def run(self):
        """Activate the compliance controller and run until SPACE/ESC, shutdown or a protective stop."""
        rate = rospy.Rate(self.rate_hz)
        # URServices methods return True whenever use_real_robot is false (Gazebo), so the
        # protective-stop query is only meaningful on the real robot.
        on_real_robot = self.arm.dashboard_services.use_real_robot
        if self.payload is not None:
            self.payload_result = apply_payload(self.arm, self.payload)
            rospy.loginfo(f"Payload set: {self.payload['mass_kg']} kg at {self.payload['center_of_gravity_m']} m")
        self.arm.zero_ft_sensor()
        state = self.read_state()
        self.tracker.reanchor(state.pose)
        if not self.tracker.in_workspace(state.pose[:3]):
            rospy.logwarn(f"Start position {state.pose[:3].round(3)} is outside the workspace box; "
                          "only motion back toward it is allowed")
        if (getattr(self.tracker, "max_orientation_deviation", None) is not None and
                self.tracker.orientation_deviation(state.pose[3:]) > self.tracker.max_orientation_deviation):
            rospy.logwarn("Start orientation is outside the orientation bound around Home; "
                          "only rotation back toward it is allowed")
        self.arm.activate_cartesian_controller()
        try:
            with ExitKeys() as keys:
                if keys.active:
                    rospy.loginfo("Teleoperation active: SPACE or ESC to exit")
                else:
                    rospy.loginfo("Teleoperation active: exit with Ctrl-C (stdin is not a terminal)")
                while not rospy.is_shutdown():
                    if keys.pressed():
                        rospy.loginfo("Exit key pressed")
                        break
                    if on_real_robot and self.arm.dashboard_services.is_protective_stopped():
                        rospy.logerr("Protective stop: exiting")
                        break
                    if (self.payload is not None and on_real_robot and
                            not self.arm.dashboard_services.ur_ros_control_running_on_robot):
                        rospy.logerr("External Control program stopped; a restart resets the payload to the "
                                     "installation default: exiting")
                        break
                    start = time.monotonic()
                    self.tick()
                    if time.monotonic() - start > self.dt:
                        rospy.logwarn_throttle(5, f"Control tick took longer than {self.dt * 1e3:.0f} ms")
                    rate.sleep()
        except rospy.ROSInterruptException:
            pass
        finally:
            try:
                self._policy_press_since = None
                if self.policy:
                    self.policy.deactivate("controller_exit")
                self.arm.activate_joint_trajectory_controller()
            finally:
                if self.policy:
                    self.policy.close()

    def tick(self):
        reading = self.mouse.read()
        state = self.read_state()
        self.tick_started_s = time.monotonic()
        self.last_state, self.last_delta, self.last_reason = state, None, "normal"
        self.tracker.last_step_diagnostics = None
        right_tap = self.right_tap.update(reading.left, reading.right)

        if not valid_state(state):
            self.invalid_state_fault(state)
            return

        if self.mode is Mode.FAULT:
            if right_tap and reading.connected:
                self.arm.zero_ft_sensor()
                self.switch_mode(Mode.TELEOP, self.read_state())
                rospy.loginfo("F/T sensor zeroed, fault cleared")
            self.publish_target(self.tracker.pose)
            return

        fault = self.detect_fault(reading, state)
        if fault:
            rospy.logerr(f"{fault}; holding pose. Tap RIGHT to zero the F/T sensor and resume.")
            self.switch_mode(Mode.FAULT, state)
            self.publish_target(self.tracker.pose)
            return

        mode = self.requested_mode(reading)
        if right_tap:
            self.switch_mode(Mode.TELEOP, state)
            self.arm.zero_ft_sensor()
            self.tracker.reanchor(self.arm.end_effector())
            self._reset_mode_state()
            rospy.loginfo("F/T sensor zeroed, target re-anchored")
            return

        if mode is not self.mode:
            try:
                self.switch_mode(mode, state)
            except Exception as exc:
                if mode is not Mode.POLICY:
                    raise
                self.policy_fault(state, exc)
                return

        if self.mode is Mode.TELEOP:
            delta = self.teleop_delta(reading, state)
        elif self.mode is Mode.POLICY:
            try:
                delta = self.policy_delta(state)
                if delta is None:
                    # Hold without integrating limiter velocity. policy_delta already chose
                    # between keeping the issued target and re-anchoring to the measured pose.
                    if self._hold_live_target and self._policy_expired():
                        self._discard_policy_motion(state)
                    self.publish_target(self.tracker.pose)
                    return
            except Exception as exc:
                self.policy_fault(state, exc)
                return
        elif self.mode is Mode.HOMING:
            delta = self.homing_delta(state)
        else:
            delta = np.zeros(6)
        self.last_delta = delta
        in_policy = self.mode is Mode.POLICY
        if self.target_management is not None and in_policy:
            delta = self.target_management.apply(delta, self.tracker.pose, state.pose)
        speed = ({} if not in_policy or self.policy_linear_velocity is None
                 else dict(linear_velocity_limit=self.policy_linear_velocity))
        if self.mode is Mode.TELEOP and self.teleop_pivot is not None:
            speed["pivot_tool0"] = self.teleop_pivot
        held = self.tracker.pose.copy() if in_policy else None
        try:
            target = self.tracker.step(
                delta, state.pose,
                enforce_tracking_error=not in_policy or self.policy_tracking_cap_enabled,
                enforce_acceleration=not in_policy or self.policy_acceleration_limit_enabled,
                refuse_orientation_limit=in_policy, **speed)
        except (ValueError, FloatingPointError) as exc:
            if in_policy and str(exc) == 'ORIENTATION_BOUND_REACHED':
                self.orientation_bound_fault(state, exc, held)
            else:
                self.policy_fault(state, exc)
            return
        if in_policy:
            try:
                # The step can cross the action deadline after policy_delta's check. Never
                # publish that candidate or its queued remainder.
                if self._policy_expired():
                    self._discard_policy_motion(state, reason="post_step_expired")
                    target = self.tracker.pose
                elif self.target_management is not None:
                    self.target_management.complete_step(target)
            except Exception as exc:
                self.policy_fault(state, exc)
                return
        self.publish_target(target)

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------

    def requested_mode(self, reading):
        if reading.left and reading.right:
            self._policy_press_since = None
            self._home_chord = True
            return Mode.HOMING
        if self._home_chord:
            # After a Home chord, both buttons must be released before anything else starts.
            self._policy_press_since = None
            if reading.left or reading.right:
                return Mode.BUTTON_WAIT
            self._home_chord = False
        if reading.left and self.policy is not None:
            if self._policy_press_since is None:
                self._policy_press_since = self.clock()
            if self.clock() - self._policy_press_since < self.policy_button_grace_s:
                return Mode.BUTTON_WAIT
            return Mode.POLICY
        self._policy_press_since = None
        if reading.left and not self._warned_no_policy:
            rospy.logwarn("LEFT pressed but no policy is loaded")
            self._warned_no_policy = True
        return Mode.TELEOP

    def switch_mode(self, mode, state):
        if not valid_state(state):
            self.invalid_state_fault(state)
            return
        self.last_reason = "mode_switch_reanchor"
        rospy.loginfo(f"Mode {self.mode.value} -> {mode.value}")
        if self.mode is Mode.POLICY and self.policy is not None:
            self.policy.deactivate(mode.value)
        self.mode = mode
        if mode is Mode.FAULT:
            self._policy_press_since = None
        self.tracker.reanchor(state.pose)
        self._reset_mode_state()
        if mode is Mode.POLICY:
            self.policy.reset(state)

    def policy_fault(self, state, error):
        rospy.logerr(f"Policy failed: {error}; holding measured pose")
        self.switch_mode(Mode.FAULT, state)
        self.publish_target(self.tracker.pose)

    def orientation_bound_fault(self, state, error, held):
        """Stop the policy at the orientation bound and hold the target published before the refused step.

        switch_mode re-anchors, which clears the limiter's velocity history; the pose is then set
        back to `held`, so no part of the refused step is published.
        """
        rospy.logerr(f"Policy stopped: {error}; holding the last target. Tap RIGHT to resume teleoperation.")
        self.switch_mode(Mode.FAULT, state)
        self.tracker.pose = np.asarray(held, dtype=float).copy()
        self.last_reason = "orientation_bound_hold"
        self.publish_target(self.tracker.pose)

    def _reset_mode_state(self):
        if self.target_management is not None:
            self.target_management.reset()
        self._teleop_moving = False
        self._teleop_idle_goal = None
        self._policy_step = np.zeros(6)
        self._policy_ticks_left = 0
        self._hold_live_target = False
        self._home_reached = False
        self._warned_no_policy = False

    def teleop_delta(self, reading, state):
        """Delta toward a goal placed relative to the measured pose, not the commanded target.

        While the mouse is deflected the goal leads the measured pose by max_lead times the
        deflection, so the target cannot run away from a robot that lags behind. On release the
        goal becomes the measured pose at that moment and is held until the mouse moves again.

        With teleop_pivot set, a rotation lead turns the measured pose about its pivot point, and a
        delta that rotates is built by pivot_delta.
        """
        lead = reading.twist * self.teleop_lead
        target = self.tracker.pose
        if np.any(lead):
            self._teleop_moving = True
            position = state.pose[:3] + lead[:3]
            if self.teleop_pivot is not None and np.any(lead[3:]):
                lever = self.tracker.rotation_matrix(state.pose[3:]) @ self.teleop_pivot
                position = position + lever - rotation_matrix(lead[3:]) @ lever
            goal = np.concatenate([position,
                                   rotate(state.pose[3:], lead[3:]) if np.any(lead[3:]) else target[3:]])
        else:
            if self._teleop_moving:
                self._teleop_moving = False
                orientation = state.pose[3:] if np.any(self.teleop_lead[3:]) else target[3:]
                self._teleop_idle_goal = np.concatenate([state.pose[:3], orientation])
            goal = target if self._teleop_idle_goal is None else self._teleop_idle_goal
        delta = np.concatenate([goal[:3] - target[:3], rotation_error(goal[3:], target[3:])])
        if self.teleop_pivot is not None and np.any(delta[3:]):
            delta = self.pivot_delta(goal, target)
        return delta

    def pivot_delta(self, goal, target):
        """The target -> goal motion as a pivot translation plus a rotation about the target's pivot
        point, both scaled by one factor s <= 1 so the limiter's magnitude and velocity stages clip
        no axis: [s * shift + lever - R(s * rotation) @ lever, s * rotation].
        """
        limiter = self.tracker.limiter
        caps = np.r_[np.minimum(limiter.max_delta_translation, limiter.max_linear_velocity * self.dt),
                     np.minimum(limiter.max_delta_rotation, limiter.max_angular_velocity * self.dt)]
        lever = self.tracker.rotation_matrix(target[3:]) @ self.teleop_pivot
        rotation = rotation_error(goal[3:], target[3:])
        shift = goal[:3] + self.tracker.rotation_matrix(goal[3:]) @ self.teleop_pivot - target[:3] - lever

        def scaled(s):
            return np.r_[s * shift + lever - rotation_matrix(s * rotation) @ lever, s * rotation]
        s = 1.0
        delta = scaled(s)
        # The tool0 delta is nearly linear in s; a few rescalings bring every axis within its cap.
        for _ in range(20):
            ratio = float(np.max(np.abs(delta) / caps))
            if ratio <= 1.0:
                break
            s *= min(ratio ** -1, 1.0 - 1e-12)
            delta = scaled(s)
        return delta

    def _policy_expired(self):
        """True once the policy's last action may no longer be executed."""
        deadline = self.policy.action_deadline()
        if deadline is None:
            return False
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not np.isfinite(deadline):
            raise ValueError("Policy.action_deadline must return a finite time.monotonic() value or None")
        return time.monotonic() > deadline

    def _discard_policy_motion(self, state, *, reason="expired_measured"):
        """Drop the rest of the current action and hold the measured pose."""
        self._policy_step = np.zeros(6)
        self._policy_ticks_left = 0
        self.tracker.reanchor(state.pose)
        if self.target_management is not None:
            self.target_management.reset()
        self.hold_counts[reason] += 1
        self.last_reason = reason

    def policy_delta(self, state):
        """The delta of this tick, or None to hold. One action is spread over policy_ticks ticks."""
        self._hold_live_target = False
        if self._policy_ticks_left and self._policy_expired():
            self._discard_policy_motion(state)
            # Try a newly delivered action on this same tick; an expired one is never reused.
        if self._policy_ticks_left == 0:
            action = self.policy.act(RobotState(stamp=state.stamp, joints=state.joints, pose=state.pose,
                                                wrench=state.wrench, target=self.tracker.pose.copy()))
            waiting = action is None
            delta = np.zeros(6) if waiting else np.asarray(action, dtype=float)
            if delta.shape != (6,) or not np.isfinite(delta).all():
                raise ValueError("Policy must return six finite Cartesian deltas")
            if self._policy_expired():
                self._discard_policy_motion(state)
                return None
            if waiting:
                self._policy_step = np.zeros(6)
                self._policy_ticks_left = 0
                if self.policy.action_deadline() is None:
                    self._discard_policy_motion(state, reason="no_source_measured")
                else:
                    # The previous action is still valid: keep its target without repeating it,
                    # cancelling its lead or restarting acceleration.
                    self.hold_counts["held_valid_target"] += 1
                    self._hold_live_target = True
                    self.last_reason = "waiting_valid_source_hold"
                return None
            if self.target_management is not None:
                self.target_management.observe(delta, state.pose, self.tracker.pose, time.monotonic())
            self._policy_step = delta / self.policy_ticks
            self._policy_ticks_left = self.policy_ticks
        if self._policy_expired():
            self._discard_policy_motion(state)
            return None
        self._policy_ticks_left -= 1
        return self._policy_step

    def homing_delta(self, state):
        target = self.tracker.pose
        position_error = self.home_pose[:3] - target[:3]
        orientation_error = rotation_error(self.home_pose[3:], target[3:])
        reached = (np.linalg.norm(self.home_pose[:3] - state.pose[:3]) < self.home_position_tolerance and
                   np.linalg.norm(rotation_error(self.home_pose[3:], state.pose[3:])) <
                   self.home_orientation_tolerance)
        if reached and not self._home_reached:
            rospy.loginfo("Home reached")
        self._home_reached = reached
        return np.concatenate([limit_norm(position_error, self.home_linear_speed * self.dt),
                               limit_norm(orientation_error, self.home_angular_speed * self.dt)])

    # ------------------------------------------------------------------
    # Robot I/O
    # ------------------------------------------------------------------

    def invalid_state_fault(self, state=None):
        """Non-finite pose or wrench: stop the policy and hold. Never re-anchor to NaN."""
        if self.mode is Mode.POLICY and self.policy is not None:
            self.policy.deactivate("nonfinite_control_state")
        self._policy_press_since = None
        self.mode = Mode.FAULT
        self._reset_mode_state()
        if hasattr(self.tracker, "limiter"):
            self.tracker.limiter.reset()
        self.last_reason = "invalid_state"
        hold = self._last_published
        if state is not None and valid_pose(getattr(state, "pose", None)):
            hold = np.asarray(state.pose, dtype=float).copy()
            self.tracker.reanchor(hold)
        rospy.logerr_throttle(1, "Invalid measured control state; policy stopped; holding the last finite target if available")
        # With an invalid pose and nothing published yet there is no known safe target: send nothing.
        if hold is not None:
            self.last_reason = "invalid_state_hold"
            self.tracker.pose = hold.copy()
            self.publish_target(hold)

    def publish_target(self, target):
        if not valid_pose(target):
            self.invalid_state_fault()
            return
        self.arm.set_cartesian_target_pose(target)
        self._last_published = np.asarray(target, dtype=float).copy()
        if self.on_publish is not None:
            self.on_publish(self, self._last_published)

    def read_state(self):
        return RobotState(stamp=self.clock(),
                          joints=np.asarray(self.arm.joint_angles(), dtype=float),
                          pose=np.asarray(self.arm.end_effector(), dtype=float),
                          wrench=np.asarray(self.arm.get_wrench(), dtype=float))

    def detect_fault(self, reading, state):
        if not reading.connected:
            return "SpaceMouse disconnected"
        force, torque = np.linalg.norm(state.wrench[:3]), np.linalg.norm(state.wrench[3:])
        if force > self.max_force or torque > self.max_torque:
            return f"F/T limit exceeded (|F|={force:.1f} N, |T|={torque:.2f} Nm)"
        return None


def run_controller(cfg, load_policy=None, setup=None):
    """Connect the mouse and the arm and run the loop until the operator exits.

    load_policy() is called after the ROS node exists and before the arm is touched; it
    returns a Policy (or None). setup(controller) is called once before the loop, for
    example to attach an on_publish observer; if it returns a callable, that is called on exit.
    """
    from ur_control.fzi_cartesian_compliance_controller import CompliantController

    payload_settings(cfg)
    mouse = SpaceMouse(**cfg["spacemouse"])
    policy = cleanup = None
    try:
        rospy.init_node("spacemouse_control_fdcc")
        if load_policy is not None:
            policy = load_policy()
        arm = CompliantController(gripper_type=None, **cfg["robot"])
        if not arm.dashboard_services.activate_ros_control_on_ur():
            raise RuntimeError("Failed to activate ROS control on the UR")
        configure_controller(arm, **cfg["controller"])
        controller = SpaceMouseController(cfg, arm, mouse, policy=policy)
        if setup is not None:
            cleanup = setup(controller)
        controller.run()
    finally:
        try:
            if policy is not None:
                policy.close()
        finally:
            try:
                if cleanup is not None:
                    cleanup()
            finally:
                mouse.close()
