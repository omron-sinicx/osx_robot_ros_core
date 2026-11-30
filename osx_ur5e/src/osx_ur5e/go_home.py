"""Planning helpers for scripts/go_home.py: a joint-space move to a saved pose.

Pure functions only (no ROS, no robot), so they can be unit tested.
"""

import math

import numpy as np

JOINT_COUNT = 6


def target_joints(cfg, pose="home"):
    """Joint target in radians. "home" is home.joints; other names come from poses."""
    if pose == "home":
        joints = cfg["home"]["joints"]
    else:
        poses = cfg.get("poses") or {}
        if pose not in poses:
            raise ValueError(f"Unknown pose '{pose}'. Available: {', '.join(['home', *poses])}")
        joints = poses[pose]
    joints = np.asarray(joints, dtype=float)
    if joints.shape != (JOINT_COUNT,) or not np.isfinite(joints).all():
        raise ValueError(f"Pose '{pose}' must be {JOINT_COUNT} finite joint angles in radians")
    return joints


def settings(cfg, max_delta_deg=None, speed_scale=1.0):
    """Limits from the go_home section, with optional per-run overrides."""
    section = cfg.get("go_home") or {}
    values = dict(
        max_joint_delta_deg=float(section.get("max_joint_delta_deg", 40.0) if max_delta_deg is None else max_delta_deg),
        max_joint_speed_deg=float(section.get("max_joint_speed_deg", 3.0)) * float(speed_scale),
        max_joint_acceleration_deg=float(section.get("max_joint_acceleration_deg", 6.0)),
        min_duration_s=float(section.get("min_duration_s", 5.0)))
    if not all(math.isfinite(v) and v > 0 for v in values.values()):
        raise ValueError("go_home limits must be finite and positive")
    if not 0.1 <= speed_scale <= 2.0:
        raise ValueError("speed scale must be within [0.1, 2]")
    return values


def plan(current, target, limits):
    """Describe the move: per-joint deltas, the delta cap check and the duration.

    The trajectory controller interpolates a quintic with zero start/end velocity
    and acceleration. Its peak speed is 1.875 * delta / T and its peak acceleration
    is 5.774 * delta / T^2, which gives the duration for the configured limits.
    """
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    if current.shape != (JOINT_COUNT,) or not np.isfinite(current).all():
        raise ValueError("Current joint angles are not available")
    delta = target - current
    largest = float(np.max(np.abs(delta)))
    speed = math.radians(limits["max_joint_speed_deg"])
    acceleration = math.radians(limits["max_joint_acceleration_deg"])
    duration = max(limits["min_duration_s"], 1.875 * largest / speed, math.sqrt(5.774 * largest / acceleration))
    cap = limits["max_joint_delta_deg"]
    return dict(current=current, target=target, delta_deg=np.degrees(delta),
                max_delta_deg=math.degrees(largest), cap_deg=cap,
                within_cap=math.degrees(largest) <= cap, duration_s=duration)


def interpolate(current, target, fraction):
    """Joint angles at a fraction [0, 1] of the move time, on the same quintic."""
    u = min(1.0, max(0.0, float(fraction)))
    s = u ** 3 * (10 + u * (-15 + 6 * u))
    return np.asarray(current, dtype=float) + s * (np.asarray(target, dtype=float) - np.asarray(current, dtype=float))


def describe(result, joint_names, pose):
    """Human-readable summary of a plan."""
    lines = [f"Target pose: {pose}",
             f"{'joint':<22}{'current [deg]':>15}{'target [deg]':>15}{'move [deg]':>13}"]
    for name, now, goal, move in zip(joint_names, np.degrees(result["current"]),
                                     np.degrees(result["target"]), result["delta_deg"]):
        flag = "  <-- over the cap" if abs(move) > result["cap_deg"] else ""
        lines.append(f"{name:<22}{now:>15.2f}{goal:>15.2f}{move:>13.2f}{flag}")
    lines.append(f"Largest joint move: {result['max_delta_deg']:.2f} deg (cap {result['cap_deg']:.1f} deg). "
                 f"Planned duration: {result['duration_s']:.1f} s.")
    return "\n".join(lines)
