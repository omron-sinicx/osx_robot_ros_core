#!/usr/bin/env python3
"""Move the arm to a saved joint pose with the joint trajectory controller.

The default is a dry run: it reads the current joints, prints the move and exits.
Nothing moves without --execute and a typed confirmation.

  rosrun osx_ur5e go_home.py                       # show the move to home.joints
  rosrun osx_ur5e go_home.py --pose test1          # a pose from the 'poses' section
  rosrun osx_ur5e go_home.py --rviz                # also animate the move in RViz
  rosrun osx_ur5e go_home.py --execute             # move after confirmation

Poses and limits come from config/control_fdcc.yaml (or --home-config). The move is a
straight joint-space interpolation; it is not collision checked. It is refused when
any joint is further than the delta cap from the target, so a large or unexpected
reconfiguration needs an explicit --max-delta-deg.

Stop any program that commands the robot (for example spacemouse_control_fdcc.py)
before using --execute.
"""

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import rospy
import yaml
from sensor_msgs.msg import JointState

from osx_ur5e import go_home
from osx_ur5e.payload import apply_payload, payload_settings
from ur_control.arm import Arm
from ur_control.constants import JOINT_ORDER, JOINT_POSITION_TRAJECTORY_CONTROLLER, ExecutionResult

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/control_fdcc.yaml"
PREVIEW_NAMESPACE = "go_home_preview"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home-config", "--config", dest="config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML with home.joints, the poses section and the go_home limits")
    parser.add_argument("--pose", default="home", help="'home' (home.joints) or a name from the poses section")
    parser.add_argument("--max-delta-deg", type=float, help="per-joint delta cap for this run (default: go_home.max_joint_delta_deg)")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="scale the configured joint speed, 0.1 to 2")
    parser.add_argument("--rviz", action="store_true", help="animate the planned move in RViz; no motion")
    parser.add_argument("--execute", action="store_true", help="move the robot after a typed confirmation")
    return parser.parse_args(argv)


def preview_in_rviz(result):
    """Loop the planned move on a translucent copy of the robot until RViz is closed.

    Publishes joint states for the copy only. The real robot's joint states, TF and
    controllers are not touched.
    """
    latest = rospy.wait_for_message("joint_states", JointState, timeout=3.0)
    publisher = rospy.Publisher(f"{PREVIEW_NAMESPACE}/joint_states", JointState, queue_size=1)
    viewer = subprocess.Popen(["roslaunch", "osx_ur5e", "go_home_preview.launch"])
    print("RViz: the solid robot is the current state; the translucent robot replays the planned move "
          "at 3x speed. Close RViz or press Ctrl-C to continue.", flush=True)
    rate = rospy.Rate(30)
    loop_s = result["duration_s"] / 3.0 + 1.0          # 3x playback, then hold the target for 1 s
    start = rospy.get_time()
    try:
        while viewer.poll() is None and not rospy.is_shutdown():
            fraction = ((rospy.get_time() - start) % loop_s) / (result["duration_s"] / 3.0)
            joints = go_home.interpolate(result["current"], result["target"], fraction)
            message = copy.deepcopy(latest)
            message.header.stamp = rospy.Time.now()
            positions = list(message.position)
            for name, angle in zip(JOINT_ORDER, joints):
                positions[message.name.index(name)] = angle
            message.position = positions
            message.velocity, message.effort = [], []
            publisher.publish(message)
            rate.sleep()
    finally:
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait(timeout=10)
        publisher.unregister()


def main():
    args = parse_arguments(rospy.myargv()[1:])
    cfg = yaml.safe_load(args.config.read_text())
    target = go_home.target_joints(cfg, args.pose)
    limits = go_home.settings(cfg, args.max_delta_deg, args.speed_scale)
    payload = payload_settings(cfg)

    rospy.init_node("go_home")
    # A dry run only reads the joint states: skip_ros_control leaves the pendant
    # program and the controllers as they are.
    arm = Arm(gripper_type=None, skip_ros_control=not args.execute, **cfg["robot"])
    result = go_home.plan(arm.joint_angles(), target, limits)
    print(go_home.describe(result, JOINT_ORDER, args.pose), flush=True)
    print("This is a straight joint-space move and is NOT collision checked.", flush=True)

    if args.rviz:
        preview_in_rviz(result)

    if not result["within_cap"]:
        print("Refused: a joint is further from the target than the cap. Move closer by hand, or pass "
              "--max-delta-deg N after reviewing the whole path.", file=sys.stderr)
        return 1
    if not args.execute:
        print("Dry run: nothing moved. Add --execute to move.")
        return 0

    # Make sure the External Control program on the pendant is running before moving.
    if not arm.dashboard_services.activate_ros_control_on_ur():
        return 0

    if arm.running_controller_name not in (None, JOINT_POSITION_TRAJECTORY_CONTROLLER):
        print(f"Refused: '{arm.running_controller_name}' is running. Stop the program that uses it first.",
              file=sys.stderr)
        return 1
    # Starting External Control resets the payload to the installation default.
    if payload is not None:
        try:
            apply_payload(arm, payload)
        except RuntimeError as error:
            print(f"Refused: {error}", file=sys.stderr)
            return 1
        print(f"Payload set: {payload['mass_kg']} kg at {payload['center_of_gravity_m']} m.", flush=True)
    # Plan again from the current joints: the arm may have moved during the preview.
    result = go_home.plan(arm.joint_angles(), target, limits)
    if not result["within_cap"]:
        print("Refused: the arm moved and is now outside the delta cap.", file=sys.stderr)
        return 1
    answer = input(f"Move to '{args.pose}' in {result['duration_s']:.1f} s? Keep the pendant stop within reach. "
                   "Type 'yes' to move: ")
    if answer.strip().lower() != "yes":
        print("Cancelled: nothing moved.")
        return 0
    zeros = [0.0] * len(JOINT_ORDER)
    outcome = arm.set_joint_positions(result["duration_s"], target, velocities=zeros, accelerations=zeros, wait=True)
    error = float(abs(arm.joint_angles() - target).max())
    print(f"Result: {outcome.name}. Largest remaining joint error: {error * 57.2958:.3f} deg.")
    return 0 if outcome == ExecutionResult.DONE else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (rospy.ROSException, ValueError) as error:
        sys.exit(f"go_home: {error}")
