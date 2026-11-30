#!/usr/bin/env python3

# The MIT License (MIT)
#
# Copyright (c) 2026 OMRON SINIC X
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Author: Cristian Beltran

"""Teleoperate the UR5e with a 3Dconnexion SpaceMouse under the FZI Cartesian compliance controller.

SpaceMouse Compact buttons:
  LEFT held          run the policy (ignored when no policy is loaded)
  RIGHT tap          zero the F/T sensor, re-anchor the target and clear a fault
  LEFT + RIGHT held  move to the home pose

Keyboard (in the terminal running the script):
  SPACE or ESC       exit; the arm returns to the joint trajectory controller

Usage:
  rosrun osx_ur5e spacemouse_control_fdcc.py                 # teleoperation
  rosrun osx_ur5e spacemouse_control_fdcc.py --pose test1    # Home is a named pose for this launch
  rosrun osx_ur5e spacemouse_control_fdcc.py --mouse-only    # print the mapped mouse input; no ROS/robot
  rosrun osx_ur5e spacemouse_control_fdcc.py --config FILE

This script has no policy. The loop itself lives in osx_ur5e.spacemouse_controller;
a project with a policy calls run_controller() from its own launcher.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from osx_ur5e.keyboard import ExitKeys
from osx_ur5e.spacemouse import SpaceMouse
from osx_ur5e.spacemouse_controller import run_controller, select_home

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config/control_fdcc.yaml"


def run_mouse_only(mouse, period_s=0.1):
    """Print the mapped base_link command until SPACE, ESC or Ctrl-C."""
    previous_count = mouse.report_count
    try:
        with ExitKeys() as keys:
            while not keys.pressed():
                time.sleep(period_s)
                reading = mouse.read()
                count = mouse.report_count
                twist = np.array2string(reading.twist, precision=2, suppress_small=True, sign=" ")
                print(f"twist {twist}  left={int(reading.left)} right={int(reading.right)}  "
                      f"reports/s={(count - previous_count) / period_s:4.0f}  "
                      f"age={reading.report_age_s:5.2f}s  connected={reading.connected}")
                previous_count = count
    except KeyboardInterrupt:
        pass


def main():
    import rospy
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="controller YAML")
    parser.add_argument("--mouse-only", action="store_true", help="print the mapped mouse input; no ROS/robot")
    parser.add_argument("--home-config", type=Path, default=None,
                        help="YAML with home.joints and named poses (default: config/control_fdcc.yaml)")
    parser.add_argument("--pose", default=None,
                        help="Home for this launch: 'home' or a name from the poses section of --home-config")
    args = parser.parse_args(rospy.myargv()[1:])
    cfg = yaml.safe_load(args.config.read_text())

    if args.mouse_only:
        if args.home_config or args.pose:
            parser.error("--mouse-only cannot select a Home")
        mouse = SpaceMouse(**cfg["spacemouse"])
        try:
            run_mouse_only(mouse)
        finally:
            mouse.close()
        return
    run_controller(select_home(cfg, args.home_config, args.pose, DEFAULT_CONFIG))


if __name__ == "__main__":
    main()
