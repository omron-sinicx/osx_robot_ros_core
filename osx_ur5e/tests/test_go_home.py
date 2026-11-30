"""go_home planning tests (no robot, no ROS master).

Run inside the container with the workspace sourced:
  python3 -m unittest discover -s osx_ur5e/tests -p test_go_home.py
"""

import math
import unittest
from pathlib import Path

import numpy as np
import yaml

from osx_ur5e import go_home

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/control_fdcc.yaml").read_text())


class GoHomeTests(unittest.TestCase):
    def test_shipped_config_has_home_and_test1(self):
        home = go_home.target_joints(CONFIG)
        np.testing.assert_array_equal(home, CONFIG["home"]["joints"])
        self.assertEqual(go_home.target_joints(CONFIG, "test1").shape, (6,))
        limits = go_home.settings(CONFIG)
        self.assertEqual(limits["max_joint_delta_deg"], 40.0)

    def test_unknown_or_malformed_pose_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown pose 'nowhere'.*home, test1"):
            go_home.target_joints(CONFIG, "nowhere")
        with self.assertRaises(ValueError):
            go_home.target_joints(dict(home=dict(joints=[0, 0, 0])))
        with self.assertRaises(ValueError):
            go_home.target_joints(dict(home=dict(joints=[0, 0, 0, 0, 0, float("nan")])))

    def test_delta_cap(self):
        limits = go_home.settings(CONFIG)
        target = np.zeros(6)
        near = np.radians([0, 39.9, 0, 0, 0, 0])
        far = np.radians([0, 0, -40.1, 0, 0, 0])
        self.assertTrue(go_home.plan(near, target, limits)["within_cap"])
        result = go_home.plan(far, target, limits)
        self.assertFalse(result["within_cap"])
        self.assertAlmostEqual(result["max_delta_deg"], 40.1)
        self.assertIn("over the cap", go_home.describe(result, ["j"] * 6, "home"))
        self.assertTrue(go_home.plan(far, target, go_home.settings(CONFIG, max_delta_deg=45))["within_cap"])

    def test_duration_respects_speed_and_acceleration_limits(self):
        limits = go_home.settings(CONFIG)
        delta = math.radians(30)
        result = go_home.plan(np.zeros(6), np.r_[delta, np.zeros(5)], limits)
        peak_speed = 1.875 * delta / result["duration_s"]
        peak_acceleration = 5.774 * delta / result["duration_s"] ** 2
        self.assertLessEqual(math.degrees(peak_speed), limits["max_joint_speed_deg"] + 1e-9)
        self.assertLessEqual(math.degrees(peak_acceleration), limits["max_joint_acceleration_deg"] + 1e-9)
        faster = go_home.plan(np.zeros(6), np.r_[delta, np.zeros(5)], go_home.settings(CONFIG, speed_scale=2.0))
        self.assertLess(faster["duration_s"], result["duration_s"])
        # A tiny move still takes the minimum duration.
        self.assertEqual(go_home.plan(np.zeros(6), np.full(6, 1e-4), limits)["duration_s"], limits["min_duration_s"])

    def test_invalid_limits_and_missing_state(self):
        with self.assertRaises(ValueError):
            go_home.settings(CONFIG, speed_scale=3.0)
        with self.assertRaises(ValueError):
            go_home.settings(CONFIG, max_delta_deg=0)
        with self.assertRaises(ValueError):
            go_home.plan([float("nan")] * 6, np.zeros(6), go_home.settings(CONFIG))

    def test_interpolation_matches_the_quintic(self):
        start, goal = np.zeros(6), np.ones(6)
        np.testing.assert_allclose(go_home.interpolate(start, goal, 0), start)
        np.testing.assert_allclose(go_home.interpolate(start, goal, 0.5), np.full(6, 0.5))
        np.testing.assert_allclose(go_home.interpolate(start, goal, 1), goal)
        np.testing.assert_allclose(go_home.interpolate(start, goal, 7), goal)
        self.assertLess(go_home.interpolate(start, goal, 0.1)[0], 0.1)   # slow start


if __name__ == "__main__":
    unittest.main()
