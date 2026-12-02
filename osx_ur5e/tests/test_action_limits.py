"""DeltaActionLimiter linear velocity override (no robot, no ROS master).

Run inside the container with the workspace sourced:
  python3 -m unittest discover -s osx_ur5e/tests -p test_action_limits.py
"""

import unittest

import numpy as np

from osx_ur5e.action_limits import DeltaActionLimiter

DT = 0.01


def limiter(velocity=0.05):
    return DeltaActionLimiter(max_delta_translation=velocity * DT, max_delta_rotation=np.deg2rad(30.0) * DT,
                              max_linear_velocity=velocity, max_linear_acceleration=5.0,
                              max_angular_velocity=np.deg2rad(30.0), max_angular_acceleration=np.deg2rad(1440.0))


class LinearVelocityOverrideTests(unittest.TestCase):
    def test_none_is_the_configured_limit(self):
        a, b = limiter(), limiter()
        rng = np.random.default_rng(0)
        for _ in range(100):
            translation, rotation = rng.uniform(-0.002, 0.002, 3), rng.uniform(-0.004, 0.004, 3)
            for x, y in zip(a.clip(translation, rotation, DT), b.clip(translation, rotation, DT, max_linear_velocity=None)):
                np.testing.assert_array_equal(x, y)

    def test_override_equals_a_limiter_built_with_that_limit(self):
        base, built = limiter(), limiter(0.13)
        rng = np.random.default_rng(1)
        for _ in range(100):
            translation, rotation = rng.uniform(-0.002, 0.002, 3), rng.uniform(-0.004, 0.004, 3)
            overridden = base.clip(translation, rotation, DT, max_delta_translation=0.13 * DT, max_linear_velocity=0.13)
            for x, y in zip(overridden, built.clip(translation, rotation, DT)):
                np.testing.assert_array_equal(x, y)
        self.assertGreater(np.abs(base._prev_linear_velocity).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
