"""Payload block of the controller YAML (no robot, no ROS master).

Run inside the container with the workspace sourced:
  python3 -m unittest discover -s osx_ur5e/tests -p test_payload_settings.py
"""

import unittest
from pathlib import Path

import yaml

from osx_ur5e.payload import payload_settings

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/control_fdcc.yaml").read_text())


class PayloadSettingsTests(unittest.TestCase):
    def test_shipped_payload(self):
        self.assertEqual(payload_settings(CONFIG), dict(mass_kg=2.0, center_of_gravity_m=[0.004, -0.002, 0.080]))

    def test_absent_and_invalid(self):
        self.assertIsNone(payload_settings({}))
        for block in (dict(mass_kg=0.0, center_of_gravity_m=[0, 0, 0]), dict(mass_kg=6.0, center_of_gravity_m=[0, 0, 0]),
                      dict(mass_kg=1.0, center_of_gravity_m=[0, 0, 0.7]), dict(mass_kg=1.0)):
            with self.subTest(block=block), self.assertRaises(ValueError):
                payload_settings(dict(payload=block))


if __name__ == "__main__":
    unittest.main()
