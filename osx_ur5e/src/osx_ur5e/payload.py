"""Payload of the mounted tool, set on the UR controller from the controller YAML.

The UR controller compensates the wrench with the installation's default payload, which it
re-applies whenever the External Control program starts. Setting the payload after the program
runs, and before the F/T zero, makes the compensation match the tool.
"""

import math
import time

KEYS = frozenset({"mass_kg", "center_of_gravity_m"})
MAX_MASS_KG = 5.0
MAX_COG_M = 0.5
# Wait after a successful set before the caller zeros the F/T sensor.
SETTLE_S = 0.5


def payload_settings(cfg):
    """The validated `payload` block {mass_kg, center_of_gravity_m (tool0 frame)}, or None when absent."""
    value = cfg.get("payload")
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != KEYS:
        raise ValueError("payload needs exactly mass_kg and center_of_gravity_m")
    mass, cog = value["mass_kg"], value["center_of_gravity_m"]
    number = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    if not number(mass) or not 0 < mass <= MAX_MASS_KG:
        raise ValueError(f"payload.mass_kg must be a finite number in (0, {MAX_MASS_KG}] kg")
    if (not isinstance(cog, (list, tuple)) or len(cog) != 3 or not all(number(v) for v in cog)
            or math.sqrt(sum(v * v for v in cog)) > MAX_COG_M):
        raise ValueError(f"payload.center_of_gravity_m must be three finite numbers within {MAX_COG_M} m of tool0")
    return dict(mass_kg=float(mass), center_of_gravity_m=[float(v) for v in cog])


def apply_payload(arm, payload, *, sleep=None, clock=time.monotonic):
    """Set `payload` through the driver's ur_hardware_interface/set_payload service and wait SETTLE_S.

    Raises RuntimeError unless ROS control is running and the service reports success. Without a
    real robot (Gazebo) nothing is sent. Returns a record of the call.
    """
    services = arm.dashboard_services
    record = dict(requested=dict(payload), service="ur_hardware_interface/set_payload", settle_s=SETTLE_S)
    if not services.use_real_robot:
        return dict(record, applied=False, reason="no real robot (use_real_robot is false)")
    if not services.activate_ros_control_on_ur():
        raise RuntimeError("Payload not set: the External Control program is not running")
    from ur_control import conversions
    proxy = services.set_payload_srv
    # ur_msgs/SetPayload names the mass field `mass` or `payload` depending on its version.
    slots = getattr(getattr(proxy, "request_class", None), "__slots__", None)
    mass_field = "mass" if isinstance(slots, (list, tuple)) and "mass" in slots else "payload"
    record["mass_field"] = mass_field
    try:
        response = proxy(**{mass_field: payload["mass_kg"],
                            "center_of_gravity": conversions.to_vector3(payload["center_of_gravity_m"])})
    except Exception as exc:
        raise RuntimeError(f"Payload not set: ur_hardware_interface/set_payload failed: {exc}") from exc
    if getattr(response, "success", None) is not True:
        raise RuntimeError(f"Payload not set: ur_hardware_interface/set_payload reported {response!r}")
    applied = clock()
    (time.sleep if sleep is None else sleep)(SETTLE_S)
    return dict(record, applied=True, response_success=True, applied_monotonic_s=applied)
