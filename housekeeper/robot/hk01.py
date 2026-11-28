"""Python interface for the HK-01 robot.

Every other module (scripts, Gymnasium environments) talks to the robot through
this class instead of using raw MuJoCo indices, so the MJCF can change without
breaking the rest of the code.

It provides:
    - differential-drive control: set_velocity(v, w), stop()
    - sensors: read_lidar(), read_wheel_speeds(), read_odometry(), read_imu(),
      bumper_pressed()
    - appearance: set_expression(), set_action_light(), set_led_color()
    - ground truth for debugging and reward computation: true_pose()

Sensor values are refreshed by mujoco.mj_step() / mujoco.mj_forward().
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

# --------------------------------------------------------------------------- #
#  Asset paths
# --------------------------------------------------------------------------- #
ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
HK01_XML = ASSETS_DIR / "robots" / "hk01" / "hk01.xml"
TEST_ARENA_XML = ASSETS_DIR / "scenes" / "test_arena.xml"

# --------------------------------------------------------------------------- #
#  Physical constants (must match hk01.xml)
# --------------------------------------------------------------------------- #
WHEEL_RADIUS = 0.075     # m
TRACK_WIDTH = 0.45       # m, distance between the two drive wheels
MAX_WHEEL_SPEED = 8.0    # rad/s (actuator ctrlrange)
MAX_LINEAR_SPEED = WHEEL_RADIUS * MAX_WHEEL_SPEED  # 0.6 m/s
NUM_LIDAR_BEAMS = 16
LIDAR_RANGE = 4.0        # m
LIDAR_SITE_RADIUS = 0.26 # m, beams start this far from the robot centre
HULL_RADIUS = 0.25       # m, collision radius
# A contact counts as a NEW collision only after this long without touching anything
# (a single bump produces many on/off contacts at the physics rate).
COLLISION_DEBOUNCE_S = 0.5
# Spinning in place with both wheels at full speed (about 2.67 rad/s)
MAX_ANGULAR_SPEED = 2.0 * MAX_LINEAR_SPEED / TRACK_WIDTH
# Beam i points at LIDAR_ANGLES[i] in the robot frame (0 = forward, positive = left)
LIDAR_ANGLES = np.arange(NUM_LIDAR_BEAMS) * (2.0 * np.pi / NUM_LIDAR_BEAMS)


# --------------------------------------------------------------------------- #
#  Differential-drive kinematics (pure functions)
# --------------------------------------------------------------------------- #
def twist_to_wheel_speeds(v: float, w: float) -> tuple[float, float]:
    """Convert a body twist (v [m/s], w [rad/s]) to (left, right) wheel speeds [rad/s].

    If a wheel would exceed its limit, BOTH are scaled down by the same factor, so
    the robot still follows the requested curve (same v/w ratio), just more slowly.
    Clipping each wheel separately would change the trajectory.
    """
    left = (v - w * TRACK_WIDTH / 2.0) / WHEEL_RADIUS
    right = (v + w * TRACK_WIDTH / 2.0) / WHEEL_RADIUS
    scale = max(1.0, abs(left) / MAX_WHEEL_SPEED, abs(right) / MAX_WHEEL_SPEED)
    return left / scale, right / scale


def wheel_speeds_to_twist(left: float, right: float) -> tuple[float, float]:
    """Inverse of twist_to_wheel_speeds: (left, right) [rad/s] -> (v, w)."""
    v = WHEEL_RADIUS * (right + left) / 2.0
    w = WHEEL_RADIUS * (right - left) / TRACK_WIDTH
    return v, w

# --------------------------------------------------------------------------- #
#  Status light colours, one per high-level action (RGB in [0, 1])
# --------------------------------------------------------------------------- #
ACTION_COLORS: dict[str, tuple[float, float, float]] = {
    "idle":        (0.30, 0.60, 1.00),  # soft blue
    "wait":        (0.15, 0.35, 1.00),  # blue
    "approach":    (0.20, 0.90, 0.35),  # green
    "follow":      (0.20, 0.90, 0.35),  # green
    "offer_help":  (0.10, 0.95, 0.95),  # cyan
    "move_away":   (1.00, 0.80, 0.10),  # yellow
    "alert":       (1.00, 0.12, 0.10),  # red
    "return_home": (1.00, 1.00, 1.00),  # white
}


# --------------------------------------------------------------------------- #
#  Facial expressions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Expression:
    """Parameters of one facial expression shown on the head screen."""

    eye_size: tuple[float, float]           # (half-width, half-height) of each eye, m
    eye_z_offset: float                     # vertical shift of the eyes, m
    mouth: str | None                       # "smile", "frown", "flat" or None
    brows: bool                             # show worried eyebrows
    color: tuple[float, float, float]       # colour of the face elements


FACE_CYAN = (0.35, 0.85, 1.00)

EXPRESSIONS: dict[str, Expression] = {
    "neutral":   Expression((0.022, 0.032), 0.000, "flat",  False, FACE_CYAN),
    "happy":     Expression((0.025, 0.013), 0.008, "smile", False, FACE_CYAN),
    "attentive": Expression((0.026, 0.040), 0.004, None,    False, (0.55, 0.95, 1.00)),
    "concerned": Expression((0.020, 0.026), -0.004, "frown", True, (1.00, 0.72, 0.25)),
    "alert":     Expression((0.030, 0.030), 0.000, "flat",  True,  (1.00, 0.20, 0.15)),
    "sleeping":  Expression((0.022, 0.004), -0.010, None,   False, (0.20, 0.35, 0.60)),
}

_MOUTH_GEOMS = {
    "smile": ("hk01_mouth_smile_l", "hk01_mouth_smile_c", "hk01_mouth_smile_r"),
    "frown": ("hk01_mouth_frown_l", "hk01_mouth_frown_c", "hk01_mouth_frown_r"),
    "flat":  ("hk01_mouth_flat",),
}
_BROW_GEOMS = ("hk01_brow_left", "hk01_brow_right")
_EYE_GEOMS = ("hk01_eye_left", "hk01_eye_right")
_LED_GEOMS = ("hk01_led_waist", "hk01_led_chest", "hk01_led_ear_left", "hk01_led_ear_right", "hk01_led_antenna")
_FLOOR_GLOW_LIGHT = "hk01_floor_glow"
_FLOOR_GLOW_INTENSITY = 0.5


class HK01:
    """Handle to an HK-01 robot inside a compiled MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        def geom_id(name: str) -> int:
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

        self._eye_ids = [geom_id(n) for n in _EYE_GEOMS]
        self._eye_base_pos = model.geom_pos[self._eye_ids].copy()
        self._mouth_ids = {k: [geom_id(n) for n in names] for k, names in _MOUTH_GEOMS.items()}
        self._brow_ids = [geom_id(n) for n in _BROW_GEOMS]
        self._led_ids = [geom_id(n) for n in _LED_GEOMS]
        self._glow_light_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, _FLOOR_GLOW_LIGHT)

        self._body_id = model.body("hk01").id
        self._actuator_ids = [model.actuator(f"hk01_wheel_{side}_vel").id for side in ("left", "right")]
        # Addresses in data.sensordata, resolved once to keep sensor reads cheap.
        self._lidar_adr = np.array(
            [model.sensor(f"hk01_lidar_{i:02d}").adr[0] for i in range(NUM_LIDAR_BEAMS)]
        )

        self.expression = "neutral"
        self.action_light = "idle"
        self.set_expression("neutral")
        self.set_action_light("idle")

    # ------------------------------------------------------------------ #
    #  Driving
    # ------------------------------------------------------------------ #
    def set_velocity(self, v: float, w: float) -> tuple[float, float]:
        """Command a forward speed v [m/s] and a turn rate w [rad/s] (positive = left).

        The command persists until changed. Returns the (v, w) actually commanded
        after applying the speed limits.
        """
        self.set_wheel_speeds(*twist_to_wheel_speeds(v, w))
        return self.commanded_velocity()

    def set_wheel_speeds(self, left: float, right: float) -> None:
        """Command each wheel's angular speed [rad/s] directly."""
        limited = np.clip((left, right), -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)
        self.data.ctrl[self._actuator_ids] = limited

    def commanded_velocity(self) -> tuple[float, float]:
        """Current command expressed as a body twist (v, w)."""
        left, right = self.data.ctrl[self._actuator_ids]
        return wheel_speeds_to_twist(float(left), float(right))

    def stop(self) -> None:
        self.set_wheel_speeds(0.0, 0.0)

    # ------------------------------------------------------------------ #
    #  Sensors (what a real robot could measure)
    # ------------------------------------------------------------------ #
    def read_lidar(self) -> np.ndarray:
        """16 distances [m] measured from the beam origins, see LIDAR_ANGLES.

        Beams that hit nothing report LIDAR_RANGE. The free gap between the robot
        hull and an obstacle is roughly distance + (LIDAR_SITE_RADIUS - HULL_RADIUS).
        """
        raw = self.data.sensordata[self._lidar_adr].copy()
        raw[raw < 0] = LIDAR_RANGE
        return np.minimum(raw, LIDAR_RANGE)

    def read_wheel_speeds(self) -> tuple[float, float]:
        """Encoder readings: (left, right) wheel angular speeds [rad/s]."""
        return (float(self.data.sensor("hk01_wheel_left_vel").data[0]),
                float(self.data.sensor("hk01_wheel_right_vel").data[0]))

    def read_odometry(self) -> tuple[float, float]:
        """(v, w) estimated from the wheel encoders (wrong if the wheels slip or stall)."""
        return wheel_speeds_to_twist(*self.read_wheel_speeds())

    def read_imu(self) -> tuple[np.ndarray, np.ndarray]:
        """(accelerometer [m/s^2], gyroscope [rad/s]) in the robot frame."""
        return (self.data.sensor("hk01_accel").data.copy(),
                self.data.sensor("hk01_gyro").data.copy())

    def bumper_force(self) -> float:
        """Total contact force on the hull [N]. 0 when not touching anything."""
        return float(self.data.sensor("hk01_bumper").data[0])

    def bumper_pressed(self) -> bool:
        return self.bumper_force() > 0.0

    # ------------------------------------------------------------------ #
    #  Ground truth (NOT available to a real robot: debugging and rewards)
    # ------------------------------------------------------------------ #
    def true_pose(self) -> tuple[float, float, float]:
        """Exact (x, y, yaw) of the robot in the world frame."""
        pos = self.data.xpos[self._body_id]
        rot = self.data.xmat[self._body_id]
        return float(pos[0]), float(pos[1]), float(np.arctan2(rot[3], rot[0]))

    def reset_pose(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Teleport the robot to (x, y, yaw), at rest and with the wheels stopped."""
        joint = self.model.joint("hk01_root")
        qpos_adr, qvel_adr = joint.qposadr[0], joint.dofadr[0]
        self.data.qpos[qpos_adr:qpos_adr + 7] = (x, y, 0.0, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        self.data.qvel[qvel_adr:qvel_adr + 6] = 0.0
        for name in ("hk01_wheel_left", "hk01_wheel_right"):
            self.data.qvel[self.model.joint(name).dofadr[0]] = 0.0
        self.stop()
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ #
    #  Appearance (purely visual: does not affect physics)
    # ------------------------------------------------------------------ #
    def set_expression(self, name: str) -> None:
        """Show one of the facial expressions defined in EXPRESSIONS."""
        if name not in EXPRESSIONS:
            raise ValueError(f"Unknown expression '{name}'. Options: {list(EXPRESSIONS)}")
        expr = EXPRESSIONS[name]
        rgb = np.asarray(expr.color)

        # Eyes: resize (ellipsoid half-sizes: depth, width, height), shift and recolour.
        for gid, base_pos in zip(self._eye_ids, self._eye_base_pos):
            self.model.geom_size[gid] = (0.006, expr.eye_size[0], expr.eye_size[1])
            self.model.geom_pos[gid] = base_pos + (0.0, 0.0, expr.eye_z_offset)
            self._set_geom_color(gid, rgb, visible=True)

        # Mouth: show only the selected shape.
        for mouth, ids in self._mouth_ids.items():
            for gid in ids:
                self._set_geom_color(gid, rgb, visible=(mouth == expr.mouth))

        for gid in self._brow_ids:
            self._set_geom_color(gid, rgb, visible=expr.brows)

        self.expression = name

    def set_led_color(self, rgb: tuple[float, float, float]) -> None:
        """Set the colour of all status LEDs and of the floor glow light."""
        rgb = np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0)
        for gid in self._led_ids:
            self._set_geom_color(gid, rgb, visible=True)
        if self._glow_light_id >= 0:
            self.model.light_diffuse[self._glow_light_id] = rgb * _FLOOR_GLOW_INTENSITY

    def set_action_light(self, action: str) -> None:
        """Set the LED colour associated with a high-level action (see ACTION_COLORS)."""
        if action not in ACTION_COLORS:
            raise ValueError(f"Unknown action '{action}'. Options: {list(ACTION_COLORS)}")
        self.set_led_color(ACTION_COLORS[action])
        self.action_light = action

    def _set_geom_color(self, geom_id: int, rgb: np.ndarray, visible: bool) -> None:
        self.model.geom_rgba[geom_id, :3] = rgb
        self.model.geom_rgba[geom_id, 3] = 1.0 if visible else 0.0


def load_test_arena() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the test arena (which includes HK-01) and return (model, data)."""
    model = mujoco.MjModel.from_xml_path(str(TEST_ARENA_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
