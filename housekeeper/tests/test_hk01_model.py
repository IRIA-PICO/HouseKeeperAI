"""Validation tests for the HK-01 MJCF model in the test arena.

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests -v
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from housekeeper.robot.hk01 import (
    EXPRESSIONS,
    ACTION_COLORS,
    HK01,
    LIDAR_RANGE,
    NUM_LIDAR_BEAMS,
    TRACK_WIDTH,
    WHEEL_RADIUS,
    load_test_arena,
)

FLOOR_CONTACT_GEOMS = {"hk01_wheel_left", "hk01_wheel_right", "hk01_caster_front", "hk01_caster_back"}


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def sim():
    model, data = load_test_arena()
    return model, data


def step(model, data, seconds: float, left: float = 0.0, right: float = 0.0) -> None:
    """Simulate `seconds` with constant wheel speed targets (rad/s)."""
    data.ctrl[:] = (left, right)
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)


def base_pose(data) -> tuple[np.ndarray, float]:
    """Return (xyz position, yaw) of the robot root body."""
    pos = data.body("hk01").xpos.copy()
    rot = data.body("hk01").xmat.reshape(3, 3)
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    return pos, yaw


def sensor(data, name: str) -> np.ndarray:
    return data.sensor(name).data.copy()


# --------------------------------------------------------------------------- #
#  Model structure
# --------------------------------------------------------------------------- #
def test_mass_and_structure(sim):
    model, _ = sim
    mass = model.body_subtreemass[model.body("hk01").id]
    assert 18.0 < mass < 28.0, f"unexpected total mass {mass:.1f} kg"
    assert model.nu == 2, "HK-01 must have exactly two wheel actuators"
    lidar = [i for i in range(model.nsensor) if model.sensor(i).name.startswith("hk01_lidar_")]
    assert len(lidar) == NUM_LIDAR_BEAMS


def test_center_of_mass_is_low(sim):
    model, data = sim
    com_z = data.subtree_com[model.body("hk01").id][2]
    assert com_z < 0.35, f"centre of mass too high ({com_z:.2f} m): robot could tip over"


# --------------------------------------------------------------------------- #
#  Static stability and collisions
# --------------------------------------------------------------------------- #
def test_robot_rests_stably(sim):
    model, data = sim
    pos0, yaw0 = base_pose(data)
    step(model, data, 3.0)
    pos, yaw = base_pose(data)
    assert np.linalg.norm(pos[:2] - pos0[:2]) < 0.005, "robot drifts with zero commands"
    assert abs(pos[2]) < 0.01, "robot is not resting on the floor"
    assert abs(yaw - yaw0) < 0.01
    up = data.body("hk01").xmat.reshape(3, 3)[:, 2]
    assert up[2] > 0.999, "robot is not upright"


def test_only_wheels_and_casters_touch_the_floor(sim):
    model, data = sim
    step(model, data, 1.0)
    assert data.ncon > 0
    for contact in data.contact[: data.ncon]:
        names = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
        assert "floor" in names, f"unexpected contact {names}"
        assert names - {"floor"} <= FLOOR_CONTACT_GEOMS, f"unexpected contact {names}"
    assert sensor(data, "hk01_bumper")[0] == 0.0, "bumper must be silent at rest"


# --------------------------------------------------------------------------- #
#  Differential drive
# --------------------------------------------------------------------------- #
def test_drive_forward_in_a_straight_line(sim):
    model, data = sim
    wheel_speed = 5.0
    step(model, data, 2.0, wheel_speed, wheel_speed)
    pos, yaw = base_pose(data)
    expected_speed = wheel_speed * WHEEL_RADIUS
    measured_speed = sensor(data, "hk01_true_linvel")[0]
    assert pos[0] > 0.5, f"robot only moved {pos[0]:.2f} m forward"
    assert abs(pos[1]) < 0.02 and abs(yaw) < 0.02, "robot does not drive straight"
    assert measured_speed == pytest.approx(expected_speed, rel=0.05)


def test_spin_in_place(sim):
    model, data = sim
    wheel_speed = 4.0
    step(model, data, 1.0, -wheel_speed, wheel_speed)  # left back, right forward -> turn left
    pos, _ = base_pose(data)
    yaw_rate = sensor(data, "hk01_gyro")[2]
    expected_rate = 2 * wheel_speed * WHEEL_RADIUS / TRACK_WIDTH
    assert np.linalg.norm(pos[:2]) < 0.03, "robot should rotate without translating"
    assert yaw_rate == pytest.approx(expected_rate, rel=0.05)


def test_bumper_detects_wall_and_robot_does_not_pass_through(sim):
    model, data = sim
    hit = False
    for _ in range(int(10.0 / model.opt.timestep)):
        data.ctrl[:] = (6.0, 6.0)  # drive towards the east wall (x = 3)
        mujoco.mj_step(model, data)
        hit |= sensor(data, "hk01_bumper")[0] > 0
    pos, _ = base_pose(data)
    assert hit, "bumper never detected the wall"
    assert pos[0] < 3.0 - 0.05 - 0.24, f"robot penetrated the wall (x = {pos[0]:.3f})"


# --------------------------------------------------------------------------- #
#  Sensors
# --------------------------------------------------------------------------- #
def test_lidar_measures_distance_to_walls(sim):
    model, data = sim
    mujoco.mj_forward(model, data)
    site_radius = 0.26
    front = sensor(data, "hk01_lidar_00")[0]   # +x: east wall inner face at x = 2.95
    right = sensor(data, "hk01_lidar_12")[0]   # -y: south wall inner face at y = -2.95
    assert front == pytest.approx(2.95 - site_radius, abs=0.01)
    assert right == pytest.approx(2.95 - site_radius, abs=0.01)
    readings = np.array([sensor(data, f"hk01_lidar_{i:02d}")[0] for i in range(NUM_LIDAR_BEAMS)])
    assert np.all((readings == -1) | ((readings > 0) & (readings <= LIDAR_RANGE)))


def test_lidar_sees_low_obstacles(sim):
    """A 10 cm high box (like a pair of shoes) must be visible to the LiDAR."""
    model, data = sim
    # obstacle_low is at (0.9, -1.3); place the robot 1 m west of it, facing east.
    data.qpos[0:3] = (-0.1, -1.3, 0.0)
    mujoco.mj_forward(model, data)
    front = sensor(data, "hk01_lidar_00")[0]
    assert front == pytest.approx(0.9 - 0.15 - (-0.1) - 0.26, abs=0.01)


# --------------------------------------------------------------------------- #
#  Appearance API
# --------------------------------------------------------------------------- #
def test_expressions_and_lights(sim):
    model, data = sim
    robot = HK01(model, data)
    for name in EXPRESSIONS:
        robot.set_expression(name)
        assert robot.expression == name
    for action in ACTION_COLORS:
        robot.set_action_light(action)
        led = model.geom("hk01_led_waist").rgba[:3]
        assert np.allclose(led, ACTION_COLORS[action])
    robot.set_expression("happy")
    assert model.geom("hk01_mouth_smile_c").rgba[3] == 1.0
    assert model.geom("hk01_mouth_frown_c").rgba[3] == 0.0
    with pytest.raises(ValueError):
        robot.set_expression("does_not_exist")


def test_appearance_does_not_change_physics(sim):
    """Changing expressions/lights must not alter the simulation."""
    model_a, data_a = load_test_arena()
    model_b, data_b = load_test_arena()
    robot_b = HK01(model_b, data_b)
    for i in range(500):
        if i % 50 == 0:
            robot_b.set_expression(list(EXPRESSIONS)[i // 50 % len(EXPRESSIONS)])
            robot_b.set_action_light("alert")
        data_a.ctrl[:] = data_b.ctrl[:] = (3.0, 5.0)
        mujoco.mj_step(model_a, data_a)
        mujoco.mj_step(model_b, data_b)
    np.testing.assert_allclose(data_a.qpos, data_b.qpos, atol=1e-10)
