"""Tests for the HK01 driving/sensor interface and the keyboard teleoperation logic.

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests -v
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from housekeeper.robot.hk01 import (
    HK01,
    LIDAR_RANGE,
    MAX_ANGULAR_SPEED,
    MAX_LINEAR_SPEED,
    MAX_WHEEL_SPEED,
    NUM_LIDAR_BEAMS,
    load_test_arena,
    twist_to_wheel_speeds,
    wheel_speeds_to_twist,
)
from housekeeper.scripts import teleop_robot as teleop_module


@pytest.fixture
def robot():
    model, data = load_test_arena()
    return HK01(model, data)


def run_for(robot: HK01, seconds: float, on_step=None) -> None:
    for _ in range(int(round(seconds / robot.model.opt.timestep))):
        mujoco.mj_step(robot.model, robot.data)
        if on_step:
            on_step()


# --------------------------------------------------------------------------- #
#  Kinematics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("v, w", [(0.3, 0.0), (0.0, 1.0), (0.2, -0.8), (-0.4, 0.5)])
def test_kinematics_round_trip(v, w):
    assert wheel_speeds_to_twist(*twist_to_wheel_speeds(v, w)) == pytest.approx((v, w))


def test_saturation_keeps_the_curvature():
    left, right = twist_to_wheel_speeds(1.5, 2.0)  # far beyond the limits
    assert max(abs(left), abs(right)) == pytest.approx(MAX_WHEEL_SPEED)
    v, w = wheel_speeds_to_twist(left, right)
    assert v / w == pytest.approx(1.5 / 2.0)


def test_speed_limits(robot):
    assert robot.set_velocity(10.0, 0.0) == pytest.approx((MAX_LINEAR_SPEED, 0.0))
    assert robot.set_velocity(0.0, -10.0) == pytest.approx((0.0, -MAX_ANGULAR_SPEED))


# --------------------------------------------------------------------------- #
#  Driving and sensors
# --------------------------------------------------------------------------- #
def test_set_velocity_drives_an_arc(robot):
    robot.set_velocity(0.3, 0.8)
    run_for(robot, 2.0)
    v, w = robot.read_odometry()
    assert v == pytest.approx(0.3, rel=0.05)
    assert w == pytest.approx(0.8, rel=0.05)
    assert robot.read_imu()[1][2] == pytest.approx(0.8, rel=0.1)
    _, y, yaw = robot.true_pose()
    assert y > 0.1 and yaw > 1.0, "positive w must turn to the left"


def test_stop(robot):
    robot.set_velocity(0.5, 0.0)
    run_for(robot, 1.0)
    robot.stop()
    run_for(robot, 1.0)
    assert robot.read_odometry() == pytest.approx((0.0, 0.0), abs=0.01)


def test_lidar_array(robot):
    lidar = robot.read_lidar()
    assert lidar.shape == (NUM_LIDAR_BEAMS,)
    assert np.all((lidar > 0) & (lidar <= LIDAR_RANGE))


def test_lidar_rotates_with_the_robot(robot):
    robot.reset_pose(0.0, 0.0, 0.0)
    east_wall = robot.read_lidar()[0]
    robot.reset_pose(0.0, 0.0, np.pi / 2)  # now facing north: east is on the right
    assert robot.read_lidar()[12] == pytest.approx(east_wall, abs=0.005)


def test_reset_pose(robot):
    robot.set_velocity(0.5, 1.0)
    run_for(robot, 1.0)
    robot.reset_pose(-1.0, 0.5, 1.2)
    assert robot.true_pose() == pytest.approx((-1.0, 0.5, 1.2), abs=1e-6)
    assert robot.commanded_velocity() == (0.0, 0.0)
    run_for(robot, 0.5)
    assert robot.true_pose() == pytest.approx((-1.0, 0.5, 1.2), abs=0.005)


def test_bumper_on_collision(robot):
    assert not robot.bumper_pressed()
    robot.reset_pose(2.4, -0.5, 0.0)  # 30 cm from the east wall
    robot.set_velocity(0.4, 0.0)
    hits = []
    run_for(robot, 2.0, lambda: hits.append(robot.bumper_pressed()))
    assert any(hits)


# --------------------------------------------------------------------------- #
#  Teleoperation logic (without opening a window)
# --------------------------------------------------------------------------- #
def test_teleop_keys(robot):
    teleop = teleop_module.TeleopController(robot)
    for _ in range(3):
        teleop.handle_key(teleop_module.KEY_UP)
    teleop.handle_key(teleop_module.KEY_LEFT)
    assert robot.commanded_velocity() == pytest.approx((0.3, 0.4))
    teleop.handle_key(teleop_module.KEY_SPACE)
    assert robot.commanded_velocity() == (0.0, 0.0)
    for _ in range(50):
        teleop.handle_key(teleop_module.KEY_DOWN)
    assert teleop.v == pytest.approx(-MAX_LINEAR_SPEED)
    teleop.handle_key(ord("2"))
    assert (robot.expression, robot.action_light) == ("happy", "approach")
    assert teleop.handle_key(ord("Q")) is False


def test_teleop_collision_counter_and_reset(robot):
    teleop = teleop_module.TeleopController(robot)
    teleop.handle_key(ord("2"))
    robot.reset_pose(2.4, -0.5, 0.0)
    teleop.v = 0.4
    robot.set_velocity(0.4, 0.0)
    lights = set()

    def after_step():
        teleop.update_bumper()
        lights.add(robot.action_light)

    run_for(robot, 2.0, after_step)
    assert teleop.collisions >= 1
    assert "alert" in lights
    labels, values = teleop.status_text()
    assert len(labels.splitlines()) == len(values.splitlines())
    teleop.handle_key(teleop_module.KEY_BACKSPACE)
    assert teleop.collisions == 0
    assert robot.true_pose() == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert robot.action_light == "approach"


def test_hold_to_drive_stops_when_released(robot):
    teleop = teleop_module.TeleopController(robot, hold_to_drive=True)
    dt = 0.016

    def hold(keys, seconds):
        for _ in range(int(seconds / dt)):
            teleop.drive_held(keys, dt)
            run_for(robot, dt)

    # Key presses reported by the viewer must not accumulate speed in this mode.
    for _ in range(5):
        teleop.handle_key(teleop_module.KEY_LEFT)
    assert teleop.w == 0.0

    hold({teleop_module.KEY_LEFT}, 1.0)
    assert teleop.w == pytest.approx(teleop_module.DRIVE_TURN_SPEED)
    hold(set(), 1.0)
    assert (teleop.v, teleop.w) == pytest.approx((0.0, 0.0))
    yaw = robot.true_pose()[2]
    hold(set(), 1.0)
    assert robot.true_pose()[2] == pytest.approx(yaw, abs=0.005), "robot keeps turning"

    hold({teleop_module.KEY_UP, teleop_module.KEY_RIGHT}, 1.0)
    assert teleop.v == pytest.approx(teleop_module.DRIVE_FORWARD_SPEED)
    assert teleop.w == pytest.approx(-teleop_module.DRIVE_TURN_SPEED)
