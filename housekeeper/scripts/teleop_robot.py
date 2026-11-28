"""Drive HK-01 with the keyboard (test arena or house) and watch its sensors.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.teleop_robot                          # test arena
    python -m housekeeper.scripts.teleop_robot --scene house             # house with person
    python -m housekeeper.scripts.teleop_robot --scene house --seed 3    # another episode

Keys (click on the MuJoCo window first):
    Up / Down      HOLD to drive forward / backward
    Left / Right   HOLD to turn (can be combined with Up / Down)
    Space          stop
    Backspace      reset the robot to the start position
    1 .. 6         neutral, happy, attentive, concerned, alert, sleeping

Release the arrows and the robot stops. The MuJoCo viewer only reports key
presses, so on Windows the arrow state is read from the operating system, and
only while the viewer window is focused. On other systems (or with --step-keys)
each arrow press changes the speed by one step and the robot keeps that speed.

The panel in the top-left corner shows the sensors; the yellow lines are the
LiDAR beams. The LEDs turn red while the bumper is touching something.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import queue
import sys
import time
from collections.abc import Callable

import mujoco
import mujoco.viewer
import numpy as np

from housekeeper.envs.house_world import HouseWorld
from housekeeper.robot.hk01 import (
    COLLISION_DEBOUNCE_S,
    HK01,
    LIDAR_ANGLES,
    MAX_ANGULAR_SPEED,
    MAX_LINEAR_SPEED,
    load_test_arena,
)

# Hold-to-drive mode
DRIVE_FORWARD_SPEED = 0.45   # m/s
DRIVE_BACKWARD_SPEED = 0.30  # m/s
DRIVE_TURN_SPEED = 1.4       # rad/s
LINEAR_ACCEL = 1.2           # m/s^2, smooth start and stop
ANGULAR_ACCEL = 7.0          # rad/s^2

# Step mode (--step-keys)
LINEAR_STEP = 0.1    # m/s per key press
ANGULAR_STEP = 0.4   # rad/s per key press
HUD_PERIOD_S = 0.1   # how often the on-screen panel is refreshed
# Time during which the viewer options are restored after one of our keys, to undo
# the viewer's built-in shortcuts (e.g. number keys hide geometry groups).
SHORTCUT_GUARD_S = 0.25
FRAME_S = 1.0 / 60.0  # redraw rate; several physics steps run per frame

# GLFW key codes
KEY_SPACE = 32
KEY_BACKSPACE = 259
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265

# key -> (expression, action light)
EXPRESSION_KEYS = {
    ord("1"): ("neutral", "idle"),
    ord("2"): ("happy", "approach"),
    ord("3"): ("attentive", "wait"),
    ord("4"): ("concerned", "move_away"),
    ord("5"): ("alert", "alert"),
    ord("6"): ("sleeping", "return_home"),
}
ARROW_KEYS = {KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT}
# Windows virtual-key codes of the arrows
_WINDOWS_ARROWS = {KEY_UP: 0x26, KEY_DOWN: 0x28, KEY_LEFT: 0x25, KEY_RIGHT: 0x27}


def read_held_arrows() -> set[int]:
    """Arrows currently held down (Windows only), if one of our windows is focused."""
    user32 = ctypes.windll.user32
    owner = ctypes.c_ulong()
    user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(owner))
    if owner.value != os.getpid():
        return set()
    return {key for key, code in _WINDOWS_ARROWS.items() if user32.GetAsyncKeyState(code) & 0x8000}


class TeleopController:
    """Turns key presses into robot commands (independent of the viewer, so testable)."""

    def __init__(self, robot: HK01, reset_fn: Callable[[], None] | None = None,
                 hold_to_drive: bool = False):
        """reset_fn restores the scene on Backspace (default: reset the MuJoCo data).

        hold_to_drive: arrows are applied with drive_held() instead of handle_key().
        """
        self.robot = robot
        self.hold_to_drive = hold_to_drive
        self.reset_fn = reset_fn
        self.v = 0.0
        self.w = 0.0
        self.collisions = 0
        self._touching = False
        self._last_contact_time = -np.inf
        self._light = "idle"

    def handle_key(self, key: int) -> bool:
        """Apply one key press. Returns False if the key is not used by the teleop."""
        if self.hold_to_drive and key in ARROW_KEYS:
            return True  # handled continuously by drive_held()
        if key == KEY_UP:
            self.v = _step(self.v, LINEAR_STEP, MAX_LINEAR_SPEED)
        elif key == KEY_DOWN:
            self.v = _step(self.v, -LINEAR_STEP, MAX_LINEAR_SPEED)
        elif key == KEY_LEFT:
            self.w = _step(self.w, ANGULAR_STEP, MAX_ANGULAR_SPEED)
        elif key == KEY_RIGHT:
            self.w = _step(self.w, -ANGULAR_STEP, MAX_ANGULAR_SPEED)
        elif key == KEY_SPACE:
            self.v = self.w = 0.0
        elif key == KEY_BACKSPACE:
            self.reset()
        elif key in EXPRESSION_KEYS:
            expression, self._light = EXPRESSION_KEYS[key]
            self.robot.set_expression(expression)
            if not self._touching:
                self.robot.set_action_light(self._light)
        else:
            return False
        self.robot.set_velocity(self.v, self.w)
        return True

    def drive_held(self, held: set[int], dt: float) -> None:
        """Move towards the speed given by the held arrows (no arrows = stop)."""
        forward = (KEY_UP in held) - (KEY_DOWN in held)
        target_v = forward * (DRIVE_FORWARD_SPEED if forward > 0 else DRIVE_BACKWARD_SPEED)
        target_w = ((KEY_LEFT in held) - (KEY_RIGHT in held)) * DRIVE_TURN_SPEED
        self.v += float(np.clip(target_v - self.v, -LINEAR_ACCEL * dt, LINEAR_ACCEL * dt))
        self.w += float(np.clip(target_w - self.w, -ANGULAR_ACCEL * dt, ANGULAR_ACCEL * dt))
        self.robot.set_velocity(self.v, self.w)

    def reset(self) -> None:
        if self.reset_fn is not None:
            self.reset_fn()
        else:
            mujoco.mj_resetData(self.robot.model, self.robot.data)
            mujoco.mj_forward(self.robot.model, self.robot.data)
        self.v = self.w = 0.0
        self.collisions = 0
        self._touching = False
        self._last_contact_time = -np.inf
        self.robot.set_action_light(self._light)

    def update_bumper(self) -> None:
        """Call after every physics step: counts new collisions and turns the LEDs red."""
        now = self.robot.data.time
        if self.robot.bumper_pressed():
            self._last_contact_time = now
        touching = now - self._last_contact_time <= COLLISION_DEBOUNCE_S
        if touching and not self._touching:
            self.collisions += 1
            self.robot.set_action_light("alert")
        elif not touching and self._touching:
            self.robot.set_action_light(self._light)
        self._touching = touching

    def status_text(self) -> tuple[str, str]:
        """(labels, values) shown in the on-screen panel."""
        v_cmd, w_cmd = self.robot.commanded_velocity()
        v_odom, w_odom = self.robot.read_odometry()
        _, gyro = self.robot.read_imu()
        lidar = self.robot.read_lidar()
        closest = int(np.argmin(lidar))
        bearing = (np.degrees(LIDAR_ANGLES[closest]) + 180.0) % 360.0 - 180.0
        x, y, yaw = self.robot.true_pose()
        rows = [
            ("Command v, w", f"{v_cmd:+.2f} m/s  {w_cmd:+.2f} rad/s"),
            ("Encoders v, w", f"{v_odom:+.2f} m/s  {w_odom:+.2f} rad/s"),
            ("Gyro z", f"{gyro[2]:+.2f} rad/s"),
            ("LiDAR front/left", f"{lidar[0]:.2f} / {lidar[4]:.2f} m"),
            ("LiDAR back/right", f"{lidar[8]:.2f} / {lidar[12]:.2f} m"),
            ("Closest beam", f"{lidar[closest]:.2f} m at {bearing:+.0f} deg"),
            ("Bumper", "HIT" if self._touching else "-"),
            ("Collisions", str(self.collisions)),
            ("True x, y, yaw", f"{x:+.2f}  {y:+.2f}  {np.degrees(yaw):+.0f} deg"),
        ]
        return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


def _step(value: float, delta: float, limit: float) -> float:
    return float(np.clip(round(value + delta, 3), -limit, limit))


def _snapshot_options(opt: mujoco.MjvOption) -> tuple[np.ndarray, ...]:
    return opt.geomgroup.copy(), opt.sitegroup.copy(), opt.flags.copy()


def _restore_options(opt: mujoco.MjvOption, snapshot: tuple[np.ndarray, ...]) -> None:
    opt.geomgroup[:], opt.sitegroup[:], opt.flags[:] = snapshot


def run(duration: float | None = None, scene: str = "arena", seed: int = 0,
        step_keys: bool = False) -> None:
    hold_to_drive = sys.platform == "win32" and not step_keys
    world = None
    if scene == "house":
        world = HouseWorld()
        world.reset(seed=seed)
        model, data, robot = world.model, world.data, world.robot
        teleop = TeleopController(robot, reset_fn=lambda: world.reset(seed=seed),
                                  hold_to_drive=hold_to_drive)
        physics_step = world.physics_step
        camera = (6.0, 90.0, -60.0)   # distance, azimuth, elevation
    else:
        model, data = load_test_arena()
        robot = HK01(model, data)
        teleop = TeleopController(robot, hold_to_drive=hold_to_drive)
        physics_step = lambda: mujoco.mj_step(model, data)
        camera = (4.0, 0.0, -35.0)
    # The key callback runs in the viewer thread: only enqueue there.
    keys: queue.Queue[int] = queue.Queue()

    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("hk01").id
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = camera
            saved_options = _snapshot_options(viewer.opt)

        steps_per_frame = max(1, round(FRAME_S / model.opt.timestep))
        frame_time = steps_per_frame * model.opt.timestep
        start = time.perf_counter()
        guard_until = 0.0
        next_hud = 0.0
        while viewer.is_running():
            step_start = time.perf_counter()
            if duration is not None and step_start - start > duration:
                break

            with viewer.lock():
                while not keys.empty():
                    if teleop.handle_key(keys.get()):
                        guard_until = step_start + SHORTCUT_GUARD_S
                if hold_to_drive:
                    held = read_held_arrows()
                    if held:
                        guard_until = step_start + SHORTCUT_GUARD_S
                    teleop.drive_held(held, frame_time)
                if step_start < guard_until:
                    _restore_options(viewer.opt, saved_options)
                else:
                    # Remember changes the user makes from the side panels.
                    saved_options = _snapshot_options(viewer.opt)

                for _ in range(steps_per_frame):
                    physics_step()
                    teleop.update_bumper()

            if step_start >= next_hud:
                labels, values = teleop.status_text()
                if world is not None:
                    person = world.person
                    labels += "\nPerson\nDistance to person"
                    values += f"\n{person.state.name} ({person.time_in_state:.0f} s)"
                    values += f"\n{world.robot_person_distance():.2f} m"
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values))
                next_hud = step_start + HUD_PERIOD_S
            viewer.sync()

            remaining = frame_time - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyboard teleoperation of HK-01")
    parser.add_argument("--duration", type=float, help="close automatically after N seconds")
    parser.add_argument("--scene", choices=("arena", "house"), default="arena")
    parser.add_argument("--seed", type=int, default=0, help="house episode seed")
    parser.add_argument("--step-keys", action="store_true",
                        help="each arrow press changes the speed (instead of holding)")
    args = parser.parse_args()
    print(__doc__)
    run(args.duration, args.scene, args.seed, args.step_keys)


if __name__ == "__main__":
    main()
