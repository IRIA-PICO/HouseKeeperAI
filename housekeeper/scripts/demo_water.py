r"""Presentation demo: the person asks for water and HK-01 brings a glass from the kitchen.

What is learned and what is scripted:
    driving        the TRAINED navigation policy (DAgger, models/nav/dagger_s2_r4), not modified or retrained
    route          A* planner, the same one AssistEnv uses
    order of steps written by hand (request -> kitchen -> pick up -> bring -> hand over). It is NOT a new
                   action of AssistEnv and the high-level assistant takes no part in it.
    the glass      only drawn: it has no mass or contacts and the robot does not really grasp it

The demo uses HouseWorld directly, so no environment, reward or model changes.

Usage (from the HouseKeeperAI folder):
    python -m housekeeper.scripts.demo_water                      # video in results/demo_water/
    python -m housekeeper.scripts.demo_water --spot bed --seed 3 --speed 2
    python -m housekeeper.scripts.demo_water --check --seeds 0 1  # no video: every spot, prints a table
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.behaviors import APPROACH_DISTANCE, BehaviorExecutor, line_of_sight
from housekeeper.envs.controllers import LowLevelController
from housekeeper.envs.house_world import HouseWorld
from housekeeper.envs.nav_env import goal_polar
from housekeeper.envs.person import SPOTS, PersonConfig, PersonState, wrap_angle
from housekeeper.robot.hk01 import COLLISION_DEBOUNCE_S

NAV_MODEL = "models/nav/dagger_s2_r4/final_model.zip"
OUTPUT_DIR = Path("results/demo_water")

CONTROL_DT = 0.1            # s, the policy was trained at 10 Hz
LEG_TIMEOUT = 90.0          # s, per drive
PICKUP_XY = (-3.75, -4.40)  # in front of the counter, right of the sink
PICKUP_RADIUS = 0.15        # m, "arrived"
GLASS_ON_COUNTER_Y = -4.98
COUNTER_HEIGHT = 0.90       # m, top of the countertop
TRAY_HEIGHT = 1.02          # m, tray on the robot's head
GLASS_ON_TRAY_X = 0.09      # m forward of the robot axis (the antenna is in the middle)
HAND_OFFSET, HAND_HEIGHT = 0.30, 0.95   # m in front of the person

# The person waits as long as needed, and nothing else happens meanwhile.
PATIENT = PersonConfig(help_duration=(600.0, 600.0), fall_rate_walking=0.0, fall_rate_standing=0.0,
                       resting_duration=(60.0, 60.0), p_walk_after_help=0.0)


class Phase(Enum):
    REQUEST = "La persona pide un vaso de agua"
    TO_KITCHEN = "El robot va a la cocina"
    PICK_UP = "Recoge el vaso de agua"
    BRING = "Lleva el vaso a la persona"
    HAND_OVER = "Le entrega el vaso"
    DONE = "¡Vaso entregado!"
    FAILED = "No ha podido completar el encargo"


DURATIONS = {Phase.REQUEST: 3.0, Phase.PICK_UP: 2.5, Phase.HAND_OVER: 2.0, Phase.DONE: 3.0, Phase.FAILED: 1.0}


@dataclass
class WaterResult:
    seed: int
    spot: str
    delivered: bool
    failed_in: str | None
    seconds: float
    metres: float
    collisions: int
    policy_calls: int
    final_distance: float


class CountingController(LowLevelController):
    """Passes everything through; counts how often the wrapped controller really drives."""

    def __init__(self, inner: LowLevelController):
        self.inner, self.lookahead, self.calls = inner, inner.lookahead, 0

    def reset(self) -> None:
        self.inner.reset()

    def velocity(self, robot, waypoint, is_final):
        self.calls += 1
        return self.inner.velocity(robot, waypoint, is_final)


class WaterExecutor(BehaviorExecutor):
    """The existing behaviours plus "drive to a fixed point", for the kitchen leg."""

    def begin_drive(self) -> None:
        self.action = None
        self._clear_path()
        self.controller.reset()
        self.world.robot.set_action_light("approach")
        self._express("neutral")

    def drive(self, target, dt: float) -> None:
        self._plan_age += dt
        self.world.robot.set_velocity(*self._drive_to(target, avoid_person=True))


class WaterDemo:
    def __init__(self, controller: LowLevelController):
        self.world = HouseWorld(PATIENT)
        self.controller = CountingController(controller)
        self.executor = WaterExecutor(self.world, self.controller)

    def reset(self, seed: int, spot: str, num_obstacles: int | None = None) -> None:
        matches = [s for s in SPOTS if s.name == spot]
        if not matches:
            raise ValueError(f"Unknown spot {spot!r}. Options: {[s.name for s in SPOTS]}")
        self.seed, self.spot = seed, spot
        self.world.reset(seed=seed, num_obstacles=num_obstacles, person_spot=matches[0])
        self.world.person.force_state(PersonState.ASKING_HELP)
        self.executor.reset()
        self.controller.calls = 0
        # An obstacle may stand right in front of the counter: use the closest free floor.
        grid = self.world.robot_grid
        self.pickup = grid.to_point(grid.nearest_free_cell(grid.to_cell(PICKUP_XY)))
        self.glass_start = np.array([self.pickup[0], GLASS_ON_COUNTER_Y, COUNTER_HEIGHT])
        self.metres, self.collisions, self._last_contact = 0.0, 0, -np.inf
        self.failed_in: str | None = None
        self._enter(Phase.REQUEST)

    # ------------------------------------------------------------------ #
    #  Sequence
    # ------------------------------------------------------------------ #
    @property
    def phase_time(self) -> float:
        return self.world.time - self._phase_start

    @property
    def finished(self) -> bool:
        return self.phase in (Phase.DONE, Phase.FAILED) and self.phase_time >= DURATIONS[self.phase]

    def _enter(self, phase: Phase) -> None:
        if phase == Phase.FAILED:
            self.failed_in = self.phase.name
        self.phase, self._phase_start = phase, self.world.time
        robot = self.world.robot
        robot.stop()
        if phase == Phase.TO_KITCHEN:
            self.executor.begin_drive()
        elif phase == Phase.BRING:
            self.executor.start(Action.APPROACH)
        elif phase in (Phase.REQUEST, Phase.HAND_OVER):
            robot.set_expression("attentive")
            robot.set_action_light("offer_help")
        elif phase == Phase.DONE:
            self.world.person.receive_help()
            robot.set_expression("happy")

    def _control(self) -> None:
        """One 10 Hz decision."""
        robot, phase = self.world.robot, self.phase
        x, y, yaw = robot.true_pose()
        if phase in (Phase.TO_KITCHEN, Phase.BRING) and self.phase_time > LEG_TIMEOUT:
            self._enter(Phase.FAILED)
        elif phase == Phase.TO_KITCHEN:
            if np.hypot(x - self.pickup[0], y - self.pickup[1]) > PICKUP_RADIUS:
                self.executor.drive(self.pickup, CONTROL_DT)
                return
            error = wrap_angle(-np.pi / 2 - yaw)   # face the counter
            if abs(error) > 0.08:
                robot.set_velocity(0.0, float(np.clip(2.5 * error, -1.5, 1.5)))
            else:
                self._enter(Phase.PICK_UP)
        elif phase == Phase.BRING:
            _, bearing = goal_polar(robot, tuple(self.world.person.position))
            if (self.world.robot_person_distance() <= APPROACH_DISTANCE + 0.05 and abs(bearing) < 0.12
                    and line_of_sight(self.world)):
                self._enter(Phase.HAND_OVER)
            else:
                self.executor.control(CONTROL_DT)
        elif phase in DURATIONS and self.phase_time >= DURATIONS[phase]:
            following = {Phase.REQUEST: Phase.TO_KITCHEN, Phase.PICK_UP: Phase.BRING, Phase.HAND_OVER: Phase.DONE}
            if phase in following:
                self._enter(following[phase])

    def run(self, on_step: Callable[[], None] | None = None) -> WaterResult:
        world = self.world

        def after_step():
            if world.robot.bumper_pressed():
                if world.time - self._last_contact > COLLISION_DEBOUNCE_S:
                    self.collisions += 1
                self._last_contact = world.time
            if on_step is not None:
                on_step()

        while not self.finished:
            self._control()
            before = world.robot.true_pose()[:2]
            world.advance(CONTROL_DT, after_step)
            self.metres += float(np.hypot(*np.subtract(world.robot.true_pose()[:2], before)))
        return WaterResult(self.seed, self.spot, self.phase == Phase.DONE, self.failed_in, round(world.time, 1),
                           round(self.metres, 1), self.collisions, self.controller.calls,
                           round(world.robot_person_distance(), 2))

    # ------------------------------------------------------------------ #
    #  Where the glass is drawn
    # ------------------------------------------------------------------ #
    def tray_position(self) -> np.ndarray:
        x, y, _ = self.world.robot.true_pose()
        return np.array([x, y, TRAY_HEIGHT])

    def glass_position(self) -> np.ndarray:
        x, y, yaw = self.world.robot.true_pose()
        on_tray = np.array([x + GLASS_ON_TRAY_X * np.cos(yaw), y + GLASS_ON_TRAY_X * np.sin(yaw),
                            TRAY_HEIGHT + 0.006])
        if self.phase in (Phase.REQUEST, Phase.TO_KITCHEN) or self.failed_in == Phase.TO_KITCHEN.name:
            return self.glass_start
        if self.phase == Phase.PICK_UP:
            return _arc(self.glass_start, on_tray, (self.phase_time - 0.5) / 1.5)
        if self.phase in (Phase.BRING, Phase.FAILED):
            return on_tray
        person = self.world.person
        px, py = person.position
        hand = np.array([px + HAND_OFFSET * np.cos(person.yaw), py + HAND_OFFSET * np.sin(person.yaw), HAND_HEIGHT])
        progress = 1.0 if self.phase == Phase.DONE else (self.phase_time - 0.3) / 1.4
        return _arc(on_tray, hand, progress)


def _arc(start: np.ndarray, end: np.ndarray, progress: float) -> np.ndarray:
    """Smooth move from start to end, rising a little in the middle."""
    t = float(np.clip(progress, 0.0, 1.0))
    t = t * t * (3.0 - 2.0 * t)
    return start + t * (end - start) + np.array([0.0, 0.0, 0.15 * np.sin(np.pi * t)])


# --------------------------------------------------------------------------- #
#  Video
# --------------------------------------------------------------------------- #
class WaterVideo:
    """Renders the demo straight to an mp4 file (no frames kept in memory)."""

    SIZE, FPS = (1280, 720), 25

    def __init__(self, demo: WaterDemo, path: Path, speed: float = 1.0):
        import imageio.v2 as imageio
        from housekeeper.rlhf.rollout import caption_font

        self.demo, self.speed = demo, speed
        self.fonts = caption_font(34), caption_font(20)
        self.renderer = mujoco.Renderer(demo.world.model, height=self.SIZE[1], width=self.SIZE[0])
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.options = mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self.view: np.ndarray | None = None    # smoothed (x, y, z, distance, elevation)
        self.at_counter = False
        self.every = max(1, round(speed / self.FPS / demo.world.model.opt.timestep))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(path, fps=self.FPS, codec="libx264", pixelformat="yuv420p",
                                         macro_block_size=None, quality=8)

    def on_step(self) -> None:
        if self.demo.world._step_count % self.every == 0:
            self.writer.append_data(self.frame())

    def _near_counter(self) -> bool:
        """The south wall hides the counter, so the pick-up is filmed from inside the kitchen."""
        demo = self.demo
        x, y, _ = demo.world.robot.true_pose()
        return (demo.phase in (Phase.TO_KITCHEN, Phase.PICK_UP, Phase.BRING)
                and np.hypot(x - demo.pickup[0], y - demo.pickup[1]) < 0.9)

    def _wanted_view(self) -> np.ndarray:
        world = self.demo.world
        rx, ry, _ = world.robot.true_pose()
        px, py = world.person.position
        gap = float(np.hypot(rx - px, ry - py))
        middle = ((rx + px) / 2, (ry + py) / 2)
        if self.demo.phase == Phase.REQUEST:                       # robot and person together
            return np.array([*middle, 0.5, float(np.clip(4.0 + 0.95 * gap, 5.0, 13.0)), -62.0])
        if self.demo.phase in (Phase.HAND_OVER, Phase.DONE) or (self.demo.phase == Phase.BRING and gap < 2.0):
            return np.array([*middle, 0.9, 3.6, -48.0])
        if self.at_counter:
            return np.array([self.demo.pickup[0], self.demo.pickup[1] - 0.3, 0.85, 2.7, -32.0])
        return np.array([rx, ry, 0.5, 4.4, -58.0])

    def frame(self) -> np.ndarray:
        from PIL import Image, ImageDraw

        cut = self._near_counter() != self.at_counter
        self.at_counter = self._near_counter()
        wanted = self._wanted_view()
        if self.view is None or cut:
            self.view = wanted
        self.view = self.view + (1.0 - np.exp(-self.speed / self.FPS / 0.7)) * (wanted - self.view)
        self.camera.azimuth = -40.0 if self.at_counter else 90.0
        self.camera.lookat[:] = self.view[:3]
        self.camera.distance, self.camera.elevation = self.view[3], self.view[4]
        self.renderer.update_scene(self.demo.world.data, camera=self.camera, scene_option=self.options)
        self._draw_props()
        image = Image.fromarray(self.renderer.render())
        self._write_caption(ImageDraw.Draw(image))
        return np.asarray(image)

    def _draw_props(self) -> None:
        cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
        tray, glass = self.demo.tray_position(), self.demo.glass_position()
        self._add(cylinder, (0.16, 0.006), tray, (0.35, 0.38, 0.42, 1.0))
        self._add(cylinder, (0.036, 0.045), glass + (0, 0, 0.047), (0.15, 0.55, 0.95, 0.85))   # water
        self._add(cylinder, (0.042, 0.065), glass + (0, 0, 0.065), (0.85, 0.95, 1.0, 0.35))    # glass

    def _add(self, kind, size, position, rgba) -> None:
        """size as in MJCF: (radius, half height) for a cylinder."""
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.array([*size, 0.0]),
                            np.asarray(position, dtype=float), np.eye(3).ravel(), np.array(rgba, np.float32))
        scene.ngeom += 1

    def _write_caption(self, draw) -> None:
        big, small = self.fonts
        width, height = self.SIZE
        text = self.demo.phase.value
        left, top, right, bottom = draw.textbbox((width / 2, height - 60), text, font=big, anchor="mm")
        draw.rounded_rectangle((left - 22, top - 14, right + 22, bottom + 14), radius=14, fill=(20, 24, 32))
        draw.text((width / 2, height - 60), text, font=big, anchor="mm", fill=(255, 255, 255))
        if self.speed != 1.0:
            draw.text((width - 20, 16), f"x{self.speed:g}", font=small, anchor="ra", fill=(255, 255, 255))

    def close(self) -> None:
        self.writer.close()
        self.renderer.close()


# --------------------------------------------------------------------------- #
#  Command line
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [s.name for s in SPOTS]
    parser.add_argument("--spot", default="sofa", choices=names, help="where the person is")
    parser.add_argument("--seed", type=int, default=0, help="obstacles of the house")
    parser.add_argument("--obstacles", type=int, default=None, help="0..6, random by default")
    parser.add_argument("--speed", type=float, default=1.0, help="video speed (1 = real time)")
    parser.add_argument("--nav-model", default=NAV_MODEL)
    parser.add_argument("--check", action="store_true", help="no video: run several spots and seeds")
    parser.add_argument("--spots", nargs="+", default=names, choices=names, help="with --check")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="with --check")
    args = parser.parse_args()

    from housekeeper.rl.nav_model import load_nav_controller
    demo = WaterDemo(load_nav_controller(args.nav_model))
    if args.check:
        results = []
        for seed in args.seeds:
            for spot in args.spots:
                started = time.perf_counter()
                demo.reset(seed, spot, args.obstacles)
                results.append(demo.run())
                print(json.dumps(asdict(results[-1])), f"({time.perf_counter() - started:.1f} s)", flush=True)
        print(f"delivered {sum(r.delivered for r in results)}/{len(results)}, "
              f"collisions {sum(r.collisions for r in results)}")
        return

    path = OUTPUT_DIR / f"water_{args.spot}_seed{args.seed}.mp4"
    demo.reset(args.seed, args.spot, args.obstacles)
    video = WaterVideo(demo, path, args.speed)
    try:
        result = demo.run(video.on_step)
    finally:
        video.close()
    print(json.dumps(asdict(result)))
    print(f"Video: {path}")


if __name__ == "__main__":
    main()
