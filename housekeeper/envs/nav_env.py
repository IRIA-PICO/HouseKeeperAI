"""Low-level Gymnasium environment: drive HK-01 to a goal point while avoiding obstacles.

    Action       Box(2,)  in [-1, 1]
                   [0] forward speed   -> [-0.6, 0.6] m/s   (negative = backwards)
                   [1] turn rate       -> [-2.67, 2.67] rad/s (positive = left)
                 If the combination exceeds what the wheels can do, both are scaled
                 down together (the robot follows the same curve, more slowly).

    Observation  Box(24,) float32, see build_nav_observation() and OBS_SLICES
                   lidar        16  distances / 4 m                          [0, 1]
                   goal_distance 1  distance to the goal / 6 m               [0, 1]
                   goal_bearing  2  cos and sin of the goal direction        [-1, 1]
                   velocity      2  v and w measured by the wheel encoders   [-1, 1]
                   bumper        1  1 if the hull is touching something      {0, 1}
                   prev_action   2  previous action                          [-1, 1]
                 The goal position relative to the robot uses the exact robot pose
                 (a real robot would get it from its localisation system).

    One step     0.1 s of simulation (10 Hz control, 500 Hz physics).
    terminated   goal reached (or collision, only if terminate_on_collision=True).
    truncated    time limit reached.
    reward       draft in envs/rewards.py (progress, success, collisions, smoothness...)

Goals are sampled so that they can be reached with local obstacle avoidance: the
shortest path is at most `max_detour` times the straight-line distance. This is how
the high-level layer will use the policy: following nearby waypoints.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from housekeeper.envs.house_world import HouseWorld
from housekeeper.envs.navigation import HOUSE_BOUNDS
from housekeeper.envs.person import PersonConfig, wrap_angle
from housekeeper.envs.rewards import NavRewardWeights, nav_reward_terms
from housekeeper.robot.hk01 import (
    COLLISION_DEBOUNCE_S,
    HK01,
    LIDAR_RANGE,
    MAX_ANGULAR_SPEED,
    MAX_LINEAR_SPEED,
    NUM_LIDAR_BEAMS,
)

GOAL_DISTANCE_SCALE = 6.0   # m, goal distances are normalised by this value

OBS_SLICES = {
    "lidar": slice(0, 16),
    "goal_distance": slice(16, 17),
    "goal_bearing": slice(17, 19),
    "velocity": slice(19, 21),
    "bumper": slice(21, 22),
    "prev_action": slice(22, 24),
}
OBS_SIZE = 24


# --------------------------------------------------------------------------- #
#  Helpers shared with any code that wants to run a trained low-level policy
# --------------------------------------------------------------------------- #
def goal_polar(robot: HK01, goal: tuple[float, float]) -> tuple[float, float]:
    """(distance [m], bearing [rad]) of the goal in the robot frame."""
    x, y, yaw = robot.true_pose()
    dx, dy = goal[0] - x, goal[1] - y
    return float(np.hypot(dx, dy)), wrap_angle(np.arctan2(dy, dx) - yaw)


def build_nav_observation(robot: HK01, goal: tuple[float, float], prev_action: np.ndarray) -> np.ndarray:
    """The observation of NavEnv for any goal point.

    Use this to run your trained policy outside NavEnv (e.g. inside the high-level
    environment), so that it sees exactly the same inputs as during training.
    """
    distance, bearing = goal_polar(robot, goal)
    v, w = robot.read_odometry()
    obs = np.concatenate([
        robot.read_lidar() / LIDAR_RANGE,
        [min(distance / GOAL_DISTANCE_SCALE, 1.0), np.cos(bearing), np.sin(bearing)],
        [np.clip(v / MAX_LINEAR_SPEED, -1, 1), np.clip(w / MAX_ANGULAR_SPEED, -1, 1)],
        [float(robot.bumper_pressed())],
        prev_action,
    ])
    return obs.astype(np.float32)


def action_to_velocity(action: np.ndarray) -> tuple[float, float]:
    """Map a normalised action to (v [m/s], w [rad/s])."""
    action = np.clip(action, -1.0, 1.0)
    return float(action[0]) * MAX_LINEAR_SPEED, float(action[1]) * MAX_ANGULAR_SPEED


@dataclass(frozen=True)
class NavConfig:
    control_dt: float = 0.1                      # s per environment step
    max_episode_time: float = 30.0               # s
    goal_radius: float = 0.25                    # m, goal reached within this distance
    goal_distance: tuple[float, float] = (1.0, 3.5)  # m, straight line from the start
    max_detour: float = 1.4                      # shortest path / straight line
    num_obstacles: int | None = None             # None = random (3..6)
    include_person: bool = True                  # a person moving around the house
    terminate_on_collision: bool = False
    min_person_distance_at_start: float = 0.9    # m


class NavEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, render_mode: str | None = None, config: NavConfig | None = None,
                 person_config: PersonConfig | None = None,
                 width: int = 960, height: int = 540, camera: str = "top",
                 reward_weights: NavRewardWeights | None = None, **config_overrides: Any):
        """camera: used by rgb_array. "top" shows the whole floor; with "overview" the
        front walls hide part of the southern rooms.
        config_overrides: any NavConfig field, e.g. NavEnv(include_person=False).
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unknown render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.reward_weights = reward_weights or NavRewardWeights()
        self.config = NavConfig(**{**vars(config or NavConfig()), **config_overrides})
        # No falls in the navigation task unless a PersonConfig asks for them.
        self.world = HouseWorld(person_config or PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0))
        self._goal_mocap = self.world.model.body("goal_marker").mocapid[0]
        self._hull_id = self.world.model.geom("hk01_hull").id

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        low = np.concatenate([np.zeros(NUM_LIDAR_BEAMS + 1), -np.ones(4), [0.0], -np.ones(2)])
        self.observation_space = spaces.Box(low.astype(np.float32), np.ones(OBS_SIZE, np.float32),
                                            dtype=np.float32)

        self.goal = (0.0, 0.0)
        self._prev_action = np.zeros(2, np.float32)
        self._steps = 0
        self._collisions = 0
        self._last_contact_time = -np.inf
        self._previous_distance = 0.0
        self._max_steps = round(self.config.max_episode_time / self.config.control_dt)

        self.width, self.height, self.camera = width, height, camera
        self._viewer = None
        self._renderer: mujoco.Renderer | None = None
        self._next_frame_time = 0.0

    # ------------------------------------------------------------------ #
    #  Reward: yours to write
    # ------------------------------------------------------------------ #
    def reward_function(self, obs: np.ndarray, action: np.ndarray, info: dict) -> float:
        """Low-level reward: DRAFT defined in envs/rewards.py, for you to review.

        Called once per step, after the simulation. The value of each term is stored
        in info["reward_terms"]. To use your own reward, override this method.

        obs     observation after the step (see OBS_SLICES).
        action  the action just applied, in [-1, 1].
        info    measurements of this step:
            distance_to_goal           m, now
            previous_distance_to_goal  m, before this step
            goal_bearing               rad, 0 = goal straight ahead, positive = left
            is_success                 True if the goal has been reached
            collision                  True if the hull touched anything during the step
            new_collision              True if a new collision started during the step
            collisions                 collisions in this episode (a new one counts only
                                       after 0.5 s without contact)
            collision_with_person      True if the person was touched during the step
            max_bumper_force           N
            min_lidar                  m, closest LiDAR reading
            distance_to_person         m between centres (inf without person)
            person_state               PersonState value (-1 without person)
            velocity                   (v, w) measured by the encoders
            commanded_velocity         (v, w) sent to the wheels
            robot_pose                 (x, y, yaw)
            goal                       (x, y)
            elapsed_time, steps        since the start of the episode
            initial_path_length        m, shortest path from start to goal

        You also have self._prev_action (the action of the PREVIOUS step) while this
        method runs, and self.world for anything else you want to measure.
        """
        terms = nav_reward_terms(info, action, self._prev_action, self.reward_weights)
        info["reward_terms"] = terms
        return sum(terms.values())

    # ------------------------------------------------------------------ #
    #  Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """options (all optional, useful for evaluation):
            "start": (x, y, yaw)   fixed robot start pose
            "goal":  (x, y)        fixed goal
        """
        super().reset(seed=seed)
        options = options or {}
        world = self.world
        world.reset(seed=int(self.np_random.integers(2**31)),
                    num_obstacles=self.config.num_obstacles,
                    include_person=self.config.include_person)

        start, goal, path_length = self._sample_task(options.get("start"), options.get("goal"))
        world.robot.reset_pose(*start)
        # Let the robot settle on its wheels at the new place without advancing time.
        mujoco.mj_step(world.model, world.data, nstep=20)
        self.goal = goal
        self._place_goal_marker()
        mujoco.mj_forward(world.model, world.data)

        self._initial_path_length = path_length
        self._prev_action = np.zeros(2, np.float32)
        self._steps = 0
        self._collisions = 0
        touching = world.robot.bumper_pressed()
        self._last_contact_time = world.time if touching else -np.inf
        self._previous_distance, _ = goal_polar(world.robot, goal)

        obs = build_nav_observation(world.robot, goal, self._prev_action)
        info = self._build_info(collision=touching, new_collision=False,
                                with_person=False, max_force=world.robot.bumper_force())
        if self.render_mode == "human":
            self._next_frame_time = time.perf_counter()
            self.render()
        return obs, info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        robot = self.world.robot
        robot.set_velocity(*action_to_velocity(action))
        self._previous_distance, _ = goal_polar(robot, self.goal)

        collision = new_collision = with_person = False
        max_force = 0.0

        def after_physics_step():
            nonlocal collision, new_collision, with_person, max_force
            force = robot.bumper_force()
            touching = force > 0.0
            if touching:
                collision = True
                max_force = max(max_force, force)
                with_person = with_person or self._touching_person()
                if self.world.time - self._last_contact_time > COLLISION_DEBOUNCE_S:
                    new_collision = True
                    self._collisions += 1
                self._last_contact_time = self.world.time

        self.world.advance(self.config.control_dt, after_physics_step)
        self._steps += 1

        obs = build_nav_observation(robot, self.goal, action)
        info = self._build_info(collision, new_collision, with_person, max_force)
        terminated = info["is_success"] or (self.config.terminate_on_collision and collision)
        truncated = not terminated and self._steps >= self._max_steps
        reward = float(self.reward_function(obs, action, info))
        self._prev_action = action

        if self.render_mode == "human":
            self.render()
        return obs, reward, bool(terminated), bool(truncated), info

    def set_goal(self, goal: tuple[float, float]) -> None:
        """Change the goal during an episode (e.g. to follow a list of waypoints)."""
        self.goal = (float(goal[0]), float(goal[1]))
        self._place_goal_marker()

    # ------------------------------------------------------------------ #
    #  Internals
    # ------------------------------------------------------------------ #
    def _build_info(self, collision, new_collision, with_person, max_force) -> dict:
        world, robot = self.world, self.world.robot
        distance, bearing = goal_polar(robot, self.goal)
        return {
            "distance_to_goal": distance,
            "previous_distance_to_goal": self._previous_distance,
            "goal_bearing": bearing,
            "is_success": bool(distance <= self.config.goal_radius),
            "collision": bool(collision),
            "new_collision": bool(new_collision),
            "collisions": self._collisions,
            "collision_with_person": bool(with_person),
            "max_bumper_force": float(max_force),
            "min_lidar": float(robot.read_lidar().min()),
            "distance_to_person": world.robot_person_distance(),
            "person_state": int(world.person.state) if world.person_enabled else -1,
            "velocity": robot.read_odometry(),
            "commanded_velocity": robot.commanded_velocity(),
            "robot_pose": robot.true_pose(),
            "goal": self.goal,
            "elapsed_time": self._steps * self.config.control_dt,
            "steps": self._steps,
            "initial_path_length": self._initial_path_length,
        }

    def _touching_person(self) -> bool:
        pairs = [{self._hull_id, g} for g in self.world.person.collision_geom_ids]
        return any({int(c.geom1), int(c.geom2)} in pairs for c in self.world.data.contact)

    def _sample_task(self, start, goal):
        """Pick a start pose and a goal; returns (start, goal, shortest path length)."""
        grid, world, cfg = self.world.robot_grid, self.world, self.config
        x_min, x_max, y_min, y_max = HOUSE_BOUNDS

        def away_from_person(point, distance):
            return not world.person_enabled or np.hypot(*(world.person.position - point)) >= distance

        def random_point(low, high):
            return (float(self.np_random.uniform(low[0], high[0])),
                    float(self.np_random.uniform(low[1], high[1])))

        for _ in range(500):
            if start is None:
                point = random_point((x_min, y_min), (x_max, y_max))
                if not grid.is_free(point) or not away_from_person(point, cfg.min_person_distance_at_start):
                    continue
                candidate_start = (*point, float(self.np_random.uniform(-np.pi, np.pi)))
            else:
                candidate_start = tuple(float(v) for v in start)
            origin = candidate_start[:2]

            if goal is not None:
                candidate_goal = (float(goal[0]), float(goal[1]))
                path = grid.plan(origin, candidate_goal)
                if path is None and start is None:
                    continue
                return candidate_start, candidate_goal, _path_length(origin, path or [candidate_goal])

            # Try several goals around this start.
            for _ in range(20):
                radius = self.np_random.uniform(*cfg.goal_distance)
                angle = self.np_random.uniform(-np.pi, np.pi)
                candidate_goal = (float(origin[0] + radius * np.cos(angle)),
                                  float(origin[1] + radius * np.sin(angle)))
                if not grid.is_free(candidate_goal) or not away_from_person(candidate_goal, 0.6):
                    continue
                path = grid.plan(origin, candidate_goal)
                if path is None:
                    continue
                length = _path_length(origin, path)
                if length <= cfg.max_detour * radius:
                    return candidate_start, candidate_goal, length
        raise RuntimeError("Could not sample a navigation task: check NavConfig "
                           "(goal_distance, max_detour) or the fixed start/goal.")

    def _place_goal_marker(self) -> None:
        self.world.data.mocap_pos[self._goal_mocap] = (self.goal[0], self.goal[1], 0.0)

    # ------------------------------------------------------------------ #
    #  Rendering
    # ------------------------------------------------------------------ #
    def _visual_options(self) -> mujoco.MjvOption:
        options = mujoco.MjvOption()
        options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        return options

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.world.model, height=self.height, width=self.width)
            self._renderer.update_scene(self.world.data, camera=self.camera,
                                        scene_option=self._visual_options())
            return self._renderer.render().copy()

        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mujoco_viewer
                self._viewer = mujoco_viewer.launch_passive(self.world.model, self.world.data)
                with self._viewer.lock():
                    self._viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
                    self._viewer.cam.distance, self._viewer.cam.azimuth = 17.0, 90.0
                    self._viewer.cam.elevation = -60.0
                self._next_frame_time = time.perf_counter()
            if self._viewer.is_running():
                self._viewer.sync()
                # Play in real time.
                self._next_frame_time += self.config.control_dt
                delay = self._next_frame_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    self._next_frame_time = time.perf_counter()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _path_length(origin, path) -> float:
    points = np.array([origin, *path])
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
