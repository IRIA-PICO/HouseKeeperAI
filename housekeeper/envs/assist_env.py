"""High-level Gymnasium environment: decide how HK-01 should behave around a person.

    Action       Discrete(7): APPROACH, FOLLOW, WAIT, OFFER_HELP, MOVE_AWAY, ALERT,
                 RETURN_HOME (see envs/behaviors.py)

    Observation  Box(41,) float32, see OBS_SLICES
                   robot_pose      4   x/6.5, y/5.5, cos(yaw), sin(yaw)
                   person_position 2   x/6.5, y/5.5
                   person_velocity 2   vx/0.8, vy/0.8 (world frame)
                   relative        3   distance/15, cos and sin of the bearing to the person
                   activity        5   one-hot: RESTING, WALKING, ASKING_HELP, SOLO_ACTIVITY,
                                       FALLEN
                   help_request    1   1 while the person is asking for help
                   waiting_time    1   seconds asking for help or lying on the floor, /60
                   alert_raised    1   1 once the current fall has been reported
                   obstacle        1   closest LiDAR reading / 4 m (the person counts too)
                   last_actions   21   one-hot of the last 3 actions, most recent first
                 Positions and activity are exact: a real robot would need localisation
                 and a perception system to estimate them.

    One step     one decision = 1 s of simulation (the behaviour runs at 10 Hz)
    Episode      60 s (truncated=True). It never terminates early.
    reward       hand-designed draft in envs/rewards.py. For RLHF, override
                 reward_function() with your learned reward model.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from housekeeper.envs.behaviors import (
    ALERT_VERIFY_DISTANCE,
    HELP_DISTANCE,
    HELP_MAX_BEARING,
    HOME_RADIUS,
    Action,
    BehaviorExecutor,
    line_of_sight,
)
from housekeeper.envs.controllers import LowLevelController, ScriptedController
from housekeeper.envs.house_world import HOME_POSE, HouseWorld
from housekeeper.envs.nav_env import goal_polar
from housekeeper.envs.person import SPOTS, PersonConfig, PersonState
from housekeeper.envs.rewards import AssistRewardWeights, assist_reward_terms
from housekeeper.robot.hk01 import COLLISION_DEBOUNCE_S, LIDAR_RANGE

NUM_ACTIONS = len(Action)
HISTORY_LENGTH = 3
PERSONAL_SPACE = 0.8   # m between centres, only used for the info measurements

OBS_SLICES = {
    "robot_pose": slice(0, 4),
    "person_position": slice(4, 6),
    "person_velocity": slice(6, 8),
    "relative": slice(8, 11),
    "activity": slice(11, 16),
    "help_request": slice(16, 17),
    "waiting_time": slice(17, 18),
    "alert_raised": slice(18, 19),
    "obstacle": slice(19, 20),
    "last_actions": slice(20, 20 + HISTORY_LENGTH * NUM_ACTIONS),
}
OBS_SIZE = 20 + HISTORY_LENGTH * NUM_ACTIONS
_VELOCITY_SCALE = 0.8   # m/s
_WAITING_SCALE = 60.0   # s


@dataclass(frozen=True)
class AssistConfig:
    decision_dt: float = 1.0          # s per environment step
    control_dt: float = 0.1           # s, behaviour/controller update period
    episode_time: float = 60.0        # s
    num_obstacles: int | None = None  # None = random (3..6)


class AssistEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 1}

    def __init__(self, render_mode: str | None = None, config: AssistConfig | None = None,
                 person_config: PersonConfig | None = None,
                 controller: LowLevelController | None = None,
                 width: int = 960, height: int = 540, camera: str = "top",
                 reward_weights: AssistRewardWeights | None = None,
                 **config_overrides: Any):
        """controller: low-level controller, ScriptedController() by default.
        config_overrides: any AssistConfig field, e.g. AssistEnv(num_obstacles=0).
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unknown render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.reward_weights = reward_weights or AssistRewardWeights()
        self.config = AssistConfig(**{**vars(config or AssistConfig()), **config_overrides})
        self.world = HouseWorld(person_config)
        self.executor = BehaviorExecutor(self.world, controller or ScriptedController())
        self._hull_id = self.world.model.geom("hk01_hull").id

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        low = np.full(OBS_SIZE, -1.0, np.float32)
        low[OBS_SLICES["activity"].start:] = 0.0
        self.observation_space = spaces.Box(low, np.ones(OBS_SIZE, np.float32), dtype=np.float32)

        self._substeps = round(self.config.decision_dt / self.config.control_dt)
        self._max_steps = round(self.config.episode_time / self.config.decision_dt)
        self._history: list[int] = []
        self._reset_counters()

        #: optional callable run every control period (10 Hz), e.g. to record video frames
        self.frame_hook: Callable[[], None] | None = None
        self.width, self.height, self.camera = width, height, camera
        self._viewer = None
        self._renderer: mujoco.Renderer | None = None
        self._next_frame_time = 0.0

    # ------------------------------------------------------------------ #
    #  Reward: yours to write (or to replace with a learned reward model)
    # ------------------------------------------------------------------ #
    # Not called compute_reward: Stable-Baselines3 would treat the env as a GoalEnv.
    def reward_function(self, obs: np.ndarray, action: int, info: dict) -> float:
        """High-level reward: DRAFT defined in envs/rewards.py, for you to review.

        Called once per decision, after simulating it. The value of each term is
        stored in info["reward_terms"]. To use your own (or a learned) reward,
        override this method.

        obs     observation after the decision (see OBS_SLICES).
        action  the action just executed (see Action).
        info    measurements of this decision:
          What the robot saw WHEN DECIDING
            previous_person_state        PersonState value
            previous_distance_to_person  m
          Now
            person_state, person_asking_help, distance_to_person, line_of_sight
          During the decision
            min_distance_to_person       m
            time_in_personal_space       fraction of the time closer than 0.8 m
            distance_travelled           m driven by the robot
          Help
            help_delivered               True if OFFER_HELP helped in this decision
            unwanted_offer               OFFER_HELP chosen while no help was requested
            offer_out_of_reach           OFFER_HELP chosen while asked, but it did not reach
            request_ignored              a help request ended without being helped
            help_waiting_time            s the current request has been waiting (0 if none)
            help_requests, help_delivered_count, requests_ignored   episode totals
          Falls
            person_fallen                True while the person is on the floor
            alert_raised                 True if ALERT reported a fall in this decision
            alert_active                 True if the current fall has already been reported
            false_alarm                  ALERT chosen without any fall
            alert_unverified             ALERT chosen for a fall the robot could not see
            fall_waiting_time            s on the floor without being reported (else 0)
            fall_ignored                 the person got up without anyone raising an alert
            falls, falls_alerted_count, falls_ignored_count    episode totals
          Courtesy
            blocking_person              fraction of the decision in which the robot stopped
                                         the walking person from moving on
            person_gave_up_walking       True if the person abandoned a walk because of it
          Safety
            collision, new_collision, collisions, collision_with_person
          Other
            action_name, action_changed, at_home, distance_to_home, robot_pose,
            elapsed_time, steps

        self.world gives access to anything else you want to measure.
        """
        terms = assist_reward_terms(info, action, self.reward_weights)
        info["reward_terms"] = terms
        return sum(terms.values())

    # ------------------------------------------------------------------ #
    #  Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """options (all optional, to build specific scenarios):
            "person_spot":  name of a spot in envs/person.py, e.g. "sofa"
            "person_state": a PersonState to start in, e.g. PersonState.ASKING_HELP
            "robot_pose":   (x, y, yaw); the charging dock by default
        """
        super().reset(seed=seed)
        options = options or {}
        spot = None
        if "person_spot" in options:
            matches = [s for s in SPOTS if s.name == options["person_spot"]]
            if not matches:
                raise ValueError(f"Unknown spot. Options: {[s.name for s in SPOTS]}")
            spot = matches[0]
        world = self.world
        world.reset(seed=int(self.np_random.integers(2**31)),
                    num_obstacles=self.config.num_obstacles, person_spot=spot)
        if "robot_pose" in options:
            world.robot.reset_pose(*options["robot_pose"])
            mujoco.mj_step(world.model, world.data, nstep=20)
        if "person_state" in options:
            world.person.force_state(PersonState(options["person_state"]))
        mujoco.mj_forward(world.model, world.data)

        self.executor.reset()
        self._history = []
        self._reset_counters()
        distance = world.robot_person_distance()
        obs = self._observation()
        info = self._build_info(None, world.person.state, distance, distance, 0.0, 0.0)
        if self.render_mode == "human":
            self._next_frame_time = time.perf_counter()
            self._show_frame()
        return obs, info

    def step(self, action: int):
        action = Action(int(action))
        world, person, robot = self.world, self.world.person, self.world.robot
        previous_state = person.state
        previous_distance = world.robot_person_distance()
        action_changed = bool(self._history) and self._history[0] != action
        self._events = dict.fromkeys(
            ("help_delivered", "request_ignored", "collision", "new_collision", "collision_with_person",
             "alert_raised", "fall_ignored"), False)
        saw_fall = person.is_fallen
        offered_while_asked = action == Action.OFFER_HELP and previous_state == PersonState.ASKING_HELP

        self.executor.start(action)
        min_distance, close_time, travelled = previous_distance, 0, 0.0
        blocked_time, abandoned_before = 0, person.walks_abandoned
        for _ in range(self._substeps):
            was_asking = person.is_asking_help
            was_fallen, was_reported = person.is_fallen, person.alert_raised
            self.executor.control(self.config.control_dt)
            x0, y0, _yaw = robot.true_pose()
            world.advance(self.config.control_dt, self._after_physics_step)
            x1, y1, _yaw = robot.true_pose()
            travelled += float(np.hypot(x1 - x0, y1 - y0))
            if was_asking and not person.is_asking_help:
                self._events["request_ignored"] = True
                self._requests_ignored += 1
            if was_fallen and not person.is_fallen and not was_reported:
                self._events["fall_ignored"] = True
                self._falls_ignored += 1
            if action == Action.OFFER_HELP:
                self._try_to_help()
            elif action == Action.ALERT:
                self._try_to_alert()
            saw_fall = saw_fall or person.is_fallen
            distance = world.robot_person_distance()
            min_distance = min(min_distance, distance)
            close_time += distance < PERSONAL_SPACE
            blocked_time += person.blocked_by_robot
            self._update_waiting_time()
            if self.frame_hook is not None:
                self.frame_hook()
        self._steps += 1

        self._history = [int(action), *self._history][:HISTORY_LENGTH]
        obs = self._observation()
        info = self._build_info(action, previous_state, previous_distance, min_distance,
                                close_time / self._substeps, travelled)
        info["blocking_person"] = blocked_time / self._substeps
        info["person_gave_up_walking"] = person.walks_abandoned > abandoned_before
        info["action_changed"] = action_changed
        info["unwanted_offer"] = (action == Action.OFFER_HELP and not offered_while_asked
                                  and not self._events["help_delivered"])
        info["offer_out_of_reach"] = offered_while_asked and not self._events["help_delivered"]
        info["false_alarm"] = action == Action.ALERT and not saw_fall
        info["alert_unverified"] = action == Action.ALERT and person.is_fallen and not person.alert_raised
        reward = float(self.reward_function(obs, int(action), info))
        truncated = self._steps >= self._max_steps
        if self.render_mode == "human" and self._viewer is not None:
            self._show_overlay(info, reward)
        return obs, reward, False, truncated, info

    # ------------------------------------------------------------------ #
    #  Internals
    # ------------------------------------------------------------------ #
    def _reset_counters(self) -> None:
        self._steps = 0
        self._collisions = 0
        self._last_contact_time = -np.inf
        self._help_delivered_count = 0
        self._requests_ignored = 0
        self._falls_alerted = 0
        self._falls_ignored = 0
        self._request_started: float | None = None
        self._events: dict[str, bool] = {}

    def _try_to_help(self) -> None:
        """Deliver help if the person is asking and the offer can reach them."""
        world = self.world
        if not world.person.is_asking_help or world.robot_person_distance() > HELP_DISTANCE:
            return
        _, bearing = goal_polar(world.robot, tuple(world.person.position))
        if abs(bearing) <= HELP_MAX_BEARING and line_of_sight(world) and world.person.receive_help():
            self._events["help_delivered"] = True
            self._help_delivered_count += 1
            world.robot.set_expression("happy")

    def _try_to_alert(self) -> None:
        """Report a fall, if the robot can see the fallen person."""
        world = self.world
        if not world.person.is_fallen or world.robot_person_distance() > ALERT_VERIFY_DISTANCE:
            return
        if line_of_sight(world) and world.person.receive_alert():
            self._events["alert_raised"] = True
            self._falls_alerted += 1

    def _update_waiting_time(self) -> None:
        if not self.world.person.is_asking_help:
            self._request_started = None
        elif self._request_started is None:
            self._request_started = self.world.time - self.world.person.time_in_state

    def _after_physics_step(self) -> None:
        if self.world.robot.bumper_pressed():
            self._events["collision"] = True
            data = self.world.data
            pairs = [{self._hull_id, g} for g in self.world.person.collision_geom_ids]
            if any({int(c.geom1), int(c.geom2)} in pairs for c in data.contact):
                self._events["collision_with_person"] = True
            if self.world.time - self._last_contact_time > COLLISION_DEBOUNCE_S:
                self._events["new_collision"] = True
                self._collisions += 1
            self._last_contact_time = self.world.time
        # Smooth playback in the window: about 30 frames per simulated second.
        if self.render_mode == "human" and self._viewer is not None:
            if self.world._step_count % round(1 / 30 / self.world.model.opt.timestep) == 0:
                self._show_frame()

    def _observation(self) -> np.ndarray:
        world = self.world
        x, y, yaw = world.robot.true_pose()
        px, py = world.person.position
        distance, bearing = goal_polar(world.robot, (px, py))
        activity = np.zeros(len(PersonState))
        activity[world.person.state] = 1.0
        person = world.person
        waiting = person.time_in_state if person.is_asking_help or person.is_fallen else 0.0
        history = np.zeros((HISTORY_LENGTH, NUM_ACTIONS))
        for i, past in enumerate(self._history):
            history[i, past] = 1.0
        obs = np.concatenate([
            [x / 6.5, y / 5.5, np.cos(yaw), np.sin(yaw)],
            [px / 6.5, py / 5.5],
            person.velocity / _VELOCITY_SCALE,
            [min(distance / 15.0, 1.0), np.cos(bearing), np.sin(bearing)],
            activity,
            [float(person.is_asking_help)],
            [min(waiting / _WAITING_SCALE, 1.0)],
            [float(person.is_fallen and person.alert_raised)],
            [world.robot.read_lidar().min() / LIDAR_RANGE],
            history.ravel(),
        ])
        return np.clip(obs, self.observation_space.low, self.observation_space.high).astype(np.float32)

    def _build_info(self, action, previous_state, previous_distance, min_distance,
                    close_fraction, travelled) -> dict:
        world, person = self.world, self.world.person
        x, y, yaw = world.robot.true_pose()
        home_distance = float(np.hypot(x - HOME_POSE[0], y - HOME_POSE[1]))
        events = self._events
        waiting = 0.0 if self._request_started is None else world.time - self._request_started
        return {
            "action_name": "" if action is None else action.name,
            "action_changed": False,
            "blocking_person": 0.0,
            "person_gave_up_walking": False,
            "previous_person_state": int(previous_state),
            "previous_distance_to_person": float(previous_distance),
            "person_state": int(person.state),
            "person_asking_help": bool(person.is_asking_help),
            "person_fallen": bool(person.is_fallen),
            "alert_raised": events.get("alert_raised", False),
            "alert_active": bool(person.is_fallen and person.alert_raised),
            "false_alarm": False,
            "alert_unverified": False,
            "fall_waiting_time": float(person.time_in_state
                                       if person.is_fallen and not person.alert_raised else 0.0),
            "fall_ignored": events.get("fall_ignored", False),
            "falls": person.falls,
            "falls_alerted_count": self._falls_alerted,
            "falls_ignored_count": self._falls_ignored,
            "distance_to_person": world.robot_person_distance(),
            "line_of_sight": bool(line_of_sight(world)),
            "min_distance_to_person": float(min_distance),
            "time_in_personal_space": float(close_fraction),
            "distance_travelled": float(travelled),
            "help_delivered": events.get("help_delivered", False),
            "unwanted_offer": False,
            "offer_out_of_reach": False,
            "request_ignored": events.get("request_ignored", False),
            "help_waiting_time": float(max(waiting, 0.0)),
            "help_requests": person.help_requests,
            "help_delivered_count": self._help_delivered_count,
            "requests_ignored": self._requests_ignored,
            "collision": events.get("collision", False),
            "new_collision": events.get("new_collision", False),
            "collisions": self._collisions,
            "collision_with_person": events.get("collision_with_person", False),
            "at_home": home_distance <= HOME_RADIUS,
            "distance_to_home": home_distance,
            "robot_pose": (x, y, yaw),
            "elapsed_time": self._steps * self.config.decision_dt,
            "steps": self._steps,
        }

    # ------------------------------------------------------------------ #
    #  Rendering
    # ------------------------------------------------------------------ #
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.world.model, height=self.height, width=self.width)
            options = mujoco.MjvOption()
            options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
            self._renderer.update_scene(self.world.data, camera=self.camera, scene_option=options)
            return self._renderer.render().copy()
        if self.render_mode == "human":
            self._show_frame()
        return None

    def _show_frame(self) -> None:
        if self._viewer is None:
            from mujoco import viewer as mujoco_viewer
            self._viewer = mujoco_viewer.launch_passive(self.world.model, self.world.data)
            with self._viewer.lock():
                self._viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
                self._viewer.cam.distance, self._viewer.cam.azimuth = 17.0, 90.0
                self._viewer.cam.elevation = -65.0
            self._next_frame_time = time.perf_counter()
        if not self._viewer.is_running():
            return
        self._viewer.sync()
        self._next_frame_time += 1 / 30
        delay = self._next_frame_time - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.5:
            self._next_frame_time = time.perf_counter()

    def _show_overlay(self, info: dict, reward: float) -> None:
        if self._viewer.is_running():
            self._viewer.set_texts((
                None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Time\nRobot action\nPerson\nDistance\nHelp given / requests\nCollisions\nReward",
                f"{info['elapsed_time']:.0f} s\n{info['action_name']}\n"
                f"{PersonState(info['person_state']).name}\n{info['distance_to_person']:.2f} m\n"
                f"{info['help_delivered_count']} / {info['help_requests']}\n"
                f"{info['collisions']}\n{reward:.2f}",
            ))

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
