"""Low-level controllers: turn "go to this nearby point" into a velocity command.

The high-level environment plans a path (A*) and hands the controller one nearby
waypoint at a time. Two implementations share the same interface:

    ScriptedController   provisional hand-written steering (no learning), the default
    PolicyController     THE PLUG for your trained NavEnv policy

To use your own policy later (example with Stable-Baselines3):

    model = PPO.load("my_nav_policy")
    controller = PolicyController(lambda obs: model.predict(obs, deterministic=True)[0])
    env = AssistEnv(controller=controller)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from housekeeper.envs.nav_env import action_to_velocity, build_nav_observation, goal_polar
from housekeeper.robot.hk01 import HK01

Point = tuple[float, float]


class LowLevelController(ABC):
    """Called at 10 Hz while the robot has somewhere to go."""

    #: how far along the planned path the waypoint is placed [m]
    lookahead: float = 0.5

    def reset(self) -> None:
        """Forget internal state (new episode or new movement)."""

    @abstractmethod
    def velocity(self, robot: HK01, waypoint: Point, is_final: bool) -> tuple[float, float]:
        """Return (v [m/s], w [rad/s]). is_final: the waypoint is the end of the path."""


class ScriptedController(LowLevelController):
    """Turn towards the waypoint, drive, slow down for things in front.

    If the bumper stays pressed it backs up for a moment to get unstuck.
    """

    lookahead = 0.4
    max_speed = 0.45      # m/s
    max_turn = 1.8        # rad/s
    turn_gain = 2.5
    _front_beams = (15, 0, 1)   # -22.5, 0 and +22.5 degrees
    _stuck_calls = 6            # 0.6 s of contact
    _backup_calls = 6

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._contact_count = 0
        self._backup_count = 0

    def velocity(self, robot, waypoint, is_final):
        distance, bearing = goal_polar(robot, waypoint)
        turn = float(np.clip(self.turn_gain * bearing, -self.max_turn, self.max_turn))

        self._contact_count = self._contact_count + 1 if robot.bumper_pressed() else 0
        if self._contact_count >= self._stuck_calls:
            self._contact_count, self._backup_count = 0, self._backup_calls
        if self._backup_count > 0:
            self._backup_count -= 1
            return -0.15, turn

        speed = self.max_speed * max(0.0, np.cos(bearing)) ** 3
        if is_final:
            speed = min(speed, 0.8 * distance + 0.05)
        front_gap = float(robot.read_lidar()[list(self._front_beams)].min())
        speed *= float(np.clip((front_gap - 0.02) / 0.25, 0.0, 1.0))
        return float(speed), turn


class PolicyController(LowLevelController):
    """Runs a trained NavEnv policy: it receives exactly the NavEnv observation."""

    lookahead = 1.0   # NavEnv goals are 1..3.5 m away

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray], lookahead: float | None = None):
        """predict(observation) -> action in [-1, 1]^2.

        lookahead: metres along the path where the waypoint is placed. None keeps the class
        default (1.0, what the NavEnv-trained policies expect); a policy trained with another
        lookahead (e.g. DAgger: 0.4) must receive it here (see housekeeper/rl/nav_model.py).
        """
        self.predict = predict
        if lookahead is not None:
            self.lookahead = float(lookahead)   # instance attribute shadows the class default
        self.reset()

    def reset(self) -> None:
        self._prev_action = np.zeros(2, np.float32)

    def velocity(self, robot, waypoint, is_final):
        observation = build_nav_observation(robot, waypoint, self._prev_action)
        action = np.clip(np.asarray(self.predict(observation), dtype=np.float32).reshape(2), -1.0, 1.0)
        self._prev_action = action
        return action_to_velocity(action)
