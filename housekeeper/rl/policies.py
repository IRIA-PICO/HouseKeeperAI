"""Reference policies for NavEnv, all with the same interface.

    policy.reset(env, seed)   called right after env.reset()
    policy.act(obs, env)      returns an action in [-1, 1]^2

`env` is the unwrapped NavEnv. Learned policies only need `obs`; the expert also
uses privileged information from `env` (the map, the exact pose and the A* path)
that the observation does NOT contain. Keep that in mind for Behavioral Cloning.

Policies:
    ExpertNavPolicy   A* path + ScriptedController (the hand-written baseline)
    GreedyNavPolicy   drive straight at the goal, ignore obstacles
    RandomNavPolicy   random actions, each one kept for a few steps
    SB3NavPolicy      a Stable-Baselines3 model in memory
    ModelNavPolicy    a trained Stable-Baselines3 model loaded from a .zip file
"""

from __future__ import annotations

import numpy as np

from housekeeper.envs.behaviors import _point_along_path  # same path follower as AssistEnv
from housekeeper.envs.controllers import ScriptedController
from housekeeper.robot.hk01 import MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED


def velocity_to_action(v: float, w: float) -> np.ndarray:
    """Inverse of nav_env.action_to_velocity: (v [m/s], w [rad/s]) -> action in [-1, 1]."""
    action = np.array([v / MAX_LINEAR_SPEED, w / MAX_ANGULAR_SPEED], dtype=np.float32)
    return np.clip(action, -1.0, 1.0)


class NavPolicy:
    """Base class: a policy that drives the robot in NavEnv."""

    name = "base"

    def reset(self, env, seed: int | None = None) -> None:
        """Forget the previous episode."""

    def act(self, obs: np.ndarray, env) -> np.ndarray:
        raise NotImplementedError


class ExpertNavPolicy(NavPolicy):
    """A* on the occupancy grid + the provisional ScriptedController.

    This mirrors how AssistEnv moves the robot (behaviors.py, _drive_to):
      1. plan a path with A* from the robot to the goal (once per goal);
      2. drop the path nodes that have already been reached;
      3. aim at a point `lookahead` metres along the path, closer if a straight
         line to it would cut a corner;
      4. ScriptedController turns that point into (v, w).
    Without step 2 the robot ends up spinning around a node it has already passed.
    """

    name = "expert"

    def __init__(self):
        self.controller = ScriptedController()
        self._path: list[tuple[float, float]] | None = None
        self._planned_goal: tuple[float, float] | None = None

    def reset(self, env, seed: int | None = None) -> None:
        self.controller.reset()
        self._path, self._planned_goal = None, None

    def act(self, obs, env) -> np.ndarray:
        robot, grid = env.world.robot, env.world.robot_grid
        x, y, _ = robot.true_pose()
        if self._path is None or self._planned_goal != env.goal:   # new goal (e.g. set_goal)
            self._path = grid.plan((x, y), env.goal)
            self._planned_goal = env.goal
        if not self._path:
            return np.zeros(2, dtype=np.float32)   # no path: stay still

        path = self._path
        while len(path) > 1:
            gap = np.hypot(path[0][0] - x, path[0][1] - y)
            if gap < 0.05 or (gap < 0.2 and grid.line_is_free((x, y), path[1])):
                path.pop(0)
            else:
                break
        lookahead = self.controller.lookahead
        waypoint, is_final = _point_along_path((x, y), path, lookahead)
        while lookahead > 0.15 and not grid.line_is_free((x, y), waypoint):
            lookahead *= 0.7
            waypoint, is_final = _point_along_path((x, y), path, lookahead)
        return velocity_to_action(*self.controller.velocity(robot, waypoint, is_final))


class GreedyNavPolicy(NavPolicy):
    """Turn towards the goal and drive straight at it. Uses only the observation.

    It shows how much of the task can be solved WITHOUT avoiding obstacles.
    """

    name = "greedy"

    def act(self, obs, env) -> np.ndarray:
        cos_bearing, sin_bearing = obs[17], obs[18]   # OBS_SLICES["goal_bearing"]
        bearing = np.arctan2(sin_bearing, cos_bearing)
        forward = 0.7 * max(0.0, cos_bearing) ** 3
        return np.array([forward, np.clip(bearing, -0.6, 0.6)], dtype=np.float32)


class RandomNavPolicy(NavPolicy):
    """Uniform random actions, each kept for `hold_steps` steps.

    A new action every 0.1 s would only make the robot shake in place. Driving
    is mostly forwards, as in scripts/random_agent.py. Seeded in reset() so that
    evaluations are reproducible.
    """

    name = "random"

    def __init__(self, hold_steps: int = 8, forward_only: bool = True):
        self.hold_steps = hold_steps
        self.forward_only = forward_only
        self.rng = np.random.default_rng()
        self._action = np.zeros(2, dtype=np.float32)
        self._steps = 0

    def reset(self, env, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self._steps = 0

    def act(self, obs, env) -> np.ndarray:
        if self._steps % self.hold_steps == 0:
            self._action = self.rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            if self.forward_only:
                self._action[0] = abs(self._action[0])
        self._steps += 1
        return self._action.copy()


class SB3NavPolicy(NavPolicy):
    """A Stable-Baselines3 model that is already in memory (e.g. while training).

    It only uses the observation, like during training.
    obs_normalizer: a VecNormalize object, if the model was trained with one.
    """

    name = "sb3"

    def __init__(self, model, deterministic: bool = True, obs_normalizer=None):
        self.model = model
        self.deterministic = deterministic
        self.obs_normalizer = obs_normalizer

    def act(self, obs, env) -> np.ndarray:
        if self.obs_normalizer is not None:
            obs = self.obs_normalizer.normalize_obs(obs)
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return np.asarray(action, dtype=np.float32).reshape(2)


class ModelNavPolicy(SB3NavPolicy):
    """A trained Stable-Baselines3 model (PPO or SAC) saved as a .zip file.

    If the model was trained with VecNormalize, pass the saved statistics file
    (vecnormalize.pkl) too: otherwise the network receives unnormalised inputs and
    behaves badly. (Our training script does not use VecNormalize: the NavEnv
    observation is already scaled to [-1, 1].)
    """

    name = "model"

    def __init__(self, model_path: str, algorithm: str = "ppo",
                 vecnormalize_path: str | None = None, deterministic: bool = True):
        import pickle

        import torch
        from stable_baselines3 import PPO, SAC

        torch.set_num_threads(1)   # a small MLP: do not steal CPU from a running training
        algorithms = {"ppo": PPO, "sac": SAC}
        if algorithm not in algorithms:
            raise ValueError(f"Unknown algorithm {algorithm!r}, choose from {sorted(algorithms)}")
        obs_normalizer = None
        if vecnormalize_path:
            with open(vecnormalize_path, "rb") as file:
                obs_normalizer = pickle.load(file)
        super().__init__(algorithms[algorithm].load(model_path, device="cpu"), deterministic, obs_normalizer)
        self.name = f"model:{model_path}"


POLICIES = {cls.name: cls for cls in (ExpertNavPolicy, GreedyNavPolicy, RandomNavPolicy)}


def make_policy(name: str) -> NavPolicy:
    """Create a reference policy by name: "expert", "greedy" or "random"."""
    if name not in POLICIES:
        raise ValueError(f"Unknown policy {name!r}, choose from {sorted(POLICIES)}")
    return POLICIES[name]()
