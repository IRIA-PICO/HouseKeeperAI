"""Tests for the low-level navigation environment HK01Nav-v0.

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests -v
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import housekeeper.envs  # noqa: F401  (registers HK01Nav-v0)
from housekeeper.envs.nav_env import OBS_SIZE, OBS_SLICES, NavEnv, build_nav_observation
from housekeeper.envs.person import SPOTS


@pytest.fixture(scope="module")
def env():
    environment = NavEnv()
    yield environment
    environment.close()


def drive_to_goal(env: NavEnv, info: dict) -> np.ndarray:
    """Tiny hand-written steering, only to test that goals can be reached."""
    bearing = info["goal_bearing"]
    forward = 0.7 * max(0.0, np.cos(bearing)) ** 3
    return np.array([forward, np.clip(bearing, -0.6, 0.6)], dtype=np.float32)


# --------------------------------------------------------------------------- #
#  Gymnasium compliance
# --------------------------------------------------------------------------- #
def test_gymnasium_env_checker():
    environment = gym.make("HK01Nav-v0")
    check_env(environment.unwrapped, skip_render_check=True)
    environment.close()


def test_observation_stays_inside_the_space(env):
    env.action_space.seed(1)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (OBS_SIZE,)
    for _ in range(150):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert reward == 0.0  # compute_reward() is intentionally empty
        if terminated or truncated:
            obs, _ = env.reset()


def test_same_seed_same_trajectory(env):
    def rollout():
        obs, info = env.reset(seed=11)
        trace = [obs]
        for i in range(60):
            obs, *_ = env.step(np.array([0.8, np.sin(i / 7)], np.float32))
            trace.append(obs)
        return info["goal"], np.array(trace)

    goal_a, trace_a = rollout()
    env.reset(seed=99)
    goal_b, trace_b = rollout()
    assert goal_a == goal_b
    np.testing.assert_allclose(trace_a, trace_b, atol=1e-6)


# --------------------------------------------------------------------------- #
#  Task sampling
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(10))
def test_sampled_tasks_are_valid(env, seed):
    _, info = env.reset(seed=seed)
    cfg = env.config
    low, high = cfg.goal_distance
    assert low - 0.05 <= info["distance_to_goal"] <= high + 0.05
    assert not info["collision"], "the robot starts inside something"
    assert env.world.robot_grid.is_free(info["goal"])
    assert info["distance_to_person"] >= cfg.min_person_distance_at_start - 0.05
    assert info["initial_path_length"] <= cfg.max_detour * info["distance_to_goal"] + 0.05


def test_goal_is_described_in_the_robot_frame(env):
    obs, info = env.reset(seed=0, options={"start": (-0.5, 0.0, 0.0), "goal": (-0.5, 0.4)})
    cos_b, sin_b = obs[OBS_SLICES["goal_bearing"]]
    assert (cos_b, sin_b) == pytest.approx((0.0, 1.0), abs=0.02), "goal to the left"
    assert info["distance_to_goal"] == pytest.approx(0.4, abs=0.01)


# --------------------------------------------------------------------------- #
#  Episode endings
# --------------------------------------------------------------------------- #
def test_reaching_the_goal_terminates(env):
    successes = 0
    for seed in range(8):
        _, info = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(drive_to_goal(env, info))
        successes += info["is_success"]
        assert terminated == info["is_success"]
    assert successes >= 4, f"only {successes}/8 goals reached with naive steering"


def test_time_limit_truncates():
    environment = NavEnv(max_episode_time=1.0)
    environment.reset(seed=0)
    for step in range(10):
        _, _, terminated, truncated, _ = environment.step(np.zeros(2, np.float32))
    assert truncated and not terminated and step == 9
    environment.close()


def test_collision_is_reported_and_can_terminate():
    environment = NavEnv(terminate_on_collision=True, include_person=False, num_obstacles=0)
    # Facing the north wall of the hall from 35 cm away.
    environment.reset(seed=0, options={"start": (0.3, 0.05, np.pi / 2), "goal": (3.0, 0.0)})
    for _ in range(60):
        obs, _, terminated, truncated, info = environment.step(np.array([0.8, 0.0], np.float32))
        if terminated or truncated:
            break
    assert terminated and info["collision"] and info["collisions"] == 1
    assert not info["collision_with_person"]
    assert obs[OBS_SLICES["bumper"]][0] in (0.0, 1.0)
    environment.close()


def test_pushing_against_a_wall_is_one_collision():
    environment = NavEnv(include_person=False, num_obstacles=0)
    environment.reset(seed=0, options={"start": (0.3, 0.05, np.pi / 2), "goal": (3.0, 0.0)})
    contact_steps = new_events = 0
    for _ in range(80):
        *_, info = environment.step(np.array([0.8, 0.0], np.float32))
        contact_steps += info["collision"]
        new_events += info["new_collision"]
    assert contact_steps > 20, "the robot should keep touching the wall"
    assert info["collisions"] == new_events == 1
    environment.close()


# --------------------------------------------------------------------------- #
#  Person
# --------------------------------------------------------------------------- #
def test_without_person():
    environment = NavEnv(include_person=False)
    _, info = environment.reset(seed=2)
    assert info["distance_to_person"] == float("inf") and info["person_state"] == -1
    environment.world.advance(3.0)
    assert environment.world.person.position[0] > 20.0
    environment.close()


def test_collision_with_the_person_is_identified(env):
    env.reset(seed=0)
    world = env.world
    window = next(s for s in SPOTS if s.name == "window")
    world.reset(seed=0, num_obstacles=0, person_spot=window)
    px, py = world.person.position
    world.robot.reset_pose(float(px), float(py) - 0.8, np.pi / 2)
    touched = False
    for _ in range(30):
        *_, info = env.step(np.array([0.6, 0.0], np.float32))
        touched |= info["collision_with_person"]
    assert touched


@pytest.mark.parametrize("offset", [0.0, 0.06, 0.12, 0.18])
def test_lidar_sees_the_whole_person(env, offset):
    """The beams must not pass between the legs: they see the collision body."""
    world = env.world
    window = next(s for s in SPOTS if s.name == "window")
    world.reset(seed=0, num_obstacles=0, person_spot=window)
    px, py = world.person.position
    world.robot.reset_pose(float(px) + offset, float(py) - 1.2, np.pi / 2)
    expected = 1.2 - np.sqrt(0.22**2 - offset**2) - 0.26
    # The cane may stick out slightly in front of the body.
    assert world.robot.read_lidar()[0] == pytest.approx(expected, abs=0.1)
    assert world.robot.read_lidar()[0] <= expected + 0.02


def test_observation_helper_matches_the_environment(env):
    obs, info = env.reset(seed=4)
    rebuilt = build_nav_observation(env.world.robot, info["goal"], np.zeros(2, np.float32))
    np.testing.assert_allclose(obs, rebuilt)


def test_rgb_array_render():
    environment = NavEnv(render_mode="rgb_array", width=320, height=180)
    environment.reset(seed=0)
    frame = environment.render()
    assert frame.shape == (180, 320, 3) and frame.dtype == np.uint8 and frame.std() > 10
    environment.close()
