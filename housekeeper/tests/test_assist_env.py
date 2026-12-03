"""Tests for the high-level environment HK01Assist-v0.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import housekeeper.envs  # noqa: F401  (registers the environments)
from housekeeper.envs.assist_env import NUM_ACTIONS, OBS_SIZE, OBS_SLICES, AssistEnv
from housekeeper.envs.behaviors import AWAY_DISTANCE, Action
from housekeeper.envs.controllers import PolicyController
from housekeeper.envs.nav_env import OBS_SIZE as NAV_OBS_SIZE
from housekeeper.envs.nav_env import OBS_SLICES as NAV_SLICES
from housekeeper.envs.person import PersonConfig, PersonState
from housekeeper.robot.hk01 import ACTION_COLORS

# A person who stays put, to test the robot behaviours on their own.
STILL = PersonConfig(resting_duration=(1e6, 1e6), activity_duration=(1e6, 1e6),
                     help_duration=(1e6, 1e6), fall_rate_walking=0.0, fall_rate_standing=0.0)


@pytest.fixture(scope="module")
def env():
    environment = AssistEnv(person_config=STILL, num_obstacles=0)
    yield environment
    environment.close()


def repeat(env, action, steps, until=lambda info: False):
    info = None
    for _ in range(steps):
        *_, info = env.step(action)
        if until(info):
            break
    return info


def close_to_person(info):
    return info["distance_to_person"] <= 1.05 and info["line_of_sight"]


# --------------------------------------------------------------------------- #
#  Gymnasium API
# --------------------------------------------------------------------------- #
def test_gymnasium_env_checker():
    environment = gym.make("HK01Assist-v0")
    check_env(environment.unwrapped, skip_render_check=True)
    environment.close()


def test_spaces_and_episode_length():
    environment = AssistEnv()
    assert environment.action_space.n == NUM_ACTIONS == 7
    obs, _ = environment.reset(seed=0)
    assert obs.shape == (OBS_SIZE,)
    environment.action_space.seed(0)
    steps, truncated = 0, False
    while not truncated:
        obs, reward, terminated, truncated, info = environment.step(environment.action_space.sample())
        steps += 1
        assert environment.observation_space.contains(obs)
        assert reward == pytest.approx(sum(info["reward_terms"].values())) and not terminated
    assert steps == 60
    assert info["elapsed_time"] == 60 and environment.world.time == pytest.approx(60.0)
    environment.close()


def test_same_seed_same_episode():
    environment = AssistEnv()
    actions = [0, 0, 0, 0, 0, 1, 1, 3, 4, 4, 2, 6]

    def rollout(seed):
        obs, _ = environment.reset(seed=seed)
        return np.array([obs] + [environment.step(a)[0] for a in actions])

    first = rollout(5)
    rollout(6)
    np.testing.assert_allclose(rollout(5), first, atol=1e-6)
    environment.close()


def test_observation_content(env):
    obs, info = env.reset(seed=1, options={"person_spot": "sofa"})
    assert obs[OBS_SLICES["activity"]].tolist() == [1, 0, 0, 0, 0]
    assert obs[OBS_SLICES["help_request"]][0] == 0
    assert obs[OBS_SLICES["last_actions"]].sum() == 0
    np.testing.assert_allclose(obs[OBS_SLICES["person_position"]], env.world.person.position / (6.5, 5.5), atol=1e-5)

    env.step(Action.WAIT)
    obs, *_ = env.step(Action.ALERT)
    history = obs[OBS_SLICES["last_actions"]].reshape(3, 7)
    assert history[0].argmax() == Action.ALERT and history[1].argmax() == Action.WAIT
    assert history[2].sum() == 0

    obs, info = env.reset(seed=1, options={"person_state": PersonState.ASKING_HELP})
    assert obs[OBS_SLICES["activity"]].tolist() == [0, 0, 1, 0, 0]
    assert obs[OBS_SLICES["help_request"]][0] == 1 and info["person_asking_help"]


# --------------------------------------------------------------------------- #
#  The 7 behaviours
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spot", ["sofa", "armchair", "kitchen_counter", "dining_table", "window"])
def test_approach_reaches_the_person(env, spot):
    env.reset(seed=2, options={"person_spot": spot})
    info = repeat(env, Action.APPROACH, 40, until=close_to_person)
    assert close_to_person(info)
    info = repeat(env, Action.APPROACH, 4)
    assert info["collisions"] == 0 and info["distance_to_person"] > 0.6
    assert abs(env.observation_space.shape[0]) == OBS_SIZE


def test_follow_keeps_more_distance_than_approach(env):
    env.reset(seed=0, options={"person_spot": "sofa"})
    info = repeat(env, Action.FOLLOW, 30)
    assert 1.1 < info["distance_to_person"] <= 1.85
    assert info["line_of_sight"] and info["collisions"] == 0


@pytest.mark.parametrize("spot", ["sofa", "armchair", "bed"])
def test_move_away_creates_distance(env, spot):
    env.reset(seed=0, options={"person_spot": spot})
    repeat(env, Action.APPROACH, 40, until=close_to_person)
    info = repeat(env, Action.MOVE_AWAY, 20, until=lambda i: i["distance_to_person"] >= AWAY_DISTANCE)
    assert info["distance_to_person"] >= AWAY_DISTANCE
    assert info["collisions"] == 0


def test_return_home(env):
    env.reset(seed=0, options={"person_spot": "dining_table"})
    repeat(env, Action.APPROACH, 25)
    assert env.step(Action.WAIT)[4]["distance_to_home"] > 2.0
    info = repeat(env, Action.RETURN_HOME, 45, until=lambda i: i["at_home"])
    assert info["at_home"] and info["collisions"] == 0


@pytest.mark.parametrize("action", [Action.WAIT, Action.ALERT])
def test_wait_and_alert_do_not_move(env, action):
    env.reset(seed=0, options={"person_spot": "bed"})
    info = repeat(env, action, 3)
    assert info["distance_travelled"] < 0.01 and info["at_home"]


def test_each_action_shows_its_light(env):
    env.reset(seed=0, options={"person_spot": "bed"})
    for action in Action:
        env.step(action)
        assert env.world.robot.action_light == action.name.lower()
        assert action.name.lower() in ACTION_COLORS


# --------------------------------------------------------------------------- #
#  Help requests
# --------------------------------------------------------------------------- #
def test_offer_help_does_not_reach_from_far(env):
    env.reset(seed=0, options={"person_spot": "sofa", "person_state": PersonState.ASKING_HELP})
    info = repeat(env, Action.OFFER_HELP, 4)
    assert not info["help_delivered"] and info["offer_out_of_reach"] and not info["unwanted_offer"]
    assert info["distance_travelled"] < 0.01 and info["person_asking_help"]
    assert info["help_waiting_time"] == pytest.approx(4.0, abs=0.2)


def test_approach_then_offer_help_succeeds(env):
    env.reset(seed=0, options={"person_spot": "sofa", "person_state": PersonState.ASKING_HELP})
    repeat(env, Action.APPROACH, 40, until=close_to_person)
    delivered = []
    for _ in range(3):
        *_, info = env.step(Action.OFFER_HELP)
        delivered.append(info["help_delivered"])
        if info["help_delivered"]:
            break
    assert delivered[-1] and info["help_delivered_count"] == 1
    assert not info["request_ignored"] and info["requests_ignored"] == 0
    assert info["previous_person_state"] == PersonState.ASKING_HELP


def test_offer_without_request_is_unwanted(env):
    env.reset(seed=0, options={"person_spot": "sofa"})
    *_, info = env.step(Action.OFFER_HELP)
    assert info["unwanted_offer"] and not info["help_delivered"]


def test_no_help_through_walls(env):
    """Robot in the hall, person in the living room right behind the wall."""
    env.reset(seed=0, options={"person_spot": "bookshelf", "person_state": PersonState.ASKING_HELP,
                               "robot_pose": (-5.7, 0.75, np.pi / 2)})
    *_, info = env.step(Action.OFFER_HELP)
    assert info["distance_to_person"] < 1.3, "test setup: robot should be within help distance"
    assert not info["line_of_sight"] and not info["help_delivered"]


def test_ignored_request_is_reported():
    environment = AssistEnv(person_config=PersonConfig(help_duration=(2.0, 2.0)), num_obstacles=0)
    environment.reset(seed=0, options={"person_state": PersonState.ASKING_HELP})
    ignored = [environment.step(Action.WAIT)[4]["request_ignored"] for _ in range(4)]
    assert sum(ignored) == 1
    assert environment.step(Action.WAIT)[4]["requests_ignored"] == 1
    environment.close()


# --------------------------------------------------------------------------- #
#  Plug for the trained low-level policy, hooks and rendering
# --------------------------------------------------------------------------- #
def test_policy_controller_receives_navenv_observations():
    seen = []

    def stand_in_policy(obs):  # hand-written stand-in for a trained model
        seen.append(obs.copy())
        cos_b, sin_b = obs[NAV_SLICES["goal_bearing"]]
        return np.array([0.6 * max(cos_b, 0.0) ** 3, np.clip(0.7 * np.arctan2(sin_b, cos_b), -0.6, 0.6)])

    environment = AssistEnv(person_config=STILL, num_obstacles=0, controller=PolicyController(stand_in_policy))
    environment.reset(seed=0, options={"person_spot": "sofa"})
    # The way to the sofa first goes AWAY from it (through the door), so only arrival counts.
    info = repeat(environment, Action.APPROACH, 45, until=close_to_person)
    assert len(seen) > 50 and all(o.shape == (NAV_OBS_SIZE,) for o in seen)
    assert close_to_person(info)
    environment.close()


def test_frame_hook_and_rgb_array():
    environment = AssistEnv(render_mode="rgb_array", width=320, height=180)
    environment.reset(seed=0)
    frames = []
    environment.frame_hook = lambda: frames.append(environment.render())
    environment.step(Action.APPROACH)
    assert len(frames) == 10, "10 frames per decision = 10 fps video"
    assert frames[0].shape == (180, 320, 3) and frames[0].std() > 10
    environment.close()


# --------------------------------------------------------------------------- #
#  Courtesy: the robot must not block the person
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("action", [Action.APPROACH, Action.FOLLOW])
def test_robot_does_not_block_a_walking_person(action):
    walking_only = PersonConfig(help_rate_while_walking=0.0, p_help_after_rest=0.0,
                                p_help_after_activity=0.0, fall_rate_walking=0.0,
                                fall_rate_standing=0.0)
    environment = AssistEnv(person_config=walking_only)
    walking = blocked = 0

    def watch():
        nonlocal walking, blocked
        person = environment.world.person
        if person.state == PersonState.WALKING:
            walking += 1
            blocked += person.blocked_by_robot

    environment.frame_hook = watch
    abandoned = 0
    for seed in range(4):
        environment.reset(seed=seed)
        repeat(environment, action, 45)
        abandoned += environment.world.person.walks_abandoned
    assert walking > 300, "test setup: the person should walk a lot"
    assert blocked / walking < 0.08, f"person blocked {blocked / walking:.0%} of the walking time"
    assert abandoned <= 1
    environment.close()


def test_robot_gets_out_of_the_way_after_helping():
    """Help, then WAIT right next to the person: they must still be able to leave."""
    from housekeeper.scripts.demo import choose_action

    environment = AssistEnv(person_config=PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0))
    walking = blocked = abandoned = 0

    def watch():
        nonlocal walking, blocked
        person = environment.world.person
        if person.state == PersonState.WALKING:
            walking += 1
            blocked += person.blocked_by_robot

    environment.frame_hook = watch
    for spot in ("armchair", "kitchen_counter", "bookshelf", "wardrobe"):
        _, info = environment.reset(seed=3, options={"person_spot": spot,
                                                     "person_state": PersonState.ASKING_HELP})
        for _ in range(55):
            *_, info = environment.step(choose_action(info))
        abandoned += environment.world.person.walks_abandoned
    assert walking > 100, "test setup: the person should walk after being helped"
    assert blocked / walking < 0.10, f"person blocked {blocked / walking:.0%} of the walking time"
    assert abandoned == 0
    environment.close()
