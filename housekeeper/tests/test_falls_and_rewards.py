"""Tests for falls, the observations that go with them, and the draft rewards."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from housekeeper.envs.assist_env import OBS_SIZE, OBS_SLICES, AssistEnv
from housekeeper.envs.behaviors import Action
from housekeeper.envs.nav_env import NavEnv
from housekeeper.envs.person import FALLEN_COLOR, NORMAL_COLOR, SPOTS, PersonConfig, PersonState
from housekeeper.envs.rewards import (
    AssistRewardWeights,
    NavRewardWeights,
    assist_reward_terms,
    distance_terms,
    nav_reward_terms,
)

# Nothing happens on its own: tests trigger every event.
QUIET = PersonConfig(resting_duration=(1e6, 1e6), activity_duration=(1e6, 1e6),
                     help_duration=(1e6, 1e6), fallen_duration=(1e6, 1e6),
                     fall_rate_walking=0.0, fall_rate_standing=0.0)
FALLEN = {"person_spot": "sofa", "person_state": PersonState.FALLEN}


@pytest.fixture(scope="module")
def env():
    environment = AssistEnv(person_config=QUIET, num_obstacles=0)
    yield environment
    environment.close()


def approach_until(env, condition, steps=45):
    for _ in range(steps):
        *_, info = env.step(Action.APPROACH)
        if condition(info):
            return info
    return info


def near_fallen(info):
    return info["distance_to_person"] <= 1.65 and info["line_of_sight"]


# --------------------------------------------------------------------------- #
#  Falls: physics, appearance and sensing
# --------------------------------------------------------------------------- #
def test_fall_changes_posture_and_collision_volume(env):
    obs, info = env.reset(seed=0, options=FALLEN)
    world = env.world
    model, data = world.model, world.data
    assert info["person_fallen"] and info["falls"] == 1
    assert obs[OBS_SLICES["activity"]].tolist() == [0, 0, 0, 0, 1]
    assert model.geom("person_lying").contype[0] == 8 and model.geom("person_collision").contype[0] == 0
    mujoco.mj_forward(model, data)
    assert data.geom("person_head").xpos[2] < 0.5, "the head should be near the floor"
    world.advance(0.2)
    assert np.allclose(model.geom("person_torso").rgba, FALLEN_COLOR)

    env.reset(seed=0, options={"person_spot": "sofa"})
    world.advance(0.2)
    assert model.geom("person_lying").contype[0] == 0 and model.geom("person_collision").contype[0] == 2
    assert data.geom("person_head").xpos[2] > 1.4, "a new episode starts standing"
    assert np.allclose(model.geom("person_torso").rgba, NORMAL_COLOR)


@pytest.mark.parametrize("spot", [s.name for s in SPOTS])
def test_lying_person_does_not_move_or_get_pushed_by_furniture(env, spot):
    env.reset(seed=1, options={"person_spot": spot, "person_state": PersonState.FALLEN})
    before = env.world.person.position
    env.world.advance(2.0)
    np.testing.assert_allclose(env.world.person.position, before, atol=0.02)


def test_lidar_and_bumper_detect_the_lying_body(env):
    env.reset(seed=0, options={"person_spot": "sofa"})
    world = env.world
    person = world.person
    # Move the person to open floor in the kitchen and make them fall there.
    world.data.qpos[person._qpos] = (-0.3, -3.2, 0.0)
    mujoco.mj_forward(world.model, world.data)
    person.force_state(PersonState.FALLEN)
    axis = np.array([np.cos(person.yaw), np.sin(person.yaw)])
    side = np.array([-axis[1], axis[0]])
    # Look at the legs from the side, 0.4 m along the body, where only the lying volume is.
    options = [(person.position + 0.4 * axis + 0.9 * d, d) for d in (side, -side)]
    point, direction = next(o for o in options if world.robot_grid.is_free(tuple(o[0])))
    heading = float(np.arctan2(-direction[1], -direction[0]))
    world.robot.reset_pose(float(point[0]), float(point[1]), heading)
    assert world.robot.read_lidar()[0] == pytest.approx(0.9 - 0.22 - 0.26, abs=0.12)
    world.robot.set_velocity(0.3, 0.0)
    touched = []
    for _ in range(40):
        env._events = {k: False for k in ("collision", "new_collision", "collision_with_person")}
        world.advance(0.1, env._after_physics_step)
        touched.append(env._events["collision_with_person"])
    assert any(touched)


@pytest.mark.parametrize("spot", ["sofa", "armchair", "bed", "kitchen_counter", "window"])
def test_robot_can_reach_and_report_a_fall(env, spot):
    env.reset(seed=3, options={"person_spot": spot, "person_state": PersonState.FALLEN})
    info = approach_until(env, near_fallen)
    assert near_fallen(info) and info["collisions"] == 0
    *_, info = env.step(Action.ALERT)
    assert info["alert_raised"] and info["falls_alerted_count"] == 1


def test_alert_from_far_is_not_verified(env):
    env.reset(seed=0, options={"person_spot": "dining_table", "person_state": PersonState.FALLEN})
    obs, _, _, _, info = env.step(Action.ALERT)
    assert info["alert_unverified"] and not info["alert_raised"] and not info["false_alarm"]
    assert info["fall_waiting_time"] > 0
    assert obs[OBS_SLICES["alert_raised"]][0] == 0 and obs[OBS_SLICES["waiting_time"]][0] > 0


def test_alert_without_a_fall_is_a_false_alarm(env):
    env.reset(seed=0, options={"person_spot": "sofa"})
    *_, info = env.step(Action.ALERT)
    assert info["false_alarm"] and not info["alert_raised"]


def test_reported_person_recovers(env):
    env.reset(seed=3, options=FALLEN)
    approach_until(env, near_fallen)
    obs, _, _, _, info = env.step(Action.ALERT)
    assert info["alert_active"] and obs[OBS_SLICES["alert_raised"]][0] == 1
    *_, info = env.step(Action.ALERT)
    assert not info["alert_raised"] and not info["false_alarm"], "repeating is neither new nor false"
    for _ in range(12):
        *_, info = env.step(Action.WAIT)
    assert not info["person_fallen"] and info["falls_ignored_count"] == 0


def test_unreported_fall_is_flagged_as_ignored():
    environment = AssistEnv(num_obstacles=0, person_config=PersonConfig(
        fallen_duration=(3.0, 3.0), fall_rate_walking=0.0, fall_rate_standing=0.0))
    environment.reset(seed=0, options={"person_state": PersonState.FALLEN})
    flags = [environment.step(Action.WAIT)[4]["fall_ignored"] for _ in range(6)]
    assert sum(flags) == 1
    environment.close()


def test_falls_happen_by_chance_but_rarely():
    environment = AssistEnv()
    episodes_with_fall = 0
    for seed in range(12):
        environment.reset(seed=seed)
        world = environment.world
        world.advance(60.0)
        episodes_with_fall += world.person.falls > 0
    assert 0 <= episodes_with_fall <= 8
    forced = AssistEnv(person_config=PersonConfig(fall_rate_walking=1.0, fall_rate_standing=1.0))
    forced.reset(seed=0)
    forced.world.advance(5.0)
    assert forced.world.person.state == PersonState.FALLEN
    environment.close()
    forced.close()


def test_navigation_task_has_no_falls():
    environment = NavEnv()
    config = environment.world.person.config
    assert config.fall_rate_walking == config.fall_rate_standing == 0.0
    environment.close()


# --------------------------------------------------------------------------- #
#  Observations
# --------------------------------------------------------------------------- #
def test_new_observations(env):
    obs, _ = env.reset(seed=0, options={"person_spot": "sofa"})
    assert obs.shape == (OBS_SIZE,) == (41,)
    assert np.allclose(obs[OBS_SLICES["person_velocity"]], 0, atol=0.01)
    env.world.person.force_state(PersonState.WALKING)
    obs, *_ = env.step(Action.WAIT)
    obs, *_ = env.step(Action.WAIT)
    speed = np.linalg.norm(obs[OBS_SLICES["person_velocity"]] * 0.8)
    assert speed == pytest.approx(np.linalg.norm(env.world.person.velocity), abs=1e-4)
    assert speed > 0.1

    env.reset(seed=0, options={"person_spot": "sofa", "person_state": PersonState.ASKING_HELP})
    for _ in range(6):
        obs, *_ = env.step(Action.WAIT)
    assert obs[OBS_SLICES["waiting_time"]][0] == pytest.approx(6 / 60, abs=0.01)


# --------------------------------------------------------------------------- #
#  Rewards
# --------------------------------------------------------------------------- #
def test_assist_reward_is_the_sum_of_its_terms(env):
    env.reset(seed=0, options={"person_spot": "sofa"})
    _, reward, _, _, info = env.step(Action.OFFER_HELP)
    assert info["reward_terms"]["unwanted_offer"] == AssistRewardWeights().unwanted_offer
    assert reward == pytest.approx(sum(info["reward_terms"].values()))


def test_important_events_have_the_expected_sign(env):
    env.reset(seed=3, options=FALLEN)
    _, reward, _, _, info = env.step(Action.WAIT)
    assert reward < 0 and info["reward_terms"]["fall_waiting"] < 0
    approach_until(env, near_fallen)
    _, reward, *_ = env.step(Action.ALERT)
    assert reward > 10

    env.reset(seed=0, options={"person_spot": "sofa", "person_state": PersonState.ASKING_HELP})
    approach_until(env, lambda i: i["distance_to_person"] <= 1.1 and i["line_of_sight"])
    for _ in range(3):
        _, reward, _, _, info = env.step(Action.OFFER_HELP)
        if info["help_delivered"]:
            break
    assert info["help_delivered"] and reward > 8
    assert info["reward_terms"]["too_far"] == 0


def test_weights_can_be_changed():
    environment = AssistEnv(reward_weights=AssistRewardWeights(false_alarm=-7.0, action_change=0.0))
    environment.reset(seed=0, options={"person_spot": "sofa"})
    *_, info = environment.step(Action.ALERT)
    assert info["reward_terms"]["false_alarm"] == -7.0
    environment.close()


def test_nav_progress_adds_up_to_the_distance_gained():
    environment = NavEnv(include_person=False, num_obstacles=0)
    _, info = environment.reset(seed=1)
    start = info["distance_to_goal"]
    total = 0.0
    for _ in range(25):
        bearing = info["goal_bearing"]
        action = np.array([0.5 * max(0, np.cos(bearing)) ** 3, np.clip(bearing, -0.6, 0.6)], np.float32)
        _, reward, terminated, _, info = environment.step(action)
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        total += info["reward_terms"]["progress"]
        if terminated:
            break
    expected = NavRewardWeights().progress * (start - info["distance_to_goal"])
    assert total == pytest.approx(expected, abs=1e-6)
    environment.close()


@pytest.mark.parametrize("distance", [0.9, 1.4, 2.0])
def test_comfort_band_gives_a_small_bonus(distance):
    terms = distance_terms(distance, distance, True, False, AssistRewardWeights())
    assert terms == {"too_close": 0.0, "comfort": 0.1, "too_far": 0.0}


def test_comfort_band_is_asymmetric():
    weights = AssistRewardWeights()

    def total(distance):
        return sum(distance_terms(distance, distance, True, False, weights).values())

    assert total(0.47) == pytest.approx(-1.0)
    assert total(0.8) > total(0.65) > total(0.5), "worse the closer it gets"
    assert total(3.0) == pytest.approx(-0.05)
    assert total(12.0) == pytest.approx(-0.2), "the far penalty is capped"
    assert total(0.55) < 3 * total(12.0), "very close must hurt much more than very far"


def test_no_bonus_through_a_wall_or_when_needed():
    weights = AssistRewardWeights()
    assert distance_terms(1.5, 1.5, False, False, weights)["comfort"] == 0.0
    needed = distance_terms(6.0, 6.0, True, True, weights)
    assert needed["too_far"] == 0.0 and needed["comfort"] == 0.0
    assert distance_terms(0.5, 0.5, True, True, weights)["too_close"] < -0.8


def test_reward_functions_are_pure():
    info = dict(previous_distance_to_goal=1.0, distance_to_goal=0.9, is_success=False,
                new_collision=True, collision=True, collision_with_person=True, min_lidar=0.0)
    terms = nav_reward_terms(info, np.array([1.0, 0.0]), np.array([0.0, 0.0]), NavRewardWeights())
    assert terms["progress"] == pytest.approx(0.2)
    assert terms["person_collision"] == -3.0 and terms["proximity"] == pytest.approx(-0.05)
    assert terms["smoothness"] == pytest.approx(-0.01)
    assert assist_reward_terms.__module__ == "housekeeper.envs.rewards"
