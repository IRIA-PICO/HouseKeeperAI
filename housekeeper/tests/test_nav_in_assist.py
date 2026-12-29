"""AssistNavEnv: the hand-over to PPO must not change what AssistEnv does."""

from pathlib import Path

import numpy as np
import pytest

from housekeeper.envs.actions import Action
from housekeeper.envs.controllers import PolicyController
from housekeeper.rl.nav_in_assist import AssistNavEnv
from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv

HIGH = "models/ppo_curriculum/ppo01/latest.zip"
pytestmark = pytest.mark.skipif(not Path(HIGH).exists(), reason="the high-level model is not available")


def policy(obs):
    """A fixed, deterministic function of the observation (bearing and distance to the waypoint)."""
    return np.array([0.6, np.clip(2.0 * np.arctan2(obs[18], obs[17]), -1, 1)], np.float32)


class _Stop(Exception):
    pass


def test_trajectory_is_the_same_as_a_plain_assistenv_run():
    steps, seed = 120, 7
    nav = AssistNavEnv(HIGH, lookahead=0.4)
    obs, _ = nav.reset(seed=seed)
    for _ in range(steps):
        obs, reward, terminated, truncated, _ = nav.step(policy(obs))
        assert np.isfinite(reward) and not terminated and not truncated
    pose, time_now, collisions = nav.env.world.robot.true_pose(), nav.env.world.time, nav.env._collisions
    nav.close()

    # The same episode without the bridge; stop at the (steps + 1)-th call of the controller.
    from stable_baselines3 import PPO
    high = PPO.load(HIGH, device="cpu")
    count = {"calls": 0}

    def plain_policy(observation):
        count["calls"] += 1
        if count["calls"] == steps + 1:
            raise _Stop
        return policy(observation)

    controller = PolicyController(plain_policy)
    controller.lookahead = 0.4
    env = CurriculumAssistEnv(stage=len(STAGES) - 1, controller=controller)
    obs, _ = env.reset(seed=seed)
    try:
        while True:
            obs, *_ = env.step(int(Action(int(high.predict(obs, deterministic=True)[0]))))
    except _Stop:
        pass
    np.testing.assert_allclose(env.world.robot.true_pose(), pose, atol=1e-9)
    assert env.world.time == pytest.approx(time_now) and env._collisions == collisions
    env.close()


def test_episode_ends_truncated_with_episode_info_and_reset_in_the_middle_works():
    nav = AssistNavEnv(HIGH)
    nav.reset(seed=3)
    for _ in range(5):
        nav.step(np.zeros(2, np.float32))
    obs, _ = nav.reset(seed=4)            # abandons the unfinished episode cleanly
    assert obs.shape == (24,)
    truncated, steps, info = False, 0, {}
    while not truncated:
        obs, reward, terminated, truncated, info = nav.step(np.array([0.5, 0.0], np.float32))
        assert np.isfinite(reward) and not terminated
        steps += 1
    assert steps > 100 and {"collisions", "falls", "help_delivered"} <= set(info)
    nav.close()
