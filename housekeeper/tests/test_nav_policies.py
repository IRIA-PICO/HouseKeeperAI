"""Tests for the reference NavEnv policies and the evaluation helpers.

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests/test_nav_policies.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.evaluation import evaluate, run_episode, save_results, summarize
from housekeeper.rl.policies import POLICIES, make_policy, velocity_to_action


@pytest.fixture(scope="module")
def env():
    environment = NavEnv(include_person=False)
    yield environment
    environment.close()


def test_velocity_to_action_is_the_inverse_of_the_env_mapping():
    from housekeeper.envs.nav_env import action_to_velocity
    action = np.array([0.5, -0.25], dtype=np.float32)
    assert np.allclose(velocity_to_action(*action_to_velocity(action)), action)


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_policies_return_valid_actions(env, name):
    policy = make_policy(name)
    obs, _ = env.reset(seed=3)
    policy.reset(env, seed=3)
    for _ in range(20):
        action = policy.act(obs, env)
        assert action.shape == (2,) and env.action_space.contains(action)
        obs, *_ = env.step(action)


@pytest.mark.parametrize("seed", [10_000, 10_001, 10_002])
def test_expert_reaches_the_goal_without_collisions(env, seed):
    result = run_episode(env, make_policy("expert"), seed=seed)
    assert result["success"] and result["collisions"] == 0
    assert result["time_to_goal"] == pytest.approx(result["episode_length"] * 0.1)


def test_evaluation_is_reproducible(env):
    first = evaluate(env, make_policy("random"), episodes=2, first_seed=7)
    second = evaluate(env, make_policy("random"), episodes=2, first_seed=7)
    assert [r["episode_reward"] for r in first] == [r["episode_reward"] for r in second]


def test_summary_and_saved_files(env, tmp_path):
    results = evaluate(env, make_policy("greedy"), episodes=2, first_seed=0)
    summary = summarize(results)
    assert 0.0 <= summary["success_rate"] <= 1.0
    if summary["success_rate"] == 0:
        assert math.isnan(summary["time_to_goal_mean"])
    # The reward terms add up to the episode reward.
    terms = sum(v for k, v in results[0].items() if k.startswith("reward_"))
    assert terms == pytest.approx(results[0]["episode_reward"])
    save_results(tmp_path, {"policy": "greedy"}, results, summary)
    assert {p.name for p in tmp_path.iterdir()} == {"config.json", "episodes.csv", "summary.json"}


def test_a_saved_sb3_model_can_be_loaded_and_evaluated(env, tmp_path):
    """An UNTRAINED PPO is enough to check loading, normalisation and the action shape."""
    import pickle

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from housekeeper.rl.policies import ModelNavPolicy

    venv = VecNormalize(DummyVecEnv([lambda: NavEnv(include_person=False)]))
    PPO("MlpPolicy", venv, n_steps=64, device="cpu").save(tmp_path / "model.zip")
    with open(tmp_path / "vecnormalize.pkl", "wb") as file:
        pickle.dump(venv, file)   # what VecNormalize.save() writes
    venv.close()

    for normalizer in (None, tmp_path / "vecnormalize.pkl"):
        policy = ModelNavPolicy(str(tmp_path / "model.zip"), "ppo", normalizer)
        obs, _ = env.reset(seed=0)
        policy.reset(env, seed=0)
        for _ in range(5):
            action = policy.act(obs, env)
            assert action.shape == (2,) and env.action_space.contains(action)
            obs, *_ = env.step(action)
