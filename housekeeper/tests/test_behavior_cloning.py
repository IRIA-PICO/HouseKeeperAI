"""Tests for the expert demonstrations and Behavioral Cloning (a few seconds).

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests/test_behavior_cloning.py -v
"""

from __future__ import annotations

import json

import numpy as np
from stable_baselines3 import PPO

from housekeeper.rl import demonstrations
from housekeeper.rl.behavior_cloning import BCConfig, discounted_returns, split_by_episode, train_bc
from housekeeper.rl.training import TrainConfig


def test_demonstrations_are_consistent_and_reloadable(tmp_path):
    transitions, episodes, seconds = demonstrations.collect({1: 1, 2: 1}, verbose=False)
    n = len(transitions["obs"])
    assert transitions["obs"].shape == (n, 24) and transitions["action"].shape == (n, 2)
    assert np.all(np.abs(transitions["action"]) <= 1.0)
    # next_obs of a step is the obs of the following step inside an episode
    inside = ~transitions["done"][:-1]
    assert np.allclose(transitions["next_obs"][:-1][inside], transitions["obs"][1:][inside])
    assert transitions["done"].sum() == len(episodes) == 2
    assert [e["level"] for e in episodes] == [1, 2] and all(e["success"] for e in episodes)

    folder = demonstrations.save("test", transitions, episodes, {"seconds": seconds}, root=tmp_path)
    loaded, loaded_episodes, meta = demonstrations.load(folder)
    assert np.array_equal(loaded["action"], transitions["action"]) and loaded_episodes == episodes


def test_returns_and_split_respect_episodes():
    returns = discounted_returns(np.array([1, 1, 1, 1.0]), np.array([0, 1, 0, 1], dtype=bool), gamma=0.5)
    assert np.allclose(returns, [1.5, 1, 1.5, 1])
    episode_ids = np.repeat(np.arange(10), 5)
    train, val = split_by_episode(episode_ids, 0.2, np.random.default_rng(0))
    assert not set(episode_ids[train]) & set(episode_ids[val]) and len(set(episode_ids[val])) == 2


def test_bc_produces_a_ppo_model_that_imitates(tmp_path):
    transitions, episodes, seconds = demonstrations.collect({1: 3}, verbose=False)
    folder = demonstrations.save("test", transitions, episodes, {"seconds": seconds}, root=tmp_path)
    run = train_bc(BCConfig(demos=str(folder), epochs=30, value_epochs=2, val_fraction=0.34),
                   TrainConfig(include_person=False, tensorboard=False), runs_dir=tmp_path)
    model = PPO.load(run / "final_model.zip")
    assert np.allclose(model.policy.log_std.detach().numpy(), -1.0)
    predicted, _ = model.predict(transitions["obs"], deterministic=True)
    assert np.mean((predicted - transitions["action"]) ** 2) < 0.05
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["cost"]["bc_training_seconds"] > 0 and config["train"]["net_arch"] == [64, 64]
