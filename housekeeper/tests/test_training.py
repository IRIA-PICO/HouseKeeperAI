"""Tests for the training infrastructure (tiny runs, a few seconds each).

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests/test_training.py -v
"""

from __future__ import annotations

import json

from stable_baselines3 import PPO

from housekeeper.envs.nav_env import NavEnv
from housekeeper.envs.rewards import NavRewardWeights
from housekeeper.rl.evaluation import evaluate, summarize
from housekeeper.rl.policies import make_policy
from housekeeper.rl.training import TrainConfig, find_run_config, train


def tiny_config(**changes) -> TrainConfig:
    values = dict(name="test", total_timesteps=128, n_envs=1, n_steps=64, batch_size=64,
                  n_epochs=1, checkpoint_freq=64, eval_freq=128, eval_episodes=1, tensorboard=False)
    values.update(changes)
    return TrainConfig(**values)


def test_a_run_saves_everything_and_can_be_resumed(tmp_path):
    run = train(tiny_config(), runs_dir=tmp_path)
    for name in ("config.json", "final_model.zip", "best_model.zip", "evaluations.csv"):
        assert (run / name).exists(), name
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == ["ppo_128_steps.zip", "ppo_64_steps.zip"]
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["train"]["total_timesteps"] == 128 and config["resumed_from"] is None
    assert find_run_config(run / "checkpoints" / "ppo_64_steps.zip") == config

    # Resume from a checkpoint, in a harder setting: a new folder, the step counter continues.
    resumed = train(tiny_config(include_person=True), resume_from=str(run / "checkpoints" / "ppo_64_steps.zip"),
                    runs_dir=tmp_path)
    assert resumed != run
    assert PPO.load(resumed / "final_model.zip").num_timesteps == 64 + 128
    info = json.loads((resumed / "config.json").read_text(encoding="utf-8"))
    assert info["timesteps_before_this_run"] == 64 and info["train"]["include_person"]


def test_collision_penalty_changes_only_the_collision_weight(tmp_path):
    run = train(tiny_config(collision_penalty=-5.0, eval_freq=10_000), runs_dir=tmp_path)
    weights = json.loads((run / "config.json").read_text(encoding="utf-8"))["reward_weights"]
    defaults = vars(NavRewardWeights())
    assert weights["new_collision"] == -5.0
    assert {k: v for k, v in weights.items() if k != "new_collision"} == \
           {k: v for k, v in defaults.items() if k != "new_collision"}
    assert "reward_weights" not in tiny_config().env_kwargs   # default: the original reward


def test_evaluation_reports_the_ablation_metrics():
    env = NavEnv(include_person=True)
    results = evaluate(env, make_policy("greedy"), episodes=8, first_seed=10_000)
    env.close()
    assert all({"line_blocked", "mean_speed"} <= set(r) for r in results)
    summary = summarize(results)
    assert summary["collision_free_success_rate"] <= summary["success_rate"]
    assert 0 <= summary["person_collision_rate"] <= summary["collision_rate"]
    assert summary["mean_speed_mean"] > 0
