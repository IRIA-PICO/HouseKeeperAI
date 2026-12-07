"""Tests for the curriculum levels and the curriculum training loop.

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests/test_curriculum.py -v
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from stable_baselines3 import PPO

from housekeeper.envs.curriculum_env import LEVELS, CurriculumNavEnv
from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.curriculum import CurriculumState, state_path_for
from housekeeper.rl.evaluation import run_episode
from housekeeper.rl.policies import make_policy
from housekeeper.rl.training import TrainConfig, train


@pytest.fixture(scope="module")
def env():
    environment = CurriculumNavEnv(include_person=True)
    yield environment
    environment.close()


def straight_line_blocked(env, info) -> bool:
    return not env.world.robot_grid.line_is_free(info["robot_pose"][:2], env.goal)


@pytest.mark.parametrize("seed", range(5))
def test_level_1_has_no_obstacles_and_a_free_line(env, seed):
    env.set_level(1)
    _, info = env.reset(seed=seed)
    assert info["curriculum_level"] == 1
    assert not env.world.obstacles.active and not env.world.person_enabled
    assert not straight_line_blocked(env, info)


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_levels_2_and_3_block_the_line_but_have_a_path(env, level, seed):
    env.set_level(level)
    _, info = env.reset(seed=seed)
    assert straight_line_blocked(env, info)
    assert len(env.world.obstacles.active) >= (1 if level == 2 else 2)
    straight = np.hypot(*(np.array(env.goal) - np.array(info["robot_pose"][:2])))
    assert info["initial_path_length"] <= env.config.max_detour * straight + 1e-6
    assert env.fallback_tasks == 0


def test_greedy_crashes_in_level_2_and_the_expert_does_not(env):
    env.set_level(2)
    greedy = run_episode(env, make_policy("greedy"), seed=3)
    expert = run_episode(env, make_policy("expert"), seed=3)
    assert greedy["collided"] and not greedy["success"]
    assert expert["success"] and not expert["collided"]


def test_level_5_is_exactly_navenv():
    curriculum, plain = CurriculumNavEnv(level=5, include_person=True), NavEnv(include_person=True)
    _, a = curriculum.reset(seed=11)
    _, b = plain.reset(seed=11)
    assert a["goal"] == b["goal"] and a["robot_pose"] == b["robot_pose"]
    assert curriculum.world.obstacles.positions == plain.world.obstacles.positions
    curriculum.close(), plain.close()


def test_replay_uses_earlier_levels_only():
    env = CurriculumNavEnv(level=4, replay_fraction=0.5, include_person=False, num_obstacles=0)
    env.reset(seed=0)
    levels = [env.reset()[1]["curriculum_level"] for _ in range(30)]
    env.close()
    assert set(levels) <= {1, 2, 3, 4} and 4 in levels and any(level < 4 for level in levels)


def test_set_level_rejects_unknown_levels(env):
    with pytest.raises(ValueError):
        env.set_level(len(LEVELS) + 1)


def test_curriculum_promotes_saves_and_resumes(tmp_path):
    """Promotion by criteria (levels 1, 2, 4), by timeout (level 3), and resume."""
    config = TrainConfig(name="test", total_timesteps=1200, n_envs=1, n_steps=64, batch_size=64,
                         n_epochs=1, tensorboard=False, eval_episodes=1, eval_freq=10_000,
                         curriculum=True, curriculum_level_budgets=[300, 300, 200, 300],
                         curriculum_min_success=[0, 0, 1.01, 0], curriculum_max_collision=[1, 1, 1, 1],
                         curriculum_eval_freq=100, curriculum_eval_episodes=1,
                         curriculum_patience=1, curriculum_min_steps=100)
    run = train(config, runs_dir=tmp_path)
    state = CurriculumState.load(run / "curriculum_state.json")
    assert state.level == 5
    assert [h["reason"] for h in state.history] == ["criteria", "criteria", "timeout", "criteria"]
    starts = sorted(p.name for p in (run / "checkpoints").glob("level*_start_*_steps.zip"))
    assert [name[:6] for name in starts] == ["level2", "level3", "level4", "level5"]

    # Resume from the start of level 3: the curriculum continues there.
    level3 = next((run / "checkpoints").glob("level3_start_*_steps.zip"))
    assert CurriculumState.load(state_path_for(level3)).level == 3
    resumed = train(TrainConfig(**{**json.loads((run / "config.json").read_text())["train"],
                                   "total_timesteps": 128}),
                    resume_from=str(level3), runs_dir=tmp_path)
    assert CurriculumState.load(resumed / "curriculum_state.json").level >= 3
    assert PPO.load(resumed / "final_model.zip").num_timesteps > PPO.load(level3).num_timesteps
