"""Curriculum Learning: when to move to the next level, and what to log (Stage 2).

The levels themselves (how tasks are generated) are in envs/curriculum_env.py.

How a curriculum run works (one model, ONE call to model.learn()):
  - The training environments start at the first level.
  - Every curriculum_eval_freq steps, the current policy is evaluated with
    deterministic actions on VALIDATION tasks of the current level.
  - Promotion when, at the same time:
        success_rate >= min_success  and  collision_rate <= max_collision
        in `patience` consecutive evaluations (one lucky evaluation is not enough)
        and at least min_steps spent in the level.
  - Every level 1-4 has a maximum budget of steps: when it runs out, the agent is
    promoted anyway ("timeout"), so it can never get stuck in a level.
  - Level 5 is the final environment and takes the rest of the budget.
  - Changing level only changes how the environments generate tasks: the network
    weights and the optimiser state are kept (nothing is reloaded).

Resuming: the curriculum state (level, steps in the level, history) is saved next
to every checkpoint as <checkpoint>_curriculum.json, and read back by --resume.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from housekeeper.envs.curriculum_env import FINAL_LEVEL, LEVELS, CurriculumNavEnv
from housekeeper.rl.evaluation import evaluate, summarize
from housekeeper.rl.policies import SB3NavPolicy

# Default promotion thresholds for levels 1-4 (validation, deterministic policy).
# Calibrated against the expert and greedy policies (results/baselines/*_level*).
MIN_SUCCESS = {1: 0.95, 2: 0.85, 3: 0.80, 4: 0.85}
MAX_COLLISION = {1: 0.05, 2: 0.15, 3: 0.20, 4: 0.15}
# Validation seeds of each level (the final environment uses 20000 + ...).
LEVEL_VALIDATION_SEED = {level: 20_000 + 1000 * level for level in LEVELS}


@dataclass
class CurriculumState:
    level: int = 1
    steps_in_level: int = 0
    consecutive_passes: int = 0
    timeout_promotions: int = 0
    history: list = field(default_factory=list)   # one dict per finished level

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CurriculumState:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def state_path_for(model_path: Path) -> Path:
    """runs/.../ppo_5000_steps.zip -> runs/.../ppo_5000_steps_curriculum.json"""
    model_path = Path(model_path)
    return model_path.with_name(model_path.stem + "_curriculum.json")


class CurriculumCallback(BaseCallback):
    """Promotes the agent through the levels and logs the curriculum to TensorBoard.

    TensorBoard:
        curriculum/level, curriculum/steps_in_level, curriculum/timeout_promotions
        eval_level/success_rate, collision_rate, ...   validation of the CURRENT level
        rollout/replay_fraction                          training episodes of an earlier level
    (eval/... for the FINAL environment is logged by NavEvalCallback, and
    reward_terms/... and rollout/collision_rate by EpisodeStatsCallback.)
    """

    def __init__(self, run_dir: Path, state: CurriculumState, budgets: list[int],
                 env_kwargs: dict, eval_freq: int, eval_episodes: int, patience: int,
                 min_steps: int, min_success: dict, max_collision: dict, verbose: int = 1):
        super().__init__(verbose)
        self.run_dir, self.state, self.budgets = Path(run_dir), state, budgets
        self.env_kwargs = env_kwargs
        self.eval_freq, self.eval_episodes = eval_freq, eval_episodes
        self.patience, self.min_steps = patience, min_steps
        self.min_success, self.max_collision = min_success, max_collision
        self.eval_env: CurriculumNavEnv | None = None
        self._level_start = 0
        self._next_eval = 0
        self._finished_replay: list[bool] = []

    # ------------------------------------------------------------------ #
    def _on_training_start(self) -> None:
        self.eval_env = CurriculumNavEnv(level=self.state.level, **self.env_kwargs)
        self._level_start = self.num_timesteps - self.state.steps_in_level
        self._next_eval = self.num_timesteps + self.eval_freq
        self.training_env.env_method("set_level", self.state.level)
        if self.verbose:
            print(f"[curriculum] starting at level {self.state.level} "
                  f"({LEVELS[self.state.level].name}), {self.state.steps_in_level:,} steps already in it")

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self._finished_replay.append(info.get("curriculum_level", self.state.level) < self.state.level)
        level = self.state.level
        self.state.steps_in_level = self.num_timesteps - self._level_start
        if level == FINAL_LEVEL:
            return True
        if self.state.steps_in_level >= self.budgets[level - 1]:
            self._promote("timeout")
        elif self.num_timesteps >= self._next_eval:
            self._next_eval = self.num_timesteps + self.eval_freq
            self._evaluate_level()
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("curriculum/level", self.state.level)
        self.logger.record("curriculum/steps_in_level", self.state.steps_in_level)
        self.logger.record("curriculum/timeout_promotions", self.state.timeout_promotions)
        if self._finished_replay:
            self.logger.record("rollout/replay_fraction", float(np.mean(self._finished_replay)))
        self._finished_replay = []

    def _on_training_end(self) -> None:
        self.eval_env.close()

    # ------------------------------------------------------------------ #
    def _evaluate_level(self) -> None:
        level = self.state.level
        start = time.perf_counter()
        policy = SB3NavPolicy(self.model, deterministic=True)
        summary = summarize(evaluate(self.eval_env, policy, self.eval_episodes,
                                     LEVEL_VALIDATION_SEED[level]))
        for key in ("success_rate", "collision_rate", "episode_reward_mean", "episode_length_mean"):
            self.logger.record(f"eval_level/{key}", summary[key])
        passed = (summary["success_rate"] >= self.min_success[level]
                  and summary["collision_rate"] <= self.max_collision[level])
        self.state.consecutive_passes = self.state.consecutive_passes + 1 if passed else 0
        if self.verbose:
            print(f"[curriculum] level {level} @ {self.num_timesteps:,} steps: "
                  f"success {100 * summary['success_rate']:.0f}% (need {100 * self.min_success[level]:.0f}%), "
                  f"collisions {100 * summary['collision_rate']:.0f}% "
                  f"(max {100 * self.max_collision[level]:.0f}%), "
                  f"passes {self.state.consecutive_passes}/{self.patience} "
                  f"({time.perf_counter() - start:.0f} s)")
        if self.state.consecutive_passes >= self.patience and self.state.steps_in_level >= self.min_steps:
            self._promote("criteria", summary)

    def _promote(self, reason: str, summary: dict | None = None) -> None:
        old, new = self.state.level, self.state.level + 1
        self.state.history.append({
            "level": old, "name": LEVELS[old].name, "reason": reason,
            "start_timesteps": self._level_start, "end_timesteps": self.num_timesteps,
            "steps": self.num_timesteps - self._level_start,
            "success_rate": summary["success_rate"] if summary else None,
            "collision_rate": summary["collision_rate"] if summary else None,
        })
        if reason == "timeout":
            self.state.timeout_promotions += 1
        self.state.level, self.state.steps_in_level, self.state.consecutive_passes = new, 0, 0
        self._level_start = self.num_timesteps
        self._next_eval = self.num_timesteps + self.eval_freq
        self.training_env.env_method("set_level", new)   # applies from each env's next episode
        self.eval_env.set_level(new)
        self.logger.record("curriculum/level", new)
        # Keep the robot's evolution: the model at the start of every level.
        model_path = self.run_dir / "checkpoints" / f"level{new}_start_{self.num_timesteps}_steps.zip"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(model_path)
        self.state.save(state_path_for(model_path))
        self.state.save(self.run_dir / "curriculum_state.json")
        if self.verbose:
            print(f"[curriculum] >>> level {old} -> {new} ({LEVELS[new].name}) at "
                  f"{self.num_timesteps:,} steps, reason: {reason}")


class CurriculumCheckpointCallback(CheckpointCallback):
    """CheckpointCallback that also saves the curriculum state next to each model."""

    def __init__(self, curriculum: CurriculumCallback, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.curriculum = curriculum

    def _on_step(self) -> bool:
        result = super()._on_step()   # saves the model when it is time
        if self.n_calls % self.save_freq == 0:
            self.curriculum.state.save(state_path_for(Path(self._checkpoint_path(extension="zip"))))
        return result
