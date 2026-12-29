"""Common training infrastructure for NavEnv experiments (Stage 1 onwards).

One training run = one folder that is never overwritten:

    runs/<name>_<date-time>/
        config.json           everything needed to repeat the run
        tensorboard/          learning curves (open with: tensorboard --logdir runs)
        checkpoints/          <algo>_<steps>_steps.zip every checkpoint_freq steps
        evaluations.csv       one row per periodic evaluation
        best_model.zip        best periodic evaluation (success rate, then reward)
        final_model.zip       the model at the end of the run
        curriculum_state.json (curriculum runs) level reached and history of the levels

Resuming: train(config, resume_from="runs/.../checkpoints/ppo_50000_steps.zip")
creates a NEW run folder, loads the network AND the optimiser state, and keeps
counting timesteps from where the loaded model stopped. The environment settings
may change when resuming.

Curriculum Learning (config.curriculum=True): the same run, but the training
environments are CurriculumNavEnv and a CurriculumCallback moves them through the
levels (see rl/curriculum.py). Everything else is identical to a conventional run,
so the two can be compared with the same budget and hyperparameters.

Seeds: training environments use seed, seed + 1...; periodic evaluation uses the
VALIDATION seeds 20000, 20001... in the FINAL environment (eval/... in TensorBoard,
best_model.zip). The test seeds 10000-10099 are only used by scripts/evaluate_nav.py
for the final results, so no model is ever selected with the test tasks.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from housekeeper.envs.curriculum_env import FINAL_LEVEL, CurriculumNavEnv
from housekeeper.envs.nav_env import NavEnv
from housekeeper.envs.rewards import NavRewardWeights
from housekeeper.rl.curriculum import (MAX_COLLISION, MIN_SUCCESS, CurriculumCallback,
                                       CurriculumCheckpointCallback, CurriculumState, state_path_for)
from housekeeper.rl.env_factory import make_nav_vec_env
from housekeeper.rl.evaluation import PROJECT_ROOT, evaluate, new_run_dir, summarize
from housekeeper.rl.policies import SB3NavPolicy

RUNS_DIR = PROJECT_ROOT / "runs"
ALGORITHMS: dict[str, type[BaseAlgorithm]] = {"ppo": PPO}   # "sac" will be added in the next experiment
# Hyperparameters stored inside the model file: they cannot change when resuming.
MODEL_HYPERPARAMETERS = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "net_arch")


@dataclass
class TrainConfig:
    # Experiment
    name: str = "ppo"                    # prefix of the run folder
    algo: str = "ppo"
    total_timesteps: int = 10_000        # when resuming: how many MORE steps
    seed: int = 0
    # Environment
    n_envs: int = 8                      # parallel copies of NavEnv (1 = no subprocesses)
    include_person: bool = False
    num_obstacles: int | None = None     # None = random 3..6
    # Reward (reward ablation): None = NavRewardWeights default (-2 per new collision)
    collision_penalty: float | None = None
    # Reward (proximity experiment): None = default (-0.05 at most, from 0.15 m)
    proximity_penalty: float | None = None    # per step when a LiDAR beam reads ~0
    proximity_distance: float | None = None   # m, LiDAR reading where the penalty starts
    # PPO
    learning_rate: float = 3e-4
    n_steps: int = 256                   # steps PER ENVIRONMENT in each rollout
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    net_arch: list[int] = field(default_factory=lambda: [64, 64])  # same net for actor and critic
    # Saving and evaluation (None = total_timesteps // 10, at least 5000)
    checkpoint_freq: int | None = None
    eval_freq: int | None = None
    eval_episodes: int = 20
    eval_first_seed: int = 20_000        # validation seeds (the test set starts at 10000)
    # Curriculum Learning (only used when curriculum=True)
    curriculum: bool = False
    curriculum_start_level: int = 1
    curriculum_budget_fractions: list[float] = field(default_factory=lambda: [0.05, 0.15, 0.2, 0.2])
    curriculum_level_budgets: list[int] | None = None   # max steps of levels 1-4 (from the fractions)
    curriculum_min_success: list[float] | None = None    # levels 1-4, None = rl/curriculum.py defaults
    curriculum_max_collision: list[float] | None = None
    curriculum_eval_freq: int = 10_000   # steps between evaluations of the current level
    curriculum_eval_episodes: int = 20
    curriculum_patience: int = 2         # consecutive passed evaluations needed
    curriculum_min_steps: int = 10_000   # minimum steps in a level before promotion
    replay_fraction: float = 0.2         # training episodes from earlier levels
    # Hardware and logging
    device: str = "cpu"
    torch_threads: int = 1
    tensorboard: bool = True

    @property
    def env_kwargs(self) -> dict:
        kwargs = {"include_person": self.include_person, "num_obstacles": self.num_obstacles}
        overrides = {"new_collision": self.collision_penalty, "proximity": self.proximity_penalty,
                     "proximity_distance": self.proximity_distance}
        overrides = {k: v for k, v in overrides.items() if v is not None}
        if overrides:
            kwargs["reward_weights"] = NavRewardWeights(**overrides)
        return kwargs

    def resolve(self) -> TrainConfig:
        """Fill in the automatic values and check the configuration."""
        if self.algo not in ALGORITHMS:
            raise ValueError(f"Algorithm {self.algo!r} is not available yet, choose from {sorted(ALGORITHMS)}")
        if self.proximity_penalty is not None and self.proximity_penalty > 0:
            raise ValueError("proximity_penalty is a penalty: it must be zero or negative")
        if self.proximity_distance is not None and self.proximity_distance <= 0:
            raise ValueError("proximity_distance must be positive")
        default_freq = max(self.total_timesteps // 10, 5_000)
        self.checkpoint_freq = self.checkpoint_freq or default_freq
        self.eval_freq = self.eval_freq or default_freq
        if self.curriculum:
            if self.curriculum_level_budgets is None:
                self.curriculum_level_budgets = [int(f * self.total_timesteps)
                                                 for f in self.curriculum_budget_fractions]
            if len(self.curriculum_level_budgets) != FINAL_LEVEL - 1:
                raise ValueError("curriculum budgets: one value per level 1-4")
            self.curriculum_min_success = self.curriculum_min_success or [MIN_SUCCESS[k] for k in range(1, 5)]
            self.curriculum_max_collision = self.curriculum_max_collision or [MAX_COLLISION[k] for k in range(1, 5)]
        if (self.n_steps * self.n_envs) % self.batch_size:
            print(f"WARNING: the rollout ({self.n_steps} x {self.n_envs} = {self.n_steps * self.n_envs} "
                  f"steps) is not a multiple of batch_size {self.batch_size}: one minibatch is smaller.")
        return self


# --------------------------------------------------------------------------- #
#  Callbacks
# --------------------------------------------------------------------------- #
class EpisodeStatsCallback(BaseCallback):
    """Logs what happened in the TRAINING episodes finished during each rollout.

        reward_terms/<term>      mean sum of each reward term per episode: which term dominates?
        rollout/collision_rate   share of episodes with at least one collision
    (SB3 already logs rollout/ep_rew_mean, rollout/ep_len_mean and rollout/success_rate.)
    """

    def __init__(self):
        super().__init__()
        self._running: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._terms: list[dict[str, float]] = []
        self._collided: list[bool] = []

    def _on_step(self) -> bool:
        for env_index, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            running = self._running[env_index]
            for name, value in info.get("reward_terms", {}).items():
                running[name] += value
            if done:
                self._terms.append(dict(running))
                self._collided.append(info.get("collisions", 0) > 0)
                self._running[env_index] = defaultdict(float)
        return True

    def _on_rollout_end(self) -> None:
        if self._terms:
            for name in self._terms[0]:
                self.logger.record(f"reward_terms/{name}", float(np.mean([t[name] for t in self._terms])))
            self.logger.record("rollout/collision_rate", float(np.mean(self._collided)))
        self._terms, self._collided = [], []


class NavEvalCallback(BaseCallback):
    """Every eval_freq steps: evaluate the current policy on fixed tasks.

    Logs eval/success_rate, eval/collision_rate, eval/episode_reward... to
    TensorBoard, appends a row to evaluations.csv and keeps best_model.zip.
    The evaluation runs a separate NavEnv in this process, with deterministic actions.
    """

    LOGGED = ("success_rate", "collision_rate", "episode_reward_mean", "episode_length_mean",
              "distance_travelled_mean", "time_to_goal_mean")

    def __init__(self, run_dir: Path, env_kwargs: dict, eval_freq: int, episodes: int,
                 first_seed: int, verbose: int = 1):
        super().__init__(verbose)
        self.run_dir, self.env_kwargs = run_dir, env_kwargs
        self.eval_freq, self.episodes, self.first_seed = eval_freq, episodes, first_seed
        self.eval_env: NavEnv | None = None
        self.best_score = (-math.inf, -math.inf)
        self._next_eval = 0

    def _on_training_start(self) -> None:
        self.eval_env = NavEnv(**self.env_kwargs)
        self._next_eval = self.num_timesteps + self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_eval:
            self._next_eval += self.eval_freq
            self.run_evaluation()
        return True

    def _on_training_end(self) -> None:
        # No extra evaluation here: evaluate final_model.zip with scripts/evaluate_nav.py.
        self.eval_env.close()

    def run_evaluation(self) -> dict:
        start = time.perf_counter()
        policy = SB3NavPolicy(self.model, deterministic=True)
        summary = summarize(evaluate(self.eval_env, policy, self.episodes, self.first_seed))

        for key in self.LOGGED:
            if not math.isnan(summary[key]):
                self.logger.record(f"eval/{key}", summary[key])
        self.logger.dump(self.num_timesteps)

        path = self.run_dir / "evaluations.csv"
        is_new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if is_new:
                writer.writerow(["timesteps", *self.LOGGED])
            writer.writerow([self.num_timesteps, *(summary[k] for k in self.LOGGED)])

        score = (summary["success_rate"], summary["episode_reward_mean"])
        is_best = score > self.best_score
        if is_best:
            self.best_score = score
            self.model.save(self.run_dir / "best_model.zip")
        if self.verbose:
            print(f"[eval @ {self.num_timesteps:,} steps] success {100 * summary['success_rate']:.0f}%  "
                  f"collisions {100 * summary['collision_rate']:.0f}%  "
                  f"reward {summary['episode_reward_mean']:+.2f}  "
                  f"length {summary['episode_length_mean']:.0f}"
                  f"{'  <- new best model' if is_best else ''}  ({time.perf_counter() - start:.0f} s)")
        return summary


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def build_model(config: TrainConfig, env, tensorboard_dir: str | None) -> BaseAlgorithm:
    """A new, untrained model."""
    return PPO("MlpPolicy", env,
               learning_rate=config.learning_rate, n_steps=config.n_steps,
               batch_size=config.batch_size, n_epochs=config.n_epochs, gamma=config.gamma,
               policy_kwargs={"net_arch": list(config.net_arch)},
               seed=config.seed, device=config.device, verbose=1,
               tensorboard_log=tensorboard_dir)


def find_run_config(model_path: Path) -> dict | None:
    """config.json of the run that produced model_path (it or its parent folder)."""
    for folder in list(Path(model_path).resolve().parents)[:2]:   # run/ or run/checkpoints/
        if (folder / "config.json").exists():
            return json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return None


def train(config: TrainConfig, resume_from: str | None = None, runs_dir: Path = RUNS_DIR) -> Path:
    """Train (or continue training) a model. Returns the run folder."""
    import torch

    config.resolve()
    torch.set_num_threads(config.torch_threads)
    run_dir = new_run_dir("", config.name, root=Path(runs_dir))
    tensorboard_dir = str(run_dir / "tensorboard") if config.tensorboard else None

    model = None
    if resume_from:
        # Load first to know how many steps the model has already done.
        model = ALGORITHMS[config.algo].load(resume_from, device=config.device)
    already_done = model.num_timesteps if model else 0

    curriculum_state = None
    env_cls, train_env_kwargs = NavEnv, config.env_kwargs
    if config.curriculum:
        curriculum_state = _initial_curriculum_state(config, resume_from)
        env_cls = CurriculumNavEnv
        train_env_kwargs = {**config.env_kwargs, "level": curriculum_state.level,
                            "replay_fraction": config.replay_fraction}
    # Different seeds when resuming, so the environments do not repeat the same tasks.
    env = make_nav_vec_env(config.n_envs, seed=config.seed + already_done,
                           env_kwargs=train_env_kwargs, env_cls=env_cls)

    if model is None:
        model = build_model(config, env, tensorboard_dir)
    else:
        # seed: without it SB3 reseeds the environments with the seed stored in the model.
        model = ALGORITHMS[config.algo].load(resume_from, env=env, device=config.device,
                                             tensorboard_log=tensorboard_dir, verbose=1,
                                             seed=config.seed + already_done)

    _save_run_config(run_dir, config, resume_from, already_done)
    print(f"Run folder: {run_dir}")
    print(f"Rollout: {config.n_steps} steps x {config.n_envs} envs = {config.n_steps * config.n_envs} "
          f"steps per update | training {config.total_timesteps:,} steps"
          + (f" (continuing from {already_done:,})" if already_done else ""))

    checkpoint_kwargs = {"save_freq": max(config.checkpoint_freq // config.n_envs, 1),
                         "save_path": str(run_dir / "checkpoints"), "name_prefix": config.algo}
    # eval/... = the FINAL environment, for conventional and curriculum runs alike.
    final_eval = NavEvalCallback(run_dir, config.env_kwargs, config.eval_freq, config.eval_episodes,
                                 config.eval_first_seed)
    if config.curriculum:
        curriculum = CurriculumCallback(
            run_dir, curriculum_state, config.curriculum_level_budgets, config.env_kwargs,
            config.curriculum_eval_freq, config.curriculum_eval_episodes, config.curriculum_patience,
            config.curriculum_min_steps,
            min_success=dict(enumerate(config.curriculum_min_success, start=1)),
            max_collision=dict(enumerate(config.curriculum_max_collision, start=1)))
        # The curriculum goes first, so checkpoints store its up-to-date state.
        callbacks = [curriculum, CurriculumCheckpointCallback(curriculum, **checkpoint_kwargs), final_eval]
    else:
        callbacks = [CheckpointCallback(**checkpoint_kwargs), final_eval]
    callbacks.append(EpisodeStatsCallback())
    start = time.perf_counter()
    try:
        model.learn(total_timesteps=config.total_timesteps, callback=callbacks,
                    tb_log_name=config.algo.upper(), reset_num_timesteps=not resume_from)
    except KeyboardInterrupt:
        print("\nInterrupted (Ctrl+C): saving the current model as final_model.zip")
    finally:
        model.save(run_dir / "final_model.zip")
        if curriculum_state is not None:
            curriculum_state.save(state_path_for(run_dir / "final_model.zip"))
            curriculum_state.save(run_dir / "curriculum_state.json")
            print(f"Curriculum: finished at level {curriculum_state.level}, "
                  f"{curriculum_state.timeout_promotions} promotion(s) by timeout")
        env.close()
    minutes = (time.perf_counter() - start) / 60
    cost = {"training_minutes": round(minutes, 2), "env_steps": model.num_timesteps - already_done}
    (run_dir / "cost.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
    print(f"Done in {minutes:.1f} min, {model.num_timesteps:,} timesteps in total. Saved in {run_dir}")
    return run_dir


def _initial_curriculum_state(config: TrainConfig, resume_from: str | None) -> CurriculumState:
    """New run: start at curriculum_start_level. Resumed run: the state saved with the model."""
    if resume_from:
        path = state_path_for(Path(resume_from))
        if path.exists():
            return CurriculumState.load(path)
        print(f"WARNING: {path.name} not found: the curriculum restarts at level "
              f"{config.curriculum_start_level}.")
    return CurriculumState(level=config.curriculum_start_level)


def _save_run_config(run_dir: Path, config: TrainConfig, resume_from: str | None,
                     already_done: int) -> None:
    import gymnasium
    import mujoco
    import stable_baselines3
    import torch

    env = NavEnv(**config.env_kwargs)
    info = {
        "train": asdict(config),
        "resumed_from": str(Path(resume_from).resolve()) if resume_from else None,
        "timesteps_before_this_run": already_done,
        "nav_config": vars(env.config),
        "reward_weights": vars(env.reward_weights),
        "git_commit": _git_commit(),
        "versions": {"python": platform.python_version(), "stable_baselines3": stable_baselines3.__version__,
                     "torch": torch.__version__, "gymnasium": gymnasium.__version__,
                     "mujoco": mujoco.__version__},
    }
    env.close()
    (run_dir / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def _git_commit() -> str | None:
    """Current commit, with "+changes" if there are uncommitted changes."""
    try:
        def git(*args):
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        return git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None
