"""Train the low-level policy (HK01Nav-v0) with PPO and curriculum learning.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m experiments.archive.lucia_nav_curriculum.train_nav --run nav01
    python -m experiments.archive.lucia_nav_curriculum.train_nav --run nav01 --resume     # continue after stopping
    tensorboard --logdir logs                                        # in another terminal

Stop it whenever you want with Ctrl+C: the model is saved before exiting.

Output
    models/nav/<run>/latest.zip         last model (used by --resume)
    models/nav/<run>/stageN_passed.zip  model at the moment it passed stage N
    models/nav/<run>/checkpoints/       periodic copies
    models/nav/<run>/state.json         current curriculum stage
    logs/nav/<run>/                     TensorBoard events, progress CSV, per-episode CSVs

Curriculum: the agent moves to the next stage when the success rate over the last
`--window` episodes of the current stage reaches the stage threshold.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from housekeeper.envs.nav_env import NavEnv

# From easy to the full task. "threshold" is the success rate needed to move on;
# every other key is a NavConfig field. num_obstacles=None means random (3..6).
# The furniture of the house is always there, also with 0 obstacles.
STAGES = [
    {"name": "cerca_sin_obstaculos", "threshold": 0.90,
     "num_obstacles": 0, "include_person": False, "goal_distance": (0.5, 1.5), "max_detour": 1.1},
    {"name": "lejos_sin_obstaculos", "threshold": 0.90,
     "num_obstacles": 0, "include_person": False, "goal_distance": (1.0, 3.0), "max_detour": 1.2},
    {"name": "pocos_obstaculos", "threshold": 0.85,
     "num_obstacles": 3, "include_person": False, "goal_distance": (1.0, 3.5), "max_detour": 1.3},
    {"name": "obstaculos_aleatorios", "threshold": 0.85,
     "num_obstacles": None, "include_person": False, "goal_distance": (1.0, 3.5), "max_detour": 1.4},
    {"name": "tarea_completa", "threshold": 0.85,
     "num_obstacles": None, "include_person": True, "goal_distance": (1.0, 3.5), "max_detour": 1.4},
]


def stage_config(index: int) -> dict:
    return {k: v for k, v in STAGES[index].items() if k not in ("name", "threshold")}


class CurriculumNavEnv(NavEnv):
    """NavEnv whose difficulty can be changed while training."""

    def __init__(self, stage: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.stage = self._episode_stage = stage
        self.config = replace(self.config, **stage_config(stage))

    def set_stage(self, stage: int) -> None:
        """Takes effect from the next episode."""
        self.stage = stage
        self.config = replace(self.config, **stage_config(stage))

    def reset(self, **kwargs):
        self._episode_stage = self.stage
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["stage"] = self._episode_stage
        return obs, reward, terminated, truncated, info


def make_env(rank: int, seed: int, stage: int, monitor_file: str):
    def _init():
        torch.set_num_threads(1)
        env = Monitor(CurriculumNavEnv(stage=stage), monitor_file,
                      info_keywords=("is_success", "collisions", "stage"))
        env.action_space.seed(seed + rank)
        return env
    return _init


class CurriculumCallback(BaseCallback):
    def __init__(self, stage: int, model_dir: Path, window: int, threshold: float | None,
                 checkpoint_every: int):
        super().__init__()
        self.stage = stage
        self.model_dir = model_dir
        self.window = window
        self.threshold_override = threshold
        self.checkpoint_every = checkpoint_every
        self.successes: deque[bool] = deque(maxlen=window)
        self.collisions: deque[int] = deque(maxlen=window)
        self.reward_terms: dict[str, list[float]] = defaultdict(list)
        self._next_checkpoint = None

    @property
    def threshold(self) -> float:
        if self.threshold_override is not None:
            return self.threshold_override
        return STAGES[self.stage]["threshold"]

    def save_latest(self) -> None:
        self.model.save(self.model_dir / "latest")
        state = {"stage": self.stage, "stage_name": STAGES[self.stage]["name"],
                 "num_timesteps": int(self.model.num_timesteps)}
        (self.model_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _on_training_start(self) -> None:
        self._next_checkpoint = self.num_timesteps + self.checkpoint_every

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            for name, value in info.get("reward_terms", {}).items():
                self.reward_terms[name].append(float(value))
            # Episodes started in the previous stage do not count for this one.
            if done and info["stage"] == self.stage:
                self.successes.append(info["is_success"])
                self.collisions.append(info["collisions"])
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("curriculum/stage", self.stage + 1)
        if self.successes:
            self.logger.record("curriculum/success_rate", float(np.mean(self.successes)))
            self.logger.record("curriculum/collisions_per_episode", float(np.mean(self.collisions)))
        for name, values in self.reward_terms.items():
            self.logger.record(f"reward_terms/{name}", float(np.mean(values)))
        self.reward_terms.clear()

        passed = len(self.successes) == self.window and np.mean(self.successes) >= self.threshold
        if passed:
            rate = float(np.mean(self.successes))
            self.model.save(self.model_dir / f"stage{self.stage + 1}_passed")
            print(f"\n*** Etapa {self.stage + 1} ({STAGES[self.stage]['name']}) superada: "
                  f"{rate:.0%} de éxito en el paso {self.num_timesteps} ***")
            if self.stage + 1 < len(STAGES):
                self.stage += 1
                self.training_env.env_method("set_stage", self.stage)
                self.successes.clear()
                self.collisions.clear()
                print(f"*** Pasa a la etapa {self.stage + 1}: {STAGES[self.stage]['name']} ***\n")

        self.save_latest()
        if self.num_timesteps >= self._next_checkpoint:
            self.model.save(self.model_dir / "checkpoints" / f"step_{self.num_timesteps}")
            self._next_checkpoint += self.checkpoint_every


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=time.strftime("nav_%Y%m%d_%H%M"), help="run name")
    parser.add_argument("--resume", action="store_true", help="continue the run named --run")
    parser.add_argument("--timesteps", type=int, default=5_000_000,
                        help="total environment steps, including those before --resume")
    parser.add_argument("--n-envs", type=int, default=8, help="parallel environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=200, help="episodes to judge a stage")
    parser.add_argument("--threshold", type=float, default=None,
                        help="same success threshold for all stages (default: per stage)")
    parser.add_argument("--checkpoint-every", type=int, default=250_000)
    parser.add_argument("--n-steps", type=int, default=1024, help="PPO steps per env and update")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for models/ and logs/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = args.out / "models" / "nav" / args.run
    log_dir = args.out / "logs" / "nav" / args.run
    latest = model_dir / "latest.zip"

    if args.resume and not latest.exists():
        raise SystemExit(f"No hay nada que reanudar: no existe {latest}")
    if not args.resume and latest.exists():
        raise SystemExit(f"La ejecución '{args.run}' ya existe. Usa --resume o cambia --run.")

    stage = 0
    if args.resume:
        stage = json.loads((model_dir / "state.json").read_text(encoding="utf-8"))["stage"]
    (model_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    # A new folder for each launch, so that resuming does not overwrite the CSV files.
    session = log_dir / time.strftime("%Y%m%d_%H%M%S")
    session.mkdir(parents=True)
    settings = {**{k: str(v) for k, v in vars(args).items()}, "stages": STAGES}
    (session / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    # A resumed run must not repeat the same episodes.
    seed = args.seed + int(time.time()) % 100_000 if args.resume else args.seed
    env_fns = [make_env(i, seed, stage, str(session / f"env{i}")) for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    env.seed(seed)

    if args.resume:
        model = PPO.load(latest, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", env, device="cpu", seed=args.seed, verbose=1,
            learning_rate=3e-4, n_steps=args.n_steps, batch_size=256, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
            policy_kwargs={"net_arch": [128, 128], "log_std_init": -0.5},
        )
    model.set_logger(configure(str(session), ["stdout", "csv", "tensorboard"]))
    torch.set_num_threads(4)

    callback = CurriculumCallback(stage, model_dir, args.window, args.threshold,
                                  args.checkpoint_every)
    remaining = args.timesteps - model.num_timesteps
    if remaining <= 0:
        env.close()
        raise SystemExit(f"Ya hay {model.num_timesteps} pasos. Sube --timesteps para seguir.")

    print(f"Ejecución '{args.run}': etapa {stage + 1}/{len(STAGES)}, "
          f"{args.n_envs} entornos, {remaining} pasos por delante.")
    try:
        model.learn(remaining, callback=callback, reset_num_timesteps=not args.resume,
                    tb_log_name=args.run)
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    finally:
        callback.model = model
        callback.save_latest()
        print(f"Modelo guardado en {latest} (etapa {callback.stage + 1})")
        try:
            env.close()
        except (BrokenPipeError, EOFError, ConnectionError):
            pass   # on Windows, Ctrl+C also stops the worker processes


if __name__ == "__main__":
    main()
