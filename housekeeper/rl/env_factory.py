"""Create NavEnv instances for training: one environment or several in parallel.

Two kinds of vectorised environment (both from Stable-Baselines3):

    DummyVecEnv    all copies run one after the other in THIS process.
                   No speed-up, but simple and easy to debug.
    SubprocVecEnv  each copy runs in its own process, in parallel on several
                   CPU cores. Faster when the simulation is the bottleneck
                   (our case: MuJoCo physics is ~85% of the step time).

Windows notes:
  - Windows has no fork(): every subprocess is started with "spawn", which
    imports the training script again. That is why every script that creates a
    SubprocVecEnv must keep its code under `if __name__ == "__main__":`.
  - Starting each subprocess takes a few seconds (import MuJoCo, build the house).

Every copy is wrapped in a Monitor, which records the episode reward, length and
"is_success" so that SB3 can log rollout/ep_rew_mean, rollout/success_rate...
"""

from __future__ import annotations

from typing import Any

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from housekeeper.envs.nav_env import NavEnv


def make_nav_vec_env(n_envs: int = 1, seed: int | None = None, subprocess: bool | None = None,
                     env_kwargs: dict[str, Any] | None = None, env_cls: type = NavEnv) -> VecEnv:
    """n_envs copies of env_cls(**env_kwargs). Copy i is seeded with seed + i.

    subprocess: True = SubprocVecEnv, False = DummyVecEnv, None = automatic
                (SubprocVecEnv when n_envs > 1).
    env_kwargs: NavEnv arguments, e.g. {"include_person": False, "num_obstacles": 3}.
    env_cls:    NavEnv, or a subclass such as CurriculumNavEnv.
    """
    if subprocess is None:
        subprocess = n_envs > 1
    vec_env_cls = SubprocVecEnv if subprocess else DummyVecEnv
    vec_env_kwargs = {"start_method": "spawn"} if subprocess else None
    return make_vec_env(env_cls, n_envs=n_envs, seed=seed, env_kwargs=env_kwargs or {},
                        vec_env_cls=vec_env_cls, vec_env_kwargs=vec_env_kwargs,
                        monitor_kwargs={"info_keywords": ("is_success",)})
