r"""Measure how fast NavEnv runs, to choose the number of parallel environments.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.benchmark_nav                    # environment only, 1 2 4 8 envs
    python -m housekeeper.scripts.benchmark_nav --envs 1 4 6 --person
    python -m housekeeper.scripts.benchmark_nav --ppo              # also PPO training speed

Two measurements:
  1. Environment only (random actions, no learning): the maximum speed the
     simulation can deliver with n_envs copies.
  2. PPO (--ppo): real training speed, including the network updates. The
     rollout is always 2048 steps in total (n_steps = 2048 / n_envs) so that every
     setting does the same amount of learning per step.

Close other heavy programs while measuring (or another training), and plug the
laptop in: on battery Windows slows the CPU down.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

ROLLOUT_STEPS = 2048


def benchmark_env(n_envs: int, steps_per_env: int, env_kwargs: dict) -> tuple[float, float]:
    """(startup seconds, environment steps per second) with random actions."""
    from housekeeper.rl.env_factory import make_nav_vec_env

    start = time.perf_counter()
    vec_env = make_nav_vec_env(n_envs, seed=0, env_kwargs=env_kwargs)
    vec_env.reset()
    startup = time.perf_counter() - start
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    for _ in range(steps_per_env):
        vec_env.step(rng.uniform(-1, 1, size=(n_envs, 2)).astype(np.float32))
    speed = n_envs * steps_per_env / (time.perf_counter() - start)
    vec_env.close()
    return startup, speed


def benchmark_ppo(n_envs: int, total_steps: int, env_kwargs: dict, device: str) -> float:
    """Training steps per second of PPO (rollouts + updates)."""
    from stable_baselines3 import PPO

    from housekeeper.rl.env_factory import make_nav_vec_env

    vec_env = make_nav_vec_env(n_envs, seed=0, env_kwargs=env_kwargs)
    model = PPO("MlpPolicy", vec_env, n_steps=ROLLOUT_STEPS // n_envs, batch_size=64,
                seed=0, device=device, verbose=0)
    model.learn(ROLLOUT_STEPS)   # warm-up: the first rollout also starts the processes
    start = time.perf_counter()
    model.learn(total_steps, reset_num_timesteps=False)
    speed = total_steps / (time.perf_counter() - start)
    vec_env.close()
    return speed


def main() -> None:
    parser = argparse.ArgumentParser(description="NavEnv speed benchmark")
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--steps-per-env", type=int, default=600)
    parser.add_argument("--person", action="store_true", help="include the moving person")
    parser.add_argument("--ppo", action="store_true", help="also measure PPO training speed")
    parser.add_argument("--ppo-steps", type=int, default=2 * ROLLOUT_STEPS,
                        help="PPO steps measured after a warm-up rollout")
    parser.add_argument("--device", default="cpu", help="torch device for PPO: cpu or cuda")
    parser.add_argument("--torch-threads", type=int, default=1,
                        help="CPU threads for the network (1 is usually best for a small MLP)")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.torch_threads)
    env_kwargs = {"include_person": args.person}
    print(f"CUDA available: {torch.cuda.is_available()}  |  person: {args.person}  |  "
          f"torch threads: {args.torch_threads}")

    print("\n1. Environment only (random actions)")
    print("   n_envs  startup   steps/s  speed-up")
    base = None
    for n_envs in args.envs:
        startup, speed = benchmark_env(n_envs, args.steps_per_env, env_kwargs)
        base = base or speed
        print(f"   {n_envs:6d}  {startup:6.1f} s  {speed:8.0f}  {speed / base:7.2f}x")

    if args.ppo:
        print(f"\n2. PPO training (rollout of {ROLLOUT_STEPS} steps, batch 64, 10 epochs, device {args.device})")
        print("   n_envs   steps/s   time for 100k steps")
        for n_envs in args.envs:
            speed = benchmark_ppo(n_envs, args.ppo_steps, env_kwargs, args.device)
            print(f"   {n_envs:6d}  {speed:8.0f}   {100_000 / speed / 60:6.1f} min")


if __name__ == "__main__":
    main()
