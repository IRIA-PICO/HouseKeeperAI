#!/usr/bin/env python3
"""Train PPO agent on HK01Nav-v0 (low-level navigation).

Usage:
    python -m experiments.archive.early_navigation.train_nav --steps 100000 --learning-rate 3e-4
    python -m experiments.archive.early_navigation.train_nav --steps 50000 --seed 42 --save models/nav_ppo_50k
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import argparse
import time

try:
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    import numpy as np
except ImportError as e:
    print(f"ERROR: Missing dependency: {e}")
    print("Install with: pip install gymnasium stable-baselines3")
    exit(1)

import housekeeper.envs  # noqa: F401


class TimeCallback(BaseCallback):
    """Log training time and speed."""

    def __init__(self, total_steps, verbose=1):
        super().__init__(verbose)
        self.start_time = time.perf_counter()
        self.last_log_steps = 0
        self.last_log_time = self.start_time
        self.total_steps = total_steps

    def _on_step(self) -> bool:
        if self.n_calls % 10000 == 0 and self.n_calls > 0:
            elapsed = time.perf_counter() - self.start_time
            steps_this_log = self.num_timesteps - self.last_log_steps
            time_this_log = time.perf_counter() - self.last_log_time
            speed = steps_this_log / time_this_log if time_this_log > 0 else 0
            remaining = self.total_steps - self.num_timesteps
            eta_min = remaining / speed / 60 if speed > 0 else 0

            print(f"\n[{self.num_timesteps:,} steps] "
                  f"{elapsed/60:.1f}m elapsed | "
                  f"{speed:.0f} steps/s | "
                  f"ETA: {eta_min:.0f}m")

            self.last_log_steps = self.num_timesteps
            self.last_log_time = time.perf_counter()

        return True


def main():
    parser = argparse.ArgumentParser(description="Train PPO on HK01Nav-v0")
    parser.add_argument("--steps", type=int, default=100000, help="Total training steps")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=str, help="Path to save model (without extension)")
    parser.add_argument("--log-dir", type=str, default="logs/nav", help="TensorBoard log dir")
    args = parser.parse_args()

    print("=" * 70)
    print("PPO Training: HK01Nav-v0 (Low-level Navigation)")
    print("=" * 70)

    # Create environment
    print(f"\n1. Creating environment...")
    env = gym.make("HK01Nav-v0", render_mode=None)
    env.action_space.seed(args.seed)

    # Create model
    print(f"2. Creating PPO model (lr={args.learning_rate}, batch_size={args.batch_size})...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        verbose=0,
        tensorboard_log=None,  # Disable tensorboard logging
    )

    # Train
    print(f"3. Training for {args.steps:,} steps...")
    print(f"   (estimated time: {args.steps/50:.0f}-{args.steps/15:.0f} seconds on CPU)")
    start = time.perf_counter()

    model.learn(
        total_timesteps=args.steps,
        callback=TimeCallback(args.steps),
        log_interval=1,
    )

    elapsed = time.perf_counter() - start
    speed = args.steps / elapsed

    print(f"\n✓ Training complete!")
    print(f"  Elapsed: {elapsed/60:.1f} minutes")
    print(f"  Speed: {speed:.0f} steps/second")

    # Save model
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save)
        print(f"  Saved to: {args.save}.zip")

    env.close()


if __name__ == "__main__":
    main()
