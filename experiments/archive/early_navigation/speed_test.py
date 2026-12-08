#!/usr/bin/env python3
"""Quick benchmark to measure PPO training speed on nav_env."""

import time
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np

# Register environments
import housekeeper.envs  # noqa: F401

print("=" * 70)
print("HouseKeeperAI - Training Speed Test (NAV ENV)")
print("=" * 70)

# Configuration
TEST_STEPS = 5000
LEARNING_RATE = 3e-4
BATCH_SIZE = 32
N_STEPS = 128

print(f"\nConfig:")
print(f"  Test steps:    {TEST_STEPS}")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Batch size:    {BATCH_SIZE}")
print(f"  N steps:       {N_STEPS}")

# Create environment
print(f"\n1. Creating environment HK01Nav-v0...")
start = time.perf_counter()
env = gym.make("HK01Nav-v0", render_mode=None)
env_time = time.perf_counter() - start
print(f"   OK in {env_time:.2f}s")

# Create model
print(f"\n2. Creating PPO model...")
start = time.perf_counter()
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    n_steps=N_STEPS,
    verbose=0,
    tensorboard_log=None,
)
model_time = time.perf_counter() - start
print(f"   OK in {model_time:.2f}s")

# Warm-up
print(f"\n3. Warm-up: running 100 steps...")
start = time.perf_counter()
model.learn(total_timesteps=100, log_interval=None)
warmup_time = time.perf_counter() - start
warmup_speed = 100 / warmup_time
print(f"   100 steps in {warmup_time:.2f}s ({warmup_speed:.1f} steps/s)")

# Main benchmark
print(f"\n4. Benchmark: running {TEST_STEPS} steps...")
start = time.perf_counter()
model.learn(total_timesteps=TEST_STEPS, log_interval=None, reset_num_timesteps=False)
training_time = time.perf_counter() - start
training_speed = TEST_STEPS / training_time

print(f"   {TEST_STEPS} steps in {training_time:.2f}s ({training_speed:.1f} steps/s)")

# Results
print("\n" + "=" * 70)
print("RESULTS & EXTRAPOLATIONS")
print("=" * 70)

training_speeds = [warmup_speed, training_speed]
avg_speed = np.mean(training_speeds)

print(f"\nAverage speed: {avg_speed:.1f} steps/s")
print(f"\nEstimated time to reach:")

milestones = [10_000, 50_000, 100_000, 500_000, 1_000_000]
for steps in milestones:
    hours = steps / avg_speed / 3600
    if hours < 0.1:
        print(f"  {steps:>8,} steps: {hours*3600:.0f}s")
    else:
        print(f"  {steps:>8,} steps: {hours:.1f}h")

env.close()

print("\n" + "=" * 70)
print("RECOMENDATIONS")
print("=" * 70)
print(f"""
Quick test (validate):
  → 10,000 steps (~{10_000/avg_speed/60:.0f} min)

Early convergence:
  → 50,000 steps (~{50_000/avg_speed/60:.0f} min)

Good policy:
  → 100,000 steps (~{100_000/avg_speed/60:.0f} min)

Production:
  → 500,000 steps (~{500_000/avg_speed/60:.0f} min)

Full training:
  → 1,000,000 steps (~{1_000_000/avg_speed/60:.0f} min)
""")
