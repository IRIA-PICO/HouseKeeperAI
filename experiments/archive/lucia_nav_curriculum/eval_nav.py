"""Evaluate a trained low-level policy and, optionally, watch it.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m experiments.archive.lucia_nav_curriculum.eval_nav models/nav/nav01/latest.zip
    python -m experiments.archive.lucia_nav_curriculum.eval_nav models/nav/nav01/latest.zip --render --episodes 5
    python -m experiments.archive.lucia_nav_curriculum.eval_nav models/nav/nav01/latest.zip --stage 1

By default it uses the full task (last curriculum stage) and episodes not seen in
training.
"""

from __future__ import annotations

import argparse

import numpy as np
from stable_baselines3 import PPO

from experiments.archive.lucia_nav_curriculum.train_nav import STAGES, CurriculumNavEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="path to a .zip model")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--stage", type=int, default=len(STAGES), choices=range(1, len(STAGES) + 1))
    parser.add_argument("--render", action="store_true", help="open the MuJoCo window")
    parser.add_argument("--seed", type=int, default=1_000_000)
    args = parser.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = CurriculumNavEnv(stage=args.stage - 1, render_mode="human" if args.render else None)

    successes, collisions, times = [], [], []
    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        successes.append(info["is_success"])
        collisions.append(info["collisions"])
        if info["is_success"]:
            times.append(info["elapsed_time"])
        if args.render:
            print(f"episodio {episode + 1}: éxito={info['is_success']} "
                  f"colisiones={info['collisions']}")
    env.close()

    print(f"\nEtapa {args.stage} ({STAGES[args.stage - 1]['name']}), {args.episodes} episodios")
    print(f"  éxito:                   {np.mean(successes):.1%}")
    print(f"  colisiones por episodio: {np.mean(collisions):.2f}")
    if times:
        print(f"  tiempo hasta la meta:    {np.mean(times):.1f} s (solo episodios con éxito)")


if __name__ == "__main__":
    main()
