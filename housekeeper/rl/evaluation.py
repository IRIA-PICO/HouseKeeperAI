"""Reproducible evaluation of a policy in NavEnv.

The same code evaluates the hand-written baselines and, later, every trained
model, so that all the numbers we compare are measured in exactly the same way.

Reproducibility: episode i uses env.reset(seed=first_seed + i). The seed fixes
the obstacles, the person, the start pose and the goal, so two policies evaluated
with the same seeds face exactly the same tasks.

Metrics of one episode (see run_episode):
    success              goal reached before the time limit
    collided             at least one collision in the episode
    collisions           number of collisions (debounced, see NavEnv)
    person_collisions    collisions that started against the person
    episode_reward       sum of the rewards
    episode_length       steps (one step = 0.1 s)
    distance_travelled   m, path actually driven by the robot
    time_to_goal         s, only for successful episodes (NaN otherwise)
    initial_path_length  m, shortest A* path from the start to the goal
    reward_<term>        sum of each reward term, to see which one dominates
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


def run_episode(env, policy, seed: int, options: dict | None = None) -> dict:
    """Play one episode and return its metrics. env is an (unwrapped) NavEnv."""
    obs, info = env.reset(seed=seed, options=options)
    policy.reset(env, seed=seed)
    position = np.array(info["robot_pose"][:2])
    total_reward, distance, person_collisions = 0.0, 0.0, 0
    term_sums: dict[str, float] = defaultdict(float)
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.act(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        for name, value in info.get("reward_terms", {}).items():
            term_sums[name] += value
        new_position = np.array(info["robot_pose"][:2])
        distance += float(np.linalg.norm(new_position - position))
        position = new_position
        person_collisions += int(info["new_collision"] and info["collision_with_person"])

    success = bool(info["is_success"])
    return {
        "seed": seed,
        "success": success,
        "collided": info["collisions"] > 0,
        "collisions": info["collisions"],
        "person_collisions": person_collisions,
        "episode_reward": total_reward,
        "episode_length": info["steps"],
        "distance_travelled": distance,
        "time_to_goal": info["elapsed_time"] if success else math.nan,
        "initial_path_length": info["initial_path_length"],
        **{f"reward_{name}": value for name, value in term_sums.items()},
    }


def evaluate(env, policy, episodes: int, first_seed: int = 0, verbose: bool = False) -> list[dict]:
    """Run `episodes` episodes with seeds first_seed, first_seed + 1, ..."""
    results = []
    for i in range(episodes):
        result = run_episode(env, policy, seed=first_seed + i)
        results.append(result)
        if verbose:
            outcome = "success" if result["success"] else "time limit"
            print(f"  episode {i + 1:3d}/{episodes} seed={result['seed']:<5d} {outcome:<10} "
                  f"reward={result['episode_reward']:+7.2f} steps={result['episode_length']:3d} "
                  f"collisions={result['collisions']}")
    return results


def summarize(results: list[dict]) -> dict:
    """Aggregate metrics over episodes (means, plus std for the main ones)."""
    def column(key):
        return np.array([r[key] for r in results], dtype=float)

    successes = column("success").astype(bool)
    summary = {
        "episodes": len(results),
        "success_rate": float(successes.mean()),
        "collision_rate": float(column("collided").mean()),
        "collisions_per_episode": float(column("collisions").mean()),
        "person_collisions_per_episode": float(column("person_collisions").mean()),
    }
    for key in ("episode_reward", "episode_length", "distance_travelled"):
        summary[f"{key}_mean"] = float(column(key).mean())
        summary[f"{key}_std"] = float(column(key).std())
    times = column("time_to_goal")[successes]
    summary["time_to_goal_mean"] = float(times.mean()) if len(times) else math.nan
    summary["time_to_goal_std"] = float(times.std()) if len(times) else math.nan
    for key in sorted(k for k in results[0] if k.startswith("reward_")):
        summary[f"{key}_mean"] = float(column(key).mean())
    return summary


def format_summary(name: str, summary: dict) -> str:
    """A short human-readable table."""
    return "\n".join([
        f"== {name} ({summary['episodes']} episodes)",
        f"   success rate        {100 * summary['success_rate']:6.1f} %",
        f"   collision rate      {100 * summary['collision_rate']:6.1f} %   "
        f"({summary['collisions_per_episode']:.2f} collisions/episode)",
        f"   episode reward      {summary['episode_reward_mean']:+7.2f} +- {summary['episode_reward_std']:.2f}",
        f"   episode length      {summary['episode_length_mean']:7.1f} +- {summary['episode_length_std']:.1f} steps",
        f"   distance travelled  {summary['distance_travelled_mean']:7.2f} +- {summary['distance_travelled_std']:.2f} m",
        f"   time to goal        {summary['time_to_goal_mean']:7.2f} +- {summary['time_to_goal_std']:.2f} s "
        f"(successful episodes)",
    ])


def new_run_dir(category: str, name: str) -> Path:
    """results/<category>/<name>_<date-time>/ : a new folder, never overwritten."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / category / f"{name}_{stamp}"
    suffix = 1
    while path.exists():
        path = RESULTS_DIR / category / f"{name}_{stamp}_{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def save_results(folder: Path, config: dict, results: list[dict], summary: dict) -> None:
    """Write config.json, episodes.csv and summary.json into folder."""
    folder = Path(folder)
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(folder / "episodes.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
