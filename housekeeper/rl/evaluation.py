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
    line_blocked         the straight line start -> goal crosses a wall, furniture or
                         an obstacle at the start (the robot has to go around)
    mean_speed           m/s, distance_travelled / episode time (low = hesitant or stuck)
    min_clearance        m, smallest free gap seen by the LiDAR between hull and anything
    near_fraction        share of steps with a free gap below NEAR_CLEARANCE
    action_change        mean squared change of the action per step (lower = smoother)
    door_task            start and goal on different sides of a hall wall (needs a door)
    reward_<term>        sum of each reward term, to see which one dominates

Summary metrics (see summarize) include the collision-free success rate (goal
reached without touching anything) and the same metrics restricted to the
episodes with a blocked straight line, the ones where avoiding matters.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from housekeeper.robot.hk01 import HULL_RADIUS, LIDAR_SITE_RADIUS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
NEAR_CLEARANCE = 0.10          # m of free gap
HALL_WALLS_Y = (-1.2, 1.2)     # the two walls with doorways, see assets/scenes/house.xml


def run_episode(env, policy, seed: int, options: dict | None = None) -> dict:
    """Play one episode and return its metrics. env is an (unwrapped) NavEnv."""
    obs, info = env.reset(seed=seed, options=options)
    policy.reset(env, seed=seed)
    position = np.array(info["robot_pose"][:2])
    blocked = line_blocked(env, position)
    door = any((position[1] - y) * (env.goal[1] - y) < 0 for y in HALL_WALLS_Y)
    previous_action = np.zeros(2)
    clearances, action_changes = [], []
    total_reward, distance, person_collisions = 0.0, 0.0, 0
    term_sums: dict[str, float] = defaultdict(float)
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.act(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        clipped = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        action_changes.append(float(np.sum((clipped - previous_action) ** 2)))
        previous_action = clipped
        clearances.append(info["min_lidar"] + LIDAR_SITE_RADIUS - HULL_RADIUS)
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
        "line_blocked": blocked,
        "mean_speed": distance / max(info["elapsed_time"], 1e-9),
        "min_clearance": min(clearances),
        "near_fraction": float(np.mean(np.array(clearances) < NEAR_CLEARANCE)),
        "action_change": float(np.mean(action_changes)),
        "door_task": door,
        **{f"reward_{name}": value for name, value in term_sums.items()},
    }


def line_blocked(env, start) -> bool:
    """True if the straight line start -> goal is not free right after reset."""
    return not env.world.robot_grid.line_is_free(start, env.goal)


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
    collided = column("collided").astype(bool)
    summary = {
        "episodes": len(results),
        "success_rate": float(successes.mean()),
        "collision_free_success_rate": float((successes & ~collided).mean()),
        "collision_rate": float(collided.mean()),
        "person_collision_rate": float((column("person_collisions") > 0).mean()),
        "collisions_per_episode": float(column("collisions").mean()),
        "person_collisions_per_episode": float(column("person_collisions").mean()),
    }
    if "line_blocked" in results[0]:
        blocked = column("line_blocked").astype(bool)
        summary["blocked_episodes"] = int(blocked.sum())
        if blocked.any():
            summary["blocked_success_rate"] = float(successes[blocked].mean())
            summary["blocked_collision_free_success_rate"] = float((successes & ~collided)[blocked].mean())
            summary["blocked_collision_rate"] = float(collided[blocked].mean())
    if "door_task" in results[0]:
        doors = column("door_task").astype(bool)
        summary["door_episodes"] = int(doors.sum())
        if doors.any():
            summary["door_success_rate"] = float(successes[doors].mean())
            summary["door_collision_free_success_rate"] = float((successes & ~collided)[doors].mean())
            summary["door_collision_rate"] = float(collided[doors].mean())
    for key in ("episode_reward", "episode_length", "distance_travelled", "mean_speed",
                "min_clearance", "near_fraction", "action_change"):
        if key not in results[0]:
            continue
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
    lines = [
        f"== {name} ({summary['episodes']} episodes)",
        f"   success rate        {100 * summary['success_rate']:6.1f} %",
        f"   collision-free succ {100 * summary['collision_free_success_rate']:6.1f} %",
        f"   collision rate      {100 * summary['collision_rate']:6.1f} %   "
        f"({summary['collisions_per_episode']:.2f} collisions/episode)",
        f"   person collisions   {100 * summary['person_collision_rate']:6.1f} % of episodes",
        f"   episode reward      {summary['episode_reward_mean']:+7.2f} +- {summary['episode_reward_std']:.2f}",
        f"   episode length      {summary['episode_length_mean']:7.1f} +- {summary['episode_length_std']:.1f} steps",
        f"   distance travelled  {summary['distance_travelled_mean']:7.2f} +- {summary['distance_travelled_std']:.2f} m",
        f"   time to goal        {summary['time_to_goal_mean']:7.2f} +- {summary['time_to_goal_std']:.2f} s "
        f"(successful episodes)",
    ]
    if "mean_speed_mean" in summary:
        lines.append(f"   mean speed          {summary['mean_speed_mean']:7.2f} m/s")
    if summary.get("blocked_episodes"):
        lines.append(f"   blocked line ({summary['blocked_episodes']:3d})  success "
                     f"{100 * summary['blocked_success_rate']:.1f} %, collision-free "
                     f"{100 * summary['blocked_collision_free_success_rate']:.1f} %, collision "
                     f"{100 * summary['blocked_collision_rate']:.1f} %")
    if "min_clearance_mean" in summary:
        lines.append(f"   min clearance       {100 * summary['min_clearance_mean']:7.1f} cm (mean of episodes)")
        lines.append(f"   time closer 10 cm   {100 * summary['near_fraction_mean']:7.1f} % of steps")
        lines.append(f"   action change       {summary['action_change_mean']:7.3f} (lower = smoother)")
    if summary.get("door_episodes"):
        lines.append(f"   door tasks   ({summary['door_episodes']:3d})  success "
                     f"{100 * summary['door_success_rate']:.1f} %, collision-free "
                     f"{100 * summary['door_collision_free_success_rate']:.1f} %, collision "
                     f"{100 * summary['door_collision_rate']:.1f} %")
    return "\n".join(lines)


def new_run_dir(category: str, name: str, root: Path = RESULTS_DIR) -> Path:
    """<root>/<category>/<name>_<date-time>/ : a new folder, never overwritten."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = root / category / f"{name}_{stamp}"
    suffix = 1
    while path.exists():
        path = root / category / f"{name}_{stamp}_{suffix}"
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
