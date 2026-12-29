r"""Recompute the evaluation metrics of results that are already saved (no new episodes).

Each pattern is one group (for example one method with several seeds): the script
prints every results folder of the group and, if there are several, their mean +- std.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.analyze_results "results/models/conv_s*_person_*" "results/models/curr_s*_person_*"
    python -m housekeeper.scripts.analyze_results "results/baselines/*_person_2*" --out results/comparison/table.csv

Old episodes.csv files (before line_blocked / mean_speed existed) are completed:
    mean_speed     distance_travelled / (episode_length * control_dt)
    line_blocked   recomputed by resetting the same environment with the same seed
                   (the task only depends on the seed, the policy is not needed)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from housekeeper.envs.curriculum_env import CurriculumNavEnv
from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.evaluation import line_blocked, summarize

# (summary key, column title, scale) of the printed table
COLUMNS = [("success_rate", "success", 100), ("collision_free_success_rate", "cf_success", 100),
           ("collision_rate", "collision", 100), ("person_collision_rate", "person_coll", 100),
           ("collisions_per_episode", "coll/ep", 1), ("mean_speed_mean", "speed", 1),
           ("time_to_goal_mean", "t_goal", 1), ("blocked_success_rate", "blk_success", 100),
           ("blocked_collision_free_success_rate", "blk_cf_succ", 100),
           ("blocked_collision_rate", "blk_coll", 100),
           ("door_collision_free_success_rate", "door_cf_succ", 100),
           ("min_clearance_mean", "min_gap_cm", 100), ("near_fraction_mean", "near_10cm", 100),
           ("action_change_mean", "act_change", 1)]


def parse_value(text: str):
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


def load_episodes(folder: Path) -> list[dict]:
    """episodes.csv of a results folder, completed with line_blocked and mean_speed."""
    with open(folder / "episodes.csv", encoding="utf-8") as file:
        rows = [{k: parse_value(v) for k, v in row.items()} for row in csv.DictReader(file)]
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    dt = config["nav_config"]["control_dt"]
    for row in rows:
        row.setdefault("mean_speed", row["distance_travelled"] / max(row["episode_length"] * dt, 1e-9))
    if "line_blocked" not in rows[0]:
        env_config = dict(config["env"])
        level = env_config.pop("level", None)
        env = CurriculumNavEnv(level=level, **env_config) if level else NavEnv(**env_config)
        for row in rows:
            _, info = env.reset(seed=int(row["seed"]))
            row["line_blocked"] = line_blocked(env, np.array(info["robot_pose"][:2]))
        env.close()
    return rows


def format_row(label: str, values: dict, stds: dict | None = None) -> str:
    cells = []
    for key, _, scale in COLUMNS:
        value = values.get(key, float("nan")) * scale
        cell = f"{value:.1f}" if scale == 100 else f"{value:.2f}"
        if stds is not None:
            cell += f"+-{stds.get(key, float('nan')) * scale:.1f}" if scale == 100 else \
                    f"+-{stds.get(key, float('nan')) * scale:.2f}"
        cells.append(f"{cell:>13}")
    return f"{label:<62}" + "".join(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute metrics of saved evaluation results")
    parser.add_argument("patterns", nargs="+", help="glob of results folders, one group per pattern")
    parser.add_argument("--out", help="also write one row per folder to this CSV file")
    args = parser.parse_args()

    print(f"{'results folder':<62}" + "".join(f"{title:>13}" for _, title, _ in COLUMNS))
    print("(rates in %, speed in m/s, t_goal in s; blk_* = episodes with the straight line blocked)")
    table = []
    for pattern in args.patterns:
        folders = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "episodes.csv").exists())
        if not folders:
            print(f"(no results match {pattern})")
            continue
        summaries = []
        for folder in folders:
            summary = summarize(load_episodes(folder))
            summaries.append(summary)
            table.append({"folder": folder.name, "group": pattern, **summary})
            print(format_row(folder.name, summary))
        if len(summaries) > 1:
            keys = [key for key, _, _ in COLUMNS]
            mean = {k: float(np.nanmean([s.get(k, np.nan) for s in summaries])) for k in keys}
            std = {k: float(np.nanstd([s.get(k, np.nan) for s in summaries])) for k in keys}
            print(format_row(f"  MEAN +- STD of {len(summaries)}", mean, std))
        print()
    if args.out and table:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(dict.fromkeys(k for row in table for k in row))
        with open(args.out, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(table)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
