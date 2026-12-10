"""Evaluate assistive PPO models with one or several low-level controllers (same seeds for all).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.evaluate_assist --tag step1_scripted ^
        --model ppo01=models/ppo_curriculum/ppo01/latest.zip ^
        --nav scripted --first-seed 25000 --episodes 200

    --model LABEL=PATH   (repeatable)  high-level PPO zip
    --nav LABEL=PATH     (repeatable)  nav zip, or "scripted"; the lookahead is read from the
                                       controller.json next to the nav zip (0.4 m for DAgger)
    Every model is evaluated with every controller on the same seeds.

Output: results/assist_nav/<tag>/<model>__<nav>_{summary,episodes}.json and comparison.csv
Seeds 40000+ are the FINAL TEST and are refused unless --allow-final-test is given.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from housekeeper.rl.assist_evaluation import (SCRIPTED, evaluate_parallel, format_summary,
                                              make_pool, save_results, sha256, summarize)
from housekeeper.rl.nav_model import read_controller_config

CSV_COLUMNS = ["model", "nav", "episodes", "reward_mean", "help_delivered", "help_total", "help_rate",
               "help_response_s_mean", "falls_alerted", "falls_total", "fall_rate", "fall_response_s_mean",
               "false_alarms", "unwanted_offers", "offers_out_of_reach", "alert_precision", "offer_precision",
               "collisions_per_episode", "episodes_with_collision", "person_collision_steps_total",
               "episodes_with_person_collision", "mean_distance_to_person", "time_in_personal_space_per_episode",
               "action_changes_per_episode", "metres_per_episode"]


def parse_pairs(items):
    out = []
    for item in items:
        label, _, path = item.partition("=")
        out.append((label, path or label))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--nav", action="append", default=None)
    parser.add_argument("--first-seed", type=int, default=25000)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--nav-lookahead", type=float, default=None, help="override (diagnostics only)")
    parser.add_argument("--out", type=Path, default=Path("results/assist_nav"))
    parser.add_argument("--allow-final-test", action="store_true")
    args = parser.parse_args()

    if args.first_seed + args.episodes > 40000 and not args.allow_final_test:
        raise SystemExit("Seeds 40000+ are the final test: refusing (use --allow-final-test only once).")
    folder = args.out / args.tag
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    models, navs = parse_pairs(args.model), parse_pairs(args.nav or ["scripted"])
    rows, t0 = [], time.time()
    pool = make_pool(args.workers)
    try:
        for nav_label, nav_path in navs:
            nav = SCRIPTED if nav_path == SCRIPTED else nav_path
            declared = None if nav == SCRIPTED else (read_controller_config(nav) or {}).get("lookahead")
            for label, path in models:
                episodes, info = evaluate_parallel(path, nav, seeds, pool, args.nav_lookahead)
                if nav != SCRIPTED:
                    expected = args.nav_lookahead if args.nav_lookahead is not None else declared
                    assert info["lookahead"] == [expected], (info, expected)
                    assert info["controller_class"] == ["PolicyController"], info
                summary = summarize(episodes)
                name = f"{label}__{nav_label}"
                meta = {"model": label, "model_path": path, "model_sha256": sha256(path),
                        "nav": nav_label, "nav_path": None if nav == SCRIPTED else nav,
                        "nav_sha256": None if nav == SCRIPTED else sha256(nav),
                        "controller": info, "declared_lookahead": declared,
                        "first_seed": args.first_seed, "episodes": args.episodes,
                        "seconds": round(time.time() - t0)}
                save_results(folder, name, episodes, summary, meta)
                print(format_summary(f"{name}  [controller {info['controller_class']}, lookahead {info['lookahead']}]",
                                     summary), flush=True)
                rows.append({"model": label, "nav": nav_label,
                             **{k: summary[k] for k in CSV_COLUMNS[2:]}})
    finally:
        pool.close()
        pool.join()
    with open(folder / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to {folder} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
