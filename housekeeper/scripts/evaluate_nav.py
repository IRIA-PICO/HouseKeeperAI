"""Evaluate reference policies in NavEnv without rendering (the Stage 1 baseline).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.evaluate_nav                          # expert, greedy, random
    python -m housekeeper.scripts.evaluate_nav --policies expert --episodes 20
    python -m housekeeper.scripts.evaluate_nav --person                 # with the person
    python -m housekeeper.scripts.evaluate_nav --obstacles 6            # fixed number of obstacles

Each policy is saved in a new folder results/baselines/<policy>_<setting>_<date-time>/
with config.json, episodes.csv (one row per episode) and summary.json.

Evaluation seeds start at 10000 by default: a "test set" of tasks that training
(which uses small seeds) will not see first.
"""

from __future__ import annotations

import argparse
import time

from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.evaluation import evaluate, format_summary, new_run_dir, save_results, summarize
from housekeeper.rl.policies import POLICIES, make_policy

EVAL_FIRST_SEED = 10_000


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate reference NavEnv policies")
    parser.add_argument("--policies", nargs="+", choices=sorted(POLICIES),
                        default=["expert", "greedy", "random"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=EVAL_FIRST_SEED, help="seed of the first episode")
    parser.add_argument("--person", action="store_true", help="include the moving person")
    parser.add_argument("--obstacles", type=int, help="number of obstacles 0..6 (default random 3..6)")
    parser.add_argument("--no-save", action="store_true", help="only print the results")
    parser.add_argument("--verbose", action="store_true", help="print every episode")
    args = parser.parse_args()

    env_config = {"include_person": args.person, "num_obstacles": args.obstacles}
    env = NavEnv(**env_config)
    setting = "person" if args.person else "noperson"
    summaries = {}
    for name in args.policies:
        start = time.perf_counter()
        results = evaluate(env, make_policy(name), args.episodes, args.seed, verbose=args.verbose)
        summaries[name] = summary = summarize(results)
        print(format_summary(name, summary))
        print(f"   ({time.perf_counter() - start:.0f} s)")
        if not args.no_save:
            folder = new_run_dir("baselines", f"{name}_{setting}")
            config = {"policy": name, "episodes": args.episodes, "first_seed": args.seed,
                      "env": env_config, "nav_config": vars(env.config),
                      "reward_weights": vars(env.reward_weights)}
            save_results(folder, config, results, summary)
            print(f"   saved in {folder}")
    env.close()

    if len(summaries) > 1:
        print("\npolicy     success  collision  reward   length  distance  time_to_goal")
        for name, s in summaries.items():
            print(f"{name:<10} {100 * s['success_rate']:6.1f}%  {100 * s['collision_rate']:7.1f}%  "
                  f"{s['episode_reward_mean']:+7.2f}  {s['episode_length_mean']:6.1f}  "
                  f"{s['distance_travelled_mean']:7.2f}  {s['time_to_goal_mean']:9.2f}")


if __name__ == "__main__":
    main()
