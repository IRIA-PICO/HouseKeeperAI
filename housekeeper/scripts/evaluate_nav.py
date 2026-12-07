r"""Evaluate policies in NavEnv without rendering: the baselines and trained models.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.evaluate_nav                          # expert, greedy, random
    python -m housekeeper.scripts.evaluate_nav --policies expert --episodes 20
    python -m housekeeper.scripts.evaluate_nav --person                 # with the person
    python -m housekeeper.scripts.evaluate_nav --obstacles 6            # fixed number of obstacles
    python -m housekeeper.scripts.evaluate_nav --level 2 --policies expert greedy   # a curriculum level

    # A trained model (add --vecnormalize file.pkl if it was trained with VecNormalize)
    python -m housekeeper.scripts.evaluate_nav --model path\to\model.zip --person
    python -m housekeeper.scripts.evaluate_nav --model path\to\model.zip --policies expert greedy

Results go to a new folder (never overwritten) with config.json, episodes.csv
(one row per episode) and summary.json:
    results/baselines/<policy>_<setting>_<date-time>/     reference policies
    results/models/<model name>_<setting>_<date-time>/    trained models

Seeds (never mix them up):
    0, 1, 2...        training environments
    10000-10099       TEST set: final results only, never used to choose a model
    20000 and above   validation: periodic evaluation and model selection during training
    30000 and above   calibration of the curriculum levels
This script uses the test set by default. Use the same --seed and --episodes as
the baseline so that every policy faces exactly the same tasks.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from housekeeper.envs.curriculum_env import LEVELS, CurriculumNavEnv
from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.evaluation import evaluate, format_summary, new_run_dir, save_results, summarize
from housekeeper.rl.policies import POLICIES, ModelNavPolicy, make_policy

EVAL_FIRST_SEED = 10_000
DEFAULT_POLICIES = ["expert", "greedy", "random"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NavEnv policies")
    parser.add_argument("--policies", nargs="+", choices=sorted(POLICIES),
                        help=f"reference policies (default {' '.join(DEFAULT_POLICIES)}, "
                             "or none when --model is given)")
    parser.add_argument("--model", help="trained Stable-Baselines3 model (.zip)")
    parser.add_argument("--algo", choices=("ppo", "sac"), default="ppo", help="algorithm of --model")
    parser.add_argument("--vecnormalize", help="VecNormalize statistics (.pkl) saved with the model")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample the model actions instead of taking the most likely one")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=EVAL_FIRST_SEED, help="seed of the first episode")
    parser.add_argument("--person", action="store_true", help="include the moving person")
    parser.add_argument("--obstacles", type=int, help="number of obstacles 0..6 (default random 3..6)")
    parser.add_argument("--level", type=int, choices=sorted(LEVELS),
                        help="curriculum level (levels 1-4 ignore --person and --obstacles)")
    parser.add_argument("--no-save", action="store_true", help="only print the results")
    parser.add_argument("--verbose", action="store_true", help="print every episode")
    args = parser.parse_args()

    # (label, results category, policy factory)
    candidates = []
    if args.model:
        # runs/<run>/final_model.zip -> "<run>_final_model" (every run has a final_model.zip)
        model_path = Path(args.model)
        run_dir = model_path.parent.parent if model_path.parent.name == "checkpoints" else model_path.parent
        model_name = (f"{run_dir.name}_{model_path.stem}" if (run_dir / "config.json").exists()
                      else model_path.stem)
        candidates.append((model_name, "models",
                           lambda: ModelNavPolicy(args.model, args.algo, args.vecnormalize,
                                                  deterministic=not args.stochastic)))
    names = args.policies if args.policies is not None else ([] if args.model else DEFAULT_POLICIES)
    candidates += [(name, "baselines", lambda name=name: make_policy(name)) for name in names]

    env_config = {"include_person": args.person, "num_obstacles": args.obstacles}
    if args.level:
        env = CurriculumNavEnv(level=args.level, **env_config)
        env_config["level"] = args.level
    else:
        env = NavEnv(**env_config)
    setting = ("person" if args.person else "noperson") + (f"_level{args.level}" if args.level else "")
    summaries = {}
    for label, category, factory in candidates:
        start = time.perf_counter()
        results = evaluate(env, factory(), args.episodes, args.seed, verbose=args.verbose)
        summaries[label] = summary = summarize(results)
        print(format_summary(label, summary))
        print(f"   ({time.perf_counter() - start:.0f} s)")
        if not args.no_save:
            folder = new_run_dir(category, f"{label}_{setting}")
            config = {"policy": label, "episodes": args.episodes, "first_seed": args.seed,
                      "env": env_config, "nav_config": vars(env.config),
                      "reward_weights": vars(env.reward_weights)}
            if category == "models":
                config["model"] = {"path": str(Path(args.model).resolve()), "algo": args.algo,
                                   "vecnormalize": args.vecnormalize,
                                   "deterministic": not args.stochastic}
            save_results(folder, config, results, summary)
            print(f"   saved in {folder}")
    env.close()

    if len(summaries) > 1:
        width = max(10, *(len(label) for label in summaries))
        print(f"\n{'policy':<{width}} success  collision  reward   length  distance  time_to_goal")
        for label, s in summaries.items():
            print(f"{label:<{width}} {100 * s['success_rate']:6.1f}%  {100 * s['collision_rate']:7.1f}%  "
                  f"{s['episode_reward_mean']:+7.2f}  {s['episode_length_mean']:6.1f}  "
                  f"{s['distance_travelled_mean']:7.2f}  {s['time_to_goal_mean']:9.2f}")


if __name__ == "__main__":
    main()
